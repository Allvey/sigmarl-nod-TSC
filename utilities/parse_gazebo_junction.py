"""VMAS map built from the same pure geometry/configuration as the Gazebo world."""
from pathlib import Path
import numpy as np
import torch

from deployment.gazebo.configuration import load_config
from deployment.gazebo.local_junction import prepare, reference_routes, shared_road_boundaries
from utilities.constants import SCENARIOS


class ParseGazeboJunction:
    def __init__(self, scenario_type="CPM_mixed_jetauto", device="cpu"):
        layout = SCENARIOS[scenario_type]
        self.config, self.geometry = prepare(load_config(Path(__file__).resolve().parents[1] / layout["deployment_profile"]))
        self.space_scale = layout["space_scale"]
        if not np.isclose(self.config["lane_width"] / self.space_scale, layout["lane_width"]):
            raise ValueError("Training layout and Gazebo profile lane widths disagree")
        for key in ("length", "width"):
            if not np.isclose(self.config["vehicle"][key] / self.space_scale, layout["vehicle"][key]):
                raise ValueError("Training vehicle dimensions and Gazebo profile disagree")
        self.bounds = {"min_x": layout["x_dim_min"], "max_x": layout["x_dim_max"],
                       "min_y": layout["y_dim_min"], "max_y": layout["y_dim_max"]}
        def tensor(points):
            return torch.tensor(np.asarray(points) / self.space_scale, dtype=torch.float32, device=device)
        self.lanelets_all = []
        for lane in self.geometry["lanelets"]:
            item = dict(lane)
            for key in ("center_line", "left_boundary", "right_boundary"):
                item[key] = tensor(lane[key])
            self.lanelets_all.append(item)
        self.neighboring_lanelets_idx = []
        self.reference_paths = []
        w, extent, radius = self.config["lane_width"], self.config["map"]["approach_extent"], self.config["map"]["corner_radius"]
        # Dense, uniform samples make CPM_mixed's index 6 .. N/2 spawn window
        # well-defined on this smaller map; no fixed car/approach assignments.
        self.reference_spacing_model = layout.get("reference_spacing_model", 0.02)
        for route in self.geometry["routes"]["intersection"]:
            points = np.asarray(route["center_line"]) / self.space_scale
            arc = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
            grid = np.linspace(0, arc[-1], int(np.ceil(arc[-1] / self.reference_spacing_model)) + 1)
            line = np.column_stack([np.interp(grid, arc, points[:, axis]) for axis in (0, 1)])
            vectors = np.diff(line, axis=0)
            lengths = np.linalg.norm(vectors, axis=1)
            vectors /= lengths[:, None]
            yaw = np.arctan2(vectors[:, 1], vectors[:, 0])
            left, right = shared_road_boundaries(route, w, extent, radius)
            self.reference_paths.append({
                "lanelet_IDs": route["lanelet_ids"], "approach": route["approach"], "maneuver": route["maneuver"],
                "center_line": torch.tensor(line, dtype=torch.float32, device=device),
                "center_line_yaw": torch.tensor(np.r_[yaw, yaw[-1]], dtype=torch.float32, device=device),
                "center_line_vec_normalized": torch.tensor(vectors, dtype=torch.float32, device=device),
                "center_line_vec_mean_length": float(lengths.mean()),
                "left_boundary": tensor(left), "right_boundary": tensor(right),
                "left_boundary_shared": tensor(left), "right_boundary_shared": tensor(right), "is_loop": False})
        self.reference_paths_intersection = self.reference_paths
        self.reference_paths_merge_in, self.reference_paths_merge_out = [], []
        # Lateral pavement containment uses Gazebo's 2.5 cm curb tolerance.
        # Extend only arm ends so CPM_mixed entry/exit respawns are not also
        # misclassified as whole-environment road collisions.
        margin = layout["lane_collision_margin"] * self.space_scale
        collision_extent = extent + max(self.config["vehicle"]["length"], self.config["vehicle"]["width"]) + margin
        route = reference_routes(w + margin, collision_extent, radius)[6]
        left, right = shared_road_boundaries(route, w + margin, collision_extent, radius)
        ring = np.concatenate([left, right[::-1]]) / self.space_scale
        self.collision_regions = [[ring.tolist()]]
        shapes = [{"kind": "polygon", "points": (np.asarray(tri) / self.space_scale).tolist(),
                   "color": [0.45, 0.45, 0.45]} for tri in self.geometry["road_triangles"]]
        shapes.extend({"kind": "line", "points": (np.asarray(mark["points"]) / self.space_scale).tolist(),
                       "color": [1, 1, 1] if mark["style"] == "solid" else [1, .85, .05], "width": 1.5}
                      for mark in self.geometry["markings"])
        self.render_asset = {"shapes": shapes}
