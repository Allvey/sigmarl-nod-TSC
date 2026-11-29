"""Shared JetAuto environment for the isolated original SigmaRL/XP-MARL trainer.

Only environment geometry, vehicle parameters and CPM-style spawning are adapted.
The vendored Actor, learned priorities, action propagation and PPO stay unchanged.
Reward selection is shared with NOD; new runs default to the original CPM reward.
"""
import hashlib
import importlib
import importlib.util
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
SCENE = "CPM_mixed_jetauto"


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_jetauto_scene(base, reward_version=None, contract_override=None):
    import torch
    from vmas.simulator.core import Agent, Box
    from utilities.colors import colors
    # Upstream remains first on sys.path; current utilities are never imported.
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from deployment.gazebo.configuration import load_config
    layout = runpy.run_path(str(ROOT / "utilities/constants.py"))["SCENARIOS"][SCENE]
    constants = importlib.import_module("utilities.constants")
    constants.SCENARIOS[SCENE] = layout
    constants.AGENTS.update(layout["vehicle"])
    parser = load_file("shared_jetauto_parser", ROOT / "utilities/parse_gazebo_junction.py")
    physics = load_file("shared_jetauto_physics", ROOT / "utilities/gazebo_planar_bicycle.py")
    reward = load_file("shared_jetauto_reward", ROOT / "utilities/jetauto_reward.py")
    selected_reward = reward_version or reward.REWARD_VERSION
    contract = contract_override or reward.reward_contract(selected_reward)
    if contract.get("version") != selected_reward:
        raise ValueError("Reward version and coefficients disagree")
    collision = load_file("shared_vehicle_collision_version", ROOT / "utilities/vehicle_collision.py")
    artwork = load_file("shared_jetauto_artwork", ROOT / "utilities/map_asset_rendering.py")
    road = load_file("shared_jetauto_road", ROOT / "utilities/road_collision.py")
    manager = importlib.import_module("utilities.map_manager")
    original_xml = manager.ParseXML
    manager.ParseXML = lambda scenario_type, device="cpu", **kwargs: (
        parser.ParseGazeboJunction(scenario_type, device) if scenario_type == SCENE
        else original_xml(scenario_type, device, **kwargs))
    source_paths = [Path(__file__).resolve(), ROOT / "utilities/parse_gazebo_junction.py",
                    ROOT / "utilities/gazebo_planar_bicycle.py", ROOT / "utilities/road_collision.py",
                    ROOT / "utilities/jetauto_reward.py",
                    ROOT / "utilities/vehicle_collision.py",
                    ROOT / "utilities/map_asset_rendering.py",
                    ROOT / "deployment/gazebo/local_junction.py", ROOT / layout["deployment_profile"],
                    ROOT / "deployment/gazebo/config/vmas_local_junction.json",
                    ROOT / "deployment/gazebo/config/jetauto_local_junction.json",
                    ROOT / "deployment/gazebo/config/jetauto_a1.json"]
    record = {"scenario": SCENE, "environment_adapter": "shared_" + selected_reward,
              "reward_version": selected_reward, "reward_contract": contract, "space_scale": layout["space_scale"],
              "vehicle_collision_version": collision.COLLISION_VERSION,
              "time_scale": layout["time_scale"], "vehicle_model_m": layout["vehicle"],
              "lane_width_model_m": layout["lane_width"], "sampling": "CPM_mixed_random_path_and_first_half_point",
              "resolved_deployment_profile": load_config(ROOT / layout["deployment_profile"]),
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}}

    class JetAutoScenario(reward.JetAutoRewardMixin, base):
        _evaluation_scene_assets = record
        jetauto_reward_version = selected_reward
        jetauto_reward_contract = contract

        def _init_params(self, batch_dim, device, **kwargs):
            kwargs["scenario_type"] = SCENE
            super()._init_params(batch_dim, device, **kwargs)
            if list(self.parameters.cpm_scenario_probabilities) != [1., 0., 0.]:
                raise ValueError("The local JetAuto map has intersection routes only")
            self.world_x_dim, self.world_y_dim = layout["world_x_dim"], layout["world_y_dim"]
            self.normalizers.pos_world = torch.tensor([self.world_x_dim, self.world_y_dim], device=device)
            self.render_origin, self.viewer_zoom = layout["render_origin"], layout["viewer_zoom"]
            self.viewer_size = tuple(layout["viewer_size"])
            paths = self.map.parser.reference_paths
            capacity = max(len(path[key]) for path in paths for key in ("left_boundary_shared", "right_boundary_shared"))
            for key in ("left_boundary", "right_boundary"):
                old = getattr(self.ref_paths_agent_related, key)
                if old.shape[-2] < capacity:
                    setattr(self.ref_paths_agent_related, key, torch.zeros(batch_dim, self.n_agents, capacity, 2, device=device))
            self._physical_road = road.RoadBoundaryCollision(self.map.parser.collision_regions, device=device)

        def _init_world(self, batch_dim, device):
            return physics.GazeboActuatorWorld(batch_dim, device, dt=self.parameters.dt,
                                               x_semidim=torch.tensor(self.world_x_dim, device=device),
                                               y_semidim=torch.tensor(self.world_y_dim, device=device))

        def _init_agents(self, world):
            for index in range(self.n_agents):
                dynamics = physics.GazeboPlanarBicycle(world, self.map.parser.config["vehicle"],
                                                       layout["space_scale"], layout["time_scale"])
                world.add_agent(Agent(name="agent_" + str(index),
                    shape=Box(length=self.agent_length, width=self.agent_width), color=tuple(colors[index]),
                    collide=False, render_action=False, u_range=[self.max_speed, self.max_steering_angle],
                    u_multiplier=[1, 1], max_speed=(dynamics.max_x**2 + dynamics.max_y**2)**.5,
                    drag=0., dynamics=dynamics))

        def _reset_scenario_related_ref_paths(self, env_i, is_reset_single_agent, agent_index):
            self.ref_paths_agent_related.scenario_id[env_i, :] = 1
            return self.ref_paths_map_related.long_term_intersection, self.ref_paths_map_related.point_extended_intersection

        def _reset_init_state(self, env_i, i_agent, is_reset_single_agent,
                              is_use_state_buffer, initial_state, ref_paths_scenario, agents):
            if is_use_state_buffer:
                raise ValueError("JetAuto baseline requires challenging state-buffer replay to be disabled")
            i_agent = int(i_agent)
            for _ in range(2000):
                path_id = torch.randint(0, len(ref_paths_scenario), (1,)).item()
                path = ref_paths_scenario[path_id]
                point_id = torch.randint(6, len(path["center_line"]) // 2, (1,)).item()
                self.ref_paths_agent_related.path_id[env_i, i_agent] = path_id
                self.ref_paths_agent_related.point_id[env_i, i_agent] = point_id
                agents[i_agent].set_pos(path["center_line"][point_id], batch_index=env_i)
                if not is_reset_single_agent and i_agent == 0:
                    break
                count = self.n_agents if is_reset_single_agent else i_agent + 1
                positions = torch.stack([agent.state.pos[env_i] for agent in agents[:count]])
                distances = (positions[i_agent] - positions).square().sum(-1)
                distances[i_agent] = distances.max() + 1
                if distances.min() >= self.constants.reset_agent_min_distance**2:
                    break
            else:
                raise RuntimeError("Could not find a safe JetAuto CPM-style spawn")
            yaw = path["center_line_yaw"][point_id]
            speed = torch.rand(1, device=self.world.device) * self.max_speed
            agents[i_agent].set_rot(yaw, batch_index=env_i)
            agents[i_agent].set_vel(torch.hstack((speed * torch.cos(yaw), speed * torch.sin(yaw))), batch_index=env_i)
            return path, path_id

        def _update_state_before_rewarding(self, agent, agent_index):
            result = super()._update_state_before_rewarding(agent, agent_index)
            if agent_index == 0:
                self.collisions.with_lanelets.copy_(self._physical_road(self.vertices))
            return result

        def extra_render(self, env_index=0):
            # Paint the actual pavement, without the upstream XML lanelet
            # connectors crossing the centre of the local junction.
            import time
            from vmas.simulator import rendering
            if self.parameters.is_real_time_rendering:
                time.sleep(max(0., self.world.dt - (time.time() - self.timer.render_begin)))
                self.timer.render_begin = time.time()
            geoms = list(artwork.static_map_geometries(self.map.parser, rendering))
            text = rendering.TextLine(text=f"XP-MARL | step {int(self.timer.step[env_index])}",
                                      x=14, y=self.viewer_size[1] - 26, font_size=13)
            geoms.append(text)
            return geoms

    return JetAutoScenario
