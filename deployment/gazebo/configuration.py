"""Load experiment profiles with explicit, relative JSON inheritance."""
import copy
import json
import math
from pathlib import Path


def merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result


def load_config(path, visited=None):
    path = Path(path).resolve()
    visited = set() if visited is None else visited
    if path in visited:
        raise ValueError("Circular experiment profile inheritance")
    visited.add(path)
    config = json.loads(path.read_text())
    similarity = config.pop("similarity", None)
    parent = config.pop("extends", None)
    if parent:
        config = merge(load_config(path.parent / parent, visited), config)
    if similarity:
        config = scale_scene(config, **similarity)
    return config


def scale_scene(config, space, time=1.0):
    """Resolve a scaled deployment from one canonical planar experiment.

    IDs, angles, sample counts, reference indices and physics watchdog wall
    seconds stay unchanged. Dynamic limits use length/time dimensional units.
    """
    if not all(math.isfinite(v) and v > 0 for v in (space, time)):
        raise ValueError("Similarity scales must be finite and positive")
    result = copy.deepcopy(config)
    def scale_fields(obj, names, factor):
        for name in names:
            if name in obj:
                obj[name] *= factor
    result["arena_size"] = [v * space for v in result["arena_size"]]
    result["lane_width"] *= space
    scale_fields(result, ("road_guard_tolerance",), space)
    # The old junction has a 0.1 m join padding; it must scale too.
    result["map"].setdefault("reference_join_padding", .1)
    scale_fields(result["map"], ("approach_extent", "corner_radius", "marking_width",
                                 "dash_length", "dash_gap", "reference_join_padding"), space)
    scale_fields(result["camera"], ("height",), space)
    scale_fields(result["vehicle"], ("length", "width", "wheel_radius", "wheel_width",
                                     "tag_size", "tag_height"), space)
    scale_fields(result["vehicle"], ("max_speed", "max_lateral_speed"), space / time)
    scale_fields(result["vehicle"], ("max_yaw_rate",), 1 / time)
    scale_fields(result["vehicle"], ("max_acceleration",), space / time**2)
    scale_fields(result["vehicle"], ("max_yaw_acceleration",), 1 / time**2)
    scale_fields(result["lidar"], ("range_min", "range_max"), space)
    for tag in result["ground_tags"]:
        scale_fields(tag, ("x", "y", "size"), space)
    for car in result["cars"]:
        scale_fields(car, ("x", "y", "spawn_distance"), space)
    traffic = result.get("traffic", {})
    scale_fields(traffic, ("holding_distance", "exit_margin"), space)
    scale_fields(traffic, ("speed",), space / time)
    result["similarity_contract"] = {"space_scale": space, "time_scale": time}
    return result
