"""Sample CPM vehicle poses near their assigned route entrances."""
import copy
import math
import secrets
import uuid
import numpy as np


def sample_spawns(config, geometry):
    if __package__:
        from .cpm_map import sample_route
        from .cpm_road import CPMRoad
        from .policy_contract import footprint
    else:
        from cpm_map import sample_route
        from cpm_road import CPMRoad
        from policy_contract import footprint
    result = copy.deepcopy(config)
    settings = result.get("spawn_randomization", {})
    if not settings.get("enabled", False):
        return result
    if result.get("scenario") != "CPM_mixed":
        raise ValueError("Random entrance spawns currently require the canonical CPM map")
    low, high = settings["distance_min_m"], settings["distance_max_m"]
    if not all(math.isfinite(x) for x in (low, high)) or not 0 <= low < high:
        raise ValueError("Invalid entrance spawn distance interval")
    length, width = result["vehicle"]["length"], result["vehicle"]["width"]
    clearance = 1.2 * math.hypot(length, width)
    seed = settings.get("seed")
    seed = secrets.randbits(63) if seed is None else seed
    rng = np.random.default_rng(seed)
    road = CPMRoad(geometry)
    accepted = []
    for car in result["cars"]:
        route = geometry.get("active_routes", geometry["routes"])[car["route_group"]][car["route_index"]]
        for _ in range(500):
            distance = float(rng.uniform(low, high))
            try:
                x, y, heading = sample_route(route["center_line"], distance)
            except ValueError:
                continue
            if any(math.hypot(x - a, y - b) < clearance for a, b in accepted):
                continue
            if road.violating_point(footprint([x, y, heading], length, width)) is not None:
                continue
            car.update(x=x, y=y, yaw=heading, spawn_distance=distance,
                       route_lanelet_ids=route["lanelet_ids"])
            accepted.append((x, y))
            break
        else:
            raise ValueError("Cannot place " + car["name"] + " safely in the entrance spawn window")
    result["spawn_sample"] = {"id": uuid.uuid4().hex, "seed": int(seed),
                              "distance_interval_m": [low, high], "minimum_center_separation_m": clearance}
    return result
