"""Canonical CPM geometry, footprint guard and old-weight deployment mapping."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deployment/gazebo"))
from configuration import load_config
from cpm_map import prepare, read_map
from cpm_road import CPMRoad
from policy_contract import footprint, resolve_speed_limit, native_world_velocity
from cpm_spawns import sample_spawns


def test_canonical_profile_has_scaled_training_vehicles_and_valid_spawns():
    config, geo = prepare(load_config(ROOT / "deployment/gazebo/config/vmas_cpm_mixed.json"))
    assert geo == read_map(3.)
    assert config["arena_size"] == [15., 13.5]
    assert config["lane_width"] == pytest.approx(.45)
    assert [config["vehicle"][k] for k in ("length", "width")] == [.48, .24]
    assert len(config["cars"]) == 4
    road = CPMRoad(geo)
    for car in config["cars"]:
        assert road.violating_point(footprint([car["x"], car["y"], car["yaw"]], .48, .24), .025) is None
    assert not road.contains([100, 100])
    assert road.violating_point(footprint([100, 100, 0], .48, .24), .025) is not None
    assert not config["traffic"]["enabled"]


@pytest.mark.parametrize("profile", ("vmas_cpm_mixed.json", "jetauto_cpm_policy.json"))
def test_old_cpm_checkpoint_preserves_native_references_and_coordinate_offset(profile):
    from policy_worker import ExternalPolicy
    model = ROOT / "checkpoints/nod_error_scale_repeat/seed5080868027432654403/02_control"
    if not model.is_dir():
        pytest.skip("Historical CPM weights are required")
    config, geo = prepare(load_config(ROOT / "deployment/gazebo/config" / profile))
    policy = ExternalPolicy(model, config, geo)
    try:
        request = {"protocol": 2, "session": "cpm-map", "seq": 1, "stamp": 1.,
                   "states": {c["name"]: [c["x"], c["y"], c["yaw"], .02, .01, .03] for c in config["cars"]},
                   "previous_actions": {c["name"]: [.1, .05] for c in config["cars"]}}
        reply = policy.infer(request)
        assert reply["observation_shape"] == [1, 4, 32]
        assert policy.manifest["model_origin"] == [2.25, 2.]
        assert policy.manifest["checkpoint"] == "reward7.38"
        assert policy.manifest["footprint_matches_training"] == (profile == "vmas_cpm_mixed.json")
        speed_limit = .5 if profile == "jetauto_cpm_policy.json" else .2
        assert policy.manifest["time_scale"] == pytest.approx(3 / speed_limit)
        assert policy.manifest["control_interval_sim_s"] == pytest.approx(.05 * 3 / speed_limit)
        for i, car in enumerate(config["cars"]):
            agent = policy.scenario.world.agents[i]
            assert agent.shape.length == pytest.approx(config["vehicle"]["length"] / 3)
            assert agent.shape.width == pytest.approx(config["vehicle"]["width"] / 3)
            torch.testing.assert_close(agent.state.pos[0], torch.tensor(np.array([car["x"], car["y"]]) / 3 + [2.25, 2.], dtype=torch.float32))
            path = policy.scenario.map.parser.reference_paths_intersection[car["route_index"]]["center_line"].numpy()
            np.testing.assert_allclose(policy.manifest["reference_paths_world_m"][car["name"]], (path - [2.25, 2.]) * 3)
        assert {r["maneuver"] for r in policy.vehicle_routes.values()} == {"straight", "left", "right"}
        broken = json.loads(json.dumps(geo))
        broken["lanelets"][0]["center_line"][0][0] += .1
        with pytest.raises(ValueError, match="canonical training map"):
            ExternalPolicy(model, config, broken)
    finally:
        policy.env.close()


def test_random_spawns_stay_near_entrances_and_are_reproducible_with_a_seed():
    from cpm_map import sample_route
    config = load_config(ROOT / "deployment/gazebo/config/vmas_cpm_mixed.json")
    geometry = read_map(3.)
    road = CPMRoad(geometry)
    positions = []
    for seed in range(20):
        config["spawn_randomization"]["seed"] = seed
        a, b = sample_spawns(config, geometry), sample_spawns(config, geometry)
        assert a["cars"] == b["cars"]
        xy = []
        for car in a["cars"]:
            assert .55 <= car["spawn_distance"] <= 1.3
            path = geometry["routes"][car["route_group"]][car["route_index"]]["center_line"]
            expected = sample_route(path, car["spawn_distance"])
            np.testing.assert_allclose([car["x"], car["y"], car["yaw"]], expected)
            assert road.violating_point(footprint(expected, .48, .24)) is None
            xy.append([car["x"], car["y"]])
        xy = np.array(xy)
        distances = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
        assert distances[np.triu_indices(4, 1)].min() >= 1.2 * np.hypot(.48, .24)
        positions.append(xy)
    assert (np.std(positions, axis=0).max(axis=1) > .1).all()
    config["spawn_randomization"].pop("seed")
    assert sample_spawns(config, geometry)["spawn_sample"]["seed"] != sample_spawns(config, geometry)["spawn_sample"]["seed"]
    config["spawn_randomization"].update(distance_min_m=1.3, distance_max_m=.55)
    with pytest.raises(ValueError, match="distance interval"):
        sample_spawns(config, geometry)


def test_half_meter_speed_cap_and_legacy_defaults():
    import math
    fast = load_config(ROOT / "deployment/gazebo/config/jetauto_cpm_policy.json")
    legacy = load_config(ROOT / "deployment/gazebo/config/vmas_cpm_mixed.json")
    assert resolve_speed_limit(None, fast) == .5
    assert resolve_speed_limit(None, legacy) == .2
    assert resolve_speed_limit(.3, fast) == .3
    with pytest.raises(ValueError, match="restart"):
        resolve_speed_limit(.5, legacy)
    for value in (.51, 0., float('nan'), float('inf')):
        with pytest.raises(ValueError):
            resolve_speed_limit(value, fast)
    for yaw in np.linspace(-math.pi, math.pi, 9):
        for steer in (-math.radians(35), 0., math.radians(35)):
            target = native_world_velocity(1., steer, [0, 0, yaw, 0, 0, 0], 3, 6, .05, .25, fast['vehicle'], .5)
            assert math.hypot(*target[:2]) <= .5 + 1e-12
            assert abs(target[2]) <= fast['vehicle']['max_yaw_rate']
