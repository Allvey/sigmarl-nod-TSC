"""Canonical geometry, native dynamics, respawn and deployed inference contracts."""
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from torchrl.envs.libs.vmas import VmasEnv

from deployment.gazebo.configuration import load_config
from deployment.gazebo.cpm_map import sample_route
from deployment.gazebo.local_junction import inside_road, prepare, validate_reference_routes
from deployment.gazebo.policy_contract import body_twist, footprint, native_world_velocity
from scenarios.road_traffic import ScenarioRoadTraffic
from utilities.helper_training import Parameters
from utilities.kinematic_bicycle import KinematicBicycle
from utilities.parse_gazebo_junction import ParseGazeboJunction

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "deployment/gazebo/config"
SCENE = "CPM_mixed_single_lane"


def environment(batch=2):
    p = Parameters.from_json(ROOT / "configs/current/config_cpm_single_lane.json")
    p.is_testing_mode, p.is_add_noise = True, False
    p.is_challenging_initial_state_buffer = False
    s = ScenarioRoadTraffic()
    s.parameters = p
    return VmasEnv(scenario=s, num_envs=batch, continuous_actions=True, max_steps=128, device="cpu")


def test_exact_similarity_including_turns_boundaries_and_spawn_positions():
    native, a = prepare(load_config(PROFILE / "cpm_single_lane_native.json"))
    scaled, b = prepare(load_config(PROFILE / "cpm_single_lane_scaled.json"))
    assert a["lanes_per_direction"] == b["lanes_per_direction"] == 1
    assert len(a["routes"]["intersection"]) == 12
    for x, y in zip(a["lanelets"], b["lanelets"]):
        for key in ("center_line", "left_boundary", "right_boundary"):
            np.testing.assert_allclose(np.array(x[key]) * 3, y[key], atol=1e-14)
    for x, y in zip(a["routes"]["intersection"], b["routes"]["intersection"]):
        np.testing.assert_allclose(np.array(x["center_line"]) * 3, y["center_line"], atol=1e-14)
        assert y["length"] == pytest.approx(3 * x["length"])
    np.testing.assert_allclose(np.array(a["road_triangles"]) * 3, b["road_triangles"], atol=1e-14)
    for x, y in zip(a["markings"], b["markings"]):
        np.testing.assert_allclose(np.array(x["points"]) * 3, y["points"], atol=1e-14)
    for x, y in zip(native["cars"], scaled["cars"]):
        np.testing.assert_allclose([x["x"] * 3, x["y"] * 3, x["yaw"]], [y["x"], y["y"], y["yaw"]], atol=1e-14)
    assert native["lane_width"] == .18 and scaled["lane_width"] == pytest.approx(.54)
    assert scaled["vehicle"]["length"] == pytest.approx(.48)
    assert scaled["vehicle"]["width"] == pytest.approx(.24)
    assert scaled["vehicle"]["max_speed"] == pytest.approx(.2)
    validate_reference_routes(scaled, b)
    stale = copy.deepcopy(scaled)
    stale["map"]["reference_join_padding"] = .1
    with pytest.raises(ValueError, match="regenerate"):
        validate_reference_routes(stale, b)


def test_all_turns_fit_the_native_footprint_and_reference_spacing():
    config, geo = prepare(load_config(PROFILE / "cpm_single_lane_native.json"))
    parser = ParseGazeboJunction(SCENE)
    for route, path in zip(geo["routes"]["intersection"], parser.reference_paths):
        distances = np.linspace(.12, route["length"] - .12, 151)
        for distance in distances:
            state = sample_route(route["center_line"], distance)
            for point in footprint(state, .16, .08):
                assert inside_road(point, .18, 1.5, .15), (route["index"], distance, point)
        assert .08 < path["center_line_vec_mean_length"] <= .0863
        assert len(path["center_line"]) // 2 > 6  # CPM spawn window is nonempty.


def test_original_vehicle_dynamics_and_random_cpm_spawns():
    env = environment(batch=8)
    try:
        s = env.scenario
        assert s.world._substeps == 1 and s.world._drag == .25
        approaches, maneuvers = set(), set()
        for _ in range(8):
            env.reset()
            ids = s.ref_paths_agent_related.path_id.flatten().tolist()
            for i in ids:
                path = s.map.parser.reference_paths[i]
                approaches.add(path["approach"])
                maneuvers.add(path["maneuver"])
            positions = torch.stack([a.state.pos for a in s.world.agents], 1)
            dist = torch.cdist(positions, positions)
            assert dist[:, torch.triu_indices(3, 3, 1)[0], torch.triu_indices(3, 3, 1)[1]].min() >= 1.2 * math.hypot(.16, .08) - 1e-6
        assert len(approaches) == 4 and maneuvers == {"straight", "left", "right"}
        assert s.jetauto_reward_version == "cpm_original"
        for a in s.world.agents:
            assert type(a.dynamics) is KinematicBicycle
            assert (a.shape.length, a.shape.width) == (.16, .08)
            assert a.max_speed == a.u_range[0] == 1
        # A single-car respawn must not create fictitious progress or erase
        # another vehicle's latest history.
        from utilities.jetauto_reward import motion_terms
        before = s.state_buffer.get_latest().clone()
        s.reset_world_at(env_index=0, agent_index=0)
        torch.testing.assert_close(s.state_buffer.get_latest()[0, 0, :2], s.world.agents[0].state.pos[0])
        torch.testing.assert_close(s.state_buffer.get_latest()[0, 1:], before[0, 1:])
        assert float(motion_terms(s, s.world.agents[0], 0)["progress"][0]) == 0.
    finally:
        env.close()


def test_scaled_bridge_velocities_match_actual_vmas_world_steps():
    env = environment(batch=1)
    try:
        env.reset()
        s = env.scenario
        agent = s.world.agents[0]
        limits = load_config(PROFILE / "cpm_single_lane_scaled.json")["vehicle"]
        for a in s.world.agents:
            a.action.u = torch.zeros(1, 2)
        for speed, steering in ((1., .3), (.7, -.5), (-.6, .2), (0., 0.)) * 4:
            x, y = agent.state.pos[0].tolist()
            heading = float(agent.state.rot[0])
            velocity = agent.state.vel[0].tolist() + [float(agent.state.ang_vel[0])]
            body = body_twist(velocity, heading)
            measured = [x * 3, y * 3, heading, body[0] / 5, body[1] / 5, body[2] / 15]
            target = native_world_velocity(speed, steering, measured, 3., 15., .05, .25, limits, .2)
            before = torch.cat((agent.state.pos[0], agent.state.rot[0])).clone()
            agent.action.u[:] = torch.tensor([speed, steering])
            for a in s.world.agents:
                a.dynamics.process_action()
            s.world.step()
            current = torch.cat((agent.state.vel[0] / 5, agent.state.ang_vel[0] / 15))
            torch.testing.assert_close(current, torch.tensor(target), atol=2e-7, rtol=2e-5)
            after = torch.cat((agent.state.pos[0], agent.state.rot[0]))
            delta = torch.tensor(target) * torch.tensor([.75 / 3, .75 / 3, .75])
            torch.testing.assert_close(after - before, delta, atol=2e-7, rtol=2e-5)
    finally:
        env.close()


def test_training_evaluation_and_external_actor_use_the_new_scene(tmp_path):
    model = tmp_path / "model"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/train_cpm_single_lane.py"),
                             "--smoke", "--threads", "2", "--output", str(model)],
                            cwd=ROOT, env=dict(os.environ, WANDB_MODE="disabled"), capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    contract = json.loads((model / "scene_contract.json").read_text())
    assert contract["vehicle_size_model_m"] == [.16, .08]
    assert contract["dynamics"] == "native_rk4_world_drag_0.25"
    data = json.loads(next(model.glob("reward*_data.json")).read_text())
    assert all(x["barrier_active"] == 0 for x in data["safety_value_metrics_list"])
    assert any(x["ppo_updates"] > 0 for x in data["safety_value_metrics_list"])
    result = subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_jetauto_nod.py"),
                             "--model-path", str(model), "--output", str(tmp_path / "eval"),
                             "--num-envs", "2", "--steps", "16"],
                            cwd=ROOT, env=dict(os.environ, WANDB_MODE="disabled"), capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((tmp_path / "eval/safety_summary.json").read_text())
    assert report["reward_reconstruction_max_error"] < 1e-6
    # Frozen deployment inference uses the exact native sampling, rather than
    # silently remapping this checkpoint to the original four-lane CPM map.
    sys.path.insert(0, str(ROOT / "deployment/gazebo"))
    from policy_worker import ExternalPolicy
    config, geometry = prepare(load_config(PROFILE / "cpm_single_lane_scaled.json"))
    policy = ExternalPolicy(model, config, geometry)
    try:
        assert policy.parameters.scenario_type == SCENE
        request = {"protocol": 2, "session": "single-lane", "seq": 0, "stamp": 0.,
                   "states": {c["name"]: [c["x"], c["y"], c["yaw"], .05, .01, .02] for c in config["cars"]},
                   "previous_actions": {c["name"]: [.2, .1] for c in config["cars"]}}
        output = policy.infer(request)
        assert output["observation_shape"] == [1, 3, 32]
        assert policy.manifest["dynamics"]["drag"] == .25
        for i, agent in enumerate(policy.scenario.world.agents):
            car = config["cars"][i]
            torch.testing.assert_close(agent.state.pos[0], torch.tensor([car["x"] / 3, car["y"] / 3]))
            assert float(agent.state.ang_vel[0]) == pytest.approx(.3)
            reference = policy.scenario.map.parser.reference_paths[car["route_index"]]["center_line"]
            np.testing.assert_allclose(policy.manifest["reference_paths_world_m"][car["name"]], reference.numpy() * 3)
    finally:
        policy.env.close()
