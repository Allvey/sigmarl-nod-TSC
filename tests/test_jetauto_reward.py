"""Behavioral regressions for the three diagnosed JetAuto reward failures."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_arclength_and_tangent_ignore_polyline_subdivision_padding_and_duplicates():
    from utilities.jetauto_reward import project_arclength
    coarse = torch.tensor([[[0., 0.], [1., 0.], [1., 1.]]])
    dense = torch.cat((torch.stack((torch.linspace(0, 1, 21), torch.zeros(21)), -1),
                       torch.stack((torch.ones(20), torch.linspace(.05, 1, 20)), -1)))
    dense = torch.cat((dense[:4], dense[3:4], dense[4:], torch.ones(7, 2)))[None]
    # At a turn and with lateral displacement, progress still measures metres.
    for position, distance, tangent in [([.31, .1], .31, [1., 0.]),
                                         ([1.05, .42], 1.42, [0., 1.])]:
        for points, count in ((coarse, 3), (dense, 42)):
            arc, direction = project_arclength(points, torch.tensor([count]), torch.tensor([position]))
            assert arc.item() == pytest.approx(distance, abs=1e-6)
            torch.testing.assert_close(direction, torch.tensor([tangent]))


def check_reward_contract(scene, motion_terms=None):
    """Run on both the native NOD scene and the isolated official XP scene."""
    if motion_terms is None:
        from utilities.jetauto_reward import motion_terms
    agents, refs = scene.world.agents, scene.ref_paths_agent_related
    # Give each car a different straight approach to avoid incidental contacts.
    for index, route in enumerate((0, 3, 6)):
        path = scene.map.parser.reference_paths[route]
        for batch in range(scene.world.batch_dim):
            scene._reset_agent_related_ref_path(batch, index, path, route,
                                                scene.ref_paths_map_related.point_extended_intersection)
            agents[index].set_pos(path["center_line"][12], batch_index=batch)
            agents[index].set_rot(path["center_line_yaw"][12], batch_index=batch)
        agents[index].state.vel.zero_()
    # Partial respawn must patch exactly one (environment, vehicle) history slot.
    for index in (0, 1, 2):
        before = scene.state_buffer.buffer.clone()
        pointer, size = scene.state_buffer.pointer, scene.state_buffer.valid_size
        scene.reset_world_at(env_index=0, agent_index=torch.tensor(index))
        latest = scene.state_buffer.get_latest()
        torch.testing.assert_close(latest[0, index, :2], agents[index].state.pos[0])
        assert latest[0, index, 6] == refs.path_id[0, index]
        assert latest[0, index, 7] == refs.point_id[0, index]
        assert scene.state_buffer.pointer == pointer and scene.state_buffer.valid_size == size
        changed = scene.state_buffer.buffer != before
        changed[(pointer - 1) % scene.state_buffer.buffer_size, 0, index] = False
        assert not changed.any(), "Respawning one vehicle corrupted another history"
        agents[index].state.vel.zero_()
        stationary = motion_terms(scene, agents[index], index)
        for value in stationary.values():
            torch.testing.assert_close(value[0], torch.tensor(0.))

    # Pure forward/reverse movement has an analytic reward independent of the
    # hardware's capacity and of short-term reference spacing.
    path = scene.map.parser.reference_paths[6]
    for batch in range(scene.world.batch_dim):
        scene._reset_agent_related_ref_path(batch, 0, path, 6,
                                            scene.ref_paths_map_related.point_extended_intersection)
    agent = agents[0]
    start = path["center_line"][15].expand(scene.world.batch_dim, -1).clone()
    for sign in (1., -1.):
        scene.state_buffer.get_latest()[:, 0, :2] = start
        agent.set_pos(start + torch.tensor([sign * .05, 0.]), batch_index=None)
        agent.set_rot(torch.zeros(scene.world.batch_dim, 1), batch_index=None)
        agent.set_vel(torch.tensor([sign, 0.]).expand_as(start), batch_index=None)
        expected = {"progress": sign * float(scene.rewards.progress),
                    "velocity": sign * (1 if sign > 0 else 2) * float(scene.rewards.higth_v),
                    "time": sign * float(scene.penalties.time)}
        for capacity in (2.5, 7.):
            agent._max_speed = capacity
            terms = motion_terms(scene, agent, 0)
            for key in terms:
                torch.testing.assert_close(terms[key], torch.full((scene.world.batch_dim,), expected[key]),
                                           atol=1e-6, rtol=1e-5)
        agent._max_speed = 2.5
        # Exercise the returned reward too, including the inherited final clip.
        # Keep the captured motion fixed while isolating unrelated penalties.
        saved = {key: getattr(scene.penalties, key) for key in (
            "near_boundary", "near_other_agents", "deviate_from_ref_path", "change_steering",
            "collide_with_agents", "collide_with_boundaries")}
        try:
            for key, value in saved.items():
                setattr(scene.penalties, key, torch.zeros_like(value))
            scene.rewards.reach_goal.zero_()
            result = scene.reward(agent)
            torch.testing.assert_close(result, torch.full_like(result, sum(expected.values())),
                                       atol=1e-6, rtol=1e-5)
            # A large collision penalty must remain saturated after replacement,
            # even when the original legacy total was already clipped to -1.
            scene.penalties.collide_with_boundaries = torch.tensor(-10.)
            original_update = scene._update_state_before_rewarding
            def force_collision(a, i):
                original_update(a, i)
                scene.collisions.with_lanelets[:, i] = True
            scene._update_state_before_rewarding = force_collision
            try:
                torch.testing.assert_close(scene.reward(agent), -torch.ones(scene.world.batch_dim))
            finally:
                scene._update_state_before_rewarding = original_update
        finally:
            for key, value in saved.items():
                setattr(scene.penalties, key, value)
    return {"respawn_stationary_progress": 0., "forward_progress": float(scene.rewards.progress),
            "reverse_progress": -float(scene.rewards.progress), "capacity_invariant": True}


def test_native_reward_contract():
    from tests.test_jetauto_training_scene import environment
    env = environment(batch=2)
    try:
        env.reset()
        check_reward_contract(env.scenario)
    finally:
        env.close()


def test_exit_respawn_then_stationary_step_has_no_teleport_progress():
    from tests.test_jetauto_training_scene import environment
    env = environment(batch=1)
    try:
        td = env.reset()
        scene = env.scenario
        path = scene.map.parser.reference_paths[6]
        scene._reset_agent_related_ref_path(0, 0, path, 6,
                                            scene.ref_paths_map_related.point_extended_intersection)
        for agent, pos in zip(scene.world.agents, ((2.49, -.3375), (-1.8, -.3375), (-.3375, 1.8))):
            agent.set_pos(torch.tensor([pos]) / 3, batch_index=None)
            agent.set_vel(torch.zeros(1, 2), batch_index=None)
            agent.set_rot(torch.zeros(1, 1), batch_index=None)
            agent.state.ang_vel.zero_()
        td["agents", "action"] = torch.zeros(1, 3, 2)
        generation = scene.nod_agent_generation.clone()
        td = env.step(td)["next"]
        assert scene.nod_agent_generation[0, 0] == generation[0, 0] + 1
        for agent in scene.world.agents:
            agent.state.vel.zero_()
            agent.state.ang_vel.zero_()
        start = scene.world.agents[0].state.pos.clone()
        td["agents", "action"] = torch.zeros(1, 3, 2)
        env.step(td)
        torch.testing.assert_close(scene.world.agents[0].state.pos, start)
        assert scene.motion_reward_components["progress"][0, 0].item() == 0.
    finally:
        env.close()


def test_isolated_xp_environment_has_identical_reward_contract(tmp_path):
    code = '''
import json, sys, torch
from pathlib import Path
from baselines.original_sigmarl.worker import load_runtime, adapt_jetauto_scene
trainer, helper, _ = load_runtime()
adapt_jetauto_scene(trainer, "CPM_mixed_jetauto", reward_version="jetauto_reward_v2")
from torchrl.envs.libs.vmas import VmasEnv
from tests.test_jetauto_reward import check_reward_contract
from baselines.jetauto_scene import load_file
motion = load_file("reward_contract_shared", Path(sys.argv[2]) / "utilities/jetauto_reward.py")
p = helper.Parameters(n_agents=3, scenario_type="CPM_mixed_jetauto", frames_per_batch=32,
                      max_steps=16, is_testing_mode=True,
                      is_challenging_initial_state_buffer=False, is_add_noise=False)
s = trainer.ScenarioRoadTraffic(); s.parameters = p
env = VmasEnv(scenario=s, num_envs=2, continuous_actions=True, max_steps=16, device="cpu")
try:
    env.reset()
    report = check_reward_contract(s, motion.motion_terms)
    Path(sys.argv[1]).write_text(json.dumps(report))
finally:
    env.close()
'''
    output = tmp_path / "reward_contract.json"
    result = subprocess.run([sys.executable, "-c", code, str(output), str(ROOT)], cwd=ROOT,
                            env=dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                                     OMP_NUM_THREADS="1"),
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(output.read_text())["capacity_invariant"]
