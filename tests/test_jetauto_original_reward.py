"""Restored CPM defaults compared with the actual inherited reward function."""
import os
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]


def check_original_reward(scene, original_reward):
    assert scene.jetauto_reward_version == "cpm_original"
    assert scene.jetauto_reward_contract["clip"] == [-1., 1.]
    assert float(scene.rewards.progress) == torch.tensor(.1).item()
    assert float(scene.rewards.higth_v) == torch.tensor(.05).item()
    assert scene.rewards.reach_goal == 0
    for key, expected in (("near_boundary", -.2), ("near_other_agents", -.2),
                          ("deviate_from_ref_path", -.02), ("change_steering", -.02),
                          ("collide_with_agents", -1.), ("collide_with_boundaries", -1.), ("time", .05)):
        torch.testing.assert_close(getattr(scene.penalties, key), torch.tensor(expected))
    agents, refs = scene.world.agents, scene.ref_paths_agent_related
    n = scene.world.batch_dim
    path = scene.map.parser.reference_paths[6]
    for b in range(n):
        scene._reset_agent_related_ref_path(b, 0, path, 6,
                                            scene.ref_paths_map_related.point_extended_intersection)
    old = torch.tensor([[-.4, -.1125]]).expand(n, 2).clone()
    for agent, pos in zip(agents, (old[0], torch.tensor([-.1125, .6]), torch.tensor([.1125, -.6]))):
        agent.set_pos(pos.expand(n, 2), batch_index=None)
        agent.set_vel(torch.zeros(n, 2), batch_index=None)
        agent.set_rot(torch.zeros(n, 1), batch_index=None)
    fore = old[:, None] + torch.tensor([[[.1, 0.], [.2, 0.], [.3, 0.]]])
    measured = {}
    for name, displacement, speed in (("forward", .04, .8), ("reverse", -.04, -.8), ("stationary", 0., 0.)):
        agents[0].set_pos(old + torch.tensor([displacement, 0.]), batch_index=None)
        agents[0].set_vel(torch.tensor([speed, 0.]).expand(n, 2), batch_index=None)
        scene.state_buffer.get_latest()[:, 0, :2] = old
        refs.short_term[:, 0] = fore
        scene.timer.step.zero_()
        actual = scene.reward(agents[0]).clone()
        assert scene.reward_components["risk"][:, 0].eq(0).all()
        assert scene.reward_components["goal"][:, 0].eq(0).all()
        # Original CPM's max speed is its policy speed limit, 1.0. The
        # JetAuto World cap remains 2.5; change it only for this reference call.
        refs.short_term[:, 0] = fore
        capacity = agents[0]._max_speed
        agents[0]._max_speed = float(agents[0].u_range[0])
        try:
            scene.timer.step.zero_()
            expected = original_reward(scene, agents[0]).clone()
        finally:
            agents[0]._max_speed = capacity
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        assert agents[0].max_speed == capacity
        measured[name] = float(actual[0])
    # This controlled state has no geometric penalties. The original's two
    # extra dense bonuses are positive while moving and zero while stationary.
    torch.testing.assert_close(torch.tensor(measured["forward"]), torch.tensor(.060444444), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(torch.tensor(measured["reverse"]), torch.tensor(-.068444444), atol=1e-6, rtol=1e-5)
    assert abs(measured["stationary"]) < 1e-6
    # Original contact penalties add, and the entire total is clipped to -1.
    update = scene._update_state_before_rewarding
    def contact_and_exit(agent, index):
        update(agent, index)
        scene.collisions.with_agents[:, index, 1] = True
        scene.collisions.with_lanelets[:, index] = True
        scene.collisions.with_exit_segments[:, index] = True
    scene._update_state_before_rewarding = contact_and_exit
    try:
        agents[0].set_pos(old + torch.tensor([.04, 0.]), batch_index=None)
        agents[0].set_vel(torch.tensor([.8, 0.]).expand(n, 2), batch_index=None)
        refs.short_term[:, 0] = fore
        scene.timer.step.zero_()
        result = scene.reward(agents[0])
        torch.testing.assert_close(result, -torch.ones(n))
        torch.testing.assert_close(scene.reward_components["collision"][:, 0], -2 * torch.ones(n))
        assert scene.reward_components["goal"][:, 0].eq(0).all()
        assert (scene.reward_components["progress"][:, 0] > 0).all()
    finally:
        scene._update_state_before_rewarding = update


def test_native_reward_matches_original_cpm():
    from tests.test_jetauto_training_scene import environment
    from scenarios.road_traffic import _RoadTrafficCore
    env = environment(batch=2, reward_version="cpm_original")
    try:
        env.reset()
        check_original_reward(env.scenario, _RoadTrafficCore.reward)
    finally:
        env.close()


def test_isolated_xp_reward_matches_pinned_upstream_reward():
    code = '''
from baselines.original_sigmarl.worker import load_runtime, adapt_jetauto_scene
trainer, helper, _ = load_runtime()
original_reward = trainer.ScenarioRoadTraffic.reward
adapt_jetauto_scene(trainer, "CPM_mixed_jetauto")
from torchrl.envs.libs.vmas import VmasEnv
from tests.test_jetauto_original_reward import check_original_reward
p = helper.Parameters(n_agents=3, scenario_type="CPM_mixed_jetauto", max_steps=16,
                      is_testing_mode=True, is_challenging_initial_state_buffer=False, is_add_noise=False)
s = trainer.ScenarioRoadTraffic(); s.parameters = p
env = VmasEnv(scenario=s, num_envs=2, continuous_actions=True, max_steps=16, device="cpu")
try:
    env.reset()
    check_original_reward(s, original_reward)
finally:
    env.close()
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1"),
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
