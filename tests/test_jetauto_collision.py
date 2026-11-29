"""Detect real overlaps in the current frame, including an approaching car."""
import os
from pathlib import Path
import subprocess
import sys

import torch


def test_prediction_penalizes_closing_before_contact_and_not_stationary_or_diverging():
    from types import SimpleNamespace
    from utilities.vehicle_collision import predictive_risk, vehicle_contacts
    shape = SimpleNamespace(length=.302/3, width=.26/3)
    agents = [SimpleNamespace(shape=shape, state=SimpleNamespace(
        pos=torch.tensor([[x, 0.]]), vel=torch.tensor([[v, 0.]]), rot=torch.zeros(1, 1)))
        for x, v in ((-.12, .8), (.12, -.8))]
    assert not vehicle_contacts(agents).any()
    assert (predictive_risk(agents, horizon=.1, margin=.01) > 0).all()
    for velocities in ((0., 0.), (-.8, .8), (.8, .8)):
        for a, v in zip(agents, velocities):
            a.state.vel[:, 0] = v
        assert not predictive_risk(agents, horizon=.1, margin=.01).any()


def check_collision_contract(scene):
    scene.distances.type = "c2c"  # This is the actual XP-MARL training profile.
    agents = scene.world.agents
    batch = scene.world.batch_dim
    for agent in agents:
        agent.set_rot(torch.zeros(batch, 1), batch_index=None)
        agent.set_vel(torch.zeros(batch, 2), batch_index=None)
    def at(index, x, y):
        agents[index].set_pos(torch.tensor([x, y]).expand(batch, 2), batch_index=None)
    def update():
        scene._update_state_before_rewarding(agents[0], 0)
        matrix = scene.collisions.with_agents.clone()
        assert torch.equal(matrix, matrix.transpose(-1, -2))
        assert not matrix.diagonal(dim1=-2, dim2=-1).any()
        return matrix
    at(0, -.07, -.1125); at(1, .07, -.1125); at(2, -.6, -.1125)
    assert not update().any()
    # Car 1 enters car 0's footprint this frame. The old loop tested car 1's
    # previous, non-overlapping vertices and silently missed this collision.
    at(1, 0., -.1125)
    assert update()[:, 0, 1].all()
    # Conversely, leaving must not produce a one-frame stale false collision.
    at(1, .07, -.1125)
    assert not update().any()
    # Agent numbering must not change the answer.
    at(0, 0., -.1125); at(1, -.07, -.1125)
    assert update()[:, 0, 1].all()
    # Coincident parallel rectangles are a real overlap too (not just edges
    # crossing at nonzero angle).
    at(1, 0., -.1125)
    assert update()[:, 0, 1].all()


def test_native_scene_uses_current_poses_for_both_vehicles():
    from tests.test_jetauto_training_scene import environment
    env = environment(batch=2)
    try:
        env.reset()
        check_collision_contract(env.scenario)
    finally:
        env.close()


def test_isolated_original_xp_uses_current_poses_for_both_vehicles():
    root = Path(__file__).resolve().parents[1]
    code = '''
from baselines.original_sigmarl.worker import load_runtime, adapt_jetauto_scene
trainer, helper, _ = load_runtime()
adapt_jetauto_scene(trainer, "CPM_mixed_jetauto")
from torchrl.envs.libs.vmas import VmasEnv
from tests.test_jetauto_collision import check_collision_contract
p = helper.Parameters(n_agents=3, scenario_type="CPM_mixed_jetauto", max_steps=16,
                      is_testing_mode=True, is_use_mtv_distance=False,
                      is_challenging_initial_state_buffer=False, is_add_noise=False)
s = trainer.ScenarioRoadTraffic(); s.parameters = p
env = VmasEnv(scenario=s, num_envs=2, continuous_actions=True, max_steps=16, device="cpu")
try:
    env.reset()
    check_collision_contract(s)
finally:
    env.close()
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=root,
                            env=dict(os.environ, PYTHONPATH=str(root), OMP_NUM_THREADS="1"),
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
