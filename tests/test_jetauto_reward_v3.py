"""Safe passage, waiting and collision must have different economic outcomes."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def check_v3_contract(scene):
    assert scene.jetauto_reward_version == "jetauto_reward_v3"
    n = scene.world.batch_dim
    refs, agents = scene.ref_paths_agent_related, scene.world.agents
    for key in ("near_boundary", "near_other_agents", "deviate_from_ref_path", "change_steering"):
        setattr(scene.penalties, key, torch.zeros_like(getattr(scene.penalties, key)))
    for agent, position in zip(agents, ((-.6, -.1125), (-.1125, .6), (.1125, -.6))):
        agent.set_pos(torch.tensor(position).expand(n, 2), batch_index=None)
        agent.set_rot(torch.zeros(n, 1), batch_index=None)
        agent.set_vel(torch.zeros(n, 2), batch_index=None)
    path = scene.map.parser.reference_paths[6]
    spawn = 12
    for batch in range(n):
        scene._reset_agent_related_ref_path(batch, 0, path, 6,
                                            scene.ref_paths_map_related.point_extended_intersection)
    refs.point_id[:, 0] = spawn
    point = path["center_line"][spawn].expand(n, 2).clone()
    agents[0].set_pos(point, batch_index=None)
    scene.state_buffer.get_latest()[:, 0, :2] = point
    # Waiting has a small, explicit cost, rather than a speed-dependent bonus.
    waiting = scene.reward(agents[0]).clone()
    torch.testing.assert_close(waiting, torch.full((n,), -.002), atol=1e-6, rtol=1e-5)
    total = torch.zeros(n)
    progress_total = torch.zeros(n)
    goal_total = torch.zeros(n)
    for index in torch.linspace(spawn + 1, len(path["center_line"]) - 1, 12).long():
        agents[0].set_pos(path["center_line"][index].expand(n, 2), batch_index=None)
        # Keep this fixed-state audit independent of the timer's episode limit.
        scene.timer.step.zero_()
        value = scene.reward(agents[0]).clone()
        total += value
        progress_total += scene.reward_components["progress"][:, 0]
        goal_total += scene.reward_components["goal"][:, 0]
        scene.state_buffer.get_latest()[:, 0, :2] = agents[0].state.pos
        if (goal_total > 0).all():
            break
    assert (progress_total <= .5 + 1e-6).all()
    torch.testing.assert_close(goal_total, torch.full((n,), .5))
    assert (total > .8).all() and (total <= 1.).all()
    # Touching the exit in the same frame as a collision cannot earn a goal.
    update = scene._update_state_before_rewarding
    def collided_exit(agent, index):
        update(agent, index)
        scene.collisions.with_agents[:, index, 1] = True
        scene.collisions.with_exit_segments[:, index] = True
    scene._update_state_before_rewarding = collided_exit
    scene.timer.step.zero_()
    collision = scene.reward(agents[0]).clone()
    scene._update_state_before_rewarding = update
    torch.testing.assert_close(collision, torch.full((n,), -2.002), atol=1e-6, rtol=1e-5)
    assert (scene.reward_components["goal"][:, 0] == 0).all()
    assert (scene.reward_components["progress"][:, 0] == 0).all()
    assert (waiting * 5 > collision).all()
    # The terminal cost is larger than the entire positive budget of a passage.
    assert (total + collision < 0).all()
    scene.reset_world_at(env_index=0, agent_index=torch.tensor(0))
    agents[0].state.vel.zero_()
    scene.timer.step.zero_()
    scene.reward(agents[0])
    assert scene.reward_components["progress"][0, 0] == 0
    return {"safe_passage_return": float(total[0]), "progress_total": float(progress_total[0]),
            "goal_total": float(goal_total[0]), "waiting_one_step": float(waiting[0]),
            "collision_step": float(collision[0])}


def test_native_v3_prefers_a_safe_passage_and_waiting_to_a_collision():
    from tests.test_jetauto_training_scene import environment
    env = environment(batch=2, reward_version="jetauto_reward_v3")
    try:
        env.reset()
        check_v3_contract(env.scenario)
    finally:
        env.close()


def test_v3_reward_penalizes_a_predicted_conflict_before_actual_contact():
    from tests.test_jetauto_training_scene import environment
    env = environment(batch=1, reward_version="jetauto_reward_v3")
    try:
        env.reset()
        scene = env.scenario
        path = scene.map.parser.reference_paths[6]
        scene._reset_agent_related_ref_path(0, 0, path, 6,
                                            scene.ref_paths_map_related.point_extended_intersection)
        for agent, x, y, speed in zip(scene.world.agents, (-.12, .12, -.1125),
                                      (-.1125, -.1125, .6), (.8, -.8, 0.)):
            agent.set_pos(torch.tensor([[x, y]]), batch_index=None)
            agent.set_vel(torch.tensor([[speed, 0.]]), batch_index=None)
            agent.set_rot(torch.zeros(1, 1), batch_index=None)
        scene.state_buffer.get_latest()[:, 0, :2] = scene.world.agents[0].state.pos
        scene.reward(scene.world.agents[0])
        assert not scene.collisions.with_agents.any()
        assert scene.reward_components["risk"][0, 0] < 0
        assert scene.reward_components["collision"][0, 0] == 0
        for agent in scene.world.agents:
            agent.state.vel.zero_()
        scene.reward(scene.world.agents[0])
        assert scene.reward_components["risk"][0, 0] == 0
    finally:
        env.close()


def test_isolated_xp_v3_has_the_same_calibrated_tradeoff(tmp_path):
    code = '''
from pathlib import Path
import json, sys
from baselines.original_sigmarl.worker import load_runtime, adapt_jetauto_scene
trainer, helper, _ = load_runtime()
adapt_jetauto_scene(trainer, "CPM_mixed_jetauto", "jetauto_reward_v3")
from torchrl.envs.libs.vmas import VmasEnv
from tests.test_jetauto_reward_v3 import check_v3_contract
p = helper.Parameters(n_agents=3, scenario_type="CPM_mixed_jetauto", max_steps=16,
                      is_testing_mode=True, is_challenging_initial_state_buffer=False, is_add_noise=False)
s = trainer.ScenarioRoadTraffic(); s.parameters = p
env = VmasEnv(scenario=s, num_envs=2, continuous_actions=True, max_steps=16, device="cpu")
try:
    env.reset()
    Path(sys.argv[1]).write_text(json.dumps(check_v3_contract(s)))
finally:
    env.close()
'''
    output = tmp_path / "calibration.json"
    result = subprocess.run([sys.executable, "-c", code, str(output)], cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                 OMP_NUM_THREADS="1"), capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(output.read_text())
    assert report["safe_passage_return"] > 0 and report["collision_step"] < -2


def test_loaded_models_keep_the_saved_objective_and_unknown_versions_fail(tmp_path):
    from utilities.jetauto_reward import saved_reward_version, saved_reward_contract, reward_contract
    (tmp_path / "baseline_provenance.json").write_text(json.dumps({
        "scene_assets": {"reward_version": "jetauto_reward_v2"}}))
    assert saved_reward_version(tmp_path) == "jetauto_reward_v2"
    (tmp_path / "scene_contract.json").write_text(json.dumps({"reward_version": "jetauto_reward_v3"}))
    assert saved_reward_version(tmp_path) == "jetauto_reward_v3"
    early_contract = reward_contract("jetauto_reward_v3")
    for key in list(early_contract):
        if key.startswith("predictive_"):
            del early_contract[key]
    (tmp_path / "scene_contract.json").write_text(json.dumps({
        "reward_version": "jetauto_reward_v3", "reward_contract": early_contract}))
    assert saved_reward_contract(tmp_path) == early_contract
    assert saved_reward_contract(tmp_path).get("predictive_risk_cost_per_step", 0) == 0
    with pytest.raises(ValueError, match="Unsupported"):
        reward_contract("unknown")
