"""Upstream distance reward semantics and task-only environment wiring."""
from pathlib import Path

import pytest
import torch

from utilities.helper_training import Parameters
from utilities.task_reward import sigmarl160_distance_reward
from utilities.nod_marl.trainer import NODOpinionManager
from utilities.nod_marl.safety_value import SafetyValueManager


CONFIG = Path(__file__).resolve().parents[1] / 'configs/current/ppo_sigmarl160_distance.json'


def test_distance_training_uses_linear_shaping_and_excludes_sparse_terms():
    progress = torch.tensor([.1, .03])
    clearance = torch.tensor([.02, .01])
    # Self is index 0, deliberately at zero distance to check self exclusion.
    distances = torch.tensor([[0., .15, .6], [0., .3, .7]])
    yes = torch.ones(2, dtype=torch.bool)
    actual = sigmarl160_distance_reward(progress, clearance, distances, yes, yes, yes,
                                        ego_index=0)
    torch.testing.assert_close(actual, torch.tensor([0., -.07]), atol=1e-7, rtol=1e-5)


def test_test_mode_keeps_progress_goal_and_both_collision_categories():
    actual = sigmarl160_distance_reward(
        torch.tensor([.1, .1, .1]), torch.zeros(3), torch.zeros(3, 8),
        torch.tensor([False, True, True]), torch.tensor([False, False, True]),
        torch.tensor([True, False, True]), ego_index=3, testing=True)
    torch.testing.assert_close(actual, torch.tensor([1., -.9, -.9]))


def test_neighbor_sum_is_not_averaged_and_final_reward_is_clipped():
    def reward(neighbors):
        return sigmarl160_distance_reward(torch.zeros(1), torch.ones(1),
            torch.zeros(1, neighbors + 1), torch.zeros(1).bool(),
            torch.zeros(1).bool(), torch.zeros(1).bool(), ego_index=0)
    torch.testing.assert_close(reward(1), torch.tensor([-.2]))
    torch.testing.assert_close(reward(2), torch.tensor([-.4]))
    torch.testing.assert_close(reward(10), torch.tensor([-1.]))


def test_task_only_config_disables_all_auxiliary_learning_and_roundtrips():
    p = Parameters.from_json(str(CONFIG))
    assert p.reward_profile == 'sigmarl160_distance'
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    for flag in ('is_using_nod_opinion', 'is_using_nod_actor', 'is_using_safety_critic',
                 'is_using_safety_constraint', 'is_using_safety_value_shadow',
                 'is_using_deadlock_critic', 'is_using_prioritized_marl'):
        assert not getattr(p, flag)
    assert p.training_init_checkpoint is None and not p.is_load_model
    assert p.safety_control_mode == 'legacy_q' and p.n_agents == 4
    assert not p.control_rate_limits and p.control_continuity_weight == 0
    assert not NODOpinionManager(p).enabled
    value = SafetyValueManager(p, 4, ('agents', 'observation'))
    assert not value.enabled and value.model is None
    assert Parameters().reward_profile == 'legacy'
    with pytest.raises(ValueError, match='Unknown task reward'):
        Parameters(reward_profile='typo')
    with pytest.raises(ValueError, match='c2c'):
        Parameters(reward_profile='sigmarl160_distance', is_use_mtv_distance=True)


@pytest.mark.parametrize('testing', [False, True])
def test_environment_replaces_legacy_reward_in_both_modes(testing):
    from torchrl.envs.libs.vmas import VmasEnv
    from scenarios.road_traffic import ScenarioRoadTraffic

    p = Parameters.from_json(str(CONFIG)); p.is_testing_mode = testing
    s = ScenarioRoadTraffic(); s.parameters = p
    env = VmasEnv(scenario=s, num_envs=2, continuous_actions=True,
                  max_steps=8, device='cpu', n_agents=4)
    try:
        env.reset()
        agent = s.world.agents[0]
        # Huge obsolete speed/time coefficients would swamp the task reward
        # if any legacy contribution leaked into the selected profile.
        agent.state.vel[:, 0] = .4
        s.rewards.higth_v.fill_(1000.)
        s.penalties.time.fill_(1000.)
        actual = s.reward(agent).clone()
        # Agent 0 has not moved; resetting initialized the state buffer at its
        # current position, so the upstream progress term must be zero.
        expected = sigmarl160_distance_reward(torch.zeros(2),
            s.distances.boundaries[:, 0], s.distances.agents[:, 0, :],
            s.collisions.with_agents[:, 0].any(-1), s.collisions.with_lanelets[:, 0],
            s.collisions.with_exit_segments[:, 0], ego_index=0, testing=testing)
        torch.testing.assert_close(actual, expected)
        assert s.world.agents[0].dynamics.rate_limits is False
        assert s.rewards.progress == pytest.approx(.1)
    finally:
        env.close()
