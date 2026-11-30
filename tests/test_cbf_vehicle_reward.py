"""CBF-inspired reward: motion sensitivity without safe-pass/density penalties."""
import math
from pathlib import Path

import pytest
import torch

from utilities.helper_training import Parameters
from utilities.nod_marl.vehicle_geometry import geometry_options
from utilities.task_reward import cbf_vehicle_reward, vehicle_cbf_violation


CONFIG = Path(__file__).resolve().parents[1] / 'configs/current/ppo_cbf_vehicle.json'


def violation(positions, velocities, yaws=None, rates=None, **options):
    positions = torch.tensor(positions, dtype=torch.float32)
    velocities = torch.tensor(velocities, dtype=torch.float32)
    if yaws is None:
        yaws = torch.zeros(positions.shape[:-1])
    else:
        yaws = torch.tensor(yaws, dtype=torch.float32)
    if rates is None:
        rates = torch.zeros_like(yaws)
    else:
        rates = torch.tensor(rates, dtype=torch.float32)
    kwargs = dict(ego_index=0, geometry=geometry_options(Parameters()),
                  alpha=5., normalizer=.2, lookahead=1.)
    kwargs.update(options)
    return vehicle_cbf_violation(positions, velocities, yaws, rates, **kwargs)


def test_close_adjacent_opposing_pass_has_no_penalty():
    # At only 0.177 m lateral spacing, center-distance shaping penalizes this
    # pass, while the full continuous circle forecast has positive clearance.
    for longitudinal in (-.3, -.05, 0., .05, .3):
        actual = violation([[0., 0.], [longitudinal, .177]],
                           [[.8, 0.], [-.8, 0.]], [0., math.pi])
        assert actual.item() == 0.


def test_head_on_crossing_and_braking_are_distinguished():
    # Identical separation: stopped motion is safe; high closing speed is not.
    stopped = violation([[0., 0.], [.28, 0.]], [[0., 0.], [0., 0.]])
    closing = violation([[0., 0.], [.28, 0.]], [[1., 0.], [-1., 0.]])
    separating = violation([[0., 0.], [.28, 0.]], [[-.5, 0.], [.5, 0.]])
    assert stopped == separating == 0.
    assert closing == 1.
    crossing = violation([[0., 0.], [.2, -.2]], [[.7, 0.], [0., .7]],
                         [0., math.pi / 2])
    assert crossing > 0.


def test_penetration_is_penalized_even_with_zero_velocity():
    # h_dot is zero, so only alpha*h detects this invalid footprint overlap.
    assert violation([[0., 0.], [.12, 0.]], [[0., 0.], [0., 0.]]) > 0.


def test_near_tangent_relevance_is_continuous_instead_of_binary():
    geometry = dict(circles=1, length=.16, width=.08, buffer=.02)
    safe_distance = 2 * math.hypot(.08, .04) + .02
    # These fast passes give a violated CBF condition, but their relevance
    # must approach zero continuously as predicted lateral clearance improves.
    def at_gap(gap):
        return violation([[0., 0.], [.3, safe_distance - gap]],
                         [[1., 0.], [-1., 0.]], geometry=geometry)
    assert at_gap(-.001) == 0.
    assert 0. < at_gap(.0001) < .01
    assert at_gap(.01) > at_gap(.0001)


def test_single_circle_matches_analytic_cbf_and_fixed_normalization():
    geometry = dict(circles=1, length=.16, width=.08, buffer=.02)
    distance = .25
    closing_speed = .4
    radius = math.hypot(.08, .04)
    h = distance**2 - (2 * radius + .02)**2
    margin = -2 * distance * closing_speed + 5 * h
    expected = min(max(-margin / .2, 0.), 1.)
    actual = violation([[0., 0.], [distance, 0.]],
                       [[closing_speed, 0.], [0., 0.]], geometry=geometry)
    assert actual.item() == pytest.approx(expected, abs=1e-6)


def test_rigid_rotation_translation_and_batch_shape_preserve_result():
    positions = torch.tensor([[[0., 0.], [.27, .03]], [[0., 0.], [.05, .177]]])
    velocities = torch.tensor([[[.3, 0.], [-.2, 0.]], [[.8, 0.], [-.8, 0.]]])
    yaws = torch.tensor([[0., .05], [0., math.pi]])
    rates = torch.tensor([[.2, -.1], [0., 0.]])
    kwargs = dict(ego_index=0, geometry=geometry_options(Parameters()),
                  alpha=5., normalizer=.2, lookahead=1.)
    expected = vehicle_cbf_violation(positions, velocities, yaws, rates, **kwargs)
    angle = .7
    rotation = torch.tensor([[math.cos(angle), -math.sin(angle)],
                             [math.sin(angle), math.cos(angle)]])
    actual = vehicle_cbf_violation(positions @ rotation.T + 3.,
                                  velocities @ rotation.T, yaws + angle, rates, **kwargs)
    assert actual.shape == (2,)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)


def test_worst_pair_not_sum_and_self_is_excluded():
    assert violation([[0., 0.]], [[0., 0.]]) == 0.
    single = violation([[0., 0.], [.27, 0.]], [[.2, 0.], [-.2, 0.]])
    duplicated = violation([[0., 0.], [.27, 0.], [.27, 0.]],
                           [[.2, 0.], [-.2, 0.], [-.2, 0.]])
    assert single > 0.
    torch.testing.assert_close(duplicated, single)


def test_reward_keeps_progress_road_shaping_and_testing_semantics():
    progress = torch.tensor([.1, .1, .1])
    clearance = torch.tensor([.02, .01, .0])
    violation_value = torch.tensor([0., .5, 1.])
    no = torch.zeros(3, dtype=torch.bool)
    actual = cbf_vehicle_reward(progress, clearance, violation_value, no, no, no,
                                vehicle_weight=.2)
    torch.testing.assert_close(actual, torch.tensor([.1, -.1, -.3]))
    actual = cbf_vehicle_reward(progress, clearance, violation_value,
        torch.tensor([False, True, True]), torch.tensor([False, False, True]),
        torch.tensor([True, False, True]), vehicle_weight=.2, testing=True)
    torch.testing.assert_close(actual, torch.tensor([1., -.9, -.9]))


def test_config_matches_distance_baseline_except_reward_and_output():
    p = Parameters.from_json(str(CONFIG))
    baseline = Parameters.from_json(str(CONFIG.with_name('ppo_sigmarl160_distance.json')))
    different = {key for key, value in p.to_dict().items()
                 if value != baseline.to_dict()[key]}
    assert different == {'reward_profile', 'where_to_save'}
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    for key, value in (('cbf_reward_alpha', 0.), ('cbf_reward_normalizer', -1.),
                       ('cbf_reward_lookahead', float('nan')),
                       ('cbf_reward_vehicle_weight', float('inf'))):
        with pytest.raises(ValueError, match='CBF reward'):
            Parameters(**{key: value})


@pytest.mark.parametrize('testing', [False, True])
def test_environment_uses_realized_motion_without_legacy_reward_leak(testing):
    from torchrl.envs.libs.vmas import VmasEnv
    from scenarios.road_traffic import ScenarioRoadTraffic

    p = Parameters.from_json(str(CONFIG)); p.is_testing_mode = testing
    scenario = ScenarioRoadTraffic(); scenario.parameters = p
    env = VmasEnv(scenario=scenario, num_envs=2, continuous_actions=True,
                  max_steps=8, device='cpu', n_agents=4)
    try:
        env.reset()
        agents = scenario.world.agents
        # Force a head-on case in both batch elements without advancing time.
        # Reset the previous position so the progress reward stays zero.
        agents[1].state.pos[:] = agents[0].state.pos + torch.tensor([.28, 0.])
        for agent in agents:
            agent.state.rot.zero_()
            agent.state.ang_vel.zero_()
            agent.state.vel.zero_()
        agents[0].state.vel[:, 0] = 1.
        agents[1].state.vel[:, 0] = -1.
        scenario.rewards.higth_v.fill_(1000.)
        scenario.penalties.time.fill_(1000.)
        actual = scenario.reward(agents[0]).clone()
        expected = cbf_vehicle_reward(torch.zeros(2), scenario.distances.boundaries[:, 0],
            torch.ones(2), scenario.collisions.with_agents[:, 0].any(-1),
            scenario.collisions.with_lanelets[:, 0],
            scenario.collisions.with_exit_segments[:, 0], vehicle_weight=.2, testing=testing)
        torch.testing.assert_close(actual, expected)
        # Changing only requested controls cannot change this realized-motion
        # reward; controls affect it only once physical dynamics have executed.
        for agent in agents:
            agent.action.u = torch.full_like(agent.state.vel, .123)
        torch.testing.assert_close(scenario.reward(agents[0]), actual)
        # Exercise the real post-dynamics reward callback for every vehicle.
        td = env.reset()
        td.set(('agents', 'action'), torch.zeros(2, 4, 2))
        rewards = env.step(td)['next', 'agents', 'reward']
        assert rewards.shape == (2, 4, 1)
        assert torch.isfinite(rewards).all()
    finally:
        env.close()
