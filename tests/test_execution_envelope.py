"""Execution equivalence, honest recovery, and bounded filter interventions."""
import math

import pytest
import torch

from utilities.nod_marl.action_envelope import held_action_rollout
from utilities.nod_marl.execution_envelope import (
    BicycleExecution, execution_step, execution_rollout, execution_clearance,
    minimum_motion_brake, project_execution_action,
)

GEOMETRY = dict(circles=3, length=.16, width=.08, buffer=.02)


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def model(**overrides):
    args = dict(dt=.05, l_f=.08, l_r=.08, max_speed=1., max_steering=math.radians(35), drag=.25)
    args.update(overrides)
    return BicycleExecution(**args)


@pytest.mark.parametrize('integration', ['euler', 'rk4'])
@pytest.mark.parametrize('drag', [0., .25])
@pytest.mark.parametrize('rate_limits', [False, True])
def test_prediction_matches_real_bicycle_forces_and_vmas_integrator(integration, drag, rate_limits):
    """Compare against unmodified VMAS, not a copy of the predictor's formula."""
    from vmas.simulator.core import World, Agent, Box
    from utilities.kinematic_bicycle import KinematicBicycle

    world = World(batch_dim=4, device='cpu', dt=.05, drag=drag, x_semidim=.4, y_semidim=.4)
    agent = Agent('ego', shape=Box(length=.16, width=.08), collide=False,
        max_speed=1., u_range=[1., math.radians(35)],
        dynamics=KinematicBicycle(world, width=.08, l_f=.08, l_r=.08,
            max_steering_angle=math.radians(35), integration=integration, rate_limits=rate_limits,
            max_acceleration=2., max_deceleration=3., max_steering_rate=1.5))
    world.add_agent(agent)
    agent.set_pos(torch.tensor([[.39, 0.], [-.1, .2], [.2, -.1], [0., 0.]]), batch_index=None)
    agent.set_rot(torch.tensor([[0.], [.7], [-1.], [2.5]]), batch_index=None)
    agent.state.vel = torch.tensor([[.8, 0.], [.2, -.1], [-.4, .1], [.3, .6]])
    agent.state.ang_vel = torch.tensor([[.2], [-.7], [.9], [1.5]])
    execution = BicycleExecution.from_agent(agent, world)
    command = torch.tensor([[1.4, .8], [-1.2, -.9], [.1, .2], [-.8, .4]])
    state = torch.cat((agent.state.pos, agent.state.rot), -1)
    motion = torch.cat((agent.state.vel, agent.state.ang_vel), -1)
    steering = agent.dynamics.control_state()[:, 1].clone()
    for _ in range(5):
        predicted, predicted_motion, controls = execution_step(state, motion, command, steering, execution)
        agent.action.u = command.clone()
        agent.dynamics.process_action()
        world.step()
        actual = torch.cat((agent.state.pos, agent.state.rot), -1)
        actual_motion = torch.cat((agent.state.vel, agent.state.ang_vel), -1)
        torch.testing.assert_close(predicted, actual, atol=3e-7, rtol=2e-6)
        torch.testing.assert_close(predicted_motion, actual_motion, atol=2e-6, rtol=2e-6)
        state, motion, steering = predicted, predicted_motion, controls[:, 1]


def test_zero_request_reverses_but_compensated_brake_stops_straight_motion():
    state, motion = tensor([0., 0., 0.]), tensor([1., 0., 0.])
    _, wrong_motion, _ = execution_step(state, motion, tensor([0., 0.]), tensor(0.), model())
    assert float(wrong_motion[0]) == pytest.approx(-.25)
    brake = minimum_motion_brake(state, motion, tensor(0.), tensor(0.), model())
    _, stopped, _ = execution_step(state, motion, brake, tensor(0.), model())
    assert brake[0] == pytest.approx(.25) and stopped[:2].norm() < 1e-12


def test_execution_rollout_uses_tick_changes_and_handles_fractional_horizon():
    state, motion = tensor([0., 0., 0.]), tensor([.8, 0., .1])
    action = tensor([.6, .1])
    roll = execution_rollout(state, motion, action, tensor(0.), model(), horizon=.113, substep=.017)
    assert float(roll['times'][-1]) == pytest.approx(.113)
    assert (roll['times'].diff() > 0).all() and roll['times'].diff().max() <= .017
    first, _, _ = execution_step(state, motion, action, tensor(0.), model())
    torch.testing.assert_close(roll['first_next'], first)
    ideal = held_action_rollout(state, action, tensor([.05]), l_f=.08, l_r=.08)[0]
    assert (ideal[:2]-first[:2]).norm() > .009


def test_execution_clearance_bounds_fine_interpolation_sweep():
    state, motion = tensor([-.3, 0., .1]), tensor([.7, .1, .3])
    other, twists = tensor([[.3, .2, 2.8]]), tensor([[-.4, .1, -.2]])
    commands = tensor([[.4, .1], [.5, -.15], [.2, .2]])
    coarse = execution_clearance(state, motion, commands, tensor(0.), other, twists, GEOMETRY,
                                 model(), substep=.017)
    fine = execution_clearance(state, motion, commands, tensor(0.), other, twists, GEOMETRY,
                               model(), substep=.001)
    assert (coarse['lower_bound'] <= fine['sampled'] + 1e-12).all()
    assert coarse['lower_bound'].shape == (3,)


def test_stationary_obstacle_is_avoided_without_reverse_or_sharp_steering():
    state, motion = tensor([-.3, 0., 0.]), tensor([.5, 0., 0.])
    nominal = tensor([.8, 0.])
    result, before, after, _ = project_execution_action(state, motion, nominal, tensor(0.),
        tensor([[.3, 0., 0.]]), tensor([[0., 0., 0.]]), GEOMETRY, model(),
        previous=tensor([.5, 0.]), speed_count=11, steering_count=15)
    assert result.status == 'projected'
    assert result.action[0] >= 0 and abs(float(result.action[1]-nominal[1])) <= math.radians(12)+1e-10
    assert before['lower_bound'] < 0 and after['lower_bound'] >= .005
    assert after['rollout']['first_motion'][0] >= 0


def test_no_certified_headon_solution_can_reduce_risk_without_claiming_safety():
    state, motion = tensor([-.3, 0., 0.]), tensor([.5, 0., 0.])
    result, _, after, _ = project_execution_action(state, motion, tensor([.5, 0.]), tensor(0.),
        tensor([[.3, 0., math.pi]]), tensor([[-.5, 0., 0.]]), GEOMETRY, model(),
        speed_count=7, steering_count=9)
    assert result.status == 'risk_recovery' and result.action[0] >= 0
    assert after['lower_bound'] < .005 and after['recovery']['near_guard_pass']
    assert after['recovery']['physical_risk'] < after['recovery']['brake_physical_risk']
    assert abs(float(result.action[1])) <= math.radians(12)+1e-10


@pytest.mark.parametrize('rear_speed', [0., .6])
def test_initial_buffer_overlap_does_not_trap_ego_with_clear_space_ahead(rear_speed):
    """Both commands share the t=0 deficit; only continued motion clears it."""
    state, motion = tensor([0., 0., 0.]), tensor([0., 0., 0.])
    result, _, after, count = project_execution_action(state, motion, tensor([.5, 0.]), tensor(0.),
        tensor([[-.22, 0., 0.]]), tensor([[rear_speed, 0., 0.]]), GEOMETRY, model(),
        speed_count=11, steering_count=15)
    assert count == 0 and result.clearance_lower < 0  # Full-interval certificate remains impossible.
    assert result.status == 'risk_recovery' and result.action[0] > .1
    assert after['rollout']['first_motion'][0] > .1
    risk = after['recovery']
    assert risk['near_guard_pass'] and risk['candidates'] > 1
    assert risk['physical_risk'] <= risk['brake_physical_risk']+1e-8
    assert risk['buffer_risk'] < risk['brake_buffer_risk']


def test_close_stationary_front_obstacle_still_brakes_instead_of_forcing_progress():
    result, _, after, count = project_execution_action(tensor([0., 0., 0.]), tensor([0., 0., 0.]),
        tensor([.5, 0.]), tensor(0.), tensor([[.22, 0., 0.]]), tensor([[0., 0., 0.]]),
        GEOMETRY, model(), speed_count=11, steering_count=15)
    assert count == 0 and result.status == 'emergency_brake'
    assert after['rollout']['first_motion'][:2].norm() < 1e-12


def test_recovery_cannot_trade_early_front_overlap_for_escaping_a_faster_rear_car():
    state, motion = tensor([0., 0., 0.]), tensor([0., 0., 0.])
    other, twists = tensor([[-.22, 0., 0.], [.25, 0., 0.]]), tensor([[.8, 0., 0.], [0., 0., 0.]])
    result, _, after, _ = project_execution_action(state, motion, tensor([.8, 0.]), tensor(0.),
        other, twists, GEOMETRY, model(), speed_count=21, steering_count=3,
        max_steering_correction=0.)
    # Circle footprint at the front must remain disjoint during the near guard,
    # even though the moving rear vehicle makes stopping undesirable.
    near = after['rollout']['times'][:-1] < .2-1e-7
    front_physical = after['pair_segment_lower'][1, near]+GEOMETRY['buffer']
    assert front_physical.min() >= -1e-5
    assert result.action[0] < 1. and after['recovery']['near_guard_pass']


def test_recovery_road_guard_can_block_an_otherwise_helpful_forward_escape():
    state, motion = tensor([0., 0., 0.]), tensor([0., 0., 0.])
    result, _, after, _ = project_execution_action(state, motion, tensor([.5, 0.]), tensor(0.),
        tensor([[-.22, 0., 0.]]), tensor([[.6, 0., 0.]]), GEOMETRY, model(),
        road_checker=lambda pose: pose[..., 0] <= 1e-10, speed_count=11, steering_count=15)
    assert result.status == 'emergency_brake' and after['road_pass']
    assert after['rollout']['first_motion'][:2].norm() < 1e-12


def test_road_gate_rejects_nominal_even_without_any_neighbor_and_preserves_safe_nominal():
    state, motion = tensor([0., 0., 0.]), tensor([.8, 0., 0.])
    empty = tensor([]).reshape(0, 3)
    road_gate = lambda poses: poses[..., 0] < .012
    nominal = tensor([.9, 0.])
    result, before, after, _ = project_execution_action(state, motion, nominal, tensor(0.),
        empty, empty, GEOMETRY, model(), road_checker=road_gate, speed_count=11, steering_count=15)
    assert result.status == 'projected' and not before['road_pass'] and after['road_pass']
    assert result.reason == 'nominal_road_contact'
    safe = tensor([.3, 0.])
    result, _, _, count = project_execution_action(state, motion, safe, tensor(0.),
        empty, empty, GEOMETRY, model(), road_checker=road_gate)
    assert result.status == 'kept' and torch.equal(result.action, safe) and count is None
