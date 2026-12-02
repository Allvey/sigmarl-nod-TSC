"""Observable-motion prediction and testing-only action execution boundaries."""
import csv
import json
import math
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from torch import nn

from utilities.nod_marl.action_envelope import (
    bicycle_derivative, build_trajectory_action_set, held_action_rollout,
    held_twist_rollout, swept_clearance,
)
from utilities.testing_action_envelope import ObservedYawHistory, TestingActionEnvelopePolicy


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


class FixedPolicy(nn.Module):
    def __init__(self, actions):
        super().__init__()
        self.register_buffer('actions', actions)

    def forward(self, td):
        return td.set(('agents', 'action'), self.actions.clone())


def problem(tmp_path, lateral=.177, *, rate_limits=False, batch=1, overlap=False):
    parameters = SimpleNamespace(is_testing_mode=True, is_continue_train=False,
        dt=.05, nod_sensing_range=.8, is_using_prioritized_marl=False)
    dynamics = SimpleNamespace(l_f=.08, l_r=.08, max_steering_angle=math.radians(35),
        dt=.05, rate_limits=rate_limits, integration='rk4', max_acceleration=1., max_deceleration=2.,
        max_steering_rate=1., control_state=lambda: tensor([[.4, 0.]]).repeat(batch, 1))
    agent = SimpleNamespace(max_speed=1., dynamics=dynamics, drag=None, collide=False,
        linear_friction=None, angular_friction=None, max_f=None, f_range=None, max_t=None,
        t_range=None, v_range=None, state=SimpleNamespace(ang_vel=torch.zeros(batch, 1)))
    scenario = SimpleNamespace(parameters=parameters, world=SimpleNamespace(agents=[agent],
        _substeps=1, _drag=.25, _gravity=torch.zeros(2), _linear_friction=0., _angular_friction=0.,
        _x_semidim=10., _y_semidim=10.), timer=SimpleNamespace(step=torch.zeros(batch)),
        nod_agent_generation=torch.zeros(batch, 2, dtype=torch.long),
        compact_hud=True, viewer_size=(1000, 800))
    positions = tensor([[[-.3, 0.], [.3, lateral]]]).repeat(batch, 1, 1)
    if overlap:
        positions[:, 1] = positions[:, 0]
    info = dict(nod_world_pos=positions,
        nod_world_vel=tensor([[[.5, 0.], [-.5, 0.]]]).repeat(batch, 1, 1),
        nod_world_yaw=tensor([[0., math.pi]]).repeat(batch, 1),
        nod_ego_generation=torch.zeros(batch, 2, dtype=torch.long),
        nod_neighbor_indices=torch.tensor([[[1], [0]]]).repeat(batch, 1, 1),
        # The false mask must not hide a visible neighbor from candidate checks.
        nod_edge_mask=torch.zeros(batch, 2, 1, dtype=torch.bool))
    td = TensorDict({'agents': {'info': info}}, batch_size=[batch])
    if rate_limits:
        td['agents', 'info', 'nod_world_vel'][:, 0, 0] = .4
    policy = FixedPolicy(tensor([[[.5, 0.], [.8, .1]]]).repeat(batch, 1, 1))
    wrapper = TestingActionEnvelopePolicy(policy, scenario, tmp_path, speed_count=11, steering_count=21)
    return wrapper, td, scenario


def test_observed_twist_matches_bicycle_and_clearance_bound_between_samples():
    ego = tensor([-.3, 0., .2]); other = tensor([[.3, .18, 2.9]])
    action = tensor([.5, .15]); other_action = tensor([[.4, -.1]])
    axles = dict(l_f=.08, l_r=.08)
    twist = bicycle_derivative(other, other_action, **axles)
    times = torch.linspace(0., 1., 131, dtype=torch.float64)
    torch.testing.assert_close(held_twist_rollout(other, twist, times),
                               held_action_rollout(other, other_action, times, **axles))
    geometry = dict(circles=3, length=.16, width=.08, buffer=.02)
    reference = swept_clearance(ego, action, other, other_action, geometry, **axles)
    observed = swept_clearance(ego, action, other, None, geometry, neighbor_twist=twist, **axles)
    torch.testing.assert_close(reference['lower_bound'], observed['lower_bound'])
    fine = swept_clearance(ego, action, other, None, geometry, substep=.001,
                           neighbor_twist=twist, **axles)
    assert observed['lower_bound'] <= fine['sampled']
    domain = build_trajectory_action_set(ego, other, None, action[None], geometry,
        action_low=tensor([-1., -.6]), action_high=tensor([1., .6]), neighbor_twist=twist, **axles)
    twist.zero_()  # The problem must own an immutable prediction snapshot.
    torch.testing.assert_close(-domain.signed_constraint(action), observed['lower_bound'])


def test_yaw_history_wrap_visibility_gap_and_respawn():
    history = ObservedYawHistory(.05)
    states = tensor([[0., 0., math.pi-.01]])
    velocity = tensor([[.2, 0.]])
    generation = torch.zeros(1, dtype=torch.long)
    assert history.update(0, 0, 0, [1], states, velocity, generation)[0][0, 2] == 0
    states[0, 2] = -math.pi+.01
    twist, sources = history.update(0, 0, 1, [1], states, velocity, generation)
    assert float(twist[0, 2]) == pytest.approx(.4)
    assert sources == ['consecutive_observed_yaw']
    generation += 1
    assert history.update(0, 0, 2, [1], states, velocity, generation)[0][0, 2] == 0
    states[0, 0] += 10
    assert history.update(0, 0, 3, [1], states, velocity, generation)[1] == ['discontinuity']
    assert history.update(0, 0, 5, [1], states, velocity, generation)[0][0, 2] == 0
    history.update(0, 0, 6, [], states[:0], velocity[:0], generation[:0])
    assert not history.frames


@pytest.mark.parametrize('lateral,expected', [(.177, 'kept'), (0., 'risk_recovery')])
def test_adjacent_pass_retained_and_uncertified_headon_recovery_changes_only_a1(tmp_path, lateral, expected):
    wrapper, td, _ = problem(tmp_path, lateral, batch=2)
    try:
        out = wrapper(td)
        original = wrapper.policy.actions
        assert torch.equal(out['agents', 'action'][:, 1], original[:, 1])
        for env in range(2):
            snap = wrapper.snapshots[env]
            assert snap['status'] == expected
            assert snap['certified'] == (expected == 'kept')
            assert snap['neighbor_count'] == 1  # even with a false NOD edge mask
        if expected == 'kept':
            assert torch.equal(out['agents', 'action'], original)
        else:
            assert not torch.equal(out['agents', 'action'][:, 0], original[:, 0])
            assert wrapper.snapshots[0]['before'] < 0
            assert wrapper.snapshots[0]['recovery']['near_guard_pass']
    finally:
        wrapper.close()
    rows = list(csv.DictReader((tmp_path / 'action_envelope.csv').open()))
    assert len(rows) == 2 and rows[0]['status'] == expected
    observed = json.loads(rows[0]['neighbor_observations'])[0]
    assert observed['agent'] == 2 and observed['twist'] == [-.5, 0., 0.]
    if expected == 'risk_recovery':
        assert rows[0]['model_certified'] == 'False'
        assert rows[0]['recovery_near_guard_pass'] == 'True'
        assert float(rows[0]['recovery_physical_risk']) < float(rows[0]['brake_physical_risk'])


def test_initial_contact_has_explicit_uncertified_brake_and_logs(tmp_path):
    wrapper, td, _ = problem(tmp_path, overlap=True)
    try:
        action = wrapper(td)['agents', 'action'][0, 0]
        assert action[0] == pytest.approx(.125) and action[1] == 0
        assert wrapper.snapshots[0]['next_speed'] < 1e-8
        assert wrapper.snapshots[0]['status'] == 'emergency_brake'
        assert not wrapper.snapshots[0]['certified']
    finally:
        wrapper.close()
    row = next(csv.DictReader((tmp_path / 'action_envelope.csv').open()))
    assert row['reason'] == 'braking_lowest_guarded_risk'
    assert int(row['recovery_candidates']) >= 1  # Initial contact no longer skips search.
    assert float(row['adopted_violation_m']) > 0
    summary = json.loads((tmp_path / 'action_envelope_summary.json').read_text())
    assert summary['counts']['uncertified'] == 1 and not summary['rollout_complete']


def test_rates_are_checked_on_executed_action_and_recovery_respects_deceleration(tmp_path):
    wrapper, td, _ = problem(tmp_path, rate_limits=True)
    try:
        out = wrapper(td)
        assert out['agents', 'action'][0, 0, 0] == .5  # original request retained
        assert float(wrapper.snapshots[0]['adopted'][0]) == pytest.approx(.45)
        assert wrapper.snapshots[0]['certified']
        pos = td['agents', 'info', 'nod_world_pos']
        pos[:, 1] = pos[:, 0]
        out = wrapper(td)
        assert float(out['agents', 'action'][0, 0, 0]) == pytest.approx(.3)
        assert wrapper.snapshots[0]['status'] in ('risk_recovery', 'emergency_brake')
        assert not wrapper.snapshots[0]['certified']
        assert abs(float(wrapper.snapshots[0]['adopted'][1])) <= .05+1e-10
    finally:
        wrapper.close()


def test_out_of_sensor_neighbor_is_not_used_or_kept_in_history(tmp_path):
    wrapper, td, _ = problem(tmp_path, 2.)
    try:
        out = wrapper(td)
        assert torch.equal(out['agents', 'action'], wrapper.policy.actions)
        assert wrapper.snapshots[0]['neighbor_count'] == 0 and not wrapper.history.frames
    finally:
        wrapper.close()
    assert next(csv.DictReader((tmp_path / 'action_envelope.csv').open()))['adopted_clearance_lower_m'] == 'inf'


def test_native_lane_contact_guard_blocks_a_new_contact_not_existing_recovery(tmp_path):
    wrapper, td, scenario = problem(tmp_path, 2.)
    scenario.lane_collision_margin = 0.
    scenario.ref_paths_agent_related = SimpleNamespace(
        left_boundary=tensor([[[[-2., .055], [2., .055]]]]),
        right_boundary=tensor([[[[-2., -.055], [2., -.055]]]]))
    try:
        state = tensor([-.3, 0., 0.])
        checker = wrapper._road_checker(0, state)
        assert checker is not None
        assert checker(state) and not checker(tensor([-.3, .04, 0.]))
        assert wrapper._road_checker(0, tensor([-.3, .04, 0.])) is None
        wrapper.policy.actions[0, 0] = tensor([1., math.radians(35)])
        wrapper(td)
        row = next(csv.DictReader((tmp_path / 'action_envelope.csv').open()))
        assert row['status'] == 'projected'
        assert row['nominal_road_pass'] == 'False' and row['adopted_road_pass'] == 'True'
        prediction = tensor(json.loads(row['predicted_next_pose']))
        assert checker(prediction)
    finally:
        wrapper.close()


def test_priority_decision_finishes_before_single_correction(tmp_path, monkeypatch):
    wrapper, td, scenario = problem(tmp_path)
    scenario.parameters.is_using_prioritized_marl = True
    scenario.parameters.prioritization_method = 'marl'
    scenario.observations = SimpleNamespace(nearing_agents_indices=torch.tensor([1]))
    wrapper.priority_module = nn.Identity()
    calls = []

    def full_ap(data, policy, priority_module, neighbors, method):
        calls.append('ap')
        policy(data); policy(data)  # AP may call base policy multiple times.
        data['agents', 'action'][:, 1] = tensor([.2, -.2])
        return data

    monkeypatch.setattr('utilities.helper_training.prioritized_ap_policy', full_ap)
    try:
        out = wrapper(td)
        assert calls == ['ap'] and wrapper.counts['decisions'] == 1
        torch.testing.assert_close(out['agents', 'action'][0, 1], tensor([.2, -.2]))
    finally:
        wrapper.close()


def test_summary_reads_a1_contacts_before_respawn_without_counting_other_agents(tmp_path):
    wrapper, td, _ = problem(tmp_path)
    wrapper(td)
    rollout = TensorDict({'next': {'agents': {'info': {
        'testing_vehicle_collision_events': torch.tensor([[[[0], [0]], [[1], [1]]]]),
        'testing_road_collision_events': torch.tensor([[[[1], [1]], [[2], [2]]]]),
        'is_collision_with_agents': torch.tensor([[[[False], [True]], [[True], [True]]]]),
        'testing_road_contact': torch.tensor([[[[False], [True]], [[False], [True]]]]),
    }}}}, batch_size=[1, 2])
    wrapper.close(rollout)
    summary = json.loads((tmp_path / 'action_envelope_summary.json').read_text())
    assert summary['rollout_complete']
    assert summary['testing_vehicle_collision_events'] == 1
    assert summary['testing_road_collision_events'] == 2
    assert summary['a1_vehicle_contact_frames'] == 1 and summary['a1_road_contact_frames'] == 0


def test_training_cannot_accidentally_enable_live_filter(tmp_path):
    wrapper, _, scenario = problem(tmp_path)
    wrapper.close()
    scenario.parameters.is_testing_mode = False
    with pytest.raises(ValueError, match='only for testing'):
        TestingActionEnvelopePolicy(wrapper.policy, scenario, tmp_path)


def test_real_vmas_info_and_action_execution_for_two_steps(tmp_path):
    """Small integration check; creates no policy checkpoint and trains nothing."""
    from torchrl.envs.libs.vmas import VmasEnv
    from utilities.helper_training import Parameters
    from scenarios.road_traffic import ScenarioRoadTraffic

    scenario = ScenarioRoadTraffic()
    scenario.parameters = Parameters(scenario_type='intersection_2', n_agents=4,
        is_testing_mode=True, is_continue_train=False, is_using_deadlock_critic=False,
        is_apply_mask=False, is_use_mtv_distance=False, max_steps=16,
        is_real_time_rendering=False, is_using_prioritized_marl=False)
    env = VmasEnv(scenario=scenario, num_envs=1, continuous_actions=True,
                  max_steps=16, device='cpu', n_agents=4)
    wrapper = None
    try:
        td = env.reset()
        policy = FixedPolicy(torch.tensor([[[.1, 0.]]]).expand(1, 4, 2).clone())
        wrapper = TestingActionEnvelopePolicy(policy, scenario, tmp_path,
                                              speed_count=5, steering_count=7)
        transitions = []
        for _ in range(2):
            td = wrapper(td)
            transition = env.step(td)
            transitions.append(transition)
            td = transition['next'].clone()
        wrapper.close(torch.stack(transitions, 1))
        assert wrapper.counts['decisions'] == 2
        assert torch.isfinite(td['agents', 'info', 'nod_world_pos']).all()
        rows = list(csv.DictReader((tmp_path / 'action_envelope_outcomes.csv').open()))
        assert len(rows) == 2 and all(row['road_contact'] != '' for row in rows)
        summary = json.loads((tmp_path / 'action_envelope_summary.json').read_text())
        assert summary['one_step_prediction']['valid_steps'] >= 1
        assert summary['one_step_prediction']['position_max_m'] < 1e-6
    finally:
        if wrapper is not None:
            wrapper.close()
        env.close()


def test_overlay_has_distinct_paths_and_hides_stale_respawn_snapshot(tmp_path, monkeypatch):
    """Check overlay composition without creating an OpenGL window."""
    import sys
    import vmas.simulator

    class Geometry:
        def __init__(self, **kwargs):
            self.options = kwargs
        def add_attr(self, value):
            pass
        def set_color(self, *color):
            self.color = color
        def set_linewidth(self, value):
            pass
        def set_translation(self, *value):
            pass

    backend = SimpleNamespace(PolyLine=Geometry, Transform=Geometry,
                              TextLine=Geometry, make_circle=Geometry)
    monkeypatch.setitem(sys.modules, 'vmas.simulator.rendering', backend)
    monkeypatch.setattr(vmas.simulator, 'rendering', backend, raising=False)
    wrapper, td, scenario = problem(tmp_path, 0.)
    try:
        wrapper(td)
        geoms = wrapper.render_geoms(0)
        colors = {getattr(g, 'color', ()) for g in geoms}
        assert (1., .45, 0.) in colors and (.9, .05, .1) in colors
        text = [g.options for g in geoms if 'text' in g.options]
        assert any('risk_recovery' in g['text'] for g in text)
        assert all(0 < g['y'] < scenario.viewer_size[1] for g in text)
        scenario.nod_agent_generation[0, 0] += 1
        assert wrapper.render_geoms(0) == []
    finally:
        wrapper.close()


@pytest.mark.parametrize('mode', ['zero', 'missing'])
def test_opinion_zero_or_missing_cache_preserves_v3_actions(tmp_path, mode):
    baseline, td, scenario = problem(tmp_path/'baseline', lateral=0.)
    wrapper = TestingActionEnvelopePolicy(baseline.policy, scenario, tmp_path/'opinion',
        speed_count=11, steering_count=21,
        opinion=mode == 'missing', fixed_rho=0. if mode == 'zero' else None)
    try:
        expected = baseline(td.clone())['agents', 'action'].clone()
        actual = wrapper(td.clone())['agents', 'action']
        assert torch.equal(expected, actual)
        assert wrapper.snapshots[0]['status'] == baseline.snapshots[0]['status']
        assert not any(x['applied'] for x in wrapper.snapshots[0]['cooperation'])
    finally:
        baseline.close()
        wrapper.close()


def test_online_opinion_changes_only_a1_and_logs_conditional_status(tmp_path):
    legacy, td, scenario = problem(tmp_path/'legacy')
    wrapper = TestingActionEnvelopePolicy(legacy.policy, scenario, tmp_path/'online', opinion=True)
    wrapper.geometry = dict(circles=3, length=.16, width=.08, buffer=.02)
    info = td['agents', 'info']
    info['nod_world_pos'][:] = tensor([[[-.2, 0.], [0., -.2]]])
    info['nod_world_yaw'][:] = tensor([[0., math.pi/2]])
    info['nod_world_vel'][:] = tensor([[[.4, 0.], [0., .2]]])
    info['nod_actor_edge_context'] = torch.ones(1, 2, 1, 1, dtype=torch.float64)
    for key in ('nod_actor_edge_mask', 'nod_actor_context_ready', 'nod_opinion_active', 'nod_edge_mask'):
        info[key] = torch.ones(1, 2, 1, dtype=torch.bool)
    info['nod_neighbor_generation'] = torch.zeros(1, 2, 1, dtype=torch.long)
    try:
        out = wrapper(td)
        assert torch.equal(out['agents', 'action'][:, 1], wrapper.policy.actions[:, 1])
        snap = wrapper.snapshots[0]
        assert snap['status'] == 'conditional_kept' and not snap['certified']
        assert snap['cooperation'][0]['opinion_valid']
        assert snap['cooperation'][0]['z'] == 1 and snap['cooperation'][0]['applied']
        wrapper.close()
        with (tmp_path/'online'/'action_envelope.csv').open() as file:
            row = next(csv.DictReader(file))
        assert row['model_certified'] == 'False' and row['conditional_model_certified'] == 'True'
        assert float(row['baseline_adopted_clearance_m']) < 0
    finally:
        legacy.close()
        wrapper.close()


def test_failed_conditional_projection_uses_original_v3_recovery(tmp_path, monkeypatch):
    import utilities.testing_action_envelope as module
    from utilities.nod_marl.action_envelope import ActionProjection
    baseline, td, scenario = problem(tmp_path/'base', lateral=0.)
    wrapper = TestingActionEnvelopePolicy(baseline.policy, scenario, tmp_path/'conditional',
        fixed_rho=1., speed_count=11, steering_count=21)
    original = module.project_execution_action
    def prediction(*args, **kwargs):
        # A synthetic hypothesis is enough to exercise the wrapper's routing;
        # separate core tests verify its trajectory geometry and executability.
        return {'path': torch.zeros(1, 1, 3)}, [dict(requested_rho=1., achieved_rho=1.,
            applied=True, reason='test', command=[.2, 0.])]
    def projection(*args, **kwargs):
        result = original(*args, **{k: v for k, v in kwargs.items() if k != 'neighbor_prediction'})
        if kwargs.get('neighbor_prediction') is not None:
            bad = ActionProjection('emergency_brake', tensor([0., 0.]), 0., True,
                                   -.1, 0., None, 'conditional_failed')
            return (bad, *result[1:])
        return result
    monkeypatch.setattr(module, 'conditional_neighbors', prediction)
    monkeypatch.setattr(module, 'project_execution_action', projection)
    try:
        expected = baseline(td.clone())['agents', 'action'].clone()
        actual = wrapper(td.clone())['agents', 'action']
        assert torch.equal(expected, actual)
        assert wrapper.snapshots[0]['status'] == 'risk_recovery'
        wrapper.close()
        row = next(csv.DictReader((tmp_path/'conditional'/'action_envelope.csv').open()))
        assert row['conditional_fallback'] == 'True' and row['model_certified'] == 'False'
    finally:
        wrapper.close()
        baseline.close()
