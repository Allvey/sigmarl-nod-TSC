"""Geometry, signs and held-bicycle limitations of the rho=0 diagnostic."""
import math
from types import SimpleNamespace

import pytest
import torch

from utilities.nod_marl.action_envelope import (
    bicycle_derivative, build_action_halfplanes, build_trajectory_action_set, circle_kinematics,
    held_action_rollout, orca_projection, swept_clearance,
)

GEOMETRY = dict(circles=3, length=.16, width=.08, buffer=.02)
AXLES = dict(l_f=.08, l_r=.08)


def tensor(value):
    return torch.tensor(value, dtype=torch.float64)


def pair(lateral=.177):
    return tensor([-.3, 0, 0]), tensor([[.3, lateral, math.pi]]), tensor([.5, 0]), tensor([[.5, 0]])


def envelope(ego, neighbor, reference, other):
    return build_action_halfplanes(ego, reference, neighbor, other, GEOMETRY, **AXLES)


def test_bicycle_mapping_matches_existing_dynamics_and_circle_finite_difference():
    from utilities.kinematic_bicycle import KinematicBicycle
    dynamics = KinematicBicycle(SimpleNamespace(dt=.001), .08, .08, .08, .61)
    states = tensor([[.1, .2, .6], [-.3, .1, -.5], [0, 0, 1]])
    actions = tensor([[.6, .3], [-.4, -.5], [0, 0]])
    derivative = bicycle_derivative(states, actions, **AXLES)
    torch.testing.assert_close(derivative, dynamics.f(states, actions[:, 1], actions[:, 0]))
    centers, velocity, _ = circle_kinematics(states, actions, GEOMETRY, **AXLES)
    next_centers, _, _ = circle_kinematics(states + derivative * 1e-7, actions, GEOMETRY, **AXLES)
    torch.testing.assert_close((next_centers - centers) / 1e-7, velocity, atol=1e-6, rtol=1e-6)


def test_projection_branches_normals_and_continuous_constant_velocity_safety():
    generator = torch.Generator().manual_seed(42)
    position = torch.randn(2000, 2, dtype=torch.float64, generator=generator)
    position = position / position.norm(dim=-1, keepdim=True) * .8
    relative = torch.randn(2000, 2, dtype=torch.float64, generator=generator)
    normal, correction, kind = orca_projection(position, relative, .12, horizon=1., dt=.05)
    assert {0, 1} == set(kind.tolist())
    torch.testing.assert_close(normal.norm(dim=-1), torch.ones(2000, dtype=torch.float64))
    # Any point in the selected supporting half-plane must avoid the truncated
    # disc obstacle under constant relative velocity (no bicycle curvature).
    tangent = torch.stack((-normal[:, 1], normal[:, 0]), -1)
    candidate = relative + correction + .04 * normal + .3 * tangent
    time = ((position * candidate).sum(-1) / candidate.square().sum(-1).clamp_min(1e-12)).clamp(0, 1)
    clearance = (position - time[:, None] * candidate).norm(dim=-1) - .12
    assert clearance.min() >= -1e-10


def test_degenerate_overlap_recovery_is_finite_but_cannot_make_current_overlap_safe():
    normal, correction, kind = orca_projection(tensor([[0, 0], [.01, 0]]), tensor([[0, 0], [.2, 0]]),
                                              .12, horizon=1., dt=.05)
    assert torch.isfinite(normal).all() and torch.isfinite(correction).all() and (kind == 2).all()
    ego, neighbor, reference, other = pair(0)
    neighbor[0, :2] = ego[:2]
    result = swept_clearance(ego, tensor([0, 0]), neighbor, other, GEOMETRY, **AXLES)
    assert result['lower_bound'] < 0 and result['sampled'] < 0


def test_safe_adjacent_pass_and_intrusion_are_distinguished_without_distance_gating():
    ego, neighbor, reference, other = pair()
    planes = envelope(ego, neighbor, reference, other)
    assert planes.signed_max(reference) < 0
    assert swept_clearance(ego, reference, neighbor, other, GEOMETRY, **AXLES)['lower_bound'] > 0
    intrusion = tensor([.5, math.radians(15)])
    assert planes.signed_max(intrusion) > 0
    assert swept_clearance(ego, intrusion, neighbor, other, GEOMETRY, **AXLES)['sampled'] < 0
    # Signed gamma is negative for already safe references. Clipping it to zero
    # would artificially tighten constraints and lose this reference clearance.
    gamma = (planes.normal * planes.correction).sum(-1)
    assert (gamma < 0).all()


def test_headon_reference_violates_and_departed_neighbor_does_not_block_progress():
    ego, neighbor, reference, other = pair(0)
    headon = envelope(ego, neighbor, reference, other)
    assert headon.violation(reference) > .1
    assert (headon.normal[..., 1] < 0).all()  # coherent side despite sin(pi) round-off
    neighbor = tensor([[0, .3, math.pi / 2]])
    assert envelope(ego, neighbor, reference, other).signed_max(reference) < 0
    assert swept_clearance(ego, reference, neighbor, other, GEOMETRY, **AXLES)['lower_bound'] > 0


def test_front_sweep_exposes_velocity_halfplane_limitation():
    ego, neighbor = tensor([0, 0, 0]), tensor([[.25, .25, 0]])
    other, reference = tensor([[0, 0]]), tensor([.5, 0])
    turning = tensor([.3, math.radians(23)])
    assert envelope(ego, neighbor, reference, other).signed_max(turning) < 0
    result = swept_clearance(ego, turning, neighbor, other, GEOMETRY, **AXLES)
    assert result['sampled'] < -.02  # actual arc contact in the diagnostic model
    assert result['lower_bound'] <= result['sampled']


def test_fixed_reference_common_action_gradients_multiple_neighbors_and_empty_scene():
    ego, neighbor, reference, other = pair()
    neighbor = torch.cat((neighbor, tensor([[.2, -.3, 0]])))
    other = torch.cat((other, tensor([[0, 0]])))
    planes = envelope(ego, neighbor, reference, other)
    point = planes.point.clone()
    action = tensor([.5, .15]).requires_grad_()
    residual = planes.residuals(action)
    assert residual.shape == (2, 3, 3)
    residual.sum().backward()
    assert action.grad.abs().sum() > 0
    reference.zero_()  # external changes cannot mutate the saved constraints
    planes.signed_max(tensor([.1, -.4]))
    torch.testing.assert_close(point, planes.point)
    result = swept_clearance(ego, action.detach(), neighbor, other, GEOMETRY, **AXLES)
    assert result['lower_bound'] <= result['sampled']
    empty = envelope(ego, neighbor[:0], reference, other[:0])
    assert empty.violation(action) == 0
    assert swept_clearance(ego, action, neighbor[:0], other[:0], GEOMETRY, **AXLES)['lower_bound'].isinf()


def test_exact_rollout_rk4_limit_and_continuous_clearance_bound():
    from utilities.kinematic_bicycle import KinematicBicycle
    dynamics = KinematicBicycle(SimpleNamespace(dt=.002), .08, .08, .08, .61)
    ego, neighbor, reference, other = pair()
    actions = tensor([[.7, .4], [0, 0], [-.2, -.3]])
    state = ego.expand(3, -1).clone()
    for _ in range(100):
        state += dynamics.runge_kutta(state, actions[:, 1], actions[:, 0])
    exact = held_action_rollout(ego, actions, tensor([0, .2]), **AXLES)
    torch.testing.assert_close(state, exact[:, -1], atol=1e-9, rtol=1e-8)
    coarse = swept_clearance(ego, actions, neighbor, other, GEOMETRY, substep=.1, **AXLES)
    fine = swept_clearance(ego, actions, neighbor, other, GEOMETRY, substep=.001, **AXLES)
    assert (coarse['lower_bound'] <= fine['sampled'] + 1e-10).all()


def test_rotation_translation_invariance_and_candidate_batching():
    ego, neighbor, reference, other = pair()
    actions = tensor([[[.4, .1], [.5, -.2]], [[.6, .3], [0, 0]]])
    planes = envelope(ego, neighbor, reference, other)
    original = planes.signed_max(actions)
    expected = torch.stack([planes.signed_max(a) for a in actions.flatten(0, 1)]).reshape(2, 2)
    torch.testing.assert_close(original, expected)
    angle = .7
    rotation = tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    for states in (ego, neighbor):
        states[..., :2] = states[..., :2] @ rotation.T + tensor([3, -2])
        states[..., 2] += angle
    torch.testing.assert_close(original, envelope(ego, neighbor, reference, other).signed_max(actions))


def test_diagnostic_export_keeps_grid_values_and_default_case_expectations(tmp_path):
    import csv
    import json
    from scripts.visualize_action_envelope import generate
    summary = generate(tmp_path, speed_count=3, steering_count=3, stage=1)
    assert summary['all_expectations_matched']
    saved = json.loads((tmp_path / 'summary.json').read_text())
    assert saved == summary
    with (tmp_path / 'action_grid.csv').open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 45
    for row in rows:
        assert float(row['violation_mps']) == max(0, float(row['signed_g_mps']))
        assert (row['combined_pass'] == 'True') == (
            row['halfplane_pass'] == 'True' and row['trajectory_certified'] == 'True')
    html = (tmp_path / 'action_envelope.html').read_text()
    assert 'name="viewport"' in html and '__ACTION_ENVELOPE_DATA__' not in html


@pytest.mark.parametrize('key,value', [('horizon', 0), ('dt', -1), ('horizon', float('nan'))])
def test_invalid_projection_parameters_rejected(key, value):
    kwargs = dict(horizon=1, dt=.05)
    kwargs[key] = value
    with pytest.raises(ValueError):
        orca_projection(tensor([.5, 0]), tensor([.2, 0]), .12, **kwargs)


def trajectory_set(ego, neighbor, other, grid=None):
    if grid is None:
        grid = torch.cartesian_prod(torch.linspace(0, 1, 11, dtype=torch.float64),
                                    torch.linspace(-.6, .6, 25, dtype=torch.float64))
    return build_trajectory_action_set(ego, neighbor, other, grid, GEOMETRY,
                                       action_low=tensor([0, -.6]), action_high=tensor([1, .6]), **AXLES)


def test_projection_preserves_exact_offgrid_nominal_and_original_snapshot():
    ego, neighbor, _, other = pair()
    domain = trajectory_set(ego, neighbor, other)
    nominal = tensor([.4771, -.0123])
    result = domain.project(nominal)
    assert result.status == 'kept' and result.cost == 0
    assert result.grid_index is None and result.clearance_lower > 0
    torch.testing.assert_close(result.action, nominal, rtol=0, atol=0)
    ego.add_(100)  # the domain keeps its prediction problem frozen
    neighbor.zero_()
    assert domain.project(nominal).status == 'kept'


def test_projection_selects_global_grid_minimum_and_recovers_headon_actions():
    ego, neighbor, nominal, other = pair(0)
    domain = trajectory_set(ego, neighbor, other)
    assert domain.feasible.any()
    assert (envelope(ego, neighbor, nominal, other).signed_max(domain.candidates) > 0).all()
    result = domain.project(nominal)
    assert result.status == 'projected' and result.clearance_lower >= 0
    torch.testing.assert_close(result.action, domain.candidates[result.grid_index])
    costs = ((domain.candidates - nominal) / domain.cost_scale).square().sum(-1)
    assert result.cost == float(costs[domain.feasible].min())
    assert domain.within_bounds(result.action)
    fine = swept_clearance(ego, result.action, neighbor, other, GEOMETRY, substep=.001, **AXLES)
    assert fine['sampled'] >= 0
    batch = domain.grid_projection_indices(domain.candidates[:9], chunk_size=2)
    brute = torch.stack([costs.new_tensor(
        int(domain.grid_projection_indices(a)), dtype=torch.long) for a in domain.candidates[:9]])
    torch.testing.assert_close(batch, brute)


def test_sweep_violation_has_gradient_and_projection_rejects_sweep_contact():
    ego, neighbor = tensor([0, 0, 0]), tensor([[.25, .25, 0]])
    other, nominal = tensor([[0, 0]]), tensor([.3, math.radians(23)]).requires_grad_()
    domain = trajectory_set(ego, neighbor, other)
    violation = domain.violation(nominal)
    assert violation > .02
    violation.backward()
    assert torch.isfinite(nominal.grad).all() and nominal.grad.abs().sum() > 0
    result = domain.project(nominal.detach())
    assert result.status == 'projected' and result.clearance_lower >= 0


def test_out_of_bounds_candidates_are_excluded_and_normalized_cost_is_used():
    ego, neighbor, _, other = pair()
    # With no neighbors these are all geometrically clear; two are out of bounds.
    grid = tensor([[1.1, 0], [.5, .7], [.4, -.3], [.8, -.1]])
    domain = trajectory_set(ego, neighbor[:0], other[:0], grid)
    assert domain.feasible.tolist() == [False, False, True, True]
    nominal = tensor([1.2, 0])
    result = domain.project(nominal)
    assert result.status == 'projected' and not result.nominal_within_bounds
    assert result.reason == 'nominal_out_of_bounds'
    costs = ((grid[2:] - nominal) / tensor([1, .6])).square().sum(-1)
    assert result.cost == float(costs.min())


def test_projection_failure_returns_no_action_and_distinguishes_grid_failure():
    ego, neighbor, nominal, other = pair(0)
    domain = trajectory_set(ego, neighbor, other, tensor([[.5, 0]]))
    result = domain.project(nominal)
    assert result.status == 'no_feasible' and result.action is None
    assert result.reason == 'grid_has_no_certified_action'
    # Current contact cannot be cleared retrospectively, even by a moving action.
    neighbor[0, :2] = ego[:2]
    touching = trajectory_set(ego, neighbor, other)
    result = touching.project(nominal)
    assert result.status == 'no_feasible' and result.action is None
    assert result.clearance_lower is None and result.reason == 'initial_buffer_contact'
    assert (touching.grid_projection_indices(tensor([[0, 0], [.5, .2]])) == -1).all()


def test_empty_grid_can_still_keep_exact_nominal_and_never_accepts_negative_clearance():
    ego, neighbor, nominal, other = pair()
    empty = trajectory_set(ego, neighbor, other, tensor([]).reshape(0, 2))
    assert empty.project(nominal).status == 'kept'
    # Almost tangent buffered circles, with a tiny actual violation.
    radius = math.hypot(GEOMETRY['length'] / 6, GEOMETRY['width'] / 2)
    x = 2 * GEOMETRY['length'] / 3 + 2 * radius + GEOMETRY['buffer'] - 1e-10
    domain = trajectory_set(tensor([0, 0, 0]), tensor([[x, 0, 0]]), tensor([[0, 0]]))
    assert domain.project(tensor([0, 0])).status == 'no_feasible'


def test_step2_exports_safe_projections_and_explicit_failure(tmp_path):
    import csv
    import json
    from scripts.visualize_action_envelope import generate
    summary = generate(tmp_path, speed_count=3, steering_count=3, stage=2)
    assert summary['stage'] == 2 and summary['all_expectations_matched']
    assert len(summary['cases']) == 6
    for case in summary['cases']:
        if case['projection_status'] == 'no_feasible':
            assert case['projected_action'] is None
            assert case['projection_reason'] == 'initial_buffer_contact'
        else:
            assert case['projected_clearance_lower_m'] >= 0
    with (tmp_path / 'action_grid.csv').open() as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        assert float(row['curve_violation_m']) == max(0, -float(row['clearance_lower_m']))
        if row['projection_status'] != 'no_feasible':
            assert float(row['projected_clearance_lower_m']) >= 0
        else:
            assert row['projected_speed_mps'] == ''
    assert json.loads((tmp_path / 'summary.json').read_text()) == summary
