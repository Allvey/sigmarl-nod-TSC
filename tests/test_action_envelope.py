"""Geometry, signs and held-bicycle limitations of the rho=0 diagnostic."""
import math
from types import SimpleNamespace

import pytest
import torch

from utilities.nod_marl.action_envelope import (
    bicycle_derivative, build_action_halfplanes, circle_kinematics,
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
    summary = generate(tmp_path, speed_count=3, steering_count=3)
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
