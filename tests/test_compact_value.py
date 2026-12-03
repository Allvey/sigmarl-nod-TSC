"""Physical invariance, causal motion, and feature/target isolation."""
import copy
import math

import pytest
import torch

from utilities.helper_training import Parameters
from utilities.nod_marl.compact_value import (
    ObservableMotionHistory, signed_body_clearance, compact_state, body_frame,
)
from utilities.nod_marl.safety_value import SafetyValueManager, value_state
from utilities.nod_marl.vehicle_geometry import geometry_options
from test_safety_value import physical_td


CONFIG = 'configs/current/policy_rollout_safety/05_compact_value.json'


def test_configuration_and_distinct_checkpoint_contract(tmp_path):
    p = Parameters.from_json(CONFIG)
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    assert p.nod_training_mode == 'value_only' and p.nod_freeze_training
    assert p.safety_value_fresh_init and not p.is_using_safety_constraint
    new = SafetyValueManager(p, 32, ('agents', 'observation'))
    old_p = copy.deepcopy(p); old_p.safety_value_input_mode = 'legacy'
    old = SafetyValueManager(old_p, 32, ('agents', 'observation'))
    path = tmp_path/'old.pth'; torch.save(old.checkpoint_state(), path)
    assert not new.load_if_available(path)
    assert new.model.node[0].in_features == 13 and new.model.edge[0].in_features == 16


def test_signed_clearance_reversed_boundary_and_body_crossing():
    vertices = torch.tensor([[[-.08, -.04], [.08, -.04], [.08, .04], [-.08, .04]]])
    boundary = torch.tensor([[[-1., .1], [1., .1], [1., .1]]])
    tangent = torch.tensor([[1., 0.]])
    count = torch.tensor([2])
    for line in (boundary, torch.tensor([[[1., .1], [-1., .1], [-1., .1]]])):
        assert signed_body_clearance(vertices, line, count, tangent, True).item() == pytest.approx(.06)
        crossed = vertices+torch.tensor([0., .08])
        assert signed_body_clearance(crossed, line, count, tangent, True).item() == pytest.approx(-.02)
    right = -boundary
    assert signed_body_clearance(vertices, right, count, tangent, False).item() == pytest.approx(.06)


def test_motion_is_causal_ego_rotation_corrected_and_resets_visibility():
    history = ObservableMotionHistory(.05, .8)
    pos = torch.tensor([[[0., 0.], [.2, 0.]]])
    vel = torch.zeros_like(pos); gen = torch.zeros(1, 2, dtype=torch.long)
    for step in range(11):
        # Ego turns through pi. Neighbor maintains its world heading.
        yaw = torch.tensor([[3.0+step*.05, 0.]])
        result = history.update(pos, vel, yaw, gen, torch.tensor([step]))
    assert result[0, 0, 1, 0] == 0.  # no fictitious opposite neighbor rotation
    assert result[0, 1, 0, 0] == pytest.approx(1.)
    assert result[0, 0, 1, 2] == 1.
    same = history.update(pos, vel, yaw, gen, torch.tensor([10]))
    assert same is result and len(history.frames) == 11
    gen[0, 1] += 1
    reset = history.update(pos, vel, yaw, gen, torch.tensor([10]))
    assert reset[0, 0, 1].eq(0).all()
    far = pos.clone(); far[0, 1, 0] = 2.
    history.update(far, vel, yaw, gen, torch.tensor([11]))
    returned = history.update(pos, vel, yaw, gen, torch.tensor([12]))
    assert returned[0, 0, 1].eq(0).all()
    observed = history.update(pos, vel, yaw, gen, torch.tensor([13]))
    assert observed[0, 0, 1, 2] == 1.


def make_compact_td():
    td = physical_td(3)
    info = td.get(('agents', 'info'))
    info.set('nod_world_yaw', torch.zeros(1, 2, 3))
    info.set('nod_world_vel', torch.zeros(1, 2, 3, 2))
    info.set('compact_node_base', torch.zeros(1, 2, 3, 11))
    info.set('compact_pair_motion', torch.zeros(1, 2, 3, 3, 3))
    info.set('compact_pair_contact', torch.zeros(1, 2, 3, 3).bool())
    info.set('compact_intent', torch.zeros(1, 2, 3, 2))
    info.get('nod_pair_features')[..., 17] = 1.
    return td


def build(td, p):
    return compact_state(td, value_state(td, ('agents', 'observation'), p.safety_safe_distance,
                        local_sensing_range=p.nod_sensing_range, geometry=geometry_options(p)), p)


def test_compact_features_invariant_to_world_frame_and_legacy_private_features():
    p = Parameters.from_json(CONFIG)
    td = make_compact_td()
    original = build(td, p)
    assert original['node'].shape[-1] == 13 and original['pair'].shape[-1] == 16
    legacy = value_state(td, ('agents', 'observation'), p.safety_safe_distance,
                         local_sensing_range=p.nod_sensing_range, geometry=geometry_options(p))
    for name in ('g', 'valid', 'mask', 'ego_gen', 'other_gen'):
        torch.testing.assert_close(original[name], legacy[name])
    changed = td.clone(); info = changed.get(('agents', 'info'))
    angle = .8
    for key in ('nod_world_pos', 'nod_world_vel'):
        info.set(key, body_frame(info.get(key), torch.tensor(-angle)))
    info.set('nod_world_pos', info.get('nod_world_pos')+torch.tensor([10., -2.]))
    info.set('nod_world_yaw', info.get('nod_world_yaw')+angle)
    # Raw observations, private NOD route features, and sampled actions are excluded.
    changed.get(('agents', 'observation')).fill_(999.)
    info.get('nod_pair_features')[..., 10:15] = 123.
    changed.set(('agents', 'action'), torch.randn(1, 2, 3, 2))
    after = build(changed, p)
    torch.testing.assert_close(original['pair'], after['pair'], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(original['node'], after['node'])
    assert original['pair'][..., 0, 1, 15].eq(1).all()  # missing uncertainty sentinel
    for tensor in (after['pair'], after['node']):
        assert torch.isfinite(tensor).all() and not tensor.requires_grad
