"""Independent physical labels, isolated backups, and mixed sequence fitting."""
import copy

import pytest
import torch

from utilities.helper_training import Parameters
from utilities.nod_marl.dgppo import dgppo_targets
from utilities.nod_marl.safety_value import (
    SafetyValueManager, geometry_labels, stratified_sequence_batches, observed_risk_window,
)
from test_compact_value import make_compact_td
from test_dgppo_minimal import states


CONFIG = 'configs/current/policy_rollout_safety/10_independent_geometry_value_100.json'


def test_sign_gap_and_clipping_preserve_physical_boundary():
    g = torch.tensor([-3., -.001, 0., .001, 3.])
    h = geometry_labels(g, .5)
    torch.testing.assert_close(h, torch.tensor([-1., -.501, -.5, .501, 1.]))
    assert torch.equal(g > 0, h > 0)


def test_independent_backup_matches_bruteforce_lambda_and_no_cross_head_leak():
    torch.manual_seed(29)
    g = torch.rand(1, 5, 2, 4, dtype=torch.float64)*2-1
    current, following = states(g)
    nxt = torch.rand_like(g)*2-1
    gamma, lam = .99, .95
    y, valid, *_ = dgppo_targets(current, following, nxt, torch.zeros(1, 5), gamma, lam,
                                 independent=True)
    expected = torch.zeros_like(y)
    for t in range(5):
        for n in range(1, 6-t):
            v = nxt[:, t+n-1]
            for k in reversed(range(t, t+n)):
                v = torch.maximum(g[:, k], (1-gamma)*g[:, k]+gamma*v)
            w = lam**(n-1) * (1 if n == 5-t else 1-lam)
            expected[:, t] += w*v
    torch.testing.assert_close(y, expected)
    changed = {k: v.clone() for k, v in current.items()}
    changed['g'][..., -2] = 10.
    cy, *_ = dgppo_targets(changed, following, nxt, torch.zeros(1, 5), gamma, lam,
                           independent=True)
    torch.testing.assert_close(y[..., 0], cy[..., 0])
    assert valid.all()


def test_floor_uses_transformed_physics_and_stops_at_identity_change():
    g = geometry_labels(torch.full((1, 4, 1, 3), -.1), .5)
    gn = g.clone(); gn[:, 2, :, 0] = .501
    current, following = states(g, gn)
    done = torch.zeros(1, 4)
    _, valid, *_ = dgppo_targets(current, following, -torch.ones_like(g), done, .99, .95,
                                 independent=True)
    floor, _ = observed_risk_window(current, following, valid, done, .99, 3)
    assert floor[0, 0, 0, 0] == pytest.approx(.99**3*.501)
    following['other_gen'][:, 1, :, 0] += 1
    _, valid, *_ = dgppo_targets(current, following, -torch.ones_like(g), done, .99, .95,
                                 independent=True)
    floor, _ = observed_risk_window(current, following, valid, done, .99, 3)
    assert floor[0, 0, 0, 0] == 0.


def test_sequence_batches_cover_all_trajectories_with_exact_source_ratio():
    normal = (torch.arange(32) < 24)[:, None].expand(32, 128)
    gen = torch.Generator().manual_seed(7)
    batches = stratified_sequence_batches(normal, 4, gen)
    assert len(batches) == 8
    assert torch.equal(torch.cat(batches).sort().values, torch.arange(32))
    assert all(normal[b, 0].sum() == 3 for b in batches)
    with pytest.raises(ValueError, match='divid'):
        stratified_sequence_batches(normal, 5, gen)


def test_new_config_and_checkpoint_contract(tmp_path):
    p = Parameters.from_json(CONFIG)
    assert p.n_iters == 100 and p.safety_value_positive_loss_fraction == .5
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    new = SafetyValueManager(p, 32, ('agents', 'observation'))
    assert new.model.local_head[-1].out_features == 1
    old_p = Parameters.from_json('configs/current/policy_rollout_safety/09_attention_gru_value_100.json')
    old = SafetyValueManager(old_p, 32, ('agents', 'observation'))
    path = tmp_path/'old.pth'; torch.save(old.checkpoint_state(), path)
    assert not new.load_if_available(path)
    invalid = copy.deepcopy(p.to_dict()); invalid['is_using_safety_constraint'] = True
    with pytest.raises(ValueError):
        Parameters.from_dict(invalid)


def test_fitting_masks_reserved_channel_and_uses_mixed_full_sequences():
    p = Parameters.from_json(CONFIG)
    p.safety_value_num_epochs = 1
    p.safety_value_rollout_steps = 2
    p.safety_value_minibatch_size = 4  # two whole trajectories
    manager = SafetyValueManager(p, 32, ('agents', 'observation'))
    td = make_compact_td().expand(2, 2).clone()
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(2, 2, 1, dtype=torch.bool))
    td.set('safety_normal_env', torch.tensor([[True, True], [False, False]]))
    state = manager.state(td)
    assert not state['valid'][..., -1].any()
    torch.testing.assert_close(state['g'], geometry_labels(state['physical_g'], .5))
    assert manager.model(state)[..., -1].eq(0).all()
    metrics = manager.train_on_rollout(td)
    assert metrics['optimizer_updates'] == 1
    assert metrics['collision_samples'] == 0
    assert metrics['collision_head_enabled'] == 0
    assert metrics['recurrent_sequence_training'] == 1
    assert all(torch.isfinite(x).all() for x in manager.model.parameters())


def test_comparison_aligns_physics_across_label_scales():
    from scripts.evaluate_cbf_safety_value_refit import compare_rollout
    old_p = Parameters.from_json('configs/current/policy_rollout_safety/09_attention_gru_value_100.json')
    new_p = Parameters.from_json(CONFIG)
    old = SafetyValueManager(old_p, 32, ('agents', 'observation'))
    new = SafetyValueManager(new_p, 32, ('agents', 'observation'))
    td = make_compact_td()
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(1, 2, 1, dtype=torch.bool))
    counts = compare_rollout(old, new, td)
    # Removed heads must yield no compared samples, not a perfect safety score.
    assert all(bucket['count'] == 0 for bucket in counts['collision'].values())
    assert sum(bucket['count'] for bucket in counts['pair'].values()) > 0
