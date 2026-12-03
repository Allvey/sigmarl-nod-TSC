"""Offline checks for the isolated CBF -> auxiliary -> bounded-control branch."""
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from scripts.evaluate_cbf_safety_value_refit import compare_rollout, summarize
from test_dgppo_opinion import sample
from test_dgppo_nod import make_policy, input_data, parameters
from test_dgppo_minimal import states
from test_nod_visualization import fixture
from utilities.helper_training import Parameters
from utilities.mappo_cavs import _load_policy_checkpoint
from utilities.nod_marl.dgppo import opinion_alpha, dgppo_advantage, prepare_dgppo_advantage
from utilities.nod_marl.finetune import actor_warmup_frozen
from utilities.nod_marl.safety_value import SafetyValueManager, grouped_value_mse, observed_risk_window
from utilities.nod_marl.visualization import opinion_alpha_lines


def config(stage):
    return Parameters.from_json(f'configs/current/cbf_nod_safety/{stage}.json')


def test_stages_preserve_base_reward_observation_and_actuators():
    base = Parameters.from_json('configs/current/ppo_cbf_vehicle.json')
    aux, refit, control = (config(stage) for stage in ('01_auxiliary', '01b_value_refit', '02_control'))
    keys = ['seed', 'n_agents', 'scenario_type', 'dt', 'frames_per_batch', 'max_steps',
            'n_nearing_agents_observed', 'is_add_noise', 'is_observe_ref_path_other_agents',
            'control_rate_limits', 'control_continuity_weight', 'vehicle_circle_count',
            'vehicle_clearance_buffer', 'reward_profile', 'cbf_reward_alpha',
            'cbf_reward_normalizer', 'cbf_reward_lookahead', 'cbf_reward_vehicle_weight']
    for p in (aux, refit, control):
        assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
        assert all(getattr(base, key) == getattr(p, key) for key in keys)
        assert p.vehicle_risk_geometry == 'multi_circle'
        assert p.nod_evidence_gate_mode == 'fixed'
        assert p.nod_variance_supervision == 'evidence_error'
    assert aux.nod_training_mode == 'auxiliary_only' and not aux.nod_freeze_training
    assert not aux.is_using_safety_constraint and not aux.is_save_intermediate_model
    assert aux.training_init_checkpoint.endswith('/reward3.00') and aux.n_iters == 30
    assert control.nod_freeze_training and control.is_using_safety_constraint
    assert refit.nod_training_mode == 'value_only' and refit.nod_freeze_training
    assert refit.training_init_checkpoint == aux.where_to_save + 'final'
    assert refit.n_iters == 10 and not refit.is_using_safety_constraint
    assert control.training_init_checkpoint == refit.where_to_save + 'final'
    for p in (refit, control):
        assert p.safety_value_loss_mode == 'grouped_mse'
        assert p.safety_value_observed_floor_seconds == .5
    assert control.n_iters == 70 and control.lr == 1e-5
    assert control.training_checkpoint_preupdate
    assert control.dgppo_weight == .2 and not control.dgppo_schedule


@pytest.mark.parametrize('change', [dict(nod_freeze_training=True),
    dict(is_using_safety_constraint=True), dict(is_using_safety_value_shadow=False),
    dict(training_init_checkpoint=None), dict(is_load_model=True, is_continue_train=True)])
def test_auxiliary_configuration_rejects_behavior_updates(change):
    with pytest.raises(ValueError):
        Parameters.from_dict(dict(config('01_auxiliary').to_dict(), **change))


def test_auxiliary_freeze_survives_value_warmup():
    aux, refit, control = (config(stage) for stage in ('01_auxiliary', '01b_value_refit', '02_control'))
    for count in [0, 5, 100]:
        manager = SimpleNamespace(barrier_fit_batches=count)
        assert actor_warmup_frozen(aux, manager)
        assert actor_warmup_frozen(refit, manager)
        assert actor_warmup_frozen(control, manager) == (count < 5)


def test_zero_column_migration_ignores_changing_auxiliary_context(tmp_path):
    p = parameters(); p.n_agents = 2
    old, _ = make_policy(p, False)
    new, nod = make_policy(p, True)
    path = tmp_path / 'base_policy.pth'; torch.save(old.state_dict(), path)
    assert _load_policy_checkpoint(path, new, p, actor_base_observation_dim=5,
                                   use_nod_actor=True) == 'migrated'
    data = input_data()
    old.get_dist(data)
    expected = [data['agents', key].clone() for key in ('loc', 'scale')]
    new.get_dist(data)
    cached_variance = data['agents', 'info', 'nod_opinion_variance'].clone()
    assert cached_variance.shape == data['agents', 'info', 'nod_neighbor_indices'].shape
    assert torch.isfinite(cached_variance).all() and (cached_variance > 0).all()
    assert not cached_variance.requires_grad
    for _ in range(3):
        # Simulate arbitrarily changing NOD hidden states, opinions and history.
        data['agents', 'info', 'nod_actor_edge_context'].normal_()
        data['agents', 'info', 'act_vel'].normal_()
        data['agents', 'info', 'act_steer'].normal_()
        new.get_dist(data)
        torch.testing.assert_close(data['agents', 'info', 'nod_opinion_variance'], cached_variance)
        for key, target in zip(('loc', 'scale'), expected):
            torch.testing.assert_close(data['agents', key], target)


def test_value_weights_transfer_and_control_contract_restarts_warmup(tmp_path):
    aux, refit, control = [SafetyValueManager(config(stage), 5, ('agents', 'observation'))
                           for stage in ('01_auxiliary', '01b_value_refit', '02_control')]
    assert aux.contract == refit.contract == control.contract
    assert aux.loss_contract != refit.loss_contract == control.loss_contract
    assert refit.observed_floor_steps == 10
    assert aux.contract['vehicle_geometry']['buffer'] == .02
    assert control.barrier_contract['penalty_cap'] == 1.
    assert control.barrier_contract['opinion_min_ttc'] == .5
    aux.barrier_fit_batches = 30
    aux.sampler_state = {"seed": 99}
    path = tmp_path / 'value.pth'; torch.save(aux.checkpoint_state(), path)
    assert refit.load_if_available(path, load_optimizer=False, continue_sampler=True)
    assert refit.sampler_state == aux.sampler_state and refit.barrier_fit_batches == 0
    assert not refit.optimizer.state
    refit.barrier_fit_batches = 10
    torch.save(refit.checkpoint_state(), path)
    assert control.load_if_available(path, load_optimizer=False)
    assert control.barrier_fit_batches == 0
    for a, b in zip(aux.model.parameters(), control.model.parameters()):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("boundary", ["identity", "terminal", "invisible"])
def test_observed_window_keeps_terminal_successor_and_censors_trajectory_breaks(boundary):
    current, following = states([[[[-1.]], [[-1.]], [[.4]], [[.8]]]],
                                [[[[-1.]], [[.4]], [[.8]], [[1.]]]])
    done = torch.zeros(1, 4, dtype=torch.bool)
    valid = current["valid"].clone()
    peak, steps = observed_risk_window(current, following, valid, done, .5, 2)
    torch.testing.assert_close(peak.flatten(), torch.tensor([.1, .2, .4, .5], dtype=peak.dtype))
    assert steps.flatten().tolist() == [2, 2, 2, 1]
    if boundary == "identity":
        current["other_gen"][:, 2:] = following["other_gen"][:, 2:] = 1
    elif boundary == "terminal":
        done[0, 1] = True
    else:
        valid[:, 2] = False
    peak, steps = observed_risk_window(current, following, valid, done, .5, 4)
    torch.testing.assert_close(peak.flatten()[:2], torch.tensor([.1, .2], dtype=peak.dtype))
    assert steps.flatten().tolist()[:2] == [2, 1]


def test_two_second_floor_catches_later_risk_without_crossing_resets():
    current, following = states([[[[-1.]]] * 50], [[[[-1.]]] * 50])
    following['g'][:, 30] = .6  # 1.55 seconds ahead of t=0 at dt=.05.
    done = torch.zeros(1, 50, dtype=torch.bool)
    short, _ = observed_risk_window(current, following, current['valid'], done, .99, 10)
    long, steps = observed_risk_window(current, following, current['valid'], done, .99, 40)
    assert short[0, 0].item() == 0.
    assert long[0, 0].item() == pytest.approx(.6 * .99 ** 31)
    assert steps[0, 0].item() == 40
    current['other_gen'][:, 20:] = following['other_gen'][:, 20:] = 1
    censored, steps = observed_risk_window(current, following, current['valid'], done, .99, 40)
    assert censored[0, 0].item() == 0. and steps[0, 0].item() == 20


def test_grouped_mse_uses_equal_head_means_and_single_group_fallback():
    y = torch.tensor([[2., -1., -2., -3.], [-2., -1., -2., -3.]], requires_grad=True)
    pred = torch.zeros_like(y, requires_grad=True)
    valid = torch.ones_like(y, dtype=torch.bool)
    valid[:, -1] = False
    loss = grouped_value_mse(pred, y, valid, .25)
    assert loss.item() == pytest.approx(.5 * (.25 * 4 + .75 * 2 + 4) / 2)
    loss.backward()
    assert y.grad is None and (pred.grad[:, -1] == 0).all()


def test_stratified_value_loss_prevents_critical_duplication_dominating_normal_risk():
    def loss_and_gradient(repeats, stratified):
        ordinary = torch.tensor(0., requires_grad=True)
        critical = torch.tensor(0., requires_grad=True)
        pred = torch.cat([ordinary.expand(1), critical.expand(repeats)]).view(-1, 1, 1).expand(-1, 1, 3)
        y = torch.tensor([2.]+[1.]*repeats).view(-1, 1, 1).expand_as(pred)
        normal = torch.tensor([True]+[False]*repeats)
        loss = grouped_value_mse(pred, y, torch.ones_like(y, dtype=torch.bool), .25,
                                 normal=normal if stratified else None)
        loss.backward()
        return loss.item(), ordinary.grad.item()
    assert loss_and_gradient(2, True) == pytest.approx(loss_and_gradient(20, True))
    assert loss_and_gradient(2, False) != pytest.approx(loss_and_gradient(20, False))


def test_stratified_loss_single_source_fallback_retains_real_targets():
    pred = torch.zeros(2, 1, 3, requires_grad=True)
    y = torch.tensor([1., -2.]).view(2, 1, 1).expand_as(pred)
    valid = torch.ones_like(y, dtype=torch.bool)
    original = grouped_value_mse(pred, y, valid, .25)
    for source in (True, False):
        loss = grouped_value_mse(pred, y, valid, .25, normal=torch.full((2,), source))
        torch.testing.assert_close(loss, original)


def test_value_comparison_excludes_incomplete_negative_windows():
    current, following = states([[[[-1.] * 3]] * 4],
                                [[[[-1.] * 3], [[1.] * 3], [[-1.] * 3], [[-1.] * 3]]])
    rollout = TensorDict({"next": TensorDict({
        "done": torch.tensor([[[False], [False], [True], [False]]]),
        "successor": torch.ones(1, 4),
    }, [1, 4])}, [1, 4])
    before = SimpleNamespace(parameters=config('01b_value_refit'),
                             state=lambda td: following if "successor" in td.keys() else current,
                             model=lambda s: torch.full_like(s["g"], -1.))
    after = SimpleNamespace(model=lambda s: torch.ones_like(s["g"]), observed_floor_steps=2,
                            state=before.state)
    counts = summarize([compare_rollout(before, after, rollout)])
    assert counts["pair"]["warning"]["count"] == 2
    assert counts["pair"]["warning"]["after_value_positive_rate"] == 1.
    assert counts["pair"]["safe_window"]["count"] == 0
    assert counts["pair"]["safe_window"]["before_value_positive_rate"] is None
    assert counts["pair"]["censored"]["count"] == 2


def guarded_data():
    td, state = sample()
    shape = td['agents', 'info', 'nod_neighbor_indices'].shape
    td.set(('agents', 'info', 'nod_opinion_variance'), torch.full(shape, .1))
    td.set(('agents', 'info', 'nod_ttc'), torch.full(shape, torch.inf))
    return td, state


def guard_alpha(td, state):
    return opinion_alpha(td, state, state['g'], alpha=10., span=2., deadzone=.1,
                         max_variance=.25, min_ttc=.5)


def test_guards_align_both_neighbor_slots_and_allow_infinite_safe_ttc():
    td, state = guarded_data()
    alpha, info = guard_alpha(td, state)
    assert alpha[0, 0, 0].tolist() == [10., 8., 12., 10., 10.]
    assert info['applied'][0, 0, 0].tolist() == [False, True, True]
    td['agents', 'info', 'nod_opinion_variance'][0, 0, 0, 0] = .5
    td['agents', 'info', 'nod_ttc'][0, 0, 0, 1] = .2
    alpha, info = guard_alpha(td, state)
    assert alpha[0, 0, 0].tolist() == [10.] * 5
    assert not info['reliable'][0, 0, 0, 1]
    assert info['imminent'][0, 0, 0, 2]
    # Neighbor slots can reorder; their world-ID-specific guard values follow.
    for key in ('nod_neighbor_indices', 'nod_neighbor_generation', 'nod_actor_edge_context',
                'nod_actor_edge_mask', 'nod_edge_mask', 'nod_ttc', 'nod_opinion_variance'):
        axis = -2 if key == 'nod_actor_edge_context' else -1
        td.set(('agents', 'info', key), td['agents', 'info', key].flip(axis))
    torch.testing.assert_close(guard_alpha(td, state)[0], alpha)


@pytest.mark.parametrize('key', ['nod_opinion_variance', 'nod_ttc'])
def test_missing_guard_cache_fails_to_fixed_alpha(key):
    td, state = guarded_data()
    td.del_(('agents', 'info', key))
    alpha, _ = guard_alpha(td, state)
    assert torch.equal(alpha, torch.full_like(alpha, 10.))


def test_bounded_penalty_and_gate_ramp_preserve_violation_detection():
    td, state = sample()
    value = torch.zeros_like(state['g'])
    following_value = torch.full_like(value, 50.)
    task = td['advantage']
    adjusted, details = dgppo_advantage(task, state, state, value, following_value,
        dt=.05, alpha=10., eps=.01, weight=.02, penalty_scale=5., penalty_cap=1.,
        gate_strength=.1)
    assert details['violation'].all()
    assert details['raw_penalty'].min() > 100
    torch.testing.assert_close(details['penalty'], torch.ones_like(task))
    torch.testing.assert_close(adjusted, torch.full_like(task, .88))
    # Legacy behavior remains the default; full gating suppresses task advantage.
    old, _ = dgppo_advantage(task, state, state, value, following_value,
        dt=.05, alpha=10., eps=.01, weight=.2)
    assert (old < -100).all()


def test_preparation_ramps_weight_and_gating_after_five_value_fits():
    p = config('02_control'); p.dgppo_opinion_alpha = False
    for count, expected_ramp in [(4, 0.), (5, .1), (9, .5), (14, 1.)]:
        td, state = sample()
        following = dict(state, g=state['g'] + 2.)
        td['next'].set('is_successor', torch.ones(1, 1))
        manager = SimpleNamespace(parameters=p, enabled=True, barrier_fit_batches=count,
            rollouts=1, state=lambda x: following if 'is_successor' in x.keys() else state,
            model=lambda s: s['g'])
        metrics = prepare_dgppo_advantage(manager, td, 'advantage')
        assert metrics['barrier_ramp'] == pytest.approx(expected_ramp)
        assert metrics['barrier_weight'] == pytest.approx(.2 * expected_ramp)
        if count < 5:
            torch.testing.assert_close(td['advantage'], torch.ones_like(td['advantage']))
        else:
            expected = 1. - expected_ramp - .2 * expected_ramp
            torch.testing.assert_close(td['advantage'], torch.full_like(td['advantage'], expected))


def test_visualization_reports_guard_fallback_without_advancing_filter():
    td, state, manager = fixture()
    p = manager.parameters
    p.dgppo_opinion_max_variance, p.dgppo_opinion_min_ttc = .25, .5
    shape = td['agents', 'info', 'nod_neighbor_indices'].shape
    td.set(('agents', 'info', 'nod_opinion_variance'), torch.full(shape, .1))
    td.set(('agents', 'info', 'nod_ttc'), torch.full(shape, torch.inf))
    td['agents', 'info', 'nod_opinion_variance'][0, 0, 0] = .5
    td['agents', 'info', 'nod_ttc'][0, 0, 1] = .2
    lines = opinion_alpha_lines(td, manager)
    assert any('A1 -> A2' in x and 'alpha=10.00  [variance: fixed]' in x for x in lines)
    assert any('A1 -> A3' in x and 'alpha=10.00  [imminent: fixed]' in x for x in lines)
