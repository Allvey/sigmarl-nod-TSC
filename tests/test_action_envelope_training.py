"""Action costs reach Actor gradients without changing physical/value targets."""
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from utilities.helper_training import Parameters
from utilities.nod_marl.envelope_training import ActionEnvelopeTraining, visible_pairs, observed_yaw_rates
from utilities.nod_marl.execution_envelope import BicycleExecution, aligned_path_clearance, execution_clearance
from utilities.nod_marl.opinion_envelope import batched_conditional_neighbors, conditional_neighbors

G = dict(circles=3, length=.16, width=.08, buffer=.02)
M = BicycleExecution(.05, .08, .08, 1., math.radians(35), .25)
T = lambda x: torch.tensor(x, dtype=torch.float64)


@pytest.mark.parametrize('rate_limits', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_batched_neighbors_and_sweeps_match_the_visualized_scalar_solver(rate_limits, dtype):
    m = replace(M, rate_limits=rate_limits)
    t = lambda x: torch.tensor(x, dtype=dtype)
    s = t([[-.2, 0., 0.]]).repeat(5, 1)
    v = t([[.4, 0., 0.]]).repeat(5, 1)
    a = t([[.5, 0.]]).repeat(5, 1)
    other = t([[0., -.2, math.pi/2]]).repeat(5, 1)
    twist = t([[0., .2, 0.]]).repeat(5, 1)
    # One unreachable symmetric interaction and one harmless adjacent pass.
    s[3, 0], other[3, 1], twist[3, 1] = -.35, -.35, .4
    other[4], twist[4] = t([.3, .22, math.pi]), t([-.4, 0., 0.])
    rho = t([0., .5, 1., 1., 1.])
    batch = batched_conditional_neighbors(s, v, a, t([0.]*5), other, twist, rho, G, m)
    lower = aligned_path_clearance(batch['ego_rollout']['path'], batch['path'],
        batch['circle_acceleration_bound'], batch['times'], G)
    for i in range(5):
        pred, diagnostics = conditional_neighbors(s[i], v[i], a[i], t(0.), other[i:i+1],
                                                  twist[i:i+1], rho[i:i+1], G, m)
        checked = execution_clearance(s[i], v[i], a[i], t(0.), other[i:i+1], twist[i:i+1],
                                      G, m, neighbor_prediction=pred)
        torch.testing.assert_close(lower[i], checked['lower_bound'], atol=2e-6, rtol=2e-5)
        assert bool(batch['applied'][i]) == diagnostics[0]['applied']
        if pred is not None:
            torch.testing.assert_close(batch['path'][i], pred['path'][0], atol=2e-6, rtol=2e-5)


def data(steps=2, z=None):
    pos = T([[[[-.2, 0.], [0., -.2]]]]).repeat(1, steps, 1, 1)
    info = dict(nod_world_pos=pos,
        nod_world_yaw=T([[[0., math.pi/2]]]).repeat(1, steps, 1),
        nod_world_vel=T([[[[.4, 0.], [0., .2]]]]).repeat(1, steps, 1, 1),
        nod_ego_generation=torch.zeros(1, steps, 2, dtype=torch.long),
        nod_neighbor_indices=torch.tensor([[[[1], [0]]]]).repeat(1, steps, 1, 1),
        nod_neighbor_generation=torch.zeros(1, steps, 2, 1, dtype=torch.long),
        nod_edge_mask=torch.ones(1, steps, 2, 1, dtype=torch.bool),
        action_envelope_yaw_rate=torch.zeros(1, steps, 2, dtype=torch.float64),
        action_envelope_control=torch.zeros(1, steps, 2, 2, dtype=torch.float64))
    if z is not None:
        info.update(nod_actor_edge_context=torch.full((1, steps, 2, 1, 1), z, dtype=torch.float64),
            nod_actor_edge_mask=torch.ones(1, steps, 2, 1, dtype=torch.bool),
            nod_actor_context_ready=torch.ones(1, steps, 2, 1, dtype=torch.bool),
            nod_opinion_active=torch.ones(1, steps, 2, 1, dtype=torch.bool))
    return TensorDict({'agents': dict(info=info,
        action=T([[[[.5, 0.], [.25, 0.]]]]).repeat(1, steps, 1, 1),
        advantage=torch.ones(1, steps, 2, 1, dtype=torch.float64),
        sample_log_prob=torch.zeros(1, steps, 2, dtype=torch.float64),
        value_target=torch.full((1, steps, 2, 1), 3., dtype=torch.float64)),
        'next': {'done': torch.zeros(1, steps, 1, dtype=torch.bool),
                 'agents': {'reward': torch.ones(1, steps, 2, 1, dtype=torch.float64)}}}, batch_size=[1, steps])


def manager(**overrides):
    defaults = dict(is_using_action_envelope_training=True, nod_sensing_range=.8, dt=.05,
        action_envelope_weight=.2, action_envelope_horizon=1., action_envelope_substep=.02,
        action_envelope_scale=.1, action_envelope_cap=1., action_envelope_chunk_size=3,
        action_envelope_ramp_batches=5)
    defaults.update(overrides)
    m = ActionEnvelopeTraining.__new__(ActionEnvelopeTraining)
    m.p = SimpleNamespace(**defaults); m.enabled = m.p.is_using_action_envelope_training
    m.previous = None; m.actor_batches = 0; m.model = M; m.geometry = G
    return m


def test_penalty_is_frozen_bounded_and_changes_only_actor_advantage():
    td = data(z=-1.)
    td['agents', 'info', 'nod_actor_edge_context'].requires_grad_(True)
    old = td.clone()
    metric = manager().prepare(td, ('agents', 'advantage'))
    delta = old['agents', 'advantage']-td['agents', 'advantage']
    assert delta.max() > 0 and float(delta.max()) <= .04+1e-12  # first ramp batch
    assert metric['envelope_advantage_changed_count'] > 0
    assert not td['agents', 'advantage'].requires_grad
    for key in [('agents', 'action'), ('agents', 'sample_log_prob'), ('agents', 'value_target'),
                ('next', 'agents', 'reward')]:
        torch.testing.assert_close(td[key], old[key], atol=0., rtol=0.)


def test_cooperation_changes_the_sampled_action_cost_not_the_physical_constraint():
    unknown, yielding = data(), data(z=1.)
    m0, m1 = manager(), manager()
    m0.prepare(unknown, ('agents', 'advantage'))
    metric = m1.prepare(yielding, ('agents', 'advantage'))
    assert yielding['agents', 'envelope_violation_m'][0, 0, 0] == 0
    assert unknown['agents', 'envelope_violation_m'][0, 0, 0] > .09
    assert metric['envelope_hypotheses_applied'] > 0
    torch.testing.assert_close(unknown['agents', 'envelope_baseline_violation_m'],
                               yielding['agents', 'envelope_baseline_violation_m'])
    # A missing opinion is exactly the observed-motion baseline, not rho=0.5.
    torch.testing.assert_close(unknown['agents', 'envelope_violation_m'],
                               unknown['agents', 'envelope_baseline_violation_m'])


def test_penalty_sends_score_function_gradient_to_actor_away_from_unsafe_sample():
    td = data()
    manager(action_envelope_ramp_batches=0).prepare(td, ('agents', 'advantage'))
    action = td['agents', 'action'][0, 0, 0, 0]
    mean = torch.tensor(.4, dtype=torch.float64, requires_grad=True)
    dist = torch.distributions.Normal(mean, mean.new_tensor(.2))
    ratio = (dist.log_prob(action)-dist.log_prob(action).detach()).exp()
    base_loss = -ratio
    loss = -ratio*td['agents', 'advantage'][0, 0, 0, 0]
    base_grad = torch.autograd.grad(base_loss, mean, retain_graph=True)[0]
    gradient = torch.autograd.grad(loss, mean)[0]
    assert gradient > base_grad  # SGD shifts the mean less toward the fast unsafe sample.
    assert not td['agents', 'envelope_violation_m'].requires_grad


def test_geometry_gate_removes_positive_task_reward_but_preserves_negative_signals():
    td = data()
    td['agents', 'advantage'][..., 0, :] = 2.
    td['agents', 'advantage'][..., 1, :] = -3.
    before = td.clone()
    m = manager(action_envelope_task_mode='gated', action_envelope_ramp_batches=0)
    metric = m.prepare(td, ('agents', 'advantage'))
    gate = td['agents', 'envelope_gate_mask']
    assert gate.all()
    expected = before['agents', 'advantage'].clamp_max(0)-td['agents', 'envelope_penalty']
    torch.testing.assert_close(td['agents', 'advantage'], expected)
    assert metric['envelope_gated_positive_advantage_after_rate'] == 0
    assert metric['envelope_task_suppression_mean'] == 1.
    assert (td['agents', 'advantage'] < 0).all()
    for key in [('agents', 'action'), ('agents', 'sample_log_prob'), ('agents', 'value_target'),
                ('next', 'agents', 'reward')]:
        assert torch.equal(td[key], before[key])
    # At ratio=1, PPO's clipped surrogate must discourage this fast unsafe sample.
    mean = torch.tensor(.4, dtype=torch.float64, requires_grad=True)
    dist = torch.distributions.Normal(mean, mean.new_tensor(.2))
    log_prob = dist.log_prob(td['agents', 'action'][0, 0, 0, 0])
    ratio = (log_prob-log_prob.detach()).exp()
    advantage = td['agents', 'advantage'][0, 0, 0, 0]
    loss = -torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage)
    loss.backward()
    assert mean.grad > 0  # Gradient descent lowers this unsafe sampled speed's mean.


def test_geometry_gate_leaves_safe_opinion_conditioned_actions_unchanged():
    td = data(z=1.)
    before = td['agents', 'advantage'].clone()
    manager(action_envelope_task_mode='gated', action_envelope_ramp_batches=0).prepare(
        td, ('agents', 'advantage'))
    safe = td['agents', 'envelope_violation_m'] == 0
    assert safe.any()
    assert not td['agents', 'envelope_gate_mask'][safe].any()
    torch.testing.assert_close(td['agents', 'advantage'][safe], before[safe], atol=0, rtol=0)


def test_geometry_gate_does_not_erase_task_rewards_for_existing_contact():
    td = data()
    td['agents', 'info', 'nod_world_pos'][..., 1, :] = T([-.19, 0.])
    before = td['agents', 'advantage'].clone()
    metric = manager(action_envelope_task_mode='gated', action_envelope_ramp_batches=0).prepare(
        td, ('agents', 'advantage'))
    assert metric['envelope_initial_violation_pairs'] > 0
    assert (td['agents', 'envelope_violation_m'] > 0).all()
    assert not td['agents', 'envelope_gate_mask'].any()
    torch.testing.assert_close(td['agents', 'advantage'], before-td['agents', 'envelope_penalty'])
    assert (td['agents', 'advantage'] > 0).all()


@pytest.mark.parametrize('active,batch,strength', [(False, 0, 0.), (True, 0, .2), (True, 4, 1.)])
def test_geometry_gate_and_cost_share_the_actor_update_ramp(active, batch, strength):
    td = data()
    m = manager(action_envelope_task_mode='gated')
    m.actor_batches = batch
    metric = m.prepare(td, ('agents', 'advantage'), actor_active=active)
    assert td['agents', 'envelope_gate_mask'].all()
    torch.testing.assert_close(td['agents', 'envelope_task_suppression'],
                               torch.full_like(td['agents', 'advantage'], strength))
    assert metric['envelope_gate_strength'] == pytest.approx(strength)
    if not active:
        assert metric['envelope_advantage_changed_count'] == 0
        assert (td['agents', 'advantage'] == 1).all()


@pytest.mark.parametrize('change', ['generation', 'gap', 'teleport', 'done', 'ego_respawn'])
def test_observed_yaw_rate_never_uses_hidden_or_stale_history(change):
    td = data(steps=2)
    info = td['agents', 'info']
    info['nod_world_yaw'][0, 0, 1] = math.pi-.01
    info['nod_world_yaw'][0, 1, 1] = -math.pi+.01
    vis = visible_pairs(info['nod_world_pos'], info['nod_neighbor_indices'], .8)
    done = torch.zeros(1, 2, dtype=torch.bool)
    rates, valid, _ = observed_yaw_rates(info, vis, done, .05)
    assert rates[0, 1, 0, 1] == pytest.approx(.4)
    if change == 'generation':info['nod_ego_generation'][0, 1, 1] += 1
    if change == 'ego_respawn':info['nod_ego_generation'][0, 1, 0] += 1
    if change == 'gap':vis[0, 0, 0, 1] = False
    if change == 'done':done[0, 0] = True
    if change == 'teleport':info['nod_world_pos'][0, 1, 1, 0] += .2
    rates, valid, _ = observed_yaw_rates(info, vis, done, .05)
    assert rates[0, 1, 0, 1] == 0 and not valid[0, 1, 0, 1]


def test_ordered_history_and_cost_are_identical_across_collector_and_compute_chunks():
    td = data(steps=4, z=.5)
    whole, split = td.clone(), td.clone()
    manager(action_envelope_chunk_size=1).prepare(whole, ('agents', 'advantage'))
    m = manager(action_envelope_chunk_size=128)
    first, last = split[:, :2].clone(), split[:, 2:].clone()
    m.prepare(first, ('agents', 'advantage')); m.prepare(last, ('agents', 'advantage'))
    for a, b in [(whole[:, :2], first), (whole[:, 2:], last)]:
        torch.testing.assert_close(a['agents', 'advantage'], b['agents', 'advantage'])


def test_absent_neighbors_and_disabled_mode_are_exact_noops():
    td = data()
    td['agents', 'info', 'nod_neighbor_indices'].fill_(-1)
    original = td['agents', 'advantage'].clone()
    metric = manager().prepare(td, ('agents', 'advantage'))
    assert not metric['envelope_active']
    torch.testing.assert_close(original, td['agents', 'advantage'])
    m = ActionEnvelopeTraining(SimpleNamespace(is_using_action_envelope_training=False), None)
    empty = TensorDict({}, batch_size=[])
    assert not m.prepare(empty, 'advantage')['envelope_enabled'] and not list(empty.keys())


def test_warmup_and_ramp_count_only_actor_updates():
    m = manager()
    assert m.prepare(data(), ('agents', 'advantage'), actor_active=False)['envelope_weight'] == 0
    m.actor_batches = 2
    assert m.prepare(data(), ('agents', 'advantage'))['envelope_weight'] == pytest.approx(.12)
    m.actor_batches = 10
    assert m.prepare(data(), ('agents', 'advantage'))['envelope_weight'] == pytest.approx(.2)


def test_configuration_has_pinned_source_frozen_nod_and_independent_output():
    p = Parameters.from_json('configs/current/action_envelope/01_control.json')
    assert p.is_using_action_envelope_training and p.nod_freeze_training and not p.dgppo_opinion_alpha
    assert p.num_epochs == 30 and p.n_iters == 30 and p.safety_finetune_target_kl == .005
    assert p.training_init_checkpoint.endswith('/02_control_fixed_alpha/reward3.18')
    for suffix in ('_policy.pth', '_critic.pth', '_nod.pth', '_safety_value.pth', '_data.json'):
        assert Path(p.training_init_checkpoint+suffix).is_file()
    source = json.loads(Path(p.training_init_checkpoint+'_data.json').read_text())['parameters']
    for key in ('reward_profile', 'cbf_reward_alpha', 'cbf_reward_normalizer',
                'cbf_reward_lookahead', 'cbf_reward_vehicle_weight', 'vehicle_risk_geometry',
                'vehicle_circle_count', 'vehicle_clearance_buffer', 'control_rate_limits',
                'safety_value_loss_mode', 'safety_value_observed_floor_seconds',
                'safety_value_positive_loss_fraction', 'dgppo_weight',
                'dgppo_penalty_scale', 'dgppo_penalty_cap', 'dgppo_ramp_batches'):
        assert getattr(p, key) == source[key]
    assert p.reward_profile == 'cbf_vehicle' and p.vehicle_risk_geometry == 'multi_circle'
    assert p.where_to_save.startswith('checkpoints/nod_cbf_action_envelope/')
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    for change in [dict(action_envelope_substep=0.), dict(action_envelope_chunk_size=0),
                   dict(dgppo_opinion_alpha=True), dict(nod_freeze_training=False),
                   dict(is_using_safety_constraint=False)]:  # disabling also requires zero DGPPO weight
        with pytest.raises(ValueError):
            Parameters.from_dict(dict(p.to_dict(), **change))


def test_shadow_control_keeps_source_and_actor_budget_without_physical_guidance():
    old = Parameters.from_json('configs/current/action_envelope/01_control.json')
    p = Parameters.from_json('configs/current/action_envelope/02_shadow_value_control.json')
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    assert p.n_iters == old.n_iters - old.safety_barrier_warmup_batches == 25
    assert p.safety_barrier_warmup_batches == p.dgppo_weight == 0
    assert not p.is_using_safety_constraint and p.is_using_safety_value_shadow
    assert p.where_to_save != old.where_to_save
    excluded = {'n_iters', 'total_frames', 'where_to_save', 'is_using_safety_constraint',
                'dgppo_weight', 'safety_barrier_warmup_batches'}
    assert {k: v for k, v in p.to_dict().items() if k not in excluded} == {
        k: v for k, v in old.to_dict().items() if k not in excluded}
    for change in [dict(is_using_action_envelope_training=False), dict(action_envelope_weight=0.),
                   dict(dgppo_weight=.2), dict(is_using_safety_value_shadow=False)]:
        with pytest.raises(ValueError):
            Parameters.from_dict(dict(p.to_dict(), **change))


def test_shadow_value_is_not_read_by_actor_advantage_or_warmup():
    from utilities.nod_marl.barrier import prepare_barrier_advantage
    from utilities.nod_marl.finetune import actor_warmup_batches, actor_warmup_frozen
    p = Parameters.from_json('configs/current/action_envelope/02_shadow_value_control.json')
    # Even stale warmup metadata or arbitrary Value predictions cannot gate PPO.
    p.safety_barrier_warmup_batches = 99
    assert actor_warmup_batches(p) == 0
    assert not actor_warmup_frozen(p, SimpleNamespace())
    def forbidden(*args):
        pytest.fail('A shadow Value must never be queried to guide the Actor')
    for fits in (0, 100):
        value = SimpleNamespace(parameters=p, enabled=True, rollouts=fits,
                                barrier_fit_batches=fits, model=forbidden, state=forbidden)
        td = data()
        raw = td['agents', 'advantage'].clone()
        metric = prepare_barrier_advantage(value, td, ('agents', 'advantage'))
        expected = (raw - raw.mean(1, keepdim=True)) / (raw.std(1, unbiased=False, keepdim=True)+1e-8)
        torch.testing.assert_close(td['agents', 'advantage'], expected)
        assert metric['barrier_enabled'] == metric['barrier_active'] == metric['barrier_weight'] == 0
        assert not actor_warmup_frozen(p, value)
        cost = manager(action_envelope_ramp_batches=0).prepare(td, ('agents', 'advantage'))
        assert cost['envelope_advantage_changed_count'] > 0
        torch.testing.assert_close(td['agents', 'advantage'], expected-td['agents', 'envelope_penalty'])
        mean = torch.tensor(.4, dtype=torch.float64, requires_grad=True)
        log_prob = torch.distributions.Normal(mean, mean.new_tensor(.2)).log_prob(
            td['agents', 'action'][0, 0, 0, 0])
        (-log_prob * td['agents', 'advantage'][0, 0, 0, 0]).backward()
        assert mean.grad > 0  # Geometry alone discourages this unsafe sample.


def test_shadow_value_still_fits_detached_physical_targets():
    from test_safety_value import physical_td
    from utilities.nod_marl.safety_value import SafetyValueManager
    p = Parameters.from_json('configs/current/action_envelope/02_shadow_value_control.json')
    p.safety_value_num_epochs = 1
    value = SafetyValueManager(p, 4, ('agents', 'observation'))
    td = physical_td()
    td.set(('agents', 'info', 'nod_world_yaw'), torch.zeros(1, 2, 3))
    td['agents', 'info', 'nod_pair_features'][..., 17] = 1.
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(1, 2, 1, dtype=torch.bool))
    td['agents', 'observation'].requires_grad_()
    before = {k: v.clone() for k, v in value.model.state_dict().items()}
    metrics = value.train_on_rollout(td)
    assert metrics['optimizer_updates'] > 0 and metrics['valid_samples'] > 0
    assert any(not torch.equal(v, before[k]) for k, v in value.model.state_dict().items())
    assert td['agents', 'observation'].grad is None
    assert all(w.grad is None for w in value.model.parameters())
    assert value.barrier_contract['actor_warmup'] == 'none_shadow_only'
    assert value.barrier_contract['action_envelope']['physical_constraints'] == 'disabled_shadow_value_only'


def test_geometry_gate_configuration_is_an_isolated_same_budget_comparison():
    from utilities.nod_marl.safety_value import SafetyValueManager
    old = Parameters.from_json('configs/current/action_envelope/02_shadow_value_control.json')
    p = Parameters.from_json('configs/current/action_envelope/03_geometric_gate_control.json')
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    assert p.action_envelope_task_mode == 'gated' and old.action_envelope_task_mode == 'additive'
    excluded = {'where_to_save', 'action_envelope_task_mode'}
    assert {k: v for k, v in p.to_dict().items() if k not in excluded} == {
        k: v for k, v in old.to_dict().items() if k not in excluded}
    assert p.n_iters == 25 and p.training_init_checkpoint.endswith('/reward3.18')
    previous, new = [SafetyValueManager(x, 4, ('agents', 'observation')) for x in (old, p)]
    assert previous.contract == new.contract and previous.loss_contract == new.loss_contract
    assert new.barrier_contract['action_envelope']['task_mode'] == 'gated'
    for changes in [dict(action_envelope_task_mode='invalid'),
                    dict(is_using_safety_constraint=True, dgppo_weight=.2, safety_barrier_warmup_batches=5)]:
        with pytest.raises(ValueError):
            Parameters.from_dict(dict(p.to_dict(), **changes))


@pytest.mark.parametrize('config_name', ['01_control', '02_shadow_value_control', '03_geometric_gate_control'])
def test_real_loaded_policy_rollout_metadata_matches_training_cost_interface(monkeypatch, config_name):
    """Three native transitions, no training or writes to the source checkpoint."""
    from utilities.mappo_cavs import mappo_cavs
    from utilities.nod_marl.safety_value import SafetyValueManager
    monkeypatch.setenv('WANDB_MODE', 'disabled')
    p = Parameters.from_json(f'configs/current/action_envelope/{config_name}.json')
    p.is_load_model = True; p.is_continue_train = False; p.is_testing_mode = True
    p.is_save_eval_results = False; p.is_real_time_rendering = False
    p.where_to_save = str(Path(p.training_init_checkpoint).parent)+'/'
    p.num_vmas_envs = 2; p.max_steps = 8; p.frames_per_batch = 16
    threads = torch.get_num_threads(); torch.set_num_threads(1)
    env = None
    try:
        env, policy, _, _ = mappo_cavs(p)
        value = env.scenario.safety_value_manager
        saved = torch.load(p.training_init_checkpoint+'_safety_value.pth', map_location='cpu')
        assert value.contract == saved['contract']
        assert value.loss_contract == saved['loss_contract']
        assert value.last_load_info.startswith('loaded shadow Value')
        with torch.no_grad():
            td = env.rollout(3, policy, break_when_any_done=False)
        assert td['agents', 'info', 'action_envelope_control'].shape == (2, 3, 4, 2)
        td.set(('agents', 'advantage'), torch.ones(2, 3, 4, 1))
        training = ActionEnvelopeTraining(p, env.scenario)
        old = td['agents', 'action'].clone()
        metric = training.prepare(td, ('agents', 'advantage'))
        assert metric['envelope_pairs'] > 0 and metric['envelope_yaw_history_valid_ratio'] > 0
        assert torch.isfinite(td['agents', 'advantage']).all()
        assert torch.equal(old, td['agents', 'action'])
        nod = env.scenario.nod_manager
        assert all(w.grad is None for w in nod.model.parameters())
        # Adding Actor guidance must not alter Safety Value's physical contract.
        enabled = SafetyValueManager(p, 5, ('agents', 'observation'))
        disabled_p = Parameters.from_dict(dict(p.to_dict(), is_using_action_envelope_training=False,
                                              safety_training_mode='scratch',
                                              training_checkpoint_preupdate=False,
                                              training_checkpoint_interval=0))
        disabled = SafetyValueManager(disabled_p, 5, ('agents', 'observation'))
        assert enabled.contract == disabled.contract
        assert 'action_envelope' in enabled.barrier_contract
    finally:
        if env is not None:env.close()
        torch.set_num_threads(threads)
