"""Causal recurrent Value, life resets, and correctly aligned bootstrap carry."""
import copy

import pytest
import torch

from utilities.helper_training import Parameters
from utilities.nod_marl.dgppo import prepare_dgppo_advantage
from utilities.nod_marl.safety_value import PairSafetyValue, SafetyValueManager
from test_compact_value import make_compact_td


CONFIG = 'configs/current/policy_rollout_safety/07_attention_gru_value.json'
V19_CONTROL = 'configs/current/policy_rollout_safety/21_v19_actor_control.json'
V19_SOFT = 'configs/current/policy_rollout_safety/21_v19_actor_soft.json'
V19_GATED = 'configs/current/policy_rollout_safety/21_v19_actor_gated.json'
V19_GATED_REFRESH = 'configs/current/policy_rollout_safety/24_v19_actor_gated_refresh.json'
V19_FIXED_ALPHA = 'configs/current/policy_rollout_safety/25_v19_gated_fixed_alpha.json'
V19_OPINION_ALPHA = 'configs/current/policy_rollout_safety/25_v19_gated_opinion_alpha.json'


def sequence():
    torch.manual_seed(17)
    n, t = 2, 6
    state = dict(node=torch.randn(1, t, n, 13), pair=torch.randn(1, t, n, n, 16),
                 mask=(~torch.eye(n, dtype=torch.bool)).expand(1, t, n, n).clone(),
                 ego_gen=torch.zeros(1, t, n, n+2, dtype=torch.long),
                 recurrent_reset=torch.zeros(1, t, n, dtype=torch.bool))
    state['recurrent_reset'][:, 0] = True
    return state


def network():
    torch.manual_seed(31)
    return PairSafetyValue(32, 16, compact=True, pooling='attention', recurrent=True)


def test_history_is_causal_and_ego_reset_cuts_previous_life():
    model = network(); state = sequence(); original = model(state)
    changed = {k: v.clone() for k, v in state.items()}
    changed['node'][:, 3:] += 10
    torch.testing.assert_close(model(changed)[:, :3], original[:, :3])
    state['recurrent_reset'][:, 3, 0] = True
    changed = {k: v.clone() for k, v in state.items()}
    changed['node'][:, :3] += 10
    changed['pair'][:, :3] -= 10
    torch.testing.assert_close(model(changed)[:, 3:, 0], model(state)[:, 3:, 0])
    assert not torch.allclose(model(changed)[:, 3:, 1], model(state)[:, 3:, 1])


def test_successor_bootstrap_matches_next_root_and_respects_respawn_terminal():
    model = network(); state = sequence()
    following = {k: torch.cat((v[:, 1:], v[:, -1:]), 1) for k, v in state.items()}
    done = torch.zeros(1, 6, 1, dtype=torch.bool)
    current_value, next_value = model.transition_values(state, following, done)
    torch.testing.assert_close(current_value, model(state))
    torch.testing.assert_close(next_value[:, :-1], current_value[:, 1:])
    # A successor in a new life is evaluated from zero carry, never the old one.
    following['ego_gen'][:, 2, 0] += 1
    done[:, 4] = True
    _, next_value = model.transition_values(state, following, done)
    for t, agents in ((2, [0]), (4, [0, 1])):
        one = {k: v[:, t:t+1].clone() for k, v in following.items()}
        one['recurrent_reset'].fill_(True)
        torch.testing.assert_close(next_value[:, t, agents], model(one)[:, 0, agents])


def test_bptt_uses_past_without_crossing_reset():
    model = network(); state = sequence()
    state['node'].requires_grad_()
    model(state)[:, -1].sum().backward()
    assert state['node'].grad[:, 0].abs().sum() > 0
    state['node'].grad.zero_(); state['recurrent_reset'][:, 3] = True
    model(state)[:, -1].sum().backward()
    assert state['node'].grad[:, :3].eq(0).all()
    assert state['node'].grad[:, 3:].abs().sum() > 0


def test_state_reset_masks_and_checkpoint_contract(tmp_path):
    p = Parameters.from_json(CONFIG)
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    model = SafetyValueManager(p, 32, ('agents', 'observation'))
    td = make_compact_td()
    td.set(('next', 'done'), torch.tensor([[[True], [False]]]))
    state = model.state(td)
    assert state['recurrent_reset'].all()
    td.get(('next', 'done')).zero_()
    td.get(('agents', 'info', 'nod_ego_generation'))[:, 1, 0] = 1
    reset = model.state(td)['recurrent_reset']
    assert reset[:, 0].all() and reset[0, 1].tolist() == [True, False, False]
    old_p = copy.deepcopy(p); old_p.safety_value_recurrent = False
    old = SafetyValueManager(old_p, 32, ('agents', 'observation'))
    path = tmp_path/'old.pth'; torch.save(old.checkpoint_state(), path)
    assert not model.load_if_available(path)
    torch.save(model.checkpoint_state(), path)
    assert model.load_if_available(path)
    invalid = p.to_dict(); invalid['is_using_safety_constraint'] = True
    with pytest.raises(ValueError, match='Recurrent Value'):
        Parameters.from_dict(invalid)


def test_frozen_pair_peak_advantage_supports_soft_and_gated_control(tmp_path):
    control, soft, gated = (Parameters.from_json(path) for path in (V19_CONTROL, V19_SOFT, V19_GATED))
    assert control.to_dict() == dict(
        soft.to_dict(), where_to_save=control.where_to_save, is_using_safety_constraint=False)
    assert gated.to_dict() == dict(
        soft.to_dict(), where_to_save=gated.where_to_save, dgppo_task_mode='gated')
    assert len({control.where_to_save, soft.where_to_save, gated.where_to_save}) == 3
    for changes in ({'safety_value_fresh_init': True},
                    {'dgppo_opinion_alpha': True}, {'dgppo_ramp_batches': 3}):
        with pytest.raises(ValueError, match='Safety Value Actor fine-tuning'):
            Parameters.from_dict(dict(soft.to_dict(), **changes))

    observation = ('agents', 'observation')
    original = Parameters.from_json(
        'configs/current/policy_rollout_safety/19_pair_peak_10step_1000.json')
    source = SafetyValueManager(original, 32, observation)
    with torch.no_grad():
        source.model.pair_head[-1].weight.zero_()
        source.model.pair_head[-1].bias.fill_(1.)
    path = tmp_path / 'v19.pth'
    torch.save(source.checkpoint_state(), path)

    td = make_compact_td()
    td.set(('agents', 'info', 'sigmarl_value_node'), torch.zeros(1, 2, 3, 10))
    td.set(('agents', 'info', 'sigmarl_value_pair'), torch.zeros(1, 2, 3, 3, 11))
    td.set(('agents', 'info', 'safety_margins'), torch.full((1, 2, 3, 3), 100.))
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(1, 2, 1, dtype=torch.bool))
    # Everyone respawns on the second transition. Old-life pairs are unusable.
    td.get(('next', 'agents', 'info', 'nod_ego_generation'))[:, 1] += 1
    advantage_key = ('agents', 'advantage')
    target_key = ('agents', 'value_target')
    task = torch.full((1, 2, 3, 1), 0.5)
    task[:, 0, 1] = -0.5
    td.set(advantage_key, task.clone())
    td.set(target_key, torch.ones_like(task))

    for params in (control, soft, gated):
        mgr = SafetyValueManager(params, 32, observation)
        assert mgr.load_if_available(path)
        assert not mgr.model.training and all(not p.requires_grad for p in mgr.model.parameters())
        batch = td.clone()
        metrics = prepare_dgppo_advantage(mgr, batch, advantage_key)
        expected = task.clone()
        if params.is_using_safety_constraint:
            if params.dgppo_task_mode == 'gated':
                expected[:, 0] = 0.
            expected[:, 0] -= params.dgppo_weight * params.dgppo_penalty_cap
            assert metrics['barrier_task_retention_mean'] == float(params.dgppo_task_mode == 'additive')
            assert metrics['barrier_unsafe_count'] == 3.
        torch.testing.assert_close(batch.get(advantage_key), expected)
        torch.testing.assert_close(batch.get(target_key), td.get(target_key))
        assert mgr.train_on_rollout(batch)['training_frozen'] == 1.
        assert not mgr.optimizer.state


def test_fitted_road_head_adds_a_hard_gate_without_changing_pair_control(tmp_path):
    directory = 'configs/current/policy_rollout_safety/'
    pair_only = Parameters.from_json(directory + '30_v19_hard_gate_pair_only.json')
    pair_and_road = Parameters.from_json(directory + '30_v19_hard_gate_pair_and_road.json')
    assert pair_only.to_dict() == dict(pair_and_road.to_dict(),
        where_to_save=pair_only.where_to_save, safety_value_road_control=False)
    for changes in ({'dgppo_task_mode': 'additive'}, {'dgppo_opinion_warning_margin': .1}):
        with pytest.raises(ValueError, match='Road Value control'):
            Parameters.from_dict(dict(pair_and_road.to_dict(), **changes))

    observation = ('agents', 'observation')
    fit = Parameters.from_json(directory + '29_v19_road_value_100.json')
    source = SafetyValueManager(fit, 32, observation)
    with torch.no_grad():
        source.model.pair_head[-1].weight.zero_()
        source.model.pair_head[-1].bias.fill_(-.1)
        source.model.local_head[-1].weight.zero_()
        source.model.local_head[-1].bias.fill_(.5)
    path = tmp_path / 'trained_road.pth'
    torch.save(source.checkpoint_state(), path)

    td = make_compact_td()
    td.set(('agents', 'info', 'sigmarl_value_node'), torch.zeros(1, 2, 3, 10))
    td.set(('agents', 'info', 'sigmarl_value_pair'), torch.zeros(1, 2, 3, 3, 11))
    td['agents', 'info', 'nod_world_pos'][..., 0] = torch.tensor([0., .6, 1.2])
    td['agents', 'info', 'safety_margins'][..., 1] = -.5
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.tensor([[[False], [True]]]))
    td['next', 'agents', 'info', 'safety_margins'][0, 1, 1:, 1] = .8
    # The respawned car's positive road margin must not affect its previous life.
    td['next', 'agents', 'info', 'nod_ego_generation'][0, 1, 1] += 1
    advantage = ('agents', 'advantage')
    task = torch.tensor([[[[.7], [-.7], [.7]], [[.7], [-.7], [.7]]]])
    td.set(advantage, task)

    for params in (pair_only, pair_and_road):
        manager = SafetyValueManager(params, 32, observation)
        assert manager.load_if_available(path)
        assert all(not p.requires_grad for p in manager.model.parameters())
        state = manager.state(td)
        assert state['valid'][..., -2].all() == params.safety_value_road_control
        assert not state['valid'][..., -1].any()
        batch = td.clone()
        metrics = prepare_dgppo_advantage(manager, batch, advantage)
        expected = task.clone()
        if params.safety_value_road_control:
            expected[:, 0] = expected[:, 1, 2] = -params.dgppo_weight * params.dgppo_penalty_cap
        torch.testing.assert_close(batch[advantage], expected)
        assert metrics['barrier_road_only_gate_count'] == (4. if params.safety_value_road_control else 0.)


def test_v19_refresh_keeps_the_same_hard_gate_and_value_initialization(tmp_path):
    frozen = Parameters.from_json(V19_GATED)
    refresh = Parameters.from_json(V19_GATED_REFRESH)
    assert not frozen.safety_value_actor_refresh
    assert refresh.to_dict() == dict(
        frozen.to_dict(), where_to_save=refresh.where_to_save,
        safety_value_actor_refresh=True, safety_value_lr=1e-4,
    )
    for changes in ({'dgppo_task_mode': 'additive'}, {'is_using_safety_constraint': False}):
        with pytest.raises(ValueError, match='refresh requires hard-gated'):
            Parameters.from_dict(dict(refresh.to_dict(), **changes))

    observation = ('agents', 'observation')
    source = SafetyValueManager(frozen, 32, observation)
    candidate = SafetyValueManager(refresh, 32, observation)
    path = tmp_path / 'value.pth'
    torch.save(source.checkpoint_state(), path)
    assert candidate.load_if_available(path)
    assert candidate.contract == source.contract and candidate.loss_contract == source.loss_contract
    assert not candidate.frozen_for_actor and candidate.model.pair_head[-1].weight.requires_grad
    assert candidate.barrier_contract['value_frozen'] is False
    torch.testing.assert_close(candidate.model.state_dict(), source.model.state_dict())


def test_v19_alpha_comparison_only_changes_opinion_control(tmp_path):
    fixed = Parameters.from_json(V19_FIXED_ALPHA)
    adaptive = Parameters.from_json(V19_OPINION_ALPHA)
    assert not fixed.dgppo_opinion_alpha and adaptive.dgppo_opinion_alpha
    assert adaptive.to_dict() == dict(fixed.to_dict(), where_to_save=adaptive.where_to_save,
                                     dgppo_opinion_alpha=True)
    assert adaptive.training_init_checkpoint.endswith('/21_v19_actor_gated/reward3.28')
    assert adaptive.nod_freeze_training and adaptive.dgppo_task_mode == 'gated'
    for changes in ({'safety_value_actor_refresh': True}, {'nod_actor_opinion_mode': 'neutral'}):
        with pytest.raises(ValueError, match='Opinion alpha requires online opinions'):
            Parameters.from_dict(dict(adaptive.to_dict(), **changes))

    observation = ('agents', 'observation')
    frozen = SafetyValueManager(fixed, 32, observation)
    candidate = SafetyValueManager(adaptive, 32, observation)
    assert candidate.frozen_for_actor and candidate.pair_only and candidate.recurrent
    assert all(not parameter.requires_grad for parameter in candidate.model.parameters())
    assert candidate.barrier_contract['opinion_controls_alpha']
    assert candidate.contract == frozen.contract and candidate.loss_contract == frozen.loss_contract
    path = tmp_path / 'safety_value.pth'
    torch.save(frozen.checkpoint_state(), path)
    assert candidate.load_if_available(path)
    torch.testing.assert_close(candidate.model.state_dict(), frozen.model.state_dict())


def test_v19_pair_alpha_and_attention_finetunes_are_matched():
    directory = 'configs/current/policy_rollout_safety/'
    fixed, adaptive, frozen, joint = [Parameters.from_json(directory + name + '.json') for name in (
        '31_v19_pair_fixed_alpha', '31_v19_pair_adaptive_alpha',
        '32_v19_pair_frozen_attention', '32_v19_pair_joint_attention',
    )]
    assert not fixed.dgppo_opinion_alpha and adaptive.dgppo_opinion_alpha
    assert adaptive.to_dict() == dict(fixed.to_dict(), where_to_save=adaptive.where_to_save,
                                     dgppo_opinion_alpha=True)
    assert fixed.training_init_checkpoint.endswith('/30_v19_hard_gate_pair_only/final')
    assert frozen.training_init_checkpoint == adaptive.where_to_save + 'final'
    assert frozen.nod_evidence_gate_freeze and not joint.nod_evidence_gate_freeze
    assert joint.to_dict() == dict(frozen.to_dict(), where_to_save=joint.where_to_save,
                                  nod_evidence_gate_freeze=False)
    assert joint.nod_evidence_gate_target == 'attention'
    assert joint.nod_evidence_gate_sequence_length == 8
    assert joint.nod_evidence_gate_supervision_weight > 0

    for parameters in (fixed, adaptive, frozen, joint):
        assert parameters.dgppo_task_mode == 'gated' and parameters.nod_freeze_training
        assert parameters.safety_value_actor_finetune and not parameters.safety_value_actor_refresh
        assert parameters.safety_value_road_control is False
        assert parameters.dgppo_alpha_span == 1 and parameters.dgppo_alpha_gain == 1
        assert parameters.n_iters == 30 and parameters.safety_finetune_target_kl == .005
        assert Parameters.from_dict(parameters.to_dict()).to_dict() == parameters.to_dict()
