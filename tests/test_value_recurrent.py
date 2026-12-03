"""Causal recurrent Value, life resets, and correctly aligned bootstrap carry."""
import copy

import pytest
import torch

from utilities.helper_training import Parameters
from utilities.nod_marl.safety_value import PairSafetyValue, SafetyValueManager
from test_compact_value import make_compact_td


CONFIG = 'configs/current/policy_rollout_safety/07_attention_gru_value.json'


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
