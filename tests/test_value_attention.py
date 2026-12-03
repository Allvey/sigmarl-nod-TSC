"""Local attention semantics and compatibility with the compact mean baseline."""
import torch
import pytest

from utilities.helper_training import Parameters
from utilities.nod_marl.safety_value import PairSafetyValue, SafetyValueManager


CONFIG = 'configs/current/policy_rollout_safety/'


def models():
    torch.manual_seed(123)
    mean = PairSafetyValue(32, 64, compact=True)
    torch.manual_seed(123)
    attention = PairSafetyValue(32, 64, compact=True, pooling='attention')
    return mean, attention


def test_uniform_initialization_preserves_mean_predictions_and_old_weights():
    mean, attention = models()
    for key, value in mean.state_dict().items():
        assert torch.equal(value, attention.state_dict()[key])
    for n in (1, 3, 8):
        mask = torch.rand(2, n, n) > .5
        mask &= ~torch.eye(n, dtype=torch.bool)
        mask[0, 0] = False
        state = dict(node=torch.randn(2, n, 13), pair=torch.randn(2, n, n, 16), mask=mask)
        valid = torch.cat((mask, torch.ones(2, n, 2, dtype=torch.bool)), -1)
        torch.testing.assert_close(mean(state)[valid], attention(state)[valid])


def test_masking_empty_neighborhood_permutation_and_gradients():
    _, model = models()
    with torch.no_grad():
        model.attention[-1].weight.normal_()
    node, pair = torch.randn(2, 3, 13), torch.randn(2, 3, 3, 16, requires_grad=True)
    mask = torch.tensor([[[0, 0, 0], [1, 0, 1], [0, 1, 0]]]*2).bool()
    state = dict(node=node, pair=pair, mask=mask)
    original = model(state)
    encoded = model.edge(torch.where(mask.unsqueeze(-1), pair, 0.))
    pooled, weights = model.aggregate_neighbors(model.node(node), encoded, mask)
    assert weights[~mask].eq(0).all() and pooled[:, 0].eq(0).all()
    torch.testing.assert_close(weights.sum(-1), mask.any(-1).float())
    order = torch.tensor([2, 0, 1])
    permuted = model(dict(node=node, pair=pair[..., order, :], mask=mask[..., order]))
    torch.testing.assert_close(original[..., :3][..., order], permuted[..., :3])
    torch.testing.assert_close(original[..., -2:], permuted[..., -2:])
    padding = pair.detach().clone(); padding[~mask] = float('nan')
    # Invalid padding cannot affect the local heads or any valid pair output.
    hidden = model(dict(node=node, pair=padding, mask=mask))
    torch.testing.assert_close(original, hidden)
    original.sum().backward()
    assert torch.isfinite(pair.grad).all() and pair.grad[~mask].eq(0).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_attention_can_learn_to_select_a_neighbor():
    _, model = models()
    node = torch.zeros(1, 1, 64)
    edge = torch.zeros(1, 1, 2, 64); edge[0, 0, :, 0] = torch.tensor([1., -1.])
    mask = torch.ones(1, 1, 2, dtype=torch.bool)
    optimizer = torch.optim.Adam(model.attention.parameters(), lr=.03)
    for _ in range(30):
        pooled, _ = model.aggregate_neighbors(node, edge, mask)
        loss = (pooled[..., 0]-1).square().mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    _, weights = model.aggregate_neighbors(node, edge, mask)
    assert weights[0, 0, 0] > .9


def test_config_changes_only_pooling_and_destination_and_guards_weights(tmp_path):
    a = Parameters.from_json(CONFIG+'05_compact_value.json')
    b = Parameters.from_json(CONFIG+'06_attention_value.json')
    assert {k for k in a.to_dict() if a.to_dict()[k] != b.to_dict()[k]} == {'safety_value_pooling', 'where_to_save'}
    assert Parameters.from_dict(b.to_dict()).to_dict() == b.to_dict()
    mean, attention = [SafetyValueManager(p, 32, ('agents', 'observation')) for p in (a, b)]
    old = tmp_path/'old.pth'; torch.save(mean.checkpoint_state(), old)
    assert not attention.load_if_available(old)
    current = tmp_path/'current.pth'; torch.save(attention.checkpoint_state(), current)
    assert attention.load_if_available(current)
    invalid = b.to_dict(); invalid['safety_value_pooling'] = 'unknown'
    with pytest.raises(ValueError, match='safety_value_pooling'):
        Parameters.from_dict(invalid)
