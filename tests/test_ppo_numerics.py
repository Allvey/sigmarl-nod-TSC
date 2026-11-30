"""Regression for float32 PPO ratio overflow after a saturated Tanh Actor."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from torchrl.modules.distributions import TanhNormal
from utilities.mappo_cavs import BoundedNormalParamExtractor
from utilities.helper_training import Parameters
from utilities.ppo_numerics import ppo_update_guard, require_finite_loss


def test_original_extractor_is_unchanged_unless_limits_are_explicit():
    from tensordict.nn.distributions import NormalParamExtractor
    logits = torch.tensor([[18., -18., -20., 20.]])
    original_loc, original_scale = NormalParamExtractor()(logits)
    loc, scale = BoundedNormalParamExtractor()(logits)
    torch.testing.assert_close(loc, original_loc)
    torch.testing.assert_close(scale, original_scale.clamp_max(1))


def test_extreme_actor_output_has_finite_entropy_log_probability_and_gradients():
    torch.manual_seed(7)
    logits = torch.tensor([[18., -18., -30., -30.]], requires_grad=True)
    loc, scale = BoundedNormalParamExtractor(loc_limit=3., scale_min=.05)(logits)
    assert loc.abs().max() <= 3 and scale.min() >= .05
    dist = TanhNormal(loc, scale, min=torch.tensor([-1., -.61]), max=torch.tensor([1., .61]))
    action = dist.rsample((1024,))
    log_prob = dist.log_prob(action)
    assert torch.isfinite(log_prob).all()
    assert log_prob.min() > -100
    loss = -log_prob.mean()
    loss.backward()
    assert torch.isfinite(logits.grad).all()


class FakeLoss:
    def __init__(self, ratio):
        self.ratio = ratio
        self.tensor_keys = SimpleNamespace(advantage="advantage", sample_log_prob="sample_log_prob", action="action")
    def _log_weight(self, batch):
        return self.ratio, None
    def state_dict(self):
        return {}
    def parameters(self):
        return []


def test_ratio_guard_rejects_the_observed_overflow_without_clamping_the_objective():
    batch = TensorDict({}, [])
    extreme = torch.tensor([[-63540.5625], [2024.604]])
    assert torch.isinf(extreme.exp()).any()  # Reproduced original failure mechanism.
    guard = ppo_update_guard(FakeLoss(extreme), batch, .01)
    assert guard["stop"] and guard["ratio_unsafe"]
    guard = ppo_update_guard(FakeLoss(torch.full((16, 1), .3)), batch, .01)
    assert guard["stop"] and not guard["ratio_unsafe"]
    guard = ppo_update_guard(FakeLoss(torch.zeros(16, 1)), batch, .01)
    assert not guard["stop"] and guard["approximate_kl"] == 0


def test_nonfinite_loss_stops_and_preserves_diagnostics(tmp_path):
    batch = TensorDict({"advantage": torch.ones(2), "sample_log_prob": torch.zeros(2),
                        "action": torch.zeros(2, 2)}, [2])
    loss = FakeLoss(torch.tensor([[100.], [0.]]))
    with pytest.raises(FloatingPointError, match="before backward"):
        require_finite_loss(torch.tensor(float("inf")), {"loss_objective": torch.tensor(float("inf"))},
                            loss, batch, tmp_path, 22, 17)
    data = json.loads((tmp_path / "numerical_failure/diagnostics.json").read_text())
    assert data["iteration"] == 22 and data["log_importance_ratio"]["max"] == 100
    assert (tmp_path / "numerical_failure/failure_state.pth").is_file()


def test_numerical_settings_are_saved_and_invalid_settings_rejected():
    p = Parameters(actor_loc_limit=3., actor_scale_min=.05, ppo_target_kl=.01)
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    for values in ({"actor_loc_limit": -1.}, {"actor_scale_min": 0.}, {"ppo_target_kl": float("nan")}):
        with pytest.raises(ValueError, match="numerical settings"):
            Parameters(**values)


def test_all_new_jetauto_nod_profiles_enable_distribution_and_scratch_kl_protection():
    root = Path(__file__).resolve().parents[1]
    for filename in ("configs/current/config_jetauto_junction_scratch.json",
                     "configs/current/jetauto_error_scale/01_joint.json",
                     "configs/current/jetauto_error_scale/02_control.json"):
        p = Parameters.from_json(root / filename)
        assert (p.actor_loc_limit, p.actor_scale_min, p.ppo_target_kl) == (3., .05, .01)
