"""PPO failure evidence: retain finite-state diagnostics before an invalid step."""
import json
from pathlib import Path

import torch


@torch.no_grad()
def ppo_update_guard(module, batch, target_kl):
    """Stop further epochs on an old rollout before exp(log_ratio) overflows.

    This does not alter/clamp the PPO ratio or advantages, or resume using an
    invalid loss. A new rollout is needed when the trust-region limit is hit.
    """
    log_ratio, _ = module._log_weight(batch.detach().clone())
    ratio_unsafe = not bool(torch.isfinite(log_ratio).all()) or bool((log_ratio > 80).any())
    if ratio_unsafe:
        return {"stop": True, "ratio_unsafe": True, "approximate_kl": float("inf")}
    # Float64 for the diagnostic only; the actual PPO objective stays unchanged.
    ratio = log_ratio.double()
    kl = float((torch.expm1(ratio) - ratio).clamp_min(0).mean())
    return {"stop": kl > target_kl, "ratio_unsafe": False, "approximate_kl": kl}


def tensor_summary(value):
    value = value.detach()
    finite = torch.isfinite(value)
    selected = value[finite]
    return {"shape": list(value.shape), "nonfinite": int((~finite).sum()),
            "min": float(selected.min()) if selected.numel() else None,
            "max": float(selected.max()) if selected.numel() else None,
            "mean": float(selected.double().mean()) if selected.numel() else None}


def require_finite_loss(loss, loss_values, module, batch, directory, iteration, updates):
    if torch.isfinite(loss).all():
        return
    destination = Path(directory) / "numerical_failure"
    destination.mkdir(parents=True, exist_ok=True)
    report = {"iteration": iteration, "ppo_updates_in_batch": updates,
              "combined_loss": tensor_summary(loss),
              "losses": {key: tensor_summary(value) for key, value in loss_values.items()}}
    with torch.no_grad():
        log_weight, dist = module._log_weight(batch.detach().clone())
        report["log_importance_ratio"] = tensor_summary(log_weight)
        for key in (module.tensor_keys.advantage, module.tensor_keys.sample_log_prob, module.tensor_keys.action):
            value = batch.get(key)
            report[str(key)] = tensor_summary(value)
        report["parameter_nonfinite"] = sum(int((~torch.isfinite(p)).sum()) for p in module.parameters())
    torch.save({"batch": batch.detach().cpu(), "loss_state": module.state_dict()}, destination / "failure_state.pth")
    (destination / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    raise FloatingPointError("Non-finite PPO loss; optimization stopped before backward. Diagnostics: " + str(destination))
