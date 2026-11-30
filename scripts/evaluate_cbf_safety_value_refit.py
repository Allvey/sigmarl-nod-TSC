"""Compare two shadow Values on identical, held-out deterministic rollouts."""

import argparse
import json
from pathlib import Path

import torch

from utilities.helper_training import Parameters
from utilities.mappo_cavs import mappo_cavs
from utilities.nod_marl.dgppo import constraint_alpha, dgppo_advantage
from utilities.nod_marl.safety_value import (
    VALUE_HEADS,
    DeterministicSafetySampler,
    SafetyValueManager,
    observed_risk_window,
)


DEFAULT_CONFIG = "configs/current/cbf_nod_safety/01b_value_refit.json"


@torch.no_grad()
def compare_rollout(before, after, rollout):
    p = before.parameters
    current, following = before.state(rollout), before.state(rollout.get("next"))
    done = rollout.get(("next", "done"))
    terminal = done.bool().reshape(*rollout.batch_size, 1, 1)
    predictions, residuals, masks = {}, {}, []
    for label, manager in (("before", before), ("after", after)):
        value, next_value = manager.model(current), manager.model(following)
        next_value = torch.where(terminal, following["g"], next_value)
        alpha = constraint_alpha(value, alpha=p.dgppo_alpha,
                                 road_safe_alpha=p.dgppo_road_alpha_safe,
                                 road_recovery_alpha=p.dgppo_road_alpha_recovery)
        _, details = dgppo_advantage(torch.zeros_like(value[..., :1]), current, following,
                                    value, next_value, dt=p.dt, alpha=alpha,
                                    eps=p.dgppo_eps, weight=0.)
        predictions[label], residuals[label] = value, details["delta"]
        masks.append(details["valid"])

    valid = masks[0] & masks[1]
    horizon = after.observed_floor_steps
    observed, steps = observed_risk_window(current, following, valid, done,
                                           p.safety_value_gamma, horizon)
    safe_now = valid & (current["g"] <= 0)
    warning = safe_now & (observed > 0)
    safe_window = safe_now & (observed == 0) & (steps == horizon)
    censored = safe_now & ~(warning | safe_window)
    counts = {}
    for name, selection in VALUE_HEADS:
        counts[name] = {}
        for category, mask in (("warning", warning), ("safe_window", safe_window), ("censored", censored)):
            bucket = dict(count=int(mask[..., selection].sum()))
            if category != "censored":
                for label in predictions:
                    bucket[f"{label}_value_positive"] = int(
                        (mask & (predictions[label] > 0))[..., selection].sum())
                    bucket[f"{label}_barrier_positive"] = int(
                        (mask & (residuals[label] > 0))[..., selection].sum())
            counts[name][category] = bucket
    return counts


def summarize(by_seed):
    total = {}
    for name, _ in VALUE_HEADS:
        total[name] = {}
        for category, fields in by_seed[0][name].items():
            counts = {field: sum(seed[name][category][field] for seed in by_seed) for field in fields}
            rates = {field + "_rate": count / counts["count"] if counts["count"] else None
                     for field, count in counts.items() if field != "count"}
            total[name][category] = {**counts, **rates}
    return total


def evaluate_seed(config, after_path, seed):
    p = Parameters.from_json(config)
    after_config = Parameters.from_json(config)
    before_prefix = Path(p.training_init_checkpoint)
    if before_prefix.name != "final":
        raise ValueError("The refit config must start from an auxiliary final checkpoint")

    p.where_to_save = str(before_prefix.parent) + "/"
    p.is_load_model = p.is_load_final_model = True
    p.is_continue_train = False
    p.seed = seed
    p.num_vmas_envs = 1  # The separate deterministic sampler uses the configured batch size.
    env, policy, _, _ = mappo_cavs(p)
    sampler = None
    try:
        before = env.scenario.safety_value_manager
        if not before.last_load_info.startswith("loaded shadow Value"):
            raise ValueError(f"Could not load auxiliary Value at {before_prefix}_safety_value.pth")
        after = SafetyValueManager(after_config, before.contract["observation_dim"], before.observation_key)
        if not after.load_if_available(after_path):
            raise ValueError(f"Could not load refitted Value at {after_path}")
        sampler = DeterministicSafetySampler(p, policy, env.scenario.nod_manager, before)
        rollout, _ = sampler.collect()
        return compare_rollout(before, after, rollout)
    finally:
        if sampler is not None:
            sampler.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--after", type=Path, help="Override the refitted Safety Value checkpoint path")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()
    p = Parameters.from_json(args.config)
    if p.nod_training_mode != "value_only" or not p.safety_value_observed_floor_seconds:
        parser.error("--config must be a value_only run with a positive observation window")
    if (p.seed in args.seeds or len(set(args.seeds)) != len(args.seeds)
            or any(seed < 0 for seed in args.seeds)):
        parser.error("--seeds must be distinct, nonnegative and different from the training seed")
    after = args.after or Path(p.where_to_save) / "final_safety_value.pth"
    if not after.is_file():
        parser.error(f"Run the Value refit first. Checkpoint missing at {after}")
    by_seed = {seed: evaluate_seed(args.config, after, seed) for seed in args.seeds}
    report = json.dumps(dict(
        before=p.training_init_checkpoint + "_safety_value.pth",
        after=str(after),
        horizon_steps=max(1, round(p.safety_value_observed_floor_seconds / p.dt)),
        dt=p.dt, per_seed=by_seed, combined=summarize(list(by_seed.values())),
    ), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
