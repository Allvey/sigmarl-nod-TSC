"""Compare two shadow Values on identical, held-out deterministic rollouts."""

import argparse
import json
import math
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
    PAIR_ENTRY_HORIZON_STEPS, PAIR_PEAK_HORIZON_STEPS, pair_first_entry_targets,
    pair_future_targets, pair_peak_targets, pair_window_targets,
)


DEFAULT_CONFIG = "configs/current/cbf_nod_safety/01b_value_refit.json"
TURN_THRESHOLD_RAD = math.radians(15)
SPEED_DROP_THRESHOLD_MPS = .2
TURN_CUE_THRESHOLDS_DEG_S = (5, 15, 30)


@torch.no_grad()
def compare_rollout(before, after, rollout):
    p = before.parameters
    current, following = before.state(rollout), before.state(rollout.get("next"))
    done = rollout.get(("next", "done"))
    terminal = done.bool().reshape(*rollout.batch_size, 1, 1)
    predictions, residuals, masks = {}, {}, []
    for label, manager in (("before", before), ("after", after)):
        own_current, own_next = manager.state(rollout), manager.state(rollout.get('next'))
        for reference, own in ((current, own_current), (following, own_next)):
            torch.testing.assert_close(reference.get('physical_g', reference['g']),
                                       own.get('physical_g', own['g']))
            for name in ('ego_gen', 'other_gen'):
                torch.testing.assert_close(reference[name], own[name])
            # A disabled collision head is absent, never a prediction of safety.
            torch.testing.assert_close(reference['valid'][..., :-1], own['valid'][..., :-1])
        if hasattr(manager, 'transition_values'):
            value, next_value = manager.transition_values(own_current, own_next, done)
        else:
            value, next_value = manager.model(own_current), manager.model(own_next)
        next_value = torch.where(terminal, own_next["g"], next_value)
        alpha = constraint_alpha(value, alpha=p.dgppo_alpha,
                                 road_safe_alpha=p.dgppo_road_alpha_safe,
                                 road_recovery_alpha=p.dgppo_road_alpha_recovery)
        _, details = dgppo_advantage(torch.zeros_like(value[..., :1]), own_current, own_next,
                                    value, next_value, dt=p.dt, alpha=alpha,
                                    eps=p.dgppo_eps, weight=0.)
        predictions[label], residuals[label] = value, details["delta"]
        masks.append(details["valid"])

    valid = masks[0] & masks[1]
    current = {**current, 'g': current.get('physical_g', current['g'])}
    following = {**following, 'g': following.get('physical_g', following['g'])}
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


@torch.no_grad()
def pair_motion_groups(rollout, next_g, horizon_steps):
    """Group by realized neighbor motion up to the first violation or window end."""
    info = rollout.get(("agents", "info"))
    following = rollout.get(("next", "agents", "info"))
    speed = info["nod_world_vel"].norm(dim=-1)
    yaw = info["nod_world_yaw"].reshape_as(speed)
    next_speed = following["nod_world_vel"].norm(dim=-1)
    next_yaw = following["nod_world_yaw"].reshape_as(next_speed)
    n_agents = speed.shape[-1]
    n_windows = speed.shape[1] - horizon_steps + 1
    unsafe = next_g[..., :n_agents].unfold(1, horizon_steps, 1) > 0
    through_first_unsafe = (unsafe.cumsum(-1) - unsafe.long()) == 0
    yaw_change = next_yaw.unfold(1, horizon_steps, 1) - yaw[:, :n_windows, :, None]
    yaw_change = torch.atan2(yaw_change.sin(), yaw_change.cos()).unsqueeze(-3)
    speed_drop = speed[:, :n_windows, :, None] - next_speed.unfold(1, horizon_steps, 1)
    turn_steps = (yaw_change.abs() >= TURN_THRESHOLD_RAD) & through_first_unsafe
    turn = turn_steps.any(-1)
    first_turn = turn_steps.int().argmax(-1, keepdim=True)
    direction = yaw_change.expand_as(turn_steps).gather(-1, first_turn).squeeze(-1).sign()
    direction = direction.masked_fill(~turn, 0.)
    slow = ((speed_drop.unsqueeze(-3) >= SPEED_DROP_THRESHOLD_MPS) & through_first_unsafe).any(-1)
    groups = dict(neither=~turn & ~slow, turn_only=turn & ~slow,
                  slow_only=slow & ~turn, turn_and_slow=turn & slow)
    return groups, direction


def turn_cue_groups(rollout, current, direction, dt):
    """Group realized turns by the causal yaw-rate information at prediction time."""
    info = rollout.get(("agents", "info"))
    _, n_windows, _, n_agents = direction.shape
    motion = info.get("compact_pair_motion", None)
    yaw = info["nod_world_yaw"].reshape(*rollout.batch_size, n_agents)
    turn_step = yaw[:, 1:] - yaw[:, :-1]
    turn_step = torch.atan2(turn_step.sin(), turn_step.cos()) / dt
    last_rate = torch.zeros_like(direction)
    # At t=0 there is no preceding frame in the collected trajectory.
    last_rate[:, 1:] = turn_step[:, :n_windows - 1, None, :]
    valid = current["valid"][..., :n_agents]
    same_pair = ((current["ego_gen"][:, 1:, :, :n_agents] == current["ego_gen"][:, :-1, :, :n_agents])
                 & (current["other_gen"][:, 1:, :, :n_agents] == current["other_gen"][:, :-1, :, :n_agents]))
    done = rollout.get(("next", "done")).bool().reshape(*rollout.batch_size)
    connected = valid[:, 1:] & valid[:, :-1] & same_pair & ~done[:, :-1, None, None]
    last_valid = torch.zeros_like(direction, dtype=torch.bool)
    last_valid[:, 1:] = connected[:, :n_windows - 1]
    groups = {}
    signals = [("last_step", last_rate, last_valid)]
    if motion is not None:
        motion = motion[:, :n_windows]
        signals.insert(0, ("observed_average", motion[..., 0], motion[..., 2].bool()))
    for name, rate, available in signals:
        usable = available & torch.isfinite(rate)
        projected_rate = rate * direction
        for degrees in TURN_CUE_THRESHOLDS_DEG_S:
            threshold = math.radians(degrees)
            groups[f"{name}_{degrees}deg_s"] = dict(
                aligned=usable & (projected_rate >= threshold),
                opposed=usable & (projected_rate <= -threshold),
                below_threshold=usable & (projected_rate.abs() < threshold),
                history_missing=~usable,
            )
    return groups


@torch.no_grad()
def pair_window_scores(before, after, rollout, *, motion_breakdown=False):
    entry_or_peak_comparison = (after.pair_entry_steps or after.pair_peak_steps) and before.pair_observed_steps

    def common_contract(manager):
        feature_keys = {"input_mode", "observation_dim", "pair_dim", "features",
                        "history_seconds", "feature_lookahead", "intent", "motion",
                        "map_route_features", "route_waypoints"}
        if entry_or_peak_comparison:
            # Score both heads against the new target on the same physical data.
            feature_keys.update(('target', 'horizon_steps', 'truncated_positive'))
        return {key: value for key, value in manager.contract.items() if key not in feature_keys}

    if not before.pair_only or common_contract(before) != common_contract(after):
        raise ValueError("Observed pair comparison needs the same physical-risk contract")
    if motion_breakdown and not after.pair_window_steps:
        raise ValueError("Motion breakdown requires a pair-window target")
    current, following = before.state(rollout), before.state(rollout.get("next"))
    after_current = after.state(rollout)
    for key in ("g", "valid", "mask", "ego_gen", "other_gen"):
        if not torch.equal(current[key], after_current[key]):
            raise ValueError(f"Observed pair comparison differs in {key}")
    done = rollout.get(("next", "done"))
    if after.pair_peak_steps:
        target, complete, *_ = pair_peak_targets(current, following, done, after.pair_peak_steps)
    elif after.pair_entry_steps:
        target, complete, *_ = pair_first_entry_targets(current, following, done, after.pair_entry_steps)
    elif before.pair_future_steps:
        target, complete = pair_future_targets(current, following, done, before.pair_future_steps)
    else:
        target, complete, *_ = pair_window_targets(current, following, done, before.pair_window_steps)
    masks = {
        "warning": complete & (current["g"] <= 0) & (target > 0),
        "safe": complete & (target <= 0),
    }
    predictions = {"before": before.model(current), "after": after.model(after_current)}
    result = {
        name: {bucket: value[mask].cpu() for bucket, mask in masks.items()}
        for name, value in predictions.items()
    }
    route_counts = rollout.get(("agents", "info", "compact_pair_map_route_count"), None)
    waypoints = rollout.get(("agents", "info", "sigmarl_value_route_waypoints"), None)
    if route_counts is None and waypoints is not None:
        from utilities.nod_marl.map_route_value import WAYPOINT_SLOTS
        route_counts = waypoints[..., 4:2 + 3 * WAYPOINT_SLOTS:3].sum(-1)
    if route_counts is not None:
        n_agents = route_counts.shape[-1]
        groups = {"fallback": route_counts == 0, "single": route_counts == 1,
                  "multiple": route_counts > 1}
        for name, value in predictions.items():
            result[name]["map_routes"] = {
                group: {bucket: value[..., :n_agents][selection & mask[..., :n_agents]].cpu()
                        for bucket, mask in masks.items()}
                for group, selection in groups.items()
            }
    if motion_breakdown:
        groups, direction = pair_motion_groups(rollout, following["g"], before.pair_window_steps)
        _, n_windows, _, n_agents = groups["neither"].shape
        pair_masks = {bucket: mask[:, :n_windows, :, :n_agents] for bucket, mask in masks.items()}
        turning_warning = pair_masks["warning"] & (direction != 0)
        cues = turn_cue_groups(rollout, current, direction, before.parameters.dt)
        for name, value in predictions.items():
            pair_value = value[:, :n_windows, :, :n_agents]
            result[name]["motion"] = {
                group: {bucket: pair_value[selection & mask].cpu() for bucket, mask in pair_masks.items()}
                for group, selection in groups.items()
            }
            result[name]["turn_cues"] = {
                signal: {category: pair_value[turning_warning & selection].cpu()
                         for category, selection in categories.items()}
                for signal, categories in cues.items()
            }
    return result


def alarm_rate(values, threshold, tie_fraction=0.):
    if not values.numel():
        return None
    alarms = int((values > threshold).sum()) + tie_fraction * int((values == threshold).sum())
    return alarms / values.numel()


def alarm_rates(scores, threshold, tie_fraction=0.):
    return dict(early_warning_recall=alarm_rate(scores["warning"], threshold, tie_fraction),
                safe_window_alarm_rate=alarm_rate(scores["safe"], threshold, tie_fraction))


def matched_alarm_point(scores, alarm_budget):
    """ROC point at the requested alarm rate, interpolating at tied scores."""
    safe = scores["safe"]
    if not safe.numel():
        return None
    alarms = alarm_budget * safe.numel()
    index = min(safe.numel() - 1, math.floor(alarms))
    threshold = float(safe.kthvalue(safe.numel() - index).values)
    above, tied = int((safe > threshold).sum()), int((safe == threshold).sum())
    tie_fraction = (alarms - above) / tied
    return dict(threshold=threshold, tie_fraction=tie_fraction,
                **alarm_rates(scores, threshold, tie_fraction))


def summarize_pair_windows(by_seed, alarm_budget):
    combined, per_seed = {}, {seed: {} for seed in by_seed}
    for model in ("before", "after"):
        scores = {bucket: torch.cat([row[model][bucket] for row in by_seed.values()])
                  for bucket in ("warning", "safe")}
        matched = matched_alarm_point(scores, alarm_budget)
        combined[model] = dict(
            counts={bucket: int(values.numel()) for bucket, values in scores.items()},
            threshold_zero=alarm_rates(scores, 0.),
            matched_alarm=matched,
        )
        for breakdown in ("motion", "map_routes"):
            groups = next(iter(by_seed.values()))[model].get(breakdown, {})
            if not groups:
                continue
            summary = {}
            for group in groups:
                subset = {bucket: torch.cat([row[model][breakdown][group][bucket]
                                             for row in by_seed.values()])
                          for bucket in ("warning", "safe")}
                summary[group] = dict(
                    counts={bucket: int(values.numel()) for bucket, values in subset.items()},
                    at_pooled_threshold=(alarm_rates(subset, matched["threshold"],
                                                     matched["tie_fraction"]) if matched else None),
                )
            combined[model][breakdown] = summary
        turn_cues = next(iter(by_seed.values()))[model].get("turn_cues", {})
        if turn_cues:
            diagnostics = {}
            for signal, categories in turn_cues.items():
                diagnostic = {}
                for category in categories:
                    values = torch.cat([row[model]["turn_cues"][signal][category]
                                        for row in by_seed.values()])
                    diagnostic[category] = dict(
                        count=int(values.numel()),
                        at_pooled_threshold=(alarm_rate(values, matched["threshold"],
                                                        matched["tie_fraction"]) if matched else None),
                    )
                diagnostics[signal] = diagnostic
            combined[model]["turn_cues"] = diagnostics
        for seed, row in by_seed.items():
            individual = row[model]
            per_seed[seed][model] = dict(
                counts={bucket: int(individual[bucket].numel()) for bucket in scores},
                threshold_zero=alarm_rates(individual, 0.),
                at_pooled_threshold=(alarm_rates(individual, matched["threshold"],
                                                 matched["tie_fraction"]) if matched else None),
            )
    return combined, per_seed


def evaluate_seed(config, after_path, seed, before_path=None, *, motion_breakdown=False):
    after_config = Parameters.from_json(config)
    before_prefix = Path(after_config.training_init_checkpoint)
    if before_prefix.name != "final":
        raise ValueError("The refit config must start from an auxiliary final checkpoint")

    # Load behavior and both Value contracts. The sampler supplies the inputs
    # needed by both models on a single trajectory.
    metadata = json.loads(Path(str(before_prefix)+'_data.json').read_text())
    p = Parameters.from_dict(metadata['parameters'])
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
        raw_observation_dim = before.contract['observation_dim']
        if before_path is not None:
            metadata_path = Path(str(before_path).replace('_safety_value.pth', '_data.json'))
            if metadata_path.is_file():
                reference = Parameters.from_dict(json.loads(metadata_path.read_text())['parameters'])
                reference.seed = seed
                before = SafetyValueManager(reference, raw_observation_dim, before.observation_key)
            if not before.load_if_available(before_path):
                raise ValueError(f'Could not load reference Value at {before_path}')
        after = SafetyValueManager(after_config, raw_observation_dim, before.observation_key)
        if not after.load_if_available(after_path):
            raise ValueError(f"Could not load refitted Value at {after_path}")
        sampling = Parameters.from_json(config)
        sampling.seed = seed
        if after.pair_only:
            sampling.safety_value_challenging_fraction = 0.
            sampling.safety_value_map_route_features = before.map_routes or after.map_routes
            sampling.safety_value_route_waypoints = before.route_waypoints or after.route_waypoints
        sampler = DeterministicSafetySampler(sampling, policy, env.scenario.nod_manager, before)
        rollout, _ = sampler.collect()
        if after.pair_only:
            return pair_window_scores(before, after, rollout, motion_breakdown=motion_breakdown)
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
    parser.add_argument("--before", type=Path, help="Optional compatible reference Value (same frozen behavior)")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    parser.add_argument("--alarm-rate", type=float, default=.01,
                        help="Matched false-alarm rate for observed pair comparisons (default: 0.01)")
    parser.add_argument("--motion-breakdown", action="store_true",
                        help="Break down pair-window errors by realized neighbor turn and slowdown")
    args = parser.parse_args()
    p = Parameters.from_json(args.config)
    pair_window = p.safety_value_label_mode in {"pair_window_1s", "pair_window_1s_lower_bound"}
    pair_future = p.safety_value_label_mode == 'pair_future_5step'
    pair_entry = p.safety_value_label_mode == 'pair_first_entry_10step'
    pair_peak = p.safety_value_label_mode == 'pair_peak_10step'
    observed_pair = pair_window or pair_future or pair_entry or pair_peak
    if p.nod_training_mode != "value_only" or not (observed_pair or p.safety_value_observed_floor_seconds):
        parser.error("--config must be a value_only run with observed pair labels or an observed floor")
    if args.motion_breakdown and not pair_window:
        parser.error("--motion-breakdown requires a pair-window config")
    if observed_pair and (args.before is None or not args.before.is_file() or
                        not args.before.name.endswith("_safety_value.pth") or
                        not args.before.with_name(args.before.name.replace(
                            "_safety_value.pth", "_data.json")).is_file()):
        parser.error("Observed pair comparison requires --before with a Value checkpoint and its data JSON")
    if not 0 < args.alarm_rate < 1:
        parser.error("--alarm-rate must be between 0 and 1")
    if (p.seed in args.seeds or len(set(args.seeds)) != len(args.seeds)
            or any(seed < 0 for seed in args.seeds)):
        parser.error("--seeds must be distinct, nonnegative and different from the training seed")
    after = args.after or Path(p.where_to_save) / "final_safety_value.pth"
    if not after.is_file():
        parser.error(f"Run the Value refit first. Checkpoint missing at {after}")
    by_seed = {seed: evaluate_seed(args.config, after, seed, args.before,
                                  motion_breakdown=args.motion_breakdown) for seed in args.seeds}
    if observed_pair:
        combined, per_seed = summarize_pair_windows(by_seed, args.alarm_rate)
        protocol = dict(starts="ordinary_only", windows="complete_pairs",
                        alarm_rate=args.alarm_rate,
                        matching="pooled_empirical_roc_interpolation_not_deployment_threshold")
        if args.motion_breakdown:
            protocol["motion_groups"] = dict(
                turn_threshold_deg=math.degrees(TURN_THRESHOLD_RAD),
                speed_drop_threshold_mps=SPEED_DROP_THRESHOLD_MPS,
                motion_cutoff="first_violation_or_window_end",
                turn_cue_thresholds_deg_s=TURN_CUE_THRESHOLDS_DEG_S,
            )
        if pair_peak:
            horizon_steps = PAIR_PEAK_HORIZON_STEPS
            protocol.update(target='successor_peak_within_horizon',
                            windows='observed_peak_if_positive_or_complete_safe')
        elif pair_entry:
            horizon_steps = PAIR_ENTRY_HORIZON_STEPS
            protocol.update(target='first_entry_within_horizon', windows='observed_entry_or_complete_no_entry')
        elif pair_future:
            horizon_steps = 5
            protocol['target'] = 'clearance_at_exact_horizon'
        else:
            horizon_steps = math.ceil(1.0 / p.dt)
    else:
        combined, per_seed = summarize(list(by_seed.values())), by_seed
        protocol = {}
        horizon_steps = max(1, round(p.safety_value_observed_floor_seconds / p.dt))
    report = json.dumps(dict(
        before=str(args.before or p.training_init_checkpoint + "_safety_value.pth"),
        after=str(after),
        horizon_steps=horizon_steps, dt=p.dt, per_seed=per_seed, combined=combined,
        **protocol,
    ), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
