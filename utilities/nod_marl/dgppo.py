"""DGPPO-style safety updates with the existing local PairSafetyValue.

Reference: MIT-REALM/dgppo, algo/utils.py and algo/dgppo.py.
Upstream copyright (c) 2025 REALM; MIT license in DGPPO_LICENSE.txt.
This is a PyTorch adaptation, not the full graph/recurrent DGPPO algorithm.
Identity masks and observed terminal boundaries adapt it to respawning VMAS cars.
"""
import torch

from .safety_value import connected_successors, same_entities, discounted_max_targets
from .barrier import aligned_opinions, aligned_future_lower_bounds


def _guarded_opinions(td, current, value, *, deadzone, max_variance, min_ttc):
    """Filter cached pre-action opinions for pairs still on the safe side."""
    available, opinions = aligned_opinions(td, current)
    n = opinions.shape[-1]
    g, v = current['g'][..., :n], value[..., :n]
    safe = current['valid'][..., :n] & torch.isfinite(g) & torch.isfinite(v) & (g <= 0) & (v < 0)
    reliable = torch.ones_like(available)
    imminent = torch.zeros_like(available)
    if max_variance is not None or min_ttc > 0:
        info = td.get(('agents', 'info'), default=None)
        ids = info.get('nod_neighbor_indices', default=None) if info is not None else None
        def align_scalar(key, fallback):
            result = opinions.new_full(opinions.shape, fallback)
            source = info.get(key, default=None) if info is not None else None
            if source is not None and ids is not None:
                if source.shape != ids.shape:
                    raise ValueError('Opinion guard cache and identities have incompatible shapes')
                # Align like aligned_opinions, including invalid/duplicate IDs.
                for index in range(n):
                    matched = (ids == index)
                    selected = torch.where(matched, source.detach(), torch.inf).amin(-1)
                    result[..., index] = torch.where(matched.sum(-1) == 1, selected, fallback)
            return result
        if max_variance is not None:
            variance = align_scalar('nod_opinion_variance', torch.inf)
            reliable = torch.isfinite(variance) & (variance > 0) & (variance <= max_variance)
        if min_ttc > 0:
            ttc = align_scalar('nod_ttc', -torch.inf)
            imminent = torch.isnan(ttc) | (ttc < min_ttc)
    applied = available & safe & reliable & ~imminent & (opinions.abs() > float(deadzone))
    return dict(available=available, opinions=opinions, safe=safe, applied=applied,
                reliable=reliable, imminent=imminent)


@torch.no_grad()
def opinion_alpha(td, current, value, *, alpha, span, gain=1.0, deadzone=0.0,
                  max_variance=None, min_ttc=0.0):
    """Adjust only safe, identity-aligned pair heads using pre-action opinions."""
    info = _guarded_opinions(td, current, value, deadzone=deadzone,
                             max_variance=max_variance, min_ttc=min_ttc)
    opinions = info['opinions']
    n = opinions.shape[-1]
    mapped_opinions = (gain * opinions).clamp(-1., 1.)
    coefficients = alpha.clone() if isinstance(alpha, torch.Tensor) else torch.full_like(value, alpha)
    pair_base = coefficients[..., :n].clone()
    coefficients[..., :n] = torch.where(
        info['applied'], pair_base + span * mapped_opinions, pair_base
    )
    return coefficients, dict(info, mapped_opinions=mapped_opinions)


@torch.no_grad()
def future_lower_alpha(td, current, value, *, alpha, span, gain=1.0, threshold=0.5):
    """Spend extra safe-side pair margin only on aligned calibrated lower bounds."""
    available, lower = aligned_future_lower_bounds(td, current)
    n = lower.shape[-1]
    g, v = current['g'][..., :n], value[..., :n]
    safe = current['valid'][..., :n] & torch.isfinite(g) & torch.isfinite(v) & (g <= 0) & (v < 0)
    applied = available & safe & (lower > threshold)
    mapped = (gain * (lower - threshold) / (1.0 - threshold)).clamp(0.0, 1.0)
    coefficients = alpha.clone() if isinstance(alpha, torch.Tensor) else torch.full_like(value, alpha)
    pair_base = coefficients[..., :n].clone()
    coefficients[..., :n] = torch.where(applied, pair_base + span * mapped, pair_base)
    return coefficients, dict(
        available=available, opinions=2.0 * lower - 1.0, lower_bounds=lower,
        safe=safe, applied=applied, mapped_opinions=mapped,
    )


@torch.no_grad()
def constraint_alpha(value, *, alpha, road_safe_alpha, road_recovery_alpha):
    """Use a stricter safe-side road rate and a stronger unsafe recovery rate."""
    if road_safe_alpha == alpha and road_recovery_alpha == alpha:
        return alpha
    coefficients = torch.full_like(value, alpha)
    road_value = value[..., -2]
    coefficients[..., -2] = torch.where(
        road_value > 0,
        road_value.new_tensor(road_recovery_alpha),
        road_value.new_tensor(road_safe_alpha),
    )
    return coefficients


@torch.no_grad()
def dgppo_targets(current, following, next_value, done, gamma, gae_lambda, *, independent=False):
    """Exact lambda mixture of nonlinear n-step max backups (not max of a mixture).

    On a continuous trajectory this matches compute_dec_ocp_gae's default
    discount_to_max=True. Missing identities end the available horizon, using
    the preceding transition's own bootstrap. True terminals use observed g.
    independent=True replaces the shared discount anchor with each own g;
    this is an adaptation, not the default official mixed-constraint target.
    Shapes: [environment, time, agent, constraint].
    """
    g, gn = current['g'], following['g']
    terminal = done.bool().reshape(*g.shape[:2], 1, 1).expand_as(g)
    valid = (current['valid'] & following['valid'] & same_entities(current, following)
             & torch.isfinite(g) & torch.isfinite(gn) & torch.isfinite(next_value))
    connected = connected_successors(current, following, valid, terminal)
    lengths = torch.ones_like(g, dtype=torch.long)
    for t in reversed(range(g.shape[1] - 1)):
        lengths[:, t] += torch.where(connected[:, t], lengths[:, t + 1], 0)
    physical_valid = current['valid'] & torch.isfinite(g)
    worst = g.masked_fill(~physical_valid, -torch.inf).amax(-1, keepdim=True)
    worst = torch.where(physical_valid.any(-1, keepdim=True), worst, 0.)
    # Opt-in pair-specific variant: no unrelated constraint enters this target.
    if independent:
        worst = g
    bootstrap = torch.where(terminal, gn, next_value)
    backup = torch.maximum(g, (1 - gamma) * worst + gamma * bootstrap)
    target = torch.zeros_like(g)
    for horizon in range(1, int(lengths.max()) + 1):
        weight = g.new_tensor(gae_lambda ** (horizon - 1))
        weight = torch.where(lengths == horizon, weight, weight * (1 - gae_lambda))
        target += torch.where(valid & (lengths >= horizon), weight * backup, 0.)
        tail = bootstrap.clone()
        tail[:, :-1] = torch.where(connected[:, :-1], backup[:, 1:], tail[:, :-1])
        backup = torch.maximum(g, (1 - gamma) * worst + gamma * tail)
    # Diagnostics use the actual observed suffix, independently of lambda targets.
    _, _, observed, steps = discounted_max_targets(current, following, next_value, done, gamma)
    return target, valid, observed, steps


@torch.no_grad()
def dgppo_advantage(task, current, following, value, next_value, *, dt, alpha, eps, weight,
                    task_mode="gated", penalty_scale=1.0, penalty_cap=None, gate_strength=1.0,
                    opinion_penalty_boost=None, opinion_warning_shift=None):
    """Task scaling is resolved upstream; never re-center the mixed advantage."""
    if task_mode not in {"gated", "additive"}:
        raise ValueError("task_mode must be 'gated' or 'additive'")
    valid = (current['valid'] & following['valid'] & same_entities(current, following)
             & torch.isfinite(value) & torch.isfinite(next_value)
             & torch.isfinite(current['g']) & torch.isfinite(following['g']))
    delta = (next_value - value) / dt + alpha * value
    valid &= torch.isfinite(delta)
    delta = torch.where(valid, delta, 0.)
    violation = (valid & (delta > 0)).any(-1)
    complete = current['valid'].any(-1) & (~current['valid'] | valid).all(-1)
    # Missing neighbors cannot erase another known violation. Unknown-only
    # transitions fall back to task PPO and are never labelled certified-safe.
    eligible = complete | violation
    raw_by_constraint = torch.where(valid, (delta + eps).clamp_min(0), 0.)
    raw_penalty = raw_by_constraint.amax(-1, keepdim=True)
    base_penalty = raw_penalty / penalty_scale
    if penalty_cap is not None:
        base_penalty = base_penalty.clamp_max(penalty_cap)
    penalty = base_penalty
    if opinion_warning_shift is not None:
        # Shift only the pair's penalty hinge. The hard gate uses unshifted delta.
        n = opinion_warning_shift.shape[-1]
        pair_penalty = (delta[..., :n] + eps + opinion_warning_shift).clamp_min(0.)
        pair_penalty = torch.where(valid[..., :n], pair_penalty, 0.)
        penalty = torch.maximum(raw_penalty, pair_penalty.amax(-1, keepdim=True)) / penalty_scale
        if penalty_cap is not None:
            penalty = penalty.clamp_max(penalty_cap)
    boosted_pairs = None
    if opinion_penalty_boost is not None:
        n = opinion_penalty_boost.shape[-1]
        boosted_pairs = valid[..., :n] & (delta[..., :n] > 0) & (opinion_penalty_boost > 0)
        pair_penalty = raw_by_constraint[..., :n] / penalty_scale
        if penalty_cap is not None:
            pair_penalty = pair_penalty.clamp_max(penalty_cap)
        # The base cap applies before the bounded boost. Other heads retain
        # their original penalty and may still dominate the maximum.
        boosted = torch.where(boosted_pairs, pair_penalty * (1 + opinion_penalty_boost), 0.)
        penalty = torch.maximum(base_penalty, boosted.amax(-1, keepdim=True))
    retention = (torch.ones_like(task) if task_mode == "additive" else
                 1. - gate_strength * violation.unsqueeze(-1).to(task.dtype))
    retained_task = retention * task
    mixed = retained_task - weight * penalty
    adjusted = torch.where(eligible.unsqueeze(-1), mixed, task) if weight > 0 else task
    return adjusted.detach(), dict(delta=delta, valid=valid, eligible=eligible,
                                   penalty=penalty, base_penalty=base_penalty, boosted_pairs=boosted_pairs,
                                   raw_penalty=raw_penalty, task_retention=retention,
                                   violation=violation, complete=complete,
                                   recovery=(value > 0) & valid)


def safety_ramp(manager, *, actor_rollouts=None):
    p = manager.parameters
    batches = getattr(p, 'dgppo_ramp_batches', 0)
    completed = manager.barrier_fit_batches if actor_rollouts is None else actor_rollouts
    return (min(1., max(0., (completed - p.safety_barrier_warmup_batches + 1) / batches))
            if batches else 1.)


def _scan_opinion_alpha(td, current, following, value, nxt, task, fixed_alpha,
                        spans, p, opinion_guards, advantage_options):
    """Compare coefficients on the same predictions, pre-action opinions and task GAE."""
    fixed, base = dgppo_advantage(task, current, following, value, nxt,
                                  alpha=fixed_alpha, **advantage_options)
    _, opinions = opinion_alpha(td, current, value, alpha=fixed_alpha, span=0.,
                                gain=p.dgppo_alpha_gain, **opinion_guards)
    n = opinions['opinions'].shape[-1]
    pair = base['valid'][..., :n] & opinions['safe']
    base_delta = base['delta'][..., :n]
    near_threshold = 0.1
    near_pair = pair & (base_delta.abs() <= near_threshold)
    active_pair = pair & opinions['applied']
    valid_vehicle = base['valid'].any(-1)
    near_vehicle = near_pair.any(-1)

    def summarize(mask, new_gate, released_gate, advantage_delta):
        count = int(mask.sum())
        added = int((new_gate & mask).sum())
        released = int((released_gate & mask).sum())
        delta = advantage_delta[mask]
        changed = int((delta != 0).sum())
        return dict(vehicle_steps=count, newly_gated=added, released_gate=released,
                    gate_flip_rate=(added + released) / count if count else None,
                    advantage_changed_count=changed,
                    advantage_changed_rate=changed / count if count else None,
                    advantage_delta_abs_mean=float(delta.mean()) if count else None)

    rows = []
    for span in spans:
        alpha, _ = opinion_alpha(td, current, value, alpha=fixed_alpha, span=span,
                                 gain=p.dgppo_alpha_gain, **opinion_guards)
        adjusted, info = dgppo_advantage(task, current, following, value, nxt,
                                         alpha=alpha, **advantage_options)
        new_gate = info['violation'] & ~base['violation']
        released_gate = base['violation'] & ~info['violation']
        pair_flips = (info['delta'][..., :n] > 0) != (base_delta > 0)
        delta = (adjusted - fixed).abs().squeeze(-1)
        coefficients = alpha[..., :n][pair]
        rows.append(dict(
            span=span,
            alpha_min=float(coefficients.min()) if coefficients.numel() else None,
            alpha_max=float(coefficients.max()) if coefficients.numel() else None,
            pair_flips=int((pair & pair_flips).sum()),
            near_pair_flips=int((near_pair & pair_flips).sum()),
            all=summarize(valid_vehicle, new_gate, released_gate, delta),
            near=summarize(near_vehicle, new_gate, released_gate, delta),
        ))
    return dict(base_alpha=p.dgppo_alpha, opinion_gain=p.dgppo_alpha_gain,
                guards=opinion_guards, near_residual_threshold=near_threshold,
                safe_pair_steps=int(pair.sum()), guard_eligible_pair_steps=int(active_pair.sum()),
                near_pair_steps=int(near_pair.sum()),
                near_guard_eligible_pair_steps=int((near_pair & active_pair).sum()),
                spans=rows)


def _negative_opinions(td, current, value, guards):
    info = _guarded_opinions(td, current, value, **guards)
    return torch.where(info['applied'], (-info['opinions']).clamp_min(0.), 0.)


def _scan_opinion_warning(current, following, value, nxt, task, alpha, margins,
                          negative_opinions, advantage_options):
    fixed, base = dgppo_advantage(task, current, following, value, nxt, alpha=alpha, **advantage_options)
    eligible = base['eligible']
    gate_open = eligible & ~base['violation']
    pair = base['valid'][..., :negative_opinions.shape[-1]] & (negative_opinions > 0)

    def summarize(mask, increase):
        delta = increase[mask]
        changed = delta[delta > 0]
        return dict(vehicle_steps=delta.numel(), changed_count=changed.numel(),
                    advantage_decrease_mean=float(delta.mean()) if delta.numel() else None,
                    advantage_decrease_mean_changed=float(changed.mean()) if changed.numel() else None,
                    advantage_decrease_max=float(changed.max()) if changed.numel() else None)

    rows = []
    for margin in margins:
        adjusted, info = dgppo_advantage(
            task, current, following, value, nxt, alpha=alpha,
            opinion_warning_shift=margin * negative_opinions, **advantage_options,
        )
        decrease = (fixed - adjusted).squeeze(-1)
        rows.append(dict(
            margin=margin,
            gate_flip_count=int((info['violation'] != base['violation']).sum()),
            eligible=summarize(eligible, decrease),
            gate_open=summarize(gate_open, decrease),
            gate_closed=summarize(eligible & ~gate_open, decrease),
            gate_open_positive_advantage_removed_count=int((
                gate_open & (fixed.squeeze(-1) > 0) & (adjusted.squeeze(-1) <= 0)
            ).sum()),
        ))
    return dict(low_opinion_pair_steps=int(pair.sum()),
                gate_open_low_opinion_vehicle_steps=int((pair.any(-1) & gate_open).sum()),
                advantage_decrease_bound_per_unit_margin=(
                    advantage_options['weight'] / advantage_options['penalty_scale']
                ), margins=rows)


@torch.no_grad()
def prepare_dgppo_advantage(manager, td, advantage_key, *, opinion_alpha_spans=None,
                            opinion_warning_margins=None, actor_rollouts=None):
    p = manager.parameters
    raw_task = td.get(advantage_key).detach()
    scanning = opinion_alpha_spans is not None or opinion_warning_margins is not None
    if not scanning:
        td.set(('agents', 'barrier_task_advantage'), raw_task.clone())
        td.set(('agents', 'barrier_violation_mask'), torch.zeros_like(raw_task, dtype=torch.bool))
    enabled = manager.enabled and p.is_using_safety_constraint
    completed = manager.barrier_fit_batches if actor_rollouts is None else actor_rollouts
    ready = enabled and completed >= p.safety_barrier_warmup_batches
    progress = manager.rollouts / max(p.n_iters, 1)
    weight = p.dgppo_weight * (2 ** (int(progress >= .5) + int(progress >= .75)) if p.dgppo_schedule else 1)
    ramp = safety_ramp(manager, actor_rollouts=actor_rollouts)
    weight *= ramp
    penalty_options = dict(penalty_scale=getattr(p, 'dgppo_penalty_scale', 1.),
                           penalty_cap=getattr(p, 'dgppo_penalty_cap', None), gate_strength=ramp)
    advantage_options = dict(dt=p.dt, eps=p.dgppo_eps, weight=weight,
                             task_mode=p.dgppo_task_mode, **penalty_options)
    metrics = dict(barrier_enabled=float(enabled), barrier_ready=float(ready), barrier_active=0.,
                   barrier_dgppo=1., barrier_weight=weight, barrier_fit_batches=manager.barrier_fit_batches,
                   barrier_task_additive=float(p.dgppo_task_mode == "additive"),
                   barrier_ramp=ramp, barrier_penalty_scale=penalty_options['penalty_scale'],
                   road_alpha_safe=p.dgppo_road_alpha_safe,
                   road_alpha_recovery=p.dgppo_road_alpha_recovery)
    if actor_rollouts is not None:
        metrics['barrier_actor_rollouts'] = float(actor_rollouts)
    opinion_mode = getattr(p, 'dgppo_opinion_alpha', False)
    penalty_gain = getattr(p, 'dgppo_opinion_penalty_gain', 0.)
    warning_margin = getattr(p, 'dgppo_opinion_warning_margin', 0.)
    opinion_guards = dict(deadzone=p.dgppo_opinion_deadzone,
                          max_variance=getattr(p, 'dgppo_opinion_max_variance', None),
                          min_ttc=getattr(p, 'dgppo_opinion_min_ttc', 0.))
    if penalty_gain:
        metrics.update(opinion_penalty_gain=penalty_gain, **dict.fromkeys([
            'opinion_penalty_pair_count', 'opinion_penalty_candidate_agent_count',
            'opinion_penalty_agent_changed_count', 'opinion_penalty_agent_changed_rate',
            'opinion_penalty_violation_changed_rate', 'opinion_penalty_delta_sum',
            'opinion_penalty_delta_mean_when_changed', 'opinion_penalty_relative_mean_when_changed',
            'opinion_penalty_advantage_delta_mean_when_changed'], 0.))
    future_lower_mode = opinion_mode and getattr(p, 'dgppo_alpha_source', 'opinion') == 'future_lower'
    if opinion_mode:
        metrics.update(opinion_alpha_enabled=1., opinion_alpha_gain=p.dgppo_alpha_gain,
                       opinion_alpha_deadzone=p.dgppo_opinion_deadzone, **dict.fromkeys([
            'opinion_pair_count', 'opinion_valid_count', 'opinion_missing_count',
            'opinion_z_mean', 'opinion_alpha_mean', 'opinion_alpha_min', 'opinion_alpha_max',
            'opinion_c_delta_abs', 'opinion_pair_flip_rate', 'opinion_agent_flip_rate',
            'opinion_advantage_delta_abs', 'opinion_advantage_changed_count',
            'opinion_advantage_changed_rate', 'opinion_mapped_z_mean',
            'opinion_alpha_saturation_rate', 'opinion_applied_count',
            'opinion_variance_blocked_count', 'opinion_imminent_blocked_count'], 0.))
    # Use the same task scaling in task-only, warmup and constrained runs.
    # Original PPO uses raw GAE; current keeps the existing time normalization.
    task = raw_task if p.ppo_training_profile == 'original' else (
        (raw_task - raw_task.mean(1, keepdim=True))
        / (raw_task.std(1, unbiased=False, keepdim=True) + 1e-8))
    if warning_margin:
        metrics.update(opinion_warning_margin=warning_margin, **dict.fromkeys([
            'opinion_warning_agent_count', 'opinion_warning_gate_open_agent_count',
            'opinion_warning_gate_open_advantage_delta_mean', 'opinion_warning_advantage_delta_max'], 0.))
    if not scanning:
        td.set(advantage_key, task)
    elif not ready or weight == 0 or penalty_gain or p.dgppo_task_mode != 'gated':
        raise ValueError("Opinion probes require an active gated barrier without an opinion penalty boost")
    elif opinion_alpha_spans is not None and (not opinion_mode or future_lower_mode or warning_margin):
        raise ValueError("Alpha span probe needs the opinion-alpha barrier")
    elif opinion_warning_margins is not None and opinion_mode:
        raise ValueError("Opinion warning probe requires fixed alpha")
    metrics['task_normalization_delta_abs'] = float((task - raw_task).abs().mean())
    if not ready or weight == 0:
        return metrics
    current, following = manager.state(td), manager.state(td.get('next'))
    done = td.get(('next', 'done'))
    if getattr(manager, 'recurrent', False):
        # Replay the ordered PPO rollout and branch each successor from its
        # own current-state carry, before PPO shuffles the samples.
        value, nxt = manager.transition_values(current, following, done)
    else:
        value, nxt = manager.model(current), manager.model(following)
    terminal = done.bool().reshape(*td.batch_size, 1, 1)
    nxt = torch.where(terminal, following['g'], nxt)
    fixed_alpha = constraint_alpha(
        value,
        alpha=p.dgppo_alpha,
        road_safe_alpha=p.dgppo_road_alpha_safe,
        road_recovery_alpha=p.dgppo_road_alpha_recovery,
    )
    if opinion_alpha_spans is not None:
        return _scan_opinion_alpha(
            td, current, following, value, nxt, task, fixed_alpha, opinion_alpha_spans,
            p, opinion_guards, advantage_options,
        )
    if opinion_warning_margins is not None:
        negative_opinions = _negative_opinions(td, current, value, opinion_guards)
        return dict(base_alpha=p.dgppo_alpha, guards=opinion_guards, **_scan_opinion_warning(
            current, following, value, nxt, task, fixed_alpha, opinion_warning_margins,
            negative_opinions, advantage_options,
        ))
    alpha = fixed_alpha
    opinion_span = p.dgppo_alpha_span * (ramp if getattr(p, 'dgppo_opinion_ramp', False) else 1.)
    metrics['opinion_alpha_effective_span'] = opinion_span
    if opinion_mode:
        if future_lower_mode:
            alpha, opinion_info = future_lower_alpha(
                td, current, value, alpha=alpha, span=opinion_span,
                gain=p.dgppo_alpha_gain,
                threshold=p.nod_future_relax_threshold,
            )
        else:
            alpha, opinion_info = opinion_alpha(td, current, value, alpha=alpha,
                                                span=opinion_span, gain=p.dgppo_alpha_gain,
                                                **opinion_guards)
    penalty_boost = None
    if penalty_gain:
        penalty_boost = penalty_gain * _negative_opinions(td, current, value, opinion_guards)
    warning_shift = (warning_margin * _negative_opinions(td, current, value, opinion_guards)
                     if warning_margin else None)
    # Scaling has already been applied above; do not normalize the mixed result.
    adjusted, info = dgppo_advantage(task, current, following, value, nxt, alpha=alpha,
                                    opinion_penalty_boost=penalty_boost,
                                    opinion_warning_shift=warning_shift, **advantage_options)
    td.set(advantage_key, adjusted)
    td.set(('agents', 'barrier_violation_mask'), info['violation'].unsqueeze(-1))
    road_control = getattr(p, 'safety_value_road_control', None)
    if road_control is not None:
        violations = info['valid'] & (info['delta'] > 0)
        road_violation = violations[..., -2]
        road_only = road_violation & ~violations[..., :-2].any(-1)
        metrics.update(
            barrier_road_enabled=float(road_control),
            barrier_road_eligible_count=float(info['valid'][..., -2].sum()),
            barrier_road_unsafe_count=float(road_violation.sum()),
            barrier_road_only_gate_count=float(road_only.sum()),
        )
    def mean(x):
        return float(x.float().mean()) if x.numel() else 0.
    if warning_margin:
        decrease = weight * (info['penalty'] - info['base_penalty']).squeeze(-1)
        decrease = torch.where(info['eligible'], decrease, 0.)
        changed = decrease > 0
        open_changed = changed & ~info['violation']
        metrics.update(opinion_warning_agent_count=float(changed.sum()),
                       opinion_warning_gate_open_agent_count=float(open_changed.sum()),
                       opinion_warning_gate_open_advantage_delta_mean=mean(decrease[open_changed]),
                       opinion_warning_advantage_delta_max=float(decrease.max()))
    if penalty_gain:
        base = info['base_penalty'].squeeze(-1)
        increase = info['penalty'].squeeze(-1) - base
        changed = (increase > 0) & info['eligible']
        boosted = info['boosted_pairs']
        metrics.update(
            opinion_penalty_pair_count=float(boosted.sum()),
            opinion_penalty_candidate_agent_count=float(boosted.any(-1).sum()),
            opinion_penalty_agent_changed_count=float(changed.sum()),
            opinion_penalty_agent_changed_rate=mean(changed[info['eligible']]),
            opinion_penalty_violation_changed_rate=mean(changed[info['violation']]),
            opinion_penalty_delta_sum=float(increase[changed].sum()),
            opinion_penalty_delta_mean_when_changed=mean(increase[changed]),
            opinion_penalty_relative_mean_when_changed=mean(increase[changed] / base[changed]),
            opinion_penalty_advantage_delta_mean_when_changed=weight * mean(increase[changed]))
    if opinion_mode:
        # Same physical predictions and task advantages: isolates the effect
        # of opinions, including suppression by a dominant road/collision head.
        fixed, fixed_info = dgppo_advantage(
            task, current, following, value, nxt, dt=p.dt, alpha=fixed_alpha,
            eps=p.dgppo_eps, weight=weight, task_mode=p.dgppo_task_mode, **penalty_options)
        n = opinion_info['opinions'].shape[-1]
        pair = info['valid'][..., :n] & info['eligible'].unsqueeze(-1) & opinion_info['safe']
        available = pair & opinion_info['available']
        coefficients = alpha[..., :n][pair]
        flips = (info['delta'][..., :n] > 0) != (fixed_info['delta'][..., :n] > 0)
        changed = adjusted.squeeze(-1) != fixed.squeeze(-1)
        metrics.update(
            opinion_pair_count=float(pair.sum()), opinion_valid_count=float(available.sum()),
            opinion_missing_count=float((pair & ~opinion_info['available']).sum()),
            opinion_z_mean=mean(opinion_info['opinions'][available]),
            opinion_mapped_z_mean=mean(opinion_info['mapped_opinions'][available]),
            opinion_alpha_saturation_rate=mean(opinion_info['mapped_opinions'][available].abs() >= 1.),
            opinion_alpha_mean=mean(coefficients),
            opinion_alpha_min=float(coefficients.min()) if coefficients.numel() else 0.,
            opinion_alpha_max=float(coefficients.max()) if coefficients.numel() else 0.,
            opinion_c_delta_abs=mean((info['delta'][..., :n] - fixed_info['delta'][..., :n])[pair].abs()),
            opinion_pair_flip_rate=mean(flips[pair]),
            opinion_agent_flip_rate=mean((info['violation'] != fixed_info['violation'])[info['eligible']]),
            opinion_advantage_delta_abs=mean((adjusted - fixed).abs()),
            opinion_advantage_changed_count=float(changed.sum()),
            opinion_advantage_changed_rate=mean(changed[info['eligible']]))
        if future_lower_mode:
            metrics.update(
                future_lower_enabled=1.0,
                future_lower_threshold=p.nod_future_relax_threshold,
                future_lower_available_count=float(available.sum()),
                future_lower_applied_count=float((opinion_info['applied'] & pair).sum()),
                future_lower_mean=mean(opinion_info['lower_bounds'][available]),
            )
        else:
            metrics.update(
                opinion_applied_count=float((opinion_info['applied'] & pair).sum()),
                opinion_applied_rate=mean(opinion_info['applied'][available]),
                opinion_variance_blocked_count=float((available & ~opinion_info['reliable']).sum()),
                opinion_variance_blocked_rate=mean(~opinion_info['reliable'][available]),
                opinion_imminent_blocked_count=float((available & opinion_info['imminent']).sum()),
                opinion_imminent_blocked_rate=mean(opinion_info['imminent'][available]))
    metrics.update(barrier_active=float(bool((adjusted != raw_task).any())),
                   barrier_eligible_count=float(info['eligible'].sum()),
                   barrier_fallback_count=float((~info['eligible']).sum()),
                   barrier_violation_rate=mean(info['violation'][info['eligible']]),
                   barrier_unsafe_count=float(info['violation'].sum()),
                   barrier_unsafe_positive_advantage_rate=mean((adjusted.squeeze(-1) > 0)[info['violation']]),
                   barrier_positive_mean=mean(info['penalty'][info['eligible']]),
                   barrier_raw_positive_mean=mean(info['raw_penalty'][info['eligible']]),
                   barrier_advantage_delta_abs=mean((adjusted - raw_task).abs()),
                   barrier_task_retention_mean=mean(
                       info['task_retention'].squeeze(-1)[info['eligible']]),
                   barrier_observed_violation_count=float((following['valid'] & (following['g'] > 0)).sum()))
    return metrics
