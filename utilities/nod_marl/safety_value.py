"""Stage 8A: identity-aligned safety State Value, with no Actor loss.

Pair channels use world agent slots (not nearest-neighbor ranks). Generation
and visibility masks censor transitions; disappearing cars are never safe zeros.
The discounted max target is an approximation, not a safety certificate.
"""

import copy
import math
import random
import time
import weakref
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .interaction import NOD_PAIR_FEATURE_DIM

VALUE_HEADS = (("pair", slice(0, -2)), ("road", slice(-2, -1)), ("collision", slice(-1, None)))
UNDERESTIMATE_MARGIN = 0.05
PAIR_EVENT_NEAR_MARGIN_M = 0.04
PAIR_ENTRY_HORIZON_STEPS = 10
PAIR_ENTRY_PRECEDING_STEPS = 5
PAIR_PEAK_HORIZON_STEPS = 10
PAIR_PEAK_SAMPLE_RATIO = (3, 3, 2)
PAIR_OPPOSING_WINDOW_SECONDS = 1.0
PAIR_OPPOSING_HEADING_DEG = 120
PAIR_OPPOSING_HARD_NEGATIVE_FRACTION = 0.75


def geometry_labels(g, gap):
    """Dimensionless sign gap; the physical boundary g=0 stays safe."""
    return torch.where(g > 0, g + gap, g - gap).clamp(-1., 1.)


def stratified_sequence_batches(normal, batch_size, generator):
    """Keep whole trajectories and both sources; no replacement or dropped rows."""
    if normal.ndim != 2 or not torch.equal(normal, normal[:, :1].expand_as(normal)):
        raise ValueError('Sequence start-source must stay constant along a trajectory')
    source = normal[:, 0].cpu().bool()
    groups = [torch.where(source)[0], torch.where(~source)[0]]
    n = source.numel()
    if batch_size < 2 or n % batch_size:
        raise ValueError('Mixed sequence batches require batch size >= 2 dividing environment count')
    count = n // batch_size
    if any(len(g) == 0 or len(g) % count for g in groups):
        raise ValueError('Each source must divide equally across sequence batches')
    shuffled = [g[torch.randperm(len(g), generator=generator)].chunk(count) for g in groups]
    return [torch.cat((shuffled[0][i], shuffled[1][i])) for i in range(count)]


@torch.no_grad()
def positive_class_weights(target, valid, cap):
    """Rollout-level weights: scarce positive targets get at most `cap`."""
    weights = []
    for _, selection in VALUE_HEADS:
        y = target[..., selection][valid[..., selection]]
        positives = int((y > 0).sum())
        weights.append(min(cap, max(1., (y.numel() - positives) / positives))
                       if positives else 1.)
    return weights


def balanced_value_loss(prediction, target, valid, positive_weights, underestimate_weight):
    """Equal head means, bounded class/underestimation weighting within heads.

    Targets are unchanged. Missing heads are omitted; single-class heads still
    train on real samples. The effective weight is <= class cap * under weight.
    """
    losses = []
    for index, (_, selection) in enumerate(VALUE_HEADS):
        mask = valid[..., selection]
        if not mask.any():
            continue
        pred, y = prediction[..., selection][mask], target[..., selection][mask].detach()
        positive = y > 0
        weights = torch.where(positive, y.new_tensor(positive_weights[index]), y.new_tensor(1.))
        low = positive & (pred.detach() < y - UNDERESTIMATE_MARGIN)
        weights = weights * torch.where(low, y.new_tensor(underestimate_weight), y.new_tensor(1.))
        losses.append((weights * F.smooth_l1_loss(pred, y, reduction="none")).sum() / weights.sum())
    return torch.stack(losses).mean() if losses else prediction.sum() * 0.


def grouped_value_mse(prediction, target, valid, positive_fraction, *, normal=None,
                      normal_fraction=.75, lower_bound_mask=None):
    """Average heads/signs, optionally reserve mass per start source within signs.

    Missing sources/classes use present samples only. Source balancing changes
    the fitting distribution; it is not an unbiased natural-risk estimator.
    A lower-bound sample belongs to the positive group and only penalizes underprediction.
    """
    losses = []
    for _, selection in VALUE_HEADS:
        mask = valid[..., selection]
        if not mask.any():
            continue
        y = target[..., selection][mask].detach()
        shortfall = y - prediction[..., selection][mask]
        if lower_bound_mask is not None:
            bound = lower_bound_mask[..., selection][mask]
            shortfall = torch.where(bound, shortfall.clamp_min(0), shortfall)
        errors = shortfall.square()
        positive = y > 0
        source = (normal[..., None, None].expand_as(valid)[..., selection][mask]
                  if normal is not None else None)
        def class_mean(selected):
            if source is None:
                return errors[selected].mean()
            ordinary, critical = selected & source, selected & ~source
            if ordinary.any() and critical.any():
                return (normal_fraction * errors[ordinary].mean()
                        + (1 - normal_fraction) * errors[critical].mean())
            return errors[selected].mean()  # Never fabricate absent samples.
        if positive.any() and (~positive).any():
            losses.append(positive_fraction * class_mean(positive)
                          + (1 - positive_fraction) * class_mean(~positive))
        else:
            losses.append(class_mean(torch.ones_like(positive)))
    return 0.5 * torch.stack(losses).mean() if losses else prediction[valid].sum()


@torch.no_grad()
def value_head_metrics(prediction, target, observed, current_g, valid, heads=VALUE_HEADS):
    """Pre-fit diagnostics; observed-safe is only a finite-window proxy."""
    def mean(values):
        return float(values.float().mean()) if values.numel() else 0.

    result = {}
    for name, selection in heads:
        mask = valid[..., selection]
        pred, y, obs, g = (x[..., selection][mask] for x in (prediction, target, observed, current_g))
        positive, unsafe = y > 0, obs > 0
        warning = (g <= 0) & unsafe
        mismatch = unsafe & ~positive
        err = (pred - y).abs()
        metrics = dict(
            samples=float(mask.sum()), observed_unsafe=float(unsafe.sum()),
            unsafe_recall=mean(pred[unsafe] > 0),
            underestimate_rate=mean(pred < obs - UNDERESTIMATE_MARGIN),
            worst_underestimate=float((obs - pred).clamp_min(0).max()) if pred.numel() else 0.,
            target_positive_count=float(positive.sum()), target_nonpositive_count=float((~positive).sum()),
            target_positive_ratio=mean(positive), target_positive_mae=mean(err[positive]),
            target_nonpositive_mae=mean(err[~positive]), target_positive_recall=mean(pred[positive] > 0),
            observed_unsafe_target_nonpositive_count=float(mismatch.sum()),
            observed_unsafe_target_nonpositive_ratio=mean(mismatch[unsafe]),
            early_warning_count=float(warning.sum()), early_warning_recall=mean(pred[warning] > 0),
            early_warning_missed_count=float((warning & (pred <= 0)).sum()),
            early_warning_underestimate_rate=mean(pred[warning] < obs[warning] - UNDERESTIMATE_MARGIN),
            observed_safe_count=float((~unsafe).sum()), observed_safe_positive_rate=mean(pred[~unsafe] > 0),
        )
        result.update({name + "_" + k: v for k, v in metrics.items()})
    return result


@contextmanager
def isolated_rng(state):
    """Persist a private stream, restoring all process RNGs even on exceptions."""
    outer_python, outer_numpy = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        try:
            if "torch" in state:
                torch.set_rng_state(state["torch"].cpu())
                random.setstate(state["python"])
                np.random.set_state(state["numpy"])
                if devices and "cuda" in state:
                    torch.cuda.set_rng_state_all(state["cuda"])
            else:
                torch.manual_seed(state["seed"])
                random.seed(state["seed"])
                np.random.seed(state["seed"] % (2**32))
            yield
        finally:
            state.update(torch=torch.get_rng_state(), python=random.getstate(),
                         numpy=np.random.get_state())
            if devices:
                state["cuda"] = torch.cuda.get_rng_state_all()
            random.setstate(outer_python)
            np.random.set_state(outer_numpy)


def value_state(td, observation_key, safe_distance, *, local_sensing_range=None, geometry=None,
                opinion_context_dim=0, clip_pair_clearance=True):
    """Build current-state-only features and dimensionless physical labels."""
    info = td.get(("agents", "info"))
    pair = info.get("nod_pair_features").detach()
    ids = info.get("nod_neighbor_indices").long()
    edge = info.get("nod_edge_mask").bool()
    if local_sensing_range is not None:
        # Existing NOD conflict features use neighbors' reference paths. The
        # no-communication DGPPO branch keeps only observable kinematics.
        pair = pair.clone()
        if geometry is not None and geometry["mode"] == "multi_circle":
            pair[..., 10:15] = 0.
        else:
            pair[..., 9:16] = 0.
        edge = pair[..., 17] > 0.5
    n = pair.shape[-3]
    if bool(((ids < 0) | (ids >= n)).any()):
        raise ValueError("Safety Value neighbor identity is out of bounds")
    dense_pair = pair.new_zeros(*pair.shape[:-2], n, pair.shape[-1])
    dense_pair.scatter_(-2, ids.unsqueeze(-1).expand_as(pair), pair)
    mask = torch.zeros(*pair.shape[:-2], n, device=pair.device, dtype=torch.bool)
    mask.scatter_(-1, ids, edge)
    mask &= ~torch.eye(n, device=pair.device, dtype=torch.bool)
    pos = info.get("nod_world_pos").detach()
    distance = (torch.cdist(pos, pos) if local_sensing_range is None
                else dense_pair[..., 6] * local_sensing_range)
    g_pair = ((safe_distance - distance) / safe_distance).clamp_min(-1)
    if geometry is not None and geometry["mode"] == "multi_circle":
        from .vehicle_geometry import dense_clearance
        clearance = dense_clearance(pos, info.get("nod_world_yaw").detach().reshape(pos.shape[:-1]), geometry)
        g_pair = (geometry["buffer"] - clearance) / geometry["scale"]
        if clip_pair_clearance:
            g_pair = g_pair.clamp_min(-1)
    margins = info.get("safety_margins").detach()
    # Road and unattributed actual collision remain separate, non-opinion heads.
    g = torch.cat([g_pair, margins[..., 1:3]], dim=-1)
    valid = torch.cat([mask, torch.ones_like(margins[..., 1:3], dtype=torch.bool)], -1)
    generation = info.get("nod_ego_generation").long().reshape(*pos.shape[:-1])
    ego_gen = generation.unsqueeze(-1).expand_as(g)
    other_gen = torch.cat([
        generation.unsqueeze(-2).expand(*generation.shape[:-1], n, n),
        generation.unsqueeze(-1).expand(*generation.shape, 2),
    ], -1)
    node = torch.cat([td.get(observation_key).detach(), margins[..., 1:3]], -1)
    state = dict(pair=dense_pair, node=node, mask=mask, valid=valid, g=g,
                 ego_gen=ego_gen, other_gen=other_gen)
    if opinion_context_dim:
        from .value_context import dense_value_context
        context = dense_value_context(td, state, opinion_context_dim)
        state['pair'] = torch.cat((dense_pair, context), -1)
    return state


def same_entities(left, right):
    return ((left["ego_gen"] == right["ego_gen"])
            & (left["other_gen"] == right["other_gen"]))


def connected_successors(current, following, valid, terminal):
    """Whether two consecutive transitions share the same physical trajectory."""
    connected = torch.zeros_like(valid)
    connected[:, :-1] = (
        valid[:, :-1] & valid[:, 1:] & ~terminal[:, :-1]
        & (following["ego_gen"][:, :-1] == current["ego_gen"][:, 1:])
        & (following["other_gen"][:, :-1] == current["other_gen"][:, 1:]))
    return connected


@torch.no_grad()
def observed_risk_window(current, following, valid, done, gamma, horizon_steps):
    """Discounted maximum positive physical g in the next H observed states."""
    if horizon_steps < 1:
        raise ValueError("The observed risk window must include at least one successor")
    terminal = done.bool().reshape(*valid.shape[:2], 1, 1)
    connected = connected_successors(current, following, valid, terminal)[:, :-1]
    first = torch.where(valid, gamma * following["g"].clamp_min(0), 0.)
    peak, steps = first, valid.long()
    for _ in range(1, min(horizon_steps, valid.shape[1])):
        peak = torch.cat((torch.maximum(first[:, :-1],
                         torch.where(connected, gamma * peak[:, 1:], 0.)), first[:, -1:]), dim=1)
        steps = torch.cat((valid[:, :-1].long()
                          + torch.where(connected, steps[:, 1:], 0), valid[:, -1:].long()), dim=1)
    return peak, steps


@torch.no_grad()
def pair_window_targets(current, following, done, horizon_steps):
    """Exact peak on complete windows and a lower bound on observed unsafe prefixes."""
    root_valid = current["valid"]
    step_valid = root_valid & following["valid"] & same_entities(current, following)
    terminal = done.bool().reshape(*step_valid.shape[:2], 1, 1)
    connected = connected_successors(current, following, step_valid, terminal)[:, :-1]
    # A terminal successor is real physics. Only links beyond it are cut.
    first = following["g"].masked_fill(~step_valid, -torch.inf)
    first_steps = step_valid.long()
    peak, steps = first, first_steps
    for _ in range(1, min(horizon_steps, step_valid.shape[1])):
        tail = peak[:, 1:].masked_fill(~connected, -torch.inf)
        peak = torch.cat((torch.maximum(first[:, :-1], tail), first[:, -1:]), dim=1)
        tail_steps = steps[:, 1:].masked_fill(~connected, 0)
        steps = torch.cat((first_steps[:, :-1] + tail_steps, first_steps[:, -1:]), dim=1)
    peak = torch.maximum(current["g"], peak)
    complete = root_valid & (steps == horizon_steps)
    incomplete = root_valid & ~complete
    # An incomplete prefix can establish danger, but not its full-window peak.
    incomplete_positive = incomplete & (peak > 0)
    labels = torch.where(complete | incomplete_positive, peak.clamp(-1., 1.), 0.)
    return labels, complete, steps, incomplete, incomplete_positive


@torch.no_grad()
def observed_pair_links(current, following, done):
    valid = (current['valid'] & following['valid'] & same_entities(current, following)
             & torch.isfinite(current['g']) & torch.isfinite(following['g']))
    terminal = done.bool().reshape(*valid.shape[:2], 1, 1)
    return valid, connected_successors(current, following, valid, terminal)


@torch.no_grad()
def pair_future_targets(current, following, done, horizon_steps):
    """Read g at the exact future step along each observed, identity-contiguous pair."""
    labels = torch.zeros_like(current['g'])
    valid = torch.zeros_like(current['valid'])
    if horizon_steps < 1:
        raise ValueError('Future clearance requires at least one successor step')
    usable = labels.shape[1] - horizon_steps + 1
    if usable <= 0:
        return labels, valid

    step_valid, links = observed_pair_links(current, following, done)
    complete = step_valid[:, horizon_steps - 1:].clone()
    if horizon_steps > 1:
        complete &= links[:, :-1].unfold(1, horizon_steps - 1, 1).all(-1)
    valid[:, :usable] = complete
    labels[:, :usable] = torch.where(complete, following['g'][:, horizon_steps - 1:], 0.)
    return labels, valid


@torch.no_grad()
def pair_first_entry_targets(current, following, done, horizon_steps):
    """First positive g within the horizon, or the exact horizon g if fully observed and safe."""
    if horizon_steps < 1:
        raise ValueError('First entry requires at least one successor step')
    reachable, links = observed_pair_links(current, following, done)
    successor = following['g']
    frames = successor.shape[1]
    timeline = torch.arange(frames, device=successor.device)[None, :, None, None]
    first_hit = torch.full_like(reachable, -1, dtype=torch.long)
    target = torch.zeros_like(successor)
    valid = torch.zeros_like(reachable)
    for offset in range(min(horizon_steps, frames)):
        roots = slice(0, frames - offset)
        risk = successor[:, offset:]
        new_hit = reachable & (risk > 0) & (first_hit[:, roots] < 0)
        first_hit[:, roots] = torch.where(new_hit, timeline[:, offset:], first_hit[:, roots])
        target[:, roots] = torch.where(new_hit, risk, target[:, roots])
        if offset + 1 == horizon_steps:
            no_hit = reachable & (first_hit[:, roots] < 0)
            target[:, roots] = torch.where(no_hit, risk, target[:, roots])
            valid[:, roots] = no_hit
        reachable = reachable[:, :-1] & links[:, offset:-1]
    # A visible entry is conclusive even if the rest of the horizon is censored.
    valid |= first_hit >= 0
    return target, valid, first_hit, links


@torch.no_grad()
def pair_peak_targets(current, following, done, horizon_steps):
    """Signed successor peak, retaining a positive peak on a truncated track."""
    if horizon_steps < 1:
        raise ValueError('Pair peak requires at least one successor step')
    reachable, links = observed_pair_links(current, following, done)
    successor = following['g']
    timeline = torch.arange(successor.shape[1], device=successor.device)[None, :, None, None]
    peak = torch.full_like(successor, -torch.inf)
    steps = torch.zeros_like(reachable, dtype=torch.long)
    first_hit = torch.full_like(steps, -1)
    for offset in range(min(horizon_steps, successor.shape[1])):
        roots = slice(0, successor.shape[1] - offset)
        risk = successor[:, offset:]
        peak[:, roots] = torch.maximum(peak[:, roots], risk.masked_fill(~reachable, -torch.inf))
        steps[:, roots] += reachable
        new_hit = reachable & (risk > 0) & (first_hit[:, roots] < 0)
        first_hit[:, roots] = torch.where(new_hit, timeline[:, offset:], first_hit[:, roots])
        reachable = reachable[:, :-1] & links[:, offset:-1]
    valid = (steps == horizon_steps) | (first_hit >= 0)
    return torch.where(valid, peak, 0.), valid, first_hit, links, steps


def paired_first_entry_events(current, valid, first_hit, links, preceding_steps, generator,
                              *, keep_unpaired=False):
    """Pair earliest warning roots with valid preceding safe roots on the same directed track."""
    safe_now = current['g'] <= 0
    positive = ((first_hit >= 0) & safe_now).nonzero()
    hits = first_hit[tuple(positive.T)].cpu().tolist()
    negative = (valid & (first_hit < 0) & safe_now).cpu()
    links = links.cpu()
    events = {}
    for (env, frame, ego, other), hit in zip(positive.cpu().tolist(), hits):
        key = (env, hit, min(ego, other), max(ego, other))
        events.setdefault(key, {}).setdefault((ego, other), []).append(frame)
    paired = []
    for (env, _, _, _), directions in events.items():
        choices = []
        for (ego, other), positives in directions.items():
            first = positives[0]
            negatives = []
            for frame in range(first - 1, max(-1, first - preceding_steps - 1), -1):
                if not links[env, frame, ego, other]:
                    break
                if negative[env, frame, ego, other]:
                    negatives.append(frame)
            count = min(len(positives), len(negatives))
            if keep_unpaired:
                warnings = positives[:preceding_steps]
                choices.append(((min(len(warnings), len(negatives)), len(warnings)),
                                ego, other, warnings + negatives))
            elif count:
                choices.append(((count,), ego, other, positives[:count] + negatives[:count]))
        if choices:
            best = max(choice[0] for choice in choices)
            tied = [choice for choice in choices if choice[0] == best]
            _, ego, other, frames = tied[int(torch.randint(len(tied), (), generator=generator))]
            paired.append(torch.tensor([(env, frame, ego, other) for frame in frames], dtype=torch.long))
    return paired, len(events)


def peak_pair_samples(current, following, done, target, valid, first_hit, links, near_margin, generator):
    """Sample event anchors and negatives from separate, violation-free tracks."""
    events, _ = paired_first_entry_events(current, valid, first_hit, links,
                                          PAIR_ENTRY_PRECEDING_STEPS, generator, keep_unpaired=True)
    empty = torch.empty((0, 4), dtype=torch.long)
    if not events:
        return empty, empty, empty, empty
    anchors = torch.cat(events).unique(dim=0)
    positive = target[tuple(anchors.to(target.device).T)].cpu() > 0
    warnings, matched = anchors[positive], anchors[~positive]

    # The geometric pair values are computed from dense simulator positions.
    # Use them to disqualify a track even when the violation frame was out of view.
    aligned = same_entities(current, following)
    terminal = done.bool().reshape(*valid.shape[:2], 1, 1)
    continuous = connected_successors(current, following, aligned, terminal)
    segment_start = torch.cat((torch.ones_like(continuous[:, :1]), ~continuous[:, :-1]), dim=1)
    segment = segment_start.long().cumsum(dim=1) - 1
    violated = (current['g'] > 0) | (aligned & (following['g'] > 0))
    clean = torch.zeros_like(segment).scatter_add_(1, segment, violated.long()).gather(1, segment) == 0
    safe = valid & (target <= 0) & clean
    near = (current['g'] >= -near_margin) | (target >= -near_margin)
    near_safe = (safe & near).nonzero().cpu()
    ordinary_safe = (safe & ~near).nonzero().cpu()
    return warnings, matched, near_safe, ordinary_safe


def opposing_pair_headings(yaw):
    return (yaw.unsqueeze(-1) - yaw.unsqueeze(-2)).cos() < math.cos(
        math.radians(PAIR_OPPOSING_HEADING_DEG))


@torch.no_grad()
def matched_opposing_safe_anchors(current, following, done, target, warnings, near_safe, yaw,
                                  horizon_steps, clearance_tolerance):
    """Mark observed safe encounters whose starting clearance matches a warning."""
    result = torch.zeros_like(current['valid'])
    if not len(warnings) or not len(near_safe):
        return result
    _, complete, hits, _, _ = pair_peak_targets(current, following, done, horizon_steps)
    safe = near_safe.to(target.device)
    env, frame, ego, other = safe.unbind(1)
    indices = (env, frame, ego, other)
    eligible = (complete[indices] & (hits[indices] < 0) & (target[indices] <= 0)
                & opposing_pair_headings(yaw)[indices])

    # g is signed scaled clearance, so differences are independent of the buffer.
    g = current['g']
    warning_g = g[tuple(warnings.to(g.device).T)].sort().values
    safe_g = g[indices]
    right = torch.searchsorted(warning_g, safe_g)
    left_g = warning_g[(right - 1).clamp_min(0)]
    right_g = warning_g[right.clamp_max(len(warning_g) - 1)]
    distance = torch.minimum((safe_g - left_g).abs(), (safe_g - right_g).abs())
    result[indices] = eligible & (distance <= clearance_tolerance)
    return result


def sample_peak_pair_anchors(pools, generator, *, opposing_near_safe=None):
    """Use 3:3:2 when available, with no duplicated anchors or dropped warnings."""
    warnings, matched, near_safe, ordinary_safe = (
        pool[torch.randperm(len(pool), generator=generator)] for pool in pools)
    matched = matched[:len(warnings)]
    conflict_count = len(warnings) + len(matched)
    safe_count = (conflict_count + 1) // 3  # Nearest integer to one safe per three conflict anchors.
    reserved = near_safe[:0]
    if opposing_near_safe is not None:
        priority = opposing_near_safe[tuple(near_safe.T)]
        reserve_count = round(PAIR_OPPOSING_HARD_NEGATIVE_FRACTION * safe_count)
        reserve_mask = priority & (priority.long().cumsum(0) <= reserve_count)
        reserved, near_safe = near_safe[reserve_mask], near_safe[~reserve_mask]
    remaining = safe_count - len(reserved)
    near_count = min(len(near_safe), max(0, (safe_count + 1) // 2 - len(reserved),
                                        remaining - len(ordinary_safe)))
    independent = torch.cat((reserved, near_safe[:near_count], ordinary_safe[:remaining - near_count]))
    return warnings, matched, independent


def future_pair_sample_pools(current, target, valid, done, near_margin, generator):
    """Keep at most one anchor per class and unordered pair event in a rollout."""
    g = current['g']
    early = valid & (g <= 0) & (target > 0)
    close_safe = valid & (g <= 0) & (g >= -near_margin) & (target <= 0)
    ordinary = (valid & ~(early | close_safe)).nonzero().cpu()

    n = g.shape[-2]
    active = (valid & ((g >= -near_margin) | early))[..., :n]
    active = active | active.transpose(-1, -2)
    previous_done = done.bool().reshape(*g.shape[:2], 1, 1)[:, :-1]
    generation = current['ego_gen'][..., 0]
    same_generation = generation[:, 1:] == generation[:, :-1]
    starts = active.clone()
    starts[:, 1:] &= ~(active[:, :-1] & ~previous_done
                       & same_generation.unsqueeze(-1) & same_generation.unsqueeze(-2))
    event_ids = starts.long().cumsum(dim=1)

    def representatives(mask):
        coords = mask.nonzero()
        numbers = event_ids[tuple(coords.T)].cpu().tolist()
        coords = coords.cpu().tolist()
        events = {}
        for index in torch.randperm(len(coords), generator=generator).tolist():
            env, _, ego, other = coords[index]
            key = (env, min(ego, other), max(ego, other), numbers[index])
            events.setdefault(key, coords[index])
        return torch.tensor(list(events.values()), dtype=torch.long).reshape(-1, 4)

    return representatives(early), representatives(close_safe), ordinary, early, close_safe


def future_pair_fit_batches(positive, close_safe, ordinary, max_batches, generator):
    """Pack 1:1:2 label batches without reusing anchors. Empty positives use the regular path."""
    count = min(len(positive), len(ordinary) // 2)
    if count == 0:
        return
    batch_count = min(max_batches, count)
    positives = positive[torch.randperm(len(positive), generator=generator)[:count]]
    close = close_safe[torch.randperm(len(close_safe), generator=generator)[:count]]
    standard = ordinary[torch.randperm(len(ordinary), generator=generator)]
    offset = 0
    extra = len(standard) - 2 * count
    for pos, near in zip(positives.tensor_split(batch_count), close.tensor_split(batch_count)):
        fill = min(extra, len(pos) - len(near))
        ordinary_count = 2 * len(pos) + fill
        yield torch.cat((pos, near, standard[offset:offset + ordinary_count]))
        offset += ordinary_count
        extra -= fill


def discounted_max_targets(current, following, next_value, done, gamma):
    """Ordered [env,time,agent,constraint] multi-step max backup.

    Missing successor identities invalidate the current target. A valid step
    before a censored suffix uses its own successor bootstrap, not that suffix.
    True terminal physics is retained; collector cuts bootstrap without reset.
    """
    g, gn = current["g"], following["g"]
    terminal = done.bool().reshape(*g.shape[:2], 1, 1).expand_as(g)
    valid = current["valid"] & following["valid"] & same_entities(current, following)
    targets, observed = torch.zeros_like(g), torch.zeros_like(g)
    observed_steps = torch.zeros_like(g)
    for t in reversed(range(g.shape[1])):
        tail = torch.maximum(gn[:, t], next_value[:, t])
        physical_tail = gn[:, t]
        count = torch.ones_like(physical_tail)
        if t + 1 < g.shape[1]:
            connected = (valid[:, t + 1]
                         & (following["ego_gen"][:, t] == current["ego_gen"][:, t + 1])
                         & (following["other_gen"][:, t] == current["other_gen"][:, t + 1])
                         & ~terminal[:, t])
            tail = torch.where(connected, targets[:, t + 1], tail)
            physical_tail = torch.where(connected, observed[:, t + 1], physical_tail)
            count = torch.where(connected, observed_steps[:, t + 1], count)
        tail = torch.where(terminal[:, t], gn[:, t], tail)
        physical_tail = torch.where(terminal[:, t], gn[:, t], physical_tail)
        count = torch.where(terminal[:, t], torch.ones_like(count), count)
        targets[:, t] = torch.maximum(g[:, t], (1 - gamma) * g[:, t] + gamma * tail)
        observed[:, t] = torch.maximum(g[:, t], physical_tail)
        observed_steps[:, t] = count + 1
    return targets.detach(), valid, observed, observed_steps


class PairSafetyValue(nn.Module):
    """Shared pair encoder + masked pooling; independent of vehicle count."""

    def __init__(self, observation_dim, width, opinion_context_dim=0, *, compact=False,
                 pooling='mean', recurrent=False, include_collision=True, map_routes=False,
                 compact_dimensions=None):
        super().__init__()
        if pooling not in {'mean', 'attention'} or (pooling == 'attention' and not compact):
            raise ValueError('Attention pooling requires compact Value; pooling must be mean or attention')
        if map_routes and not compact:
            raise ValueError('Map route features require compact Value')
        edge_dim = NOD_PAIR_FEATURE_DIM + (opinion_context_dim+1 if opinion_context_dim else 0)
        node_dim = observation_dim + 2
        if compact_dimensions is not None:
            node_dim, edge_dim = compact_dimensions
        elif compact:
            from .compact_value import NODE_DIM, PAIR_DIM
            node_dim, edge_dim = NODE_DIM, PAIR_DIM
        self.edge = nn.Sequential(nn.Linear(edge_dim, width), nn.Tanh())
        self.node = nn.Sequential(nn.Linear(node_dim, width), nn.Tanh())
        self.pair_head = nn.Sequential(nn.Linear(3 * width, width), nn.Tanh(), nn.Linear(width, 1))
        self.include_collision = include_collision
        self.local_head = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(),
                                        nn.Linear(width, 2 if include_collision else 1))
        # Construct after the common encoders/heads: the same isolated seed
        # gives mean and attention variants identical common initial weights.
        self.attention = None
        if pooling == 'attention':
            self.attention = nn.Sequential(nn.Linear(2 * width, min(32, width)), nn.Tanh(),
                                           nn.Linear(min(32, width), 1))
            # Start exactly at mean pooling, then learn neighbor selection.
            nn.init.zeros_(self.attention[-1].weight)
            nn.init.zeros_(self.attention[-1].bias)
        self.gru = nn.GRUCell(2 * width, width) if recurrent else None
        if map_routes:
            from .map_route_value import FEATURE_DIM
            # Identical initialization on the shared inputs and layers.
            original = self.edge[0]
            expanded = nn.Linear(edge_dim + FEATURE_DIM, width)
            with torch.no_grad():
                expanded.weight.zero_()
                expanded.weight[:, :edge_dim].copy_(original.weight)
                expanded.bias.copy_(original.bias)
            self.edge[0] = expanded

    def aggregate_neighbors(self, node, edge, mask):
        """Return pooled context and identity-aligned, inspectable weights.

        Empty neighborhoods have zero context/weights, with finite gradients.
        Masked neighbors never participate in softmax or its normalization.
        """
        if self.attention is None:
            weights = mask.to(edge.dtype) / mask.sum(-1, keepdim=True).clamp_min(1)
        else:
            own = node.unsqueeze(-2).expand_as(edge)
            logits = self.attention(torch.cat((own, edge), -1)).squeeze(-1)
            logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
            weights = logits.softmax(-1) * mask.to(logits.dtype)
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        return (edge * weights.unsqueeze(-1)).sum(-2), weights

    def encode(self, state):
        mask = state['mask']
        # Keep old mean-mode computation/checkpoints unchanged. Attention mode
        # also guards masked feature padding before running learned encoders.
        pair = (torch.where(mask.unsqueeze(-1), state['pair'], 0.)
                if self.attention is not None else state['pair'])
        edge = self.edge(pair)
        node = self.node(state["node"])
        if self.attention is None:
            pooled = (edge * mask.unsqueeze(-1)).sum(-2) / mask.sum(-1, keepdim=True).clamp_min(1)
        else:
            pooled, _ = self.aggregate_neighbors(node, edge, mask)
        return node, edge, pooled

    def readout(self, node, edge, neighbor_context):
        context = torch.cat([node, neighbor_context], -1)
        pair_value = self.pair_head(torch.cat([
            edge, context.unsqueeze(-2).expand(*edge.shape[:-1], context.shape[-1])
        ], -1)).squeeze(-1)
        local = self.local_head(context)
        if not self.include_collision:
            # Reserved tensor-layout slot, not a trained collision output.
            local = torch.cat((local, torch.zeros_like(local)), -1)
        return torch.cat([pair_value, local], -1)

    def recurrent_step(self, node, pooled, hidden, reset):
        hidden = torch.where(reset.unsqueeze(-1), 0., hidden)
        inputs = torch.cat((node, pooled), -1)
        return self.gru(inputs.flatten(0, 1), hidden.flatten(0, 1)).reshape_as(hidden)

    def recurrent_sequence(self, node, pooled, reset):
        if node.ndim != 4 or reset.shape != node.shape[:-1]:
            raise ValueError('Recurrent Value needs complete [env,time,agent] sequences and reset masks')
        hidden = node.new_zeros(node.shape[0], node.shape[2], node.shape[-1])
        history = []
        for t in range(node.shape[1]):
            hidden = self.recurrent_step(node[:, t], pooled[:, t], hidden, reset[:, t])
            history.append(hidden)
        return torch.stack(history, 1)

    def forward(self, state):
        node, edge, pooled = self.encode(state)
        if self.gru is not None:
            if 'recurrent_reset' not in state:
                raise ValueError('Recurrent Value prediction requires a causal rollout sequence, not isolated frames')
            pooled = self.recurrent_sequence(node, pooled, state['recurrent_reset'])
        return self.readout(node, edge, pooled)

    def transition_values(self, current, following, done):
        """Successor GRU consumes h after its own current state, never h=0.

        Successors are parallel one-step evaluations; their carries never feed
        the root sequence. A terminal/respawn discards the previous life carry.
        """
        if self.gru is None:
            return self(current), self(following)
        node, edge, pooled = self.encode(current)
        carry = self.recurrent_sequence(node, pooled, current['recurrent_reset'])
        value = self.readout(node, edge, carry)
        next_node, next_edge, next_pool = self.encode(following)
        continuous = current['ego_gen'][..., 0] == following['ego_gen'][..., 0]
        terminal = done.bool().reshape(*done.shape[:2], -1).any(-1)
        continuous &= ~terminal.unsqueeze(-1)
        incoming = torch.where(continuous.unsqueeze(-1), carry, 0.)
        inputs = torch.cat((next_node, next_pool), -1)
        successor = self.gru(inputs.reshape(-1, inputs.shape[-1]),
                             incoming.reshape(-1, incoming.shape[-1])).reshape_as(incoming)
        return value, self.readout(next_node, next_edge, successor)


class SafetyStartBuffer:
    """Physical episode starts, never old actions/targets or recurrent states.

    Reserve ordinary environments for unconditioned pre-fit diagnostics. Mine
    at most one start per danger type and episode, from identity-contiguous
    trajectories, rather than the scenario's globally reset state history.
    """

    def __init__(self, parameters):
        from utilities.helper_scenario import InitialStateBuffer
        p = parameters
        self.lookback = p.safety_value_start_lookback
        self.successful_interactions = p.safety_value_successful_interactions
        self.road_only = getattr(p, 'safety_value_train_road_head', False)
        if self.road_only:
            self.successful_interactions = False
        self.ttc_limit = p.nod_ttc_limit
        from .vehicle_geometry import geometry_options
        self.resolution_distance = geometry_options(p)["length"] / 2
        count = (max(1, round(p.safety_value_num_envs * p.safety_value_challenging_fraction))
                 if p.safety_value_challenging_fraction else 0)
        self.normal_envs = max(1, p.safety_value_num_envs - count)
        self.active = torch.zeros(p.safety_value_num_envs, device=p.device, dtype=torch.bool)
        pool_names = ("collision", "road", "resolved") if self.successful_interactions else ("collision", "road")
        if self.road_only:
            pool_names = ("road",)
        self.pools = {name: InitialStateBuffer(buffer=torch.zeros(
            p.safety_value_start_buffer_size, p.n_agents, 9, device=p.device)) for name in pool_names}
        self.contract = dict(version=1, scenario=p.scenario_type, agents=p.n_agents,
                             dt=p.dt, lookback=self.lookback, capacity=p.safety_value_start_buffer_size,
                             scenario_probabilities=list(p.cpm_scenario_probabilities))
        if self.successful_interactions:
            self.contract.update(version=2, ttc_limit=self.ttc_limit,
                                 resolution_distance=self.resolution_distance,
                                 geometry=geometry_options(p),
                                 success_window_steps=self.lookback)
        if self.road_only:
            self.contract['hazards'] = list(pool_names)

    def sample(self, env_index):
        self.active[env_index] = False
        pools = [pool for pool in self.pools.values() if pool.valid_size]
        if env_index < self.normal_envs or not pools:
            return None
        # Equal choice of populated types includes successful avoidance when enabled.
        pool = pools[int(torch.randint(len(pools), ()))]
        self.active[env_index] = True
        return pool.get_random().clone()

    @torch.no_grad()
    def update(self, td):
        info, nxt = td.get(("agents", "info")), td.get(("next", "agents", "info"))
        states, gen, ng = (info["safety_reset_state"], info["nod_ego_generation"],
                           nxt["nod_ego_generation"])
        safe = (info["safety_margins"] <= 0).flatten(2).all(-1)
        finite = torch.isfinite(states).flatten(2).all(-1)
        done = td.get(("next", "done")).reshape(*td.batch_size).bool()
        hazards = dict(collision=(nxt["safety_margins"][..., 2] > 0).any(-1),
                       road=(nxt["safety_margins"][..., 1] > 0).any(-1))
        metrics = {}
        for name, hazard in hazards.items():
            if name not in self.pools:
                continue
            added, seen = 0, set()
            for env, t in hazard.nonzero().tolist():
                episode = (env, *gen[env, t].reshape(-1).tolist())
                if episode in seen:
                    continue
                # A short episode may provide fewer than lookback steps.
                start = max(0, t + 1 - self.lookback)
                identity = gen[env, t]
                eligible = ((gen[env, start:t+1] == identity).flatten(1).all(-1)
                            & safe[env, start:t+1] & finite[env, start:t+1])
                choices = eligible.nonzero().flatten()
                if not choices.numel():
                    continue
                start += int(choices[0])
                if (not (gen[env, start:t+1] == identity).all()
                        or not (ng[env, start:t+1] == identity).all()
                        or done[env, start:t].any()):
                    continue
                self.pools[name].add(states[env, start].detach())
                seen.add(episode)
                added += 1
            metrics[name + "_starts_added"] = float(added)
            metrics[name + "_start_buffer_size"] = float(self.pools[name].valid_size)
        if self.successful_interactions:
            added = self._mine_resolved(info, nxt, states, gen, ng, safe, finite, done)
            metrics.update(resolved_starts_added=float(added),
                           resolved_start_buffer_size=float(self.pools["resolved"].valid_size))
        return metrics

    def _mine_resolved(self, info, nxt, states, gen, ng, safe, finite, done):
        """Store safe starts of observed, resolved physical collision predictions.

        This only selects reset states. It never creates positive risk labels.
        Require a complete window, unchanged identities, no physical violation,
        a resolved final quarter-second and increasing separation. Merely both
        stopping while close does not count as successful avoidance.
        """
        ids = info["nod_neighbor_indices"].long()
        conflict = info["nod_conflict_valid"].bool() & (info["nod_ttc"] < self.ttc_limit)
        candidates = conflict & info["nod_edge_mask"].bool()
        next_safe = (nxt["safety_margins"] <= 0).flatten(2).all(-1)
        added, seen = 0, set()
        for env, t, agent, slot in candidates.nonzero().tolist():
            end = t + self.lookback
            if end >= states.shape[1]:
                continue  # Censored windows are not successful examples.
            identity = gen[env, t]
            episode = (env, *identity.reshape(-1).tolist())
            other = int(ids[env, t, agent, slot])
            if episode in seen or other < 0 or other >= states.shape[2] or other == agent:
                continue
            window = slice(t, end + 1)
            if (not (gen[env, window] == identity).all()
                    or not (ng[env, window] == identity).all()
                    or done[env, window].any()
                    or not (safe[env, window] & next_safe[env, window] & finite[env, window]).all()):
                continue
            same = ids[env, window, agent] == other
            if not same.any(-1).all():
                continue  # Neighbor rank changes are OK; missing identities are not.
            pair_conflict = (same & conflict[env, window, agent]).any(-1)
            tail = max(1, round(self.lookback / 8))  # Last 0.25 s for a 2 s window.
            if pair_conflict[-tail:].any():
                continue
            separation = torch.linalg.vector_norm(
                states[env, window, agent, :2] - states[env, window, other, :2], dim=-1)
            if separation[-1] <= separation[0] + self.resolution_distance:
                continue
            self.pools["resolved"].add(states[env, t].detach())
            seen.add(episode)
            added += 1
        return added

    def state_dict(self):
        return dict(contract=self.contract, pools={name: dict(
            buffer=pool.buffer.detach().clone(), pointer=pool.pointer, valid_size=pool.valid_size)
            for name, pool in self.pools.items()})

    def load_state_dict(self, state):
        if not state or state.get("contract") != self.contract:
            return False
        for name, pool in self.pools.items():
            saved = state["pools"][name]
            pool.buffer.copy_(saved["buffer"])
            pool.pointer, pool.valid_size = saved["pointer"], saved["valid_size"]
        return True


class SafetyValueManager:
    """Independent shadow learner; never registered with the PPO optimizer."""

    def __init__(self, parameters, observation_dim, observation_key):
        self.enabled = bool(getattr(parameters, "is_using_safety_value_shadow", False))
        self.frozen_for_actor = (
            bool(getattr(parameters, "safety_value_frozen_checkpoint", None))
            or (parameters.safety_value_actor_finetune and not parameters.safety_value_actor_refresh)
        )
        self.parameters, self.observation_key = parameters, observation_key
        self.dgppo = parameters.safety_control_mode == "dgppo"
        self.input_mode = parameters.safety_value_input_mode
        self.compact = self.input_mode != 'legacy'
        self.map_routes = getattr(parameters, 'safety_value_map_route_features', False)
        self.route_waypoints = parameters.safety_value_route_waypoints
        self.recurrent = parameters.safety_value_recurrent
        self.independent_geometry = parameters.safety_value_label_mode == "independent_geometry"
        self.pair_window_lower_bound = parameters.safety_value_label_mode == "pair_window_1s_lower_bound"
        self.pair_window_steps = (math.ceil(1.0 / parameters.dt)
                                  if self.pair_window_lower_bound or
                                  parameters.safety_value_label_mode == "pair_window_1s" else 0)
        self.pair_future_steps = 5 if parameters.safety_value_label_mode == 'pair_future_5step' else 0
        self.pair_entry_steps = (PAIR_ENTRY_HORIZON_STEPS
                                 if parameters.safety_value_label_mode == 'pair_first_entry_10step' else 0)
        self.pair_peak_steps = (PAIR_PEAK_HORIZON_STEPS
                                if parameters.safety_value_label_mode == 'pair_peak_10step' else 0)
        self.pair_dgppo_lambda = parameters.safety_value_label_mode == 'pair_dgppo_lambda'
        self.train_road_head = parameters.safety_value_train_road_head
        self.road_control = parameters.safety_value_road_control
        self.pair_peak_sampling = not self.train_road_head and bool(self.pair_peak_steps or self.pair_dgppo_lambda)
        self.pair_opposing_hard_negatives = parameters.safety_value_pair_opposing_hard_negatives
        self.pair_observed_steps = self.pair_future_steps or self.pair_entry_steps or self.pair_peak_steps
        self.pair_event_sampling = parameters.safety_value_pair_event_sampling
        self.pair_only = bool(self.pair_window_steps or self.pair_observed_steps or self.pair_dgppo_lambda)
        self.metric_heads = VALUE_HEADS[:1] if self.pair_only else VALUE_HEADS
        if self.train_road_head:
            self.metric_heads = VALUE_HEADS[1:2]
        from .opinion import NODOpinionModel
        self.opinion_context_dim = (parameters.nod_hidden_dim + NODOpinionModel.risk_dim + 2
                                   if parameters.safety_value_opinion_context else 0)
        self.observed_floor_steps = (
            max(1, round(parameters.safety_value_observed_floor_seconds / parameters.dt))
            if parameters.safety_value_observed_floor_seconds else 0)
        self.stratified_mse = parameters.safety_value_loss_mode == "stratified_mse"
        self.grouped_mse = parameters.safety_value_loss_mode in {"grouped_mse", "stratified_mse"}
        self.updates = self.rollouts = self.frames = 0
        self.sampler_state = {"seed": int(parameters.seed or 0) ^ 0x3856414C}
        self.start_buffer_state = None
        self.barrier_fit_batches = 0
        self.barrier_contract = dict(
            version=1, mode=parameters.safety_control_mode,
            enabled=parameters.is_using_safety_constraint,
            kappa=parameters.safety_barrier_kappa, road_kappa=parameters.safety_barrier_road_kappa,
            nu=parameters.safety_barrier_nu, strength=parameters.safety_barrier_strength,
            warmup=parameters.safety_barrier_warmup_batches,
            gate="warmup_only_experiment", recovery="nonincrease_value",
            advantage="soft_task_mask_minus_max_positive", normalization="unchanged_task_GAE",
            nod_frozen=parameters.nod_freeze_training,
        )
        if parameters.safety_control_mode == 'barrier_opinion':
            self.barrier_contract.update(kappa_min=parameters.safety_barrier_kappa_min,
                                         kappa_max=parameters.safety_barrier_kappa_max,
                                         opinion="cached_preaction_z_world_slot_generation",
                                         missing_opinion="kappa_min")
        if parameters.safety_control_mode in {'barrier_fixed', 'barrier_opinion', 'dgppo'} and (
                not self.enabled or parameters.is_using_prioritized_marl):
            raise ValueError("Stage 8B requires Safety Value and non-prioritized MARL")
        self.contract = dict(
            version=1, mode="state_value_shadow", observation_dim=observation_dim,
            width=parameters.safety_value_hidden_dim, pair_dim=NOD_PAIR_FEATURE_DIM,
            gamma=parameters.safety_value_gamma, target_tau=parameters.safety_value_target_tau,
            safe_distance=parameters.safety_safe_distance,
            boundary_margin=parameters.safety_boundary_margin, dt=parameters.dt,
            identity="world_slot_and_generation", heads="pair_distance,road,collision",
            sensing_range=parameters.nod_sensing_range,
            interaction_distance=parameters.nod_interaction_distance,
            conflict_radius=parameters.nod_conflict_radius, ttc_limit=parameters.nod_ttc_limit,
        )
        self.loss_contract = ({"mode": "legacy"} if parameters.safety_value_loss_mode == "legacy" else dict(
            mode="balanced", positive_weight_cap=parameters.safety_value_positive_weight_cap,
            underestimate_weight=parameters.safety_value_underestimate_weight,
            underestimate_margin=UNDERESTIMATE_MARGIN, reduction="equal_head_weighted_mean",
            class_counts="valid_rollout_targets",
        ))
        if self.dgppo:
            self.contract.update(mode="dgppo_minimal_value", target="max_lambda_cross_head",
                                 gae_lambda=parameters.dgppo_lambda, target_tau=None,
                                 features="local_kinematics_no_neighbor_path", mask="sensing_range")
            self.loss_contract = dict(mode="mse", reduction="half_mean_valid", bootstrap="preupdate_model")
            if self.grouped_mse:
                self.loss_contract.update(mode="grouped_mse", reduction="half_equal_head_group_mean",
                    positive_fraction=parameters.safety_value_positive_loss_fraction)
            if self.stratified_mse:
                count = max(1, round(parameters.safety_value_num_envs
                                     * parameters.safety_value_challenging_fraction))
                self.normal_fraction = max(1, parameters.safety_value_num_envs-count) / parameters.safety_value_num_envs
                self.loss_contract.update(mode="stratified_mse", normal_fraction=self.normal_fraction,
                    strata="head_then_target_sign_then_start_source", missing="present_strata_only")
            if self.observed_floor_steps:
                self.loss_contract.update(
                    target_floor="discounted_positive_physical_successors",
                    target_floor_steps=self.observed_floor_steps)
            self.barrier_contract.update(mode="dgppo", alpha=parameters.dgppo_alpha,
                eps=parameters.dgppo_eps, weight=parameters.dgppo_weight,
                schedule=parameters.dgppo_schedule, schedule_iters=parameters.n_iters, dt=parameters.dt,
                recovery="positive_value_contraction", advantage="feasible_task_minus_risk_rate",
                normalization="per_env_agent_time_including_warmup", partial_successor="known_violation_retained")
            if (parameters.dgppo_penalty_scale != 1.0 or parameters.dgppo_penalty_cap is not None
                    or parameters.dgppo_ramp_batches):
                self.barrier_contract.update(
                    penalty_scale=parameters.dgppo_penalty_scale,
                    penalty_cap=parameters.dgppo_penalty_cap,
                    ramp_batches=parameters.dgppo_ramp_batches,
                    ramp_rule="linear_after_value_warmup_weight_and_task_gate")
            if (parameters.dgppo_road_alpha_safe != parameters.dgppo_alpha
                    or parameters.dgppo_road_alpha_recovery != parameters.dgppo_alpha):
                self.barrier_contract.update(
                    road_alpha_safe=parameters.dgppo_road_alpha_safe,
                    road_alpha_recovery=parameters.dgppo_road_alpha_recovery,
                    road_alpha_rule="safe_strict_recovery_strong",
                )
            if parameters.dgppo_task_mode == "additive":
                self.barrier_contract.update(dgppo_task_mode="additive",
                                             advantage="full_task_minus_risk_rate")
            if parameters.ppo_training_profile == "original":
                self.barrier_contract.update(
                    normalization="raw_task_GAE_including_warmup", ppo_training_profile="original",
                    task_ppo=dict(num_epochs=parameters.num_epochs, lr=parameters.lr,
                                  lmbda=parameters.lmbda, clip_epsilon=parameters.clip_epsilon))
            if parameters.is_using_nod_actor:
                # Only the policy/warmup contract changes, not Value features,
                # targets or compatible Value weights.
                self.barrier_contract.update(
                    nod_actor=True, nod_observation_mode=parameters.nod_observation_mode,
                    opinion_controls_alpha=False)
            if parameters.dgppo_opinion_alpha:
                self.barrier_contract.update(
                    opinion_controls_alpha=True, alpha_span=parameters.dgppo_alpha_span,
                    opinion="cached_preaction_z_world_slot_generation",
                    opinion_alpha_rule="base_plus_span_z_when_value_negative_and_g_nonpositive",
                    missing_opinion="fixed_alpha", unsafe_opinion="fixed_alpha")
                if getattr(parameters, "dgppo_alpha_source", "opinion") == "future_lower":
                    self.barrier_contract.update(
                        alpha_source="calibrated_future_lower",
                        opinion="cached_preaction_calibrated_lower_world_slot_generation",
                        opinion_alpha_rule="base_plus_span_positive_normalized_lower_when_safe",
                        future_lower_correction=parameters.nod_future_lower_correction,
                        future_relax_threshold=parameters.nod_future_relax_threshold,
                    )
                # Gain=1 preserves the old contract. A changed gain invalidates
                # only the barrier contract and restarts its warmup.
                if parameters.dgppo_alpha_gain != 1.0:
                    alpha_rule = (
                        "base_plus_span_clipped_gain_positive_normalized_lower_when_safe"
                        if getattr(parameters, "dgppo_alpha_source", "opinion") == "future_lower"
                        else "base_plus_span_clipped_gain_z_when_value_negative_and_g_nonpositive"
                    )
                    self.barrier_contract.update(
                        alpha_gain=parameters.dgppo_alpha_gain,
                        opinion_alpha_rule=alpha_rule)
                if parameters.dgppo_opinion_deadzone != 0.0:
                    self.barrier_contract.update(
                        opinion_deadzone=parameters.dgppo_opinion_deadzone,
                        deadzone_fallback="fixed_alpha",
                    )
                if parameters.dgppo_opinion_max_variance is not None or parameters.dgppo_opinion_min_ttc:
                    self.barrier_contract.update(
                        opinion_max_variance=parameters.dgppo_opinion_max_variance,
                        opinion_min_ttc=parameters.dgppo_opinion_min_ttc,
                        guard_fallback="fixed_alpha_missing_unreliable_or_imminent")
            if parameters.dgppo_opinion_penalty_gain:
                self.barrier_contract.update(
                    opinion_penalty_gain=parameters.dgppo_opinion_penalty_gain,
                    opinion_penalty_rule="boost_bounded_safe_side_pair_violation_before_max",
                    opinion_deadzone=parameters.dgppo_opinion_deadzone,
                    opinion_max_variance=parameters.dgppo_opinion_max_variance,
                    opinion_min_ttc=parameters.dgppo_opinion_min_ttc)
            if parameters.dgppo_opinion_warning_margin:
                self.barrier_contract.update(
                    opinion_warning_margin=parameters.dgppo_opinion_warning_margin,
                    opinion_warning_rule="shift_safe_side_pair_penalty_hinge_with_negative_opinion",
                    opinion_deadzone=parameters.dgppo_opinion_deadzone,
                    opinion_max_variance=parameters.dgppo_opinion_max_variance,
                    opinion_min_ttc=parameters.dgppo_opinion_min_ttc)
        if parameters.safety_training_mode == 'finetune':
            self.barrier_contract.update(safety_training_mode='finetune',
                                         actor_warmup=('frozen_until_value_fit_batches'
                                             if parameters.is_using_safety_constraint else 'none_shadow_only'),
                                         finetune_lr=parameters.safety_finetune_lr,
                                         target_kl=parameters.safety_finetune_target_kl)
            if parameters.safety_finetune_fixed_ppo_updates:
                self.barrier_contract.update(
                    fixed_ppo_updates=parameters.safety_finetune_fixed_ppo_updates,
                    kl_limit_mode="monitor")
        if getattr(parameters, "nod_evidence_gate_mode", "fixed") == "ppo":
            self.barrier_contract.update(
                evidence_gate="ppo_bounded_logit_residual_one_step_replay",
                evidence_gate_max_logit_shift=parameters.nod_evidence_gate_max_logit_shift,
                evidence_gate_hidden_dim=parameters.nod_evidence_gate_hidden_dim,
                predictor="frozen_future_evidence",
            )
            if parameters.nod_evidence_gate_sequence_length > 1:
                self.barrier_contract.update(
                    evidence_gate="ppo_bounded_logit_residual_sequence_replay",
                    evidence_gate_sequence_length=parameters.nod_evidence_gate_sequence_length,
                    evidence_gate_boundary="cached_detached_opinion_identity_and_terminal_reset",
                )
            if parameters.nod_evidence_gate_only_iters > 0:
                self.barrier_contract.update(evidence_gate_only_iters=parameters.nod_evidence_gate_only_iters)
            if parameters.nod_evidence_gate_target == "attention":
                self.barrier_contract.update(
                    control_weight_target="unified_attention",
                    attention_rule="same_ppo_A_in_self_amplification_evidence_and_actor_context",
                )
            if parameters.nod_evidence_target == "geometric":
                self.barrier_contract.update(
                    predictor=("geometric_evidence_with_supervised_history_and_variance"
                               if not parameters.nod_freeze_training
                               else "geometric_evidence_with_frozen_history_and_variance"),
                    attention_frozen=parameters.nod_evidence_gate_freeze,
                    responsibility_supervision_weight=parameters.nod_evidence_gate_supervision_weight,
                )
        self.model = self.target = self.optimizer = None
        compact_dimensions = None
        if self.input_mode == 'sigmarl_v120':
            from .compact_value import SIGMARL_NODE_DIM, SIGMARL_PAIR_DIM
            compact_dimensions = (SIGMARL_NODE_DIM, SIGMARL_PAIR_DIM)
            self.contract.update(input_mode=self.input_mode, observation_dim=SIGMARL_NODE_DIM,
                                 pair_dim=SIGMARL_PAIR_DIM,
                                 features='sigmarl_v120_ego_route_and_neighbor_vertices')
            if self.route_waypoints:
                from .map_route_value import WAYPOINT_DIM, WAYPOINT_SLOTS, WAYPOINT_PREVIEW_STEPS
                compact_dimensions = (SIGMARL_NODE_DIM, SIGMARL_PAIR_DIM + WAYPOINT_DIM)
                self.contract.update(pair_dim=compact_dimensions[1], route_waypoints=dict(
                    version=1, source='observed_pose_and_public_directed_route_catalog',
                    capacity=WAYPOINT_SLOTS, preview_quarter_lengths=WAYPOINT_PREVIEW_STEPS,
                    frame='normalized_ego', padding='zero_with_per_route_validity',
                    fields='first_near,far_xy_and_valid_per_route,near_offsets_for_other_routes'))
        elif self.compact:
            from .compact_value import NODE_DIM, PAIR_DIM, HISTORY_SECONDS, LOOKAHEAD
            self.contract.update(input_mode='compact_v1', observation_dim=NODE_DIM,
                                 pair_dim=PAIR_DIM, history_seconds=HISTORY_SECONDS,
                                 feature_lookahead=LOOKAHEAD,
                                 intent='detached_normalized_TanhNormal_mode',
                                 motion='visible_identity_contiguous_finite_difference',
                                 features='body_route_motion_z_variance_v1')
            if self.map_routes:
                from .map_route_value import FEATURE_DIM, HORIZON
                self.contract.update(pair_dim=PAIR_DIM + FEATURE_DIM,
                                     map_route_features=dict(
                                         version=1, horizon=HORIZON,
                                         source='own_navigation_and_public_directed_route_catalog',
                                         fallback='observed_constant_velocity',
                                         fields='minimum_clearance,time_to_minimum,branch_hazard_fraction'))
        if parameters.safety_value_pooling == 'attention':
            self.contract['neighbor_pooling'] = dict(
                version=1, mode='masked_additive_attention',
                hidden_dim=min(32, parameters.safety_value_hidden_dim),
                inputs='own_node_and_observable_pair_encoding', initialization='uniform',
                pair_skip=True, empty_neighborhood='zero')
        if self.recurrent:
            self.contract['history'] = dict(version=1, type='own_value_gru',
                width=parameters.safety_value_hidden_dim, input='own_node_and_pooled_neighbors',
                reset='episode_or_ego_generation', bootstrap='current_carry_then_successor',
                training='full_rollout_sequences_zero_at_reset')
        if self.opinion_context_dim:
            self.contract['opinion_context'] = dict(
                version=1, dim=self.opinion_context_dim, availability=True,
                source='detached_causal_gru_risk_attention_z',
                successor='continuous_next_root_or_private_final_update')
        if parameters.road_safety_geometry == 'physical':
            self.contract['road_geometry'] = dict(version=1, mode='physical_union',
                scale=parameters.safety_road_scale, geometry='assets/maps/physical',
                clearance='signed_body_curb_separation')
        if parameters.dgppo_opinion_ramp:
            self.barrier_contract['opinion_ramp'] = 'same_linear_ramp_as_safety_weight'
        if parameters.reward_profile != "legacy":
            self.contract["reward_profile"] = parameters.reward_profile
        if parameters.reward_profile == "cbf_vehicle":
            self.contract["cbf_reward"] = dict(
                alpha=parameters.cbf_reward_alpha, normalizer=parameters.cbf_reward_normalizer,
                lookahead=parameters.cbf_reward_lookahead, weight=parameters.cbf_reward_vehicle_weight,
                circle_count=parameters.vehicle_circle_count,
                clearance_buffer=parameters.vehicle_clearance_buffer)
        from .vehicle_geometry import geometry_contract
        footprint = geometry_contract(parameters)
        if footprint is not None:
            self.contract.update(vehicle_geometry=footprint, heads="pair_clearance,road,collision")
        if parameters.control_rate_limits:
            self.contract["actuator"] = dict(acceleration=parameters.control_max_acceleration,
                deceleration=parameters.control_max_deceleration,
                steering_rate=parameters.control_max_steering_rate)
            self.barrier_contract["control_continuity_weight"] = parameters.control_continuity_weight
        if self.independent_geometry:
            self.contract.update(target='max_lambda_own_constraint', heads='pair_clearance,road',
                                 label_gap=parameters.safety_value_label_gap,
                                 label_transform='signed_gap_then_clip_minus1_plus1',
                                 reserved_collision_slot='invalid_zero_no_trainable_head')
            self.loss_contract['sequence_batches'] = 'exact_mixed_sources_no_replacement'
        if self.pair_window_steps:
            self.contract.update(target='observed_pair_peak', heads='pair_clearance',
                                 horizon_steps=self.pair_window_steps, gamma=None, gae_lambda=None,
                                 label_transform='clip_minus1_plus1',
                                 reserved_local_slots='invalid_road_and_collision')
            self.loss_contract.update(bootstrap=None,
                                      sequence_batches='exact_mixed_sources_no_replacement')
            if self.pair_window_lower_bound:
                self.loss_contract['incomplete_positive'] = 'one_sided_mse_within_positive_group'
        if self.pair_observed_steps:
            target = 'observed_pair_first_entry' if self.pair_entry_steps else 'observed_pair_future_clearance'
            self.contract.update(target=target, heads='pair_clearance',
                                 horizon_steps=self.pair_observed_steps, gamma=None, gae_lambda=None,
                                 label_transform='scaled_signed_clearance',
                                 reserved_local_slots='invalid_road_and_collision')
            self.loss_contract.update(bootstrap=None,
                                      sequence_batches=('exact_mixed_sources_no_replacement' if self.stratified_mse
                                                        else 'shuffled_sequences_no_replacement'))
        if self.pair_entry_steps:
            self.loss_contract.update(sequence_batches='whole_history_paired_first_entry',
                                      preceding_steps=PAIR_ENTRY_PRECEDING_STEPS, positive_negative_ratio=[1, 1])
        if self.pair_peak_steps:
            self.contract.update(target='observed_pair_successor_peak',
                                 truncated_positive='max_risk_observed_before_cut')
        if self.train_road_head or self.road_control is not None:
            self.contract['road_head'] = dict(
                target='observed_road_successor_peak', horizon_steps=self.pair_peak_steps,
                margin=parameters.safety_boundary_margin, scale=parameters.safety_road_scale,
                truncated_positive='max_risk_observed_before_cut')
        if self.road_control is not None:
            self.barrier_contract['road_head_active'] = self.road_control
        if self.pair_dgppo_lambda:
            self.contract.update(target='max_lambda_own_pair', heads='pair_clearance',
                                 label_transform='scaled_signed_clearance',
                                 reserved_local_slots='invalid_road_and_collision')
            self.loss_contract.update(sample_horizon_steps=PAIR_PEAK_HORIZON_STEPS)
        if self.pair_peak_sampling:
            self.loss_contract.update(sequence_batches='whole_history_peak_pair_anchors',
                                      pair_event_ratio=list(PAIR_PEAK_SAMPLE_RATIO),
                                      preceding_steps=PAIR_ENTRY_PRECEDING_STEPS,
                                      near_margin_m=PAIR_EVENT_NEAR_MARGIN_M)
        if self.pair_opposing_hard_negatives:
            self.loss_contract['opposing_hard_negatives'] = dict(
                safe_window_seconds=PAIR_OPPOSING_WINDOW_SECONDS,
                heading_difference_min_deg=PAIR_OPPOSING_HEADING_DEG,
                starting_clearance_tolerance_m=PAIR_EVENT_NEAR_MARGIN_M,
                independent_safe_priority_fraction=PAIR_OPPOSING_HARD_NEGATIVE_FRACTION,
            )
        if self.pair_event_sampling:
            self.loss_contract.update(sequence_batches='whole_history_sampled_pair_anchors',
                                      pair_event_ratio=[1, 1, 2], near_margin_m=PAIR_EVENT_NEAR_MARGIN_M,
                                      anchors_per_unordered_event_per_class=1)
        self.last_load_info = "disabled" if not self.enabled else "fresh shadow Value"
        if parameters.is_using_action_envelope_training:
            self.barrier_contract['action_envelope'] = dict(
                version=1, mode='detached_sampled_action_advantage',
                horizon=parameters.action_envelope_horizon, substep=parameters.action_envelope_substep,
                weight=parameters.action_envelope_weight, scale_m=parameters.action_envelope_scale,
                cap=parameters.action_envelope_cap, ramp_batches=parameters.action_envelope_ramp_batches,
                margin_m=.005, neighbor_hypothesis='opinion_conditioned_bicycle',
                physical_constraints=('fixed_DGPPO_unchanged' if parameters.is_using_safety_constraint
                                      else 'disabled_shadow_value_only'))
            if parameters.action_envelope_task_mode == 'gated':
                self.barrier_contract['action_envelope'].update(
                    task_mode='gated', gate='positive_task_only_on_predicted_entry_from_clear_pair',
                    gate_ramp='same_actor_batch_ramp_as_cost', current_contact='retain_task_signal')
        if not self.enabled:
            return
        with isolated_rng({"seed": int(parameters.seed or 0) ^ 0x38564E45}):
            self.model = PairSafetyValue(observation_dim, parameters.safety_value_hidden_dim,
                                        self.opinion_context_dim, compact=self.compact,
                                        pooling=parameters.safety_value_pooling,
                                        recurrent=self.recurrent,
                                        map_routes=self.map_routes,
                                        compact_dimensions=compact_dimensions,
                                        include_collision=not (self.independent_geometry or
                                                               self.pair_only)).to(parameters.device)
        if self.train_road_head:
            self.model.requires_grad_(False)
            self.model.local_head.requires_grad_(True)
        elif self.pair_only:
            self.model.local_head.requires_grad_(False)
        if self.frozen_for_actor:
            self.model.requires_grad_(False).eval()
            self.barrier_contract.update(value_frozen=True, actor_warmup='none_frozen_value')
            if getattr(parameters, "safety_value_frozen_checkpoint", None):
                self.barrier_contract.update(actor_warmup='task_ppo_only', ramp_counter='actor_rollouts')
        elif parameters.safety_value_actor_refresh:
            self.barrier_contract.update(value_frozen=False, actor_warmup='none_pretrained_value',
                                         value_update='post_ppo_fit_on_pre_ppo_deterministic_rollout')
        self.target = None if self.dgppo else copy.deepcopy(self.model).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=parameters.safety_value_lr)
        self.generator = torch.Generator(device="cpu").manual_seed(int(parameters.seed or 0) ^ 0x38564F50)

    def state(self, td):
        from .vehicle_geometry import geometry_options
        state = value_state(td, self.observation_key, self.parameters.safety_safe_distance,
                           local_sensing_range=self.parameters.nod_sensing_range if self.dgppo else None,
                           geometry=geometry_options(self.parameters),
                           opinion_context_dim=self.opinion_context_dim,
                           clip_pair_clearance=not (self.pair_observed_steps or self.pair_dgppo_lambda))
        if self.input_mode == 'sigmarl_v120':
            info = td.get(('agents', 'info'))
            state['node'] = info.get('sigmarl_value_node').detach()
            pair = info.get('sigmarl_value_pair').detach()
            if self.route_waypoints:
                pair = torch.cat((pair, info.get('sigmarl_value_route_waypoints').detach()), -1)
            state['pair'] = torch.where(state['mask'].unsqueeze(-1), pair, 0.)
        elif self.compact:
            from .compact_value import compact_state
            state = compact_state(td, state, self.parameters)
        if self.recurrent and len(td.batch_size) == 2:
            generation = state['ego_gen'][..., 0]
            reset = torch.ones_like(generation, dtype=torch.bool)
            reset[:, 1:] = generation[:, 1:] != generation[:, :-1]
            done = td.get(('next', 'done'), default=None)
            if done is not None:
                terminal = done.bool().reshape(*td.batch_size, -1).any(-1)
                reset[:, 1:] |= terminal[:, :-1, None]
            state['recurrent_reset'] = reset
        if self.independent_geometry:
            state['physical_g'] = state['g'].clone()
            state['g'] = geometry_labels(state['g'], self.parameters.safety_value_label_gap)
            state['valid'] = state['valid'].clone()
            state['valid'][..., -1] = False
        if self.train_road_head:
            state['valid'] = torch.zeros_like(state['valid'])
            state['valid'][..., -2] = True
        elif self.pair_only:
            state['valid'] = state['valid'].clone()
            state['valid'][..., -1] = False
            if not self.road_control:
                state['valid'][..., -2] = False
        return state

    def transition_values(self, current, following, done):
        return self.model.transition_values(current, following, done)

    @torch.no_grad()
    def predict(self, td):
        state = self.state(td)
        return self.model(state), state["valid"]

    def train_on_rollout(self, td):
        if not self.enabled:
            return {}
        if self.frozen_for_actor:
            return {"enabled": 1.0, "training_frozen": 1.0}
        p = self.parameters
        if p.safety_value_lr_min is not None:
            # Count collected rollouts even when no eligible collision window is fitted.
            decay_step = self.rollouts + 1 - p.safety_value_lr_hold_rollouts
            progress = min(1., max(0., decay_step / p.safety_value_lr_decay_rollouts))
            fraction = 0.5 * (1. + math.cos(math.pi * progress))
            lr = p.safety_value_lr_min + (p.safety_value_lr - p.safety_value_lr_min) * fraction
            for group in self.optimizer.param_groups:
                group['lr'] = lr
        current, following = self.state(td), self.state(td.get("next"))
        done = td.get(("next", "done"))
        gamma = self.parameters.safety_value_gamma
        floor_metrics = {}
        if self.independent_geometry:
            # Include terminal successor contacts before respawn, not only roots.
            raw = following['physical_g']
            contacts = raw[..., -1] > 0
            n = raw.shape[-1] - 2
            others = ~torch.eye(n, device=raw.device, dtype=torch.bool)
            covered = ((raw[..., :-2] > 0) & others).any(-1) | (raw[..., -2] > 0)
            visible = ((raw[..., :-2] > 0) & following['valid'][..., :-2]).any(-1) | (raw[..., -2] > 0)
            floor_metrics.update(collision_head_enabled=0.,
                                physical_contact_count=float(contacts.sum()),
                                physical_contact_geometry_uncovered_count=float((contacts & ~covered).sum()),
                                physical_contact_unobservable_count=float((contacts & covered & ~visible).sum()))
        window_observed = window_valid = None
        next_value = None
        lower_bound_mask = None
        with torch.no_grad():
            if self.pair_peak_sampling or self.train_road_head:
                sample_peak, sample_valid, first_hit, links, sample_steps = pair_peak_targets(
                    current, following, done, PAIR_PEAK_HORIZON_STEPS)
            if self.pair_peak_steps:
                before = self.model(current)
                y, valid, steps = sample_peak, sample_valid, sample_steps
                observed = y
                head = 'road' if self.train_road_head else 'pair'
                floor_metrics[f'{head}_peak_seconds'] = self.pair_peak_steps * self.parameters.dt
                floor_metrics[f'{head}_peak_truncated_positive_count'] = float(
                    (valid & (steps < self.pair_peak_steps)).sum())
            elif self.pair_entry_steps:
                before = self.model(current)
                y, valid, first_hit, links = pair_first_entry_targets(current, following, done, self.pair_entry_steps)
                observed = y
                timeline = torch.arange(y.shape[1], device=y.device)[None, :, None, None]
                steps = torch.where(first_hit >= 0, first_hit - timeline + 1, valid.long() * self.pair_entry_steps)
                floor_metrics['pair_entry_seconds'] = self.pair_entry_steps * self.parameters.dt
            elif self.pair_future_steps:
                before = self.model(current)
                y, valid = pair_future_targets(current, following, done, self.pair_future_steps)
                observed = y
                steps = valid.long() * self.pair_future_steps
                floor_metrics['pair_future_seconds'] = self.pair_future_steps * self.parameters.dt
            elif self.pair_window_steps:
                before = self.model(current)
                y, valid, steps, incomplete, incomplete_positive = pair_window_targets(
                    current, following, done, self.pair_window_steps)
                observed = y
                floor_metrics.update(
                    pair_window_seconds=self.pair_window_steps * self.parameters.dt,
                    pair_incomplete_window_count=float(incomplete.sum()),
                    pair_incomplete_window_observed_positive_count=float(incomplete_positive.sum()),
                )
                if self.pair_window_lower_bound:
                    lower_bound_mask = incomplete_positive
                    floor_metrics.update(
                        pair_lower_bound_samples=float(lower_bound_mask.sum()),
                        pair_lower_bound_early_warning_samples=float(
                            (lower_bound_mask & (current["g"] <= 0)).sum()),
                    )
            elif self.recurrent:
                before, next_value = self.transition_values(current, following, done)
            else:
                before = self.model(current)
                next_value = (self.model if self.dgppo else self.target)(following)
            if self.dgppo and (not self.pair_only or self.pair_dgppo_lambda):
                from .dgppo import dgppo_targets
                y, valid, observed, steps = dgppo_targets(
                    current, following, next_value, done, gamma, self.parameters.dgppo_lambda,
                    independent=self.independent_geometry or self.pair_dgppo_lambda)
                if self.observed_floor_steps:
                    floor, window_steps = observed_risk_window(
                        current, following, valid, done, gamma, self.observed_floor_steps)
                    window_observed = torch.maximum(current["g"], floor)
                    # A positive observation is conclusive within this horizon;
                    # an incomplete all-safe window is not a negative example.
                    window_valid = valid & ((window_observed > 0)
                                            | (window_steps >= self.observed_floor_steps))
                    raised = (floor > 0) & (floor > y)
                    for name, selection in VALUE_HEADS:
                        floor_metrics[name + "_floor_raised_count"] = float(raised[..., selection].sum())
                        floor_metrics[name + "_floor_sign_corrected_count"] = float(
                            (raised & (y <= 0))[..., selection].sum())
                    y = torch.where(raised, floor, y)
            elif not self.pair_only:
                y, valid, observed, steps = discounted_max_targets(
                    current, following, next_value, done, gamma)
        if not all(torch.isfinite(x).all() for x in (current["pair"], current["node"], y, before)):
            raise ValueError("Non-finite Stage-8A Safety State Value data")
        metrics = {"shadow_only": 1., "actor_updates": 0., "valid_samples": float(valid.sum()),
                   "invalid_ratio": float((~valid).float().mean()), "optimizer_updates": 0.,
                   "learning_rate": float(self.optimizer.param_groups[0]['lr'])}
        metrics.update(floor_metrics)
        # All reported errors use pre-fit predictions. Observed suffix max is
        # a finite-window diagnostic, not ground truth for the infinite future.
        metrics.update(value_head_metrics(before, y, observed, current["g"], valid, self.metric_heads))
        if self.pair_window_steps:
            already_unsafe = valid & (current["g"] > 0)
            count = already_unsafe.sum()
            metrics["pair_current_unsafe_count"] = float(count)
            metrics["pair_current_unsafe_recall"] = float(
                (already_unsafe & (before > 0)).sum() / count.clamp_min(1))
        if window_observed is not None:
            metrics["window_seconds"] = self.observed_floor_steps * self.parameters.dt
            metrics.update({"window_" + k: v for k, v in value_head_metrics(
                before, y, window_observed, current["g"], window_valid).items()})
        # Ordinary lanes never use stored starts, including after auto-reset.
        # These are pre-fit training diagnostics, not a held-out test set.
        normal = td.get("safety_normal_env", default=None)
        if self.stratified_mse and normal is None:
            raise ValueError("Stratified Value loss requires independent sampler start-source masks")
        if normal is not None and (not self.pair_observed_steps or self.stratified_mse or self.train_road_head):
            for name, selection in (("normal", normal), ("challenge", ~normal)):
                group_valid = valid & selection[..., None, None]
                metrics.update({name + "_" + k: v for k, v in value_head_metrics(
                    before, y, observed, current["g"], group_valid, self.metric_heads).items()})
                if window_observed is not None:
                    metrics.update({name + "_window_" + k: v for k, v in value_head_metrics(
                        before, y, window_observed, current["g"],
                        window_valid & selection[..., None, None]).items()})
        positive_weights = positive_class_weights(y, valid, self.parameters.safety_value_positive_weight_cap)
        balanced = self.parameters.safety_value_loss_mode == "balanced"
        metrics["balanced_loss"] = float(balanced)
        metrics["grouped_mse"] = float(self.grouped_mse)
        metrics["stratified_mse"] = float(self.stratified_mse)
        if self.dgppo and (not self.pair_only or self.pair_dgppo_lambda):
            metrics["dgppo_target"] = 1.
        for head, weight in zip(VALUE_HEADS, positive_weights):
            if head in self.metric_heads:
                metrics[head[0] + "_positive_class_weight"] = weight if balanced else 1.
        if valid.any():
            metrics.update(value_mean=float(before[valid].mean()),
                           value_zero_ratio=float((before[valid].abs() < 1e-3).float().mean()),
                           prefit_target_mae=float((before[valid] - y[valid]).abs().mean()),
                           observed_steps_mean=float(steps[valid].float().mean()))
            if next_value is not None:
                metrics["next_value_delta_abs"] = float((next_value - before)[valid].abs().mean())
            if self.train_road_head:
                metrics['road_peak_mae'] = metrics['prefit_target_mae']
                metrics['road_persistence_mae'] = float((current['g'][valid] - y[valid]).abs().mean())
            elif self.pair_observed_steps:
                scale = self.parameters.vehicle_risk_scale
                metrics['pair_future_mae_m'] = metrics['prefit_target_mae'] * scale
                metrics['pair_persistence_mae_m'] = float((current['g'][valid] - y[valid]).abs().mean()) * scale
        fit_valid = valid if lower_bound_mask is None else valid | lower_bound_mask
        if self.pair_window_lower_bound:
            metrics['fit_samples'] = float(fit_valid.sum())
        if self.recurrent:
            # Shuffle whole environments, retaining every temporal dependency.
            # 512 nominal frames / 128 steps = four full trajectories per batch.
            batch, target, masks = current, y, fit_valid
            batch_size = max(1, self.parameters.safety_value_minibatch_size // td.shape[1])
        else:
            batch = {k: v.flatten(0, 1) for k, v in current.items()}
            target, masks = y.flatten(0, 1), fit_valid.flatten(0, 1)
            batch_size = self.parameters.safety_value_minibatch_size
        metrics['recurrent_sequence_training'] = float(self.recurrent)
        use_event_batches = False
        fitted_pairs = fitted_early = fitted_near = 0
        peak_counts = [0, 0, 0]
        opposing_near_safe = None
        opposing_fit_count = 0
        if self.pair_peak_sampling:
            # The v19 window selects frames. The multi-step target supplies their regression labels.
            near_margin = PAIR_EVENT_NEAR_MARGIN_M / p.vehicle_risk_scale
            peak_pools = peak_pair_samples(current, following, done, sample_peak, sample_valid & valid,
                first_hit, links, near_margin, self.generator)
            for name, pool in zip(('warning', 'matched_safe', 'near_safe', 'ordinary_safe'), peak_pools):
                metrics[f'pair_peak_available_{name}'] = float(len(pool))
            if self.pair_opposing_hard_negatives:
                yaw = td.get(('agents', 'info', 'nod_world_yaw')).reshape(current['g'].shape[:-1])
                opposing_near_safe = matched_opposing_safe_anchors(
                    current, following, done, y, peak_pools[0], peak_pools[2], yaw,
                    math.ceil(PAIR_OPPOSING_WINDOW_SECONDS / p.dt), near_margin).cpu()
                metrics['pair_peak_available_opposing_hard_negative'] = float(opposing_near_safe.sum())
        if self.pair_entry_steps:
            paired, candidates = paired_first_entry_events(
                current, valid, first_hit, links, PAIR_ENTRY_PRECEDING_STEPS, self.generator)
            selected_examples = sum(len(event) for event in paired)
            metrics.update(pair_entry_candidate_events=float(candidates), pair_entry_paired_events=float(len(paired)),
                           pair_entry_fit_positive=float(selected_examples // 2),
                           pair_entry_fit_negative=float(selected_examples // 2))
        if self.pair_event_sampling:
            positive, close_safe, ordinary, early_mask, close_mask = future_pair_sample_pools(
                current, y, valid, done, PAIR_EVENT_NEAR_MARGIN_M / self.parameters.vehicle_risk_scale,
                self.generator)
            use_event_batches = len(positive) > 0 and len(ordinary) >= 2
            metrics.update(pair_early_events=float(len(positive)), pair_near_safe_events=float(len(close_safe)),
                           pair_event_fallback_rollout=float(not use_event_batches))
        losses = []
        for _ in range(self.parameters.safety_value_num_epochs):
            if self.pair_peak_sampling:
                if not len(peak_pools[0]):
                    break
                selected = sample_peak_pair_anchors(
                    peak_pools, self.generator, opposing_near_safe=opposing_near_safe)
                for index, pool in enumerate(selected):
                    peak_counts[index] += len(pool)
                if opposing_near_safe is not None:
                    opposing_fit_count += int(opposing_near_safe[tuple(selected[2].T)].sum())
                num_batches = min(len(selected[0]), math.ceil(target.shape[0] / batch_size))
                chunks = [pool.tensor_split(num_batches) for pool in selected]
                batches = ((None, torch.cat(parts)) for parts in zip(*chunks))
            elif self.pair_entry_steps:
                if not paired:
                    break
                order = torch.randperm(len(paired), generator=self.generator).tolist()
                num_batches = min(len(paired), math.ceil(target.shape[0] / batch_size))
                chunk_size = math.ceil(len(paired) / num_batches)
                batches = ((None, torch.cat([paired[i] for i in order[start:start + chunk_size]]))
                           for start in range(0, len(paired), chunk_size))
            elif use_event_batches:
                selected = future_pair_fit_batches(positive, close_safe, ordinary,
                    math.ceil(target.shape[0] / batch_size), self.generator)
                batches = ((None, anchors) for anchors in selected)
            else:
                if self.stratified_mse and (self.independent_geometry or self.pair_only):
                    sequence_batches = stratified_sequence_batches(normal, batch_size, self.generator)
                else:
                    order = torch.randperm(target.shape[0], generator=self.generator)
                    sequence_batches = order.split(batch_size)
                batches = ((ids, None) for ids in sequence_batches)
            for ids, anchors in batches:
                if anchors is None:
                    ids = ids.to(target.device)
                    mask = masks[ids]
                else:
                    env, frame, ego, other = anchors.to(target.device).unbind(1)
                    ids, local_env = env.unique(return_inverse=True)
                    mask = torch.zeros_like(masks[ids])
                    mask[local_env, frame, ego, other] = True
                if not mask.any():
                    continue
                if self.pair_event_sampling:
                    fitted_pairs += int(mask.sum())
                    fitted_early += int(early_mask[ids][mask].sum())
                    fitted_near += int(close_mask[ids][mask].sum())
                pred = self.model({k: v[ids] for k, v in batch.items()})
                if self.grouped_mse:
                    selected_normal = (normal[ids] if self.recurrent else normal.flatten(0, 1)[ids]) if self.stratified_mse else None
                    selected_bounds = (lower_bound_mask[ids].flatten(0, 1)
                                       if lower_bound_mask is not None else None)
                    if self.recurrent:
                        pred = pred.flatten(0, 1)
                        selected_target, mask = target[ids].flatten(0, 1), mask.flatten(0, 1)
                        if selected_normal is not None:
                            selected_normal = selected_normal.flatten(0, 1)
                    else:
                        selected_target = target[ids]
                    loss = grouped_value_mse(pred, selected_target, mask,
                        self.parameters.safety_value_positive_loss_fraction,
                        normal=selected_normal,
                        normal_fraction=self.normal_fraction if self.stratified_mse else .75,
                        lower_bound_mask=selected_bounds)
                elif self.dgppo:
                    loss = 0.5 * F.mse_loss(pred[mask], target[ids][mask])
                else:
                    loss = (balanced_value_loss(pred, target[ids], mask, positive_weights,
                                                self.parameters.safety_value_underestimate_weight)
                            if balanced else F.smooth_l1_loss(pred[mask], target[ids][mask]))
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
                self.optimizer.step()
                self.updates += 1
                losses.append(float(loss.detach()))
        if self.pair_event_sampling:
            metrics.update(pair_event_fit_samples=float(fitted_pairs), pair_event_fit_early=float(fitted_early),
                           pair_event_fit_near_safe=float(fitted_near),
                           pair_event_fit_early_fraction=fitted_early / max(1, fitted_pairs))
        if self.pair_peak_sampling:
            total = sum(peak_counts)
            for name, count in zip(('warning', 'matched_safe', 'independent_safe'), peak_counts):
                metrics[f'pair_peak_fit_{name}'] = float(count)
                metrics[f'pair_peak_fit_{name}_fraction'] = count / max(1, total)
            metrics['pair_peak_fit_conflict_fraction'] = sum(peak_counts[:2]) / max(1, total)
            if opposing_near_safe is not None:
                metrics['pair_peak_fit_opposing_hard_negative'] = float(opposing_fit_count)
                metrics['pair_peak_fit_opposing_hard_negative_fraction'] = opposing_fit_count / max(1, peak_counts[2])
        self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            if self.stratified_mse:
                after = self.model(current)
                for name, selection in (("normal", normal), ("challenge", ~normal)):
                    metrics.update({"postfit_" + name + "_" + k: v
                        for k, v in value_head_metrics(after, y, observed, current['g'],
                            valid & selection[..., None, None], self.metric_heads).items()})
            for dest, src in zip(self.target.parameters() if self.target is not None else [], self.model.parameters()):
                dest.lerp_(src, self.parameters.safety_value_target_tau)
        self.rollouts += 1
        if losses:
            self.barrier_fit_batches += 1
        self.frames += td.numel()
        metrics.update(optimizer_updates=float(len(losses)), training_loss=float(np.mean(losses)) if losses else 0.,
                       deterministic_frames=float(td.numel()), total_deterministic_frames=float(self.frames))
        return metrics

    def checkpoint_state(self):
        if not self.enabled:
            return None
        return dict(contract=self.contract, loss_contract=self.loss_contract,
                    model=self.model.state_dict(), target=self.target.state_dict() if self.target is not None else None,
                    optimizer=self.optimizer.state_dict(), updates=self.updates, rollouts=self.rollouts,
                    frames=self.frames, generator=self.generator.get_state(), sampler_state=self.sampler_state,
                    start_buffer_state=self.start_buffer_state,
                    barrier_contract=self.barrier_contract, barrier_fit_batches=self.barrier_fit_batches)

    def load_if_available(self, path, *, load_optimizer=False, continue_sampler=False,
                          expand_waypoints=False):
        if not self.enabled:
            return False
        if not Path(path).is_file():
            self.last_load_info = "missing sidecar; fresh shadow Value (no safety control)"
            print("[INFO] Safety Value:", self.last_load_info)
            return False
        checkpoint = torch.load(path, map_location=self.parameters.device)
        source_contract = checkpoint.get('contract')
        road_transfer = (self.train_road_head and not load_optimizer
                         and source_contract == {k: v for k, v in self.contract.items() if k != 'road_head'})
        expanded = False
        if checkpoint.get('contract') != self.contract and expand_waypoints and self.route_waypoints:
            from .compact_value import SIGMARL_PAIR_DIM
            base_contract = dict(self.contract, pair_dim=SIGMARL_PAIR_DIM)
            del base_contract['route_waypoints']
            if checkpoint.get('contract') == base_contract and not load_optimizer:
                weights = checkpoint['model']['edge.0.weight']
                checkpoint['model']['edge.0.weight'] = F.pad(
                    weights, (0, self.contract['pair_dim'] - SIGMARL_PAIR_DIM))
                expanded = True
        if source_contract != self.contract and not (expanded or road_transfer):
            self.last_load_info = "incompatible State Value contract; fresh shadow Value (old Q is not migrated)"
            print("[WARN] Safety Value:", self.last_load_info)
            return False
        self.model.load_state_dict(checkpoint["model"])
        if self.target is not None:
            self.target.load_state_dict(checkpoint["target"])
        self.updates, self.rollouts, self.frames = (checkpoint[k] for k in ("updates", "rollouts", "frames"))
        loss_changed = checkpoint.get("loss_contract", {"mode": "legacy"}) != self.loss_contract
        barrier_changed = checkpoint.get('barrier_contract') != self.barrier_contract
        self.barrier_fit_batches = (checkpoint.get('barrier_fit_batches', 0)
                                   if load_optimizer and not barrier_changed and not loss_changed else 0)
        if not load_optimizer and self.parameters.dgppo_opinion_ramp:
            # Testing HUD must describe the scored bundle's alpha schedule.
            # The explicit fine-tuning initializer resets this counter later.
            self.barrier_fit_batches = checkpoint.get('barrier_fit_batches', 0)
        if load_optimizer:
            if not loss_changed:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
            else:
                # Retain compatible Value/target weights; old Adam moments were
                # fitted with another loss. Do not silently reuse them.
                self.optimizer.state.clear()
            self.generator.set_state(checkpoint["generator"].cpu())
        if (load_optimizer or continue_sampler) and not road_transfer:
            self.sampler_state = checkpoint["sampler_state"]
            self.start_buffer_state = checkpoint.get("start_buffer_state")
        self.last_load_info = "loaded shadow Value; not used for action selection"
        if road_transfer:
            self.last_load_info += '; v19 pair weights fixed, fitting the road head with fresh Adam and sampling'
        if expanded:
            self.last_load_info += '; initialized new waypoint weights to zero with fresh Adam'
        if load_optimizer and loss_changed:
            self.last_load_info += "; optimizer reset after loss contract change"
        if load_optimizer and (barrier_changed or loss_changed) and self.parameters.safety_control_mode in {'barrier_fixed', 'barrier_opinion', 'dgppo'}:
            self.last_load_info += "; barrier starts fresh warmup (Value weights retained)"
        print("[INFO] Safety Value:", self.last_load_info)
        return True


class DeterministicSafetySampler:
    """Separate environment, policy copy, NOD state and persistent RNG stream.

    Each batch starts fresh, after syncing policy/NOD weights. Thus no histories
    generated with old opinion weights are carried into a new batch or resume.
    """

    def __init__(self, parameters, policy, nod_manager, manager):
        from torchrl.envs import RewardSum
        from torchrl.envs.libs.vmas import VmasEnv
        from scenarios.road_traffic import ScenarioRoadTraffic
        from utilities.helper_training import TransformedEnvCustom
        from .trainer import NODOpinionManager
        from .policy import NODActorInputModule

        if parameters.is_using_prioritized_marl:
            raise ValueError("Stage 8A shadow sampling currently requires is_using_prioritized_marl=false")
        self.manager = manager
        self.source_policy, self.source_nod = policy, nod_manager
        with isolated_rng(manager.sampler_state):
            p = copy.deepcopy(parameters)
            p.is_using_deadlock_critic = False
            # Keep the original PPO/testing initial-state settings untouched.
            p.is_challenging_initial_state_buffer = False
            p.num_vmas_envs = parameters.safety_value_num_envs
            scenario = ScenarioRoadTraffic()
            scenario.parameters = p
            self.input_modes = {p.safety_value_input_mode, manager.input_mode}
            scenario.safety_value_input_modes = self.input_modes
            self.starts = SafetyStartBuffer(p) if p.safety_value_challenging_fraction else None
            if self.starts is not None:
                scenario.safety_start_buffer = self.starts
                restored = self.starts.load_state_dict(manager.start_buffer_state)
                if manager.start_buffer_state is not None and not restored:
                    print("[INFO] Safety Value: incompatible start buffer; collecting fresh starts")
            base = VmasEnv(scenario=scenario, num_envs=p.num_vmas_envs,
                           continuous_actions=True, max_steps=p.max_steps,
                           device=p.device, n_agents=p.n_agents)
            self.env = TransformedEnvCustom(base, RewardSum(
                in_keys=[base.reward_key], out_keys=[("agents", "episode_reward")]))
            self.nod = NODOpinionManager(p)
            scenario.nod_manager = self.nod
            self.policy = copy.deepcopy(policy)
            for module in self.policy.modules():
                if isinstance(module, NODActorInputModule):
                    object.__setattr__(module, "_nod_manager_ref", weakref.ref(self.nod))
            self.policy.requires_grad_(False)
        self.steps = parameters.safety_value_rollout_steps
        self.last_metrics = {}

    @torch.no_grad()
    def collect(self):
        from torchrl.envs.utils import ExplorationType, set_exploration_type
        with isolated_rng(self.manager.sampler_state), set_exploration_type(ExplorationType.MODE):
            self.policy.load_state_dict(self.source_policy.state_dict())
            self.nod.model.load_state_dict(self.source_nod.model.state_dict())
            self.nod.reset_online_state()
            start = time.monotonic()
            rollout = self.env.rollout(self.steps, self.policy, break_when_any_done=False)
            if self.manager.opinion_context_dim or 'compact_v1' in self.input_modes:
                from .value_context import prepare_value_successors
                prepare_value_successors(rollout, self.policy)
                if 'compact_v1' in self.input_modes:
                    from .compact_value import prepare_compact_intents
                    prepare_compact_intents(rollout, self.policy)
            self.last_metrics = {}
            if self.starts is not None:
                normal = (torch.arange(rollout.shape[0], device=rollout.device)
                          < self.starts.normal_envs)
                rollout.set("safety_normal_env", normal[:, None].expand(*rollout.batch_size))
                self.last_metrics.update(self.starts.update(rollout))
                active = rollout.get(("agents", "info", "safety_challenging_start"))
                self.last_metrics.update(challenging_start_frame_ratio=float(active.float().mean()),
                                         normal_env_count=float(normal.sum()),
                                         challenge_env_count=float((~normal).sum()))
                self.manager.start_buffer_state = self.starts.state_dict()
            return rollout, time.monotonic() - start

    def close(self):
        with isolated_rng(self.manager.sampler_state):
            self.env.close()
