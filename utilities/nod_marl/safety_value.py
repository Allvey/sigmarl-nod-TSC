"""Stage 8A: identity-aligned safety State Value, with no Actor loss.

Pair channels use world agent slots (not nearest-neighbor ranks). Generation
and visibility masks censor transitions; disappearing cars are never safe zeros.
The discounted max target is an approximation, not a safety certificate.
"""

import copy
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
                      normal_fraction=.75):
    """Average heads/signs, optionally reserve mass per start source within signs.

    Missing sources/classes use present samples only. Source balancing changes
    the fitting distribution; it is not an unbiased natural-risk estimator.
    """
    losses = []
    for _, selection in VALUE_HEADS:
        mask = valid[..., selection]
        if not mask.any():
            continue
        y = target[..., selection][mask].detach()
        errors = (prediction[..., selection][mask] - y).square()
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
def value_head_metrics(prediction, target, observed, current_g, valid):
    """Pre-fit diagnostics; observed-safe is only a finite-window proxy."""
    def mean(values):
        return float(values.float().mean()) if values.numel() else 0.

    result = {}
    for name, selection in VALUE_HEADS:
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
                opinion_context_dim=0):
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
        g_pair = ((geometry["buffer"] - clearance) / geometry["scale"]).clamp_min(-1)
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
                 pooling='mean', recurrent=False, include_collision=True):
        super().__init__()
        if pooling not in {'mean', 'attention'} or (pooling == 'attention' and not compact):
            raise ValueError('Attention pooling requires compact Value; pooling must be mean or attention')
        edge_dim = NOD_PAIR_FEATURE_DIM + (opinion_context_dim+1 if opinion_context_dim else 0)
        if compact:
            from .compact_value import NODE_DIM, PAIR_DIM
            edge_dim = PAIR_DIM
        self.edge = nn.Sequential(nn.Linear(edge_dim, width), nn.Tanh())
        self.node = nn.Sequential(nn.Linear(NODE_DIM if compact else observation_dim + 2, width), nn.Tanh())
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

    def recurrent_sequence(self, node, pooled, reset):
        if node.ndim != 4 or reset.shape != node.shape[:-1]:
            raise ValueError('Recurrent Value needs complete [env,time,agent] sequences and reset masks')
        hidden = node.new_zeros(node.shape[0], node.shape[2], node.shape[-1])
        history = []
        for t in range(node.shape[1]):
            hidden = torch.where(reset[:, t].unsqueeze(-1), 0., hidden)
            inputs = torch.cat((node[:, t], pooled[:, t]), -1)
            hidden = self.gru(inputs.flatten(0, 1), hidden.flatten(0, 1)).reshape_as(hidden)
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
        self.ttc_limit = p.nod_ttc_limit
        from .vehicle_geometry import geometry_options
        self.resolution_distance = geometry_options(p)["length"] / 2
        count = (max(1, round(p.safety_value_num_envs * p.safety_value_challenging_fraction))
                 if p.safety_value_challenging_fraction else 0)
        self.normal_envs = max(1, p.safety_value_num_envs - count)
        self.active = torch.zeros(p.safety_value_num_envs, device=p.device, dtype=torch.bool)
        self.pools = {name: InitialStateBuffer(buffer=torch.zeros(
            p.safety_value_start_buffer_size, p.n_agents, 9, device=p.device))
            for name in (("collision", "road", "resolved") if self.successful_interactions
                         else ("collision", "road"))}
        self.contract = dict(version=1, scenario=p.scenario_type, agents=p.n_agents,
                             dt=p.dt, lookback=self.lookback, capacity=p.safety_value_start_buffer_size,
                             scenario_probabilities=list(p.cpm_scenario_probabilities))
        if self.successful_interactions:
            self.contract.update(version=2, ttc_limit=self.ttc_limit,
                                 resolution_distance=self.resolution_distance,
                                 geometry=geometry_options(p),
                                 success_window_steps=self.lookback)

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
        self.parameters, self.observation_key = parameters, observation_key
        self.dgppo = parameters.safety_control_mode == "dgppo"
        self.compact = parameters.safety_value_input_mode == 'compact_v1'
        self.recurrent = parameters.safety_value_recurrent
        self.independent_geometry = parameters.safety_value_label_mode == "independent_geometry"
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
        if parameters.safety_training_mode == 'finetune':
            self.barrier_contract.update(safety_training_mode='finetune',
                                         actor_warmup=('frozen_until_value_fit_batches'
                                             if parameters.is_using_safety_constraint else 'none_shadow_only'),
                                         finetune_lr=parameters.safety_finetune_lr,
                                         target_kl=parameters.safety_finetune_target_kl)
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
        self.model = self.target = self.optimizer = None
        if self.compact:
            from .compact_value import NODE_DIM, PAIR_DIM, HISTORY_SECONDS, LOOKAHEAD
            self.contract.update(input_mode='compact_v1', observation_dim=NODE_DIM,
                                 pair_dim=PAIR_DIM, history_seconds=HISTORY_SECONDS,
                                 feature_lookahead=LOOKAHEAD,
                                 intent='detached_normalized_TanhNormal_mode',
                                 motion='visible_identity_contiguous_finite_difference',
                                 features='body_route_motion_z_variance_v1')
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
                                        include_collision=not self.independent_geometry).to(parameters.device)
        self.target = None if self.dgppo else copy.deepcopy(self.model).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=parameters.safety_value_lr)
        self.generator = torch.Generator(device="cpu").manual_seed(int(parameters.seed or 0) ^ 0x38564F50)

    def state(self, td):
        from .vehicle_geometry import geometry_options
        state = value_state(td, self.observation_key, self.parameters.safety_safe_distance,
                           local_sensing_range=self.parameters.nod_sensing_range if self.dgppo else None,
                           geometry=geometry_options(self.parameters),
                           opinion_context_dim=self.opinion_context_dim)
        if self.compact:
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
        with torch.no_grad():
            if self.recurrent:
                before, next_value = self.transition_values(current, following, done)
            else:
                before = self.model(current)
                next_value = (self.model if self.dgppo else self.target)(following)
            if self.dgppo:
                from .dgppo import dgppo_targets
                y, valid, observed, steps = dgppo_targets(
                    current, following, next_value, done, gamma, self.parameters.dgppo_lambda,
                    independent=self.independent_geometry)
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
            else:
                y, valid, observed, steps = discounted_max_targets(
                    current, following, next_value, done, gamma)
        if not all(torch.isfinite(x).all() for x in (current["pair"], current["node"], y, before)):
            raise ValueError("Non-finite Stage-8A Safety State Value data")
        metrics = {"shadow_only": 1., "actor_updates": 0., "valid_samples": float(valid.sum()),
                   "invalid_ratio": float((~valid).float().mean()), "optimizer_updates": 0.}
        metrics.update(floor_metrics)
        # All reported errors use pre-fit predictions. Observed suffix max is
        # a finite-window diagnostic, not ground truth for the infinite future.
        metrics.update(value_head_metrics(before, y, observed, current["g"], valid))
        if window_observed is not None:
            metrics["window_seconds"] = self.observed_floor_steps * self.parameters.dt
            metrics.update({"window_" + k: v for k, v in value_head_metrics(
                before, y, window_observed, current["g"], window_valid).items()})
        # Ordinary lanes never use stored starts, including after auto-reset.
        # These are pre-fit training diagnostics, not a held-out test set.
        normal = td.get("safety_normal_env", default=None)
        if self.stratified_mse and normal is None:
            raise ValueError("Stratified Value loss requires independent sampler start-source masks")
        if normal is not None:
            for name, selection in (("normal", normal), ("challenge", ~normal)):
                group_valid = valid & selection[..., None, None]
                metrics.update({name + "_" + k: v for k, v in value_head_metrics(
                    before, y, observed, current["g"], group_valid).items()})
                if window_observed is not None:
                    metrics.update({name + "_window_" + k: v for k, v in value_head_metrics(
                        before, y, window_observed, current["g"],
                        window_valid & selection[..., None, None]).items()})
        positive_weights = positive_class_weights(y, valid, self.parameters.safety_value_positive_weight_cap)
        balanced = self.parameters.safety_value_loss_mode == "balanced"
        metrics["balanced_loss"] = float(balanced)
        metrics["grouped_mse"] = float(self.grouped_mse)
        metrics["stratified_mse"] = float(self.stratified_mse)
        if self.dgppo:
            metrics["dgppo_target"] = 1.
        for (name, _), weight in zip(VALUE_HEADS, positive_weights):
            metrics[name + "_positive_class_weight"] = weight if balanced else 1.
        if valid.any():
            metrics.update(value_mean=float(before[valid].mean()),
                           value_zero_ratio=float((before[valid].abs() < 1e-3).float().mean()),
                           prefit_target_mae=float((before[valid] - y[valid]).abs().mean()),
                           observed_steps_mean=float(steps[valid].mean()),
                           next_value_delta_abs=float((next_value - before)[valid].abs().mean()))
        if self.recurrent:
            # Shuffle whole environments, retaining every temporal dependency.
            # 512 nominal frames / 128 steps = four full trajectories per batch.
            batch, target, masks = current, y, valid
            batch_size = max(1, self.parameters.safety_value_minibatch_size // td.shape[1])
        else:
            batch = {k: v.flatten(0, 1) for k, v in current.items()}
            target, masks = y.flatten(0, 1), valid.flatten(0, 1)
            batch_size = self.parameters.safety_value_minibatch_size
        metrics['recurrent_sequence_training'] = float(self.recurrent)
        losses = []
        for _ in range(self.parameters.safety_value_num_epochs):
            if self.independent_geometry:
                batches = stratified_sequence_batches(normal, batch_size, self.generator)
            else:
                order = torch.randperm(target.shape[0], generator=self.generator)
                batches = order.split(batch_size)
            for ids in batches:
                ids = ids.to(target.device)
                mask = masks[ids]
                if not mask.any():
                    continue
                pred = self.model({k: v[ids] for k, v in batch.items()})
                if self.grouped_mse:
                    selected_normal = (normal[ids] if self.recurrent else normal.flatten(0, 1)[ids]) if self.stratified_mse else None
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
                        normal_fraction=self.normal_fraction if self.stratified_mse else .75)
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
        self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            if self.stratified_mse:
                after = self.model(current)
                for name, selection in (("normal", normal), ("challenge", ~normal)):
                    metrics.update({"postfit_" + name + "_" + k: v
                        for k, v in value_head_metrics(after, y, observed, current['g'],
                            valid & selection[..., None, None]).items()})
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

    def load_if_available(self, path, *, load_optimizer=False, continue_sampler=False):
        if not self.enabled:
            return False
        if not Path(path).is_file():
            self.last_load_info = "missing sidecar; fresh shadow Value (no safety control)"
            print("[INFO] Safety Value:", self.last_load_info)
            return False
        checkpoint = torch.load(path, map_location=self.parameters.device)
        if checkpoint.get("contract") != self.contract:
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
        if load_optimizer or continue_sampler:
            self.sampler_state = checkpoint["sampler_state"]
            self.start_buffer_state = checkpoint.get("start_buffer_state")
        self.last_load_info = "loaded shadow Value; not used for action selection"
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
            if self.manager.opinion_context_dim or self.manager.compact:
                from .value_context import prepare_value_successors
                prepare_value_successors(rollout, self.policy)
                if self.manager.compact:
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
