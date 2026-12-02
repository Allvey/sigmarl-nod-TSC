"""Frozen, sampled-action geometry costs for on-policy Actor updates.

No projection/replacement, reward modification, future neighbor actions, or new
network. Cached opinions select conditional motion hypotheses, not certificates.
Physical DGPPO/Safety losses remain separate. All agents of the shared policy
receive their own locally observed directed-pair cost.
"""
import time

import torch

from .action_envelope import held_twist_rollout, circle_twist_kinematics
from .barrier import aligned_opinions
from .execution_envelope import BicycleExecution, aligned_path_clearance
from .opinion_envelope import batched_conditional_neighbors
from .vehicle_geometry import geometry_options, pair_clearance


@torch.no_grad()
def visible_pairs(positions, ids, sensing_range):
    n = positions.shape[-2]
    valid = (ids >= 0) & (ids < n)
    counts = torch.zeros(*positions.shape[:-1], n, dtype=torch.long, device=positions.device)
    counts.scatter_add_(-1, ids.clamp(0, n-1), valid.long())
    distance = (positions[..., :, None, :]-positions[..., None, :, :]).norm(dim=-1)
    return (counts > 0) & (distance <= sensing_range) & ~torch.eye(n, dtype=torch.bool, device=positions.device)


@torch.no_grad()
def observed_yaw_rates(info, visible, done, dt, previous=None):
    """Only consecutive local observations; respawn, gaps and teleports reset.

    Pair-specific visibility prevents a global agent slot from supplying unseen
    neighbor history. Carry the last pre-action frame across collector batches.
    """
    pos = info.get('nod_world_pos').detach()
    b, steps, n = pos.shape[:3]
    yaw = info.get('nod_world_yaw').detach().reshape(b, steps, n)
    generation = info.get('nod_ego_generation').reshape(b, steps, n)
    speed = info.get('nod_world_vel').detach().norm(dim=-1)
    current = dict(pos=pos, yaw=yaw, generation=generation, speed=speed, visible=visible, done=done)
    usable = previous is not None and previous['yaw'].shape == (b, n)
    shifted = {}
    for key, value in current.items():
        start = previous[key][:, None].to(value) if usable else value[:, :1]
        shifted[key] = torch.cat((start, value[:, :-1]), 1)
    angle = yaw-shifted['yaw']
    rate = torch.atan2(angle.sin(), angle.cos())/dt
    same = generation == shifted['generation']
    travel = dt*torch.maximum(speed, shifted['speed'])+.05
    continuous = (pos-shifted['pos']).norm(dim=-1) <= travel
    valid = (visible & shifted['visible'] & same[..., :, None] & same[..., None, :]
             & continuous[..., None, :] & ~shifted['done'][..., None, None])
    if not usable:
        valid[:, 0] = False
    rates = torch.where(valid, rate[..., None, :], torch.zeros_like(rate[..., None, :]))
    carry = {key: value[:, -1].clone() for key, value in current.items()}
    return rates, valid, carry


class ActionEnvelopeTraining:
    def __init__(self, parameters, scenario):
        self.p = parameters
        self.enabled = parameters.is_using_action_envelope_training
        self.previous = None
        self.actor_batches = 0
        if self.enabled:
            self.model = BicycleExecution.from_agent(scenario.world.agents[0], scenario.world)
            if any(BicycleExecution.from_agent(a, scenario.world) != self.model for a in scenario.world.agents[1:]):
                raise ValueError('Envelope training requires homogeneous vehicle dynamics')
            self.geometry = geometry_options(parameters)

    @torch.no_grad()
    def prepare(self, td, advantage_key, *, actor_active=True):
        p = self.p
        metrics = dict(envelope_enabled=float(self.enabled), envelope_active=0., envelope_weight=0.)
        if not self.enabled:
            return metrics
        started = time.perf_counter()
        if len(td.batch_size) != 2:
            raise ValueError('Envelope costs require ordered [environment,time] rollout batches')
        info = td.get(('agents', 'info'))
        pos = info.get('nod_world_pos').detach()
        b, steps, n = pos.shape[:3]
        size = b*steps
        yaw = info.get('nod_world_yaw').detach().reshape(size, n)
        vel = info.get('nod_world_vel').detach().reshape(size, n, 2)
        own_rate = info.get('action_envelope_yaw_rate').detach().reshape(size, n, 1)
        steer = info.get('action_envelope_control').detach().reshape(size, n, 2)[..., 1]
        action = td.get(('agents', 'action')).detach().reshape(size, n, 2)
        state = torch.cat((pos.reshape(size, n, 2), yaw[..., None]), -1)
        motion = torch.cat((vel, own_rate), -1)
        ids = info.get('nod_neighbor_indices').long()
        visible = visible_pairs(pos, ids, p.nod_sensing_range)
        done = td.get(('next', 'done'), default=None)
        done = (torch.zeros(b, steps, dtype=torch.bool, device=pos.device) if done is None
                else done.reshape(b, steps, -1).any(-1))
        rates, rate_valid, carry = observed_yaw_rates(info, visible, done, p.dt, self.previous)
        self.previous = carry
        rates = rates.reshape(size, n, n)
        generation = info.get('nod_ego_generation').reshape(size, n)
        flat = td.reshape(-1)
        context = flat.get(('agents', 'info', 'nod_actor_edge_context'), default=None)
        prototype = pos if context is None else context
        current = dict(g=prototype.new_zeros(size, n, n+2),
            valid=torch.ones(size, n, n+2, dtype=torch.bool, device=pos.device),
            other_gen=generation[:, None, :].expand(size, n, n))
        known, z = aligned_opinions(flat, current)
        rho = torch.where(known, (z+1)/2, torch.zeros_like(z)).to(pos)
        pairs = visible.reshape(size, n, n).nonzero(as_tuple=False)
        conditional_lower = pos.new_full((size, n, n), float('inf'))
        baseline_lower = conditional_lower.clone()
        initial_lower = conditional_lower.clone()
        applied_count = unreachable_count = contact_count = 0
        for chunk in pairs.split(p.action_envelope_chunk_size):
            if not len(chunk):
                continue
            frame, ego, neighbor = chunk.unbind(-1)
            other = state[frame, neighbor]
            initial_lower[frame, ego, neighbor] = pair_clearance(
                other[:, :2]-state[frame, ego, :2], state[frame, ego, 2], other[:, 2],
                self.geometry)-self.geometry['buffer']
            twists = torch.cat((vel[frame, neighbor], rates[frame, ego, neighbor, None]), -1)
            hypothesis = batched_conditional_neighbors(state[frame, ego], motion[frame, ego],
                action[frame, ego], steer[frame, ego], other, twists, rho[frame, ego, neighbor],
                self.geometry, self.model, horizon=p.action_envelope_horizon,
                substep=p.action_envelope_substep)
            path, times = hypothesis['ego_rollout']['path'], hypothesis['times']
            conditional_lower[frame, ego, neighbor] = aligned_path_clearance(
                path, hypothesis['path'], hypothesis['circle_acceleration_bound'], times, self.geometry)
            original = held_twist_rollout(other, twists, times)
            _, nv, _ = circle_twist_kinematics(other, twists, self.geometry)
            bound = (twists[:, 2].abs()[:, None]*nv.norm(dim=-1))[:, None, :].expand(
                -1, len(times)-1, -1)
            baseline_lower[frame, ego, neighbor] = aligned_path_clearance(path, original, bound, times, self.geometry)
            applied_count += int(hypothesis['applied'].sum())
            unreachable_count += int((hypothesis['reason'] == 3).sum())
            contact_count += int((hypothesis['reason'] == 2).sum())
        if torch.isnan(conditional_lower).any() or torch.isnan(baseline_lower).any():
            raise ValueError('Non-finite action envelope geometry')
        # Worst locally observed neighbor. Empty visible sets give exactly zero.
        violation = (.005-conditional_lower.amin(-1)).clamp_min(0).reshape(b, steps, n, 1)
        baseline_violation = (.005-baseline_lower.amin(-1)).clamp_min(0).reshape_as(violation)
        penalty = (violation/p.action_envelope_scale).clamp_max(p.action_envelope_cap)
        ramp = min(1., (self.actor_batches+1)/max(1, p.action_envelope_ramp_batches))
        weight = p.action_envelope_weight*ramp if actor_active else 0.
        advantage = td.get(advantage_key)
        if advantage.shape != penalty.shape:
            raise ValueError('Envelope cost and Actor advantage shapes differ')
        task_mode = getattr(p, 'action_envelope_task_mode', 'additive')
        # Current contact is independent of the action being selected. Do not
        # erase task rewards for escaping that existing violation. This mask
        # identifies entry from clear pairs, not existence of a safe alternative.
        entry = ((initial_lower > .005) & (conditional_lower < .005)).any(-1).reshape_as(violation)
        gate = entry & (task_mode == 'gated')
        gate_strength = ramp if actor_active else 0.
        suppression = gate_strength*gate.to(advantage.dtype)*advantage.clamp_min(0)
        adjusted = advantage-suppression-weight*penalty
        td.set(('agents', 'envelope_base_advantage'), advantage.detach().clone())
        td.set(('agents', 'envelope_violation_m'), violation)
        td.set(('agents', 'envelope_baseline_violation_m'), baseline_violation)
        td.set(('agents', 'envelope_penalty'), weight*penalty)
        td.set(('agents', 'envelope_task_suppression'), suppression)
        td.set(('agents', 'envelope_gate_mask'), gate)
        td.set(advantage_key, adjusted)
        visible_flat = visible.reshape(size, n, n)
        def masked_mean(values, mask):
            return float(values[mask].float().mean()) if mask.any() else 0.
        metrics.update(envelope_active=float(bool(weight and (penalty > 0).any())),
            envelope_weight=weight, envelope_ramp=ramp, envelope_pairs=float(len(pairs)),
            envelope_valid_opinions=float((known & visible_flat).sum()),
            envelope_hypotheses_applied=float(applied_count), envelope_unreachable=float(unreachable_count),
            envelope_initial_contact=float(contact_count),
            envelope_yaw_history_valid_ratio=float(rate_valid[visible].float().mean()) if visible.any() else 0.,
            envelope_rho_mean=float(rho[visible_flat].mean()) if visible.any() else 0.,
            envelope_violation_rate=float((violation > 0).float().mean()),
            envelope_violation_mean_m=float(violation.mean()),
            envelope_baseline_violation_mean_m=float(baseline_violation.mean()),
            envelope_opinion_violation_delta_m=float((violation-baseline_violation).mean()),
            envelope_penalty_mean=float((weight*penalty).mean()),
            envelope_penalty_max=float((weight*penalty).max()),
            envelope_task_gated=float(task_mode == 'gated'),
            envelope_gate_strength=gate_strength if task_mode == 'gated' else 0.,
            envelope_gate_count=float(gate.sum()),
            envelope_initial_violation_pairs=float(((initial_lower <= .005) & visible_flat).sum()),
            envelope_task_suppression_mean=float(suppression.mean()),
            envelope_advantage_delta_abs=float((adjusted-advantage).abs().mean()),
            envelope_violating_positive_advantage_before_rate=masked_mean(advantage > 0, violation > 0),
            envelope_violating_positive_advantage_after_rate=masked_mean(adjusted > 0, violation > 0),
            envelope_gated_positive_advantage_before_rate=masked_mean(advantage > 0, gate),
            envelope_gated_positive_advantage_after_rate=masked_mean(adjusted > 0, gate),
            envelope_advantage_changed_count=float((adjusted != advantage).sum()),
            envelope_compute_seconds=time.perf_counter()-started)
        return metrics
