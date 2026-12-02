"""Observable, opinion-conditioned neighbor hypotheses; no future intent access.

rho is an assumed normal-velocity contribution, never a probability or a
guaranteed responsibility share. One executable command governs all neighbor
circles. Instantaneous ORCA targets only select a hypothesis; swept trajectories
remain the feasibility test. The original no-extra-yield prediction is retained.
"""
import math

import torch

from .action_envelope import circle_twist_kinematics, held_twist_rollout, orca_projection
from .execution_envelope import execution_step, execution_rollout
from .vehicle_geometry import circle_offsets


def cached_cooperation(td, positions, generations, ids, *, env=0, ego=0):
    """Reuse the existing pre-action identity/activity checks without a Value net."""
    from .barrier import aligned_opinions
    batch, n = positions.shape[:2]
    context = td.get(('agents', 'info', 'nod_actor_edge_context'), default=None)
    prototype = positions if context is None else context
    current = dict(g=prototype.new_zeros(batch, n, n+2),
                   valid=torch.ones(batch, n, n+2, dtype=torch.bool, device=positions.device),
                   other_gen=generations[:, None, :].expand(batch, n, n))
    available, opinions = aligned_opinions(td, current)
    known, z = available[env, ego, ids], opinions[env, ego, ids].to(positions)
    rho = torch.where(known, (z+1)/2, torch.zeros_like(z))
    return rho, known, z


def conditional_neighbors(state, motion, nominal, steering_state, other, twists, rho,
                          geometry, model, *, horizon=1., substep=.02,
                          speed_count=21, steering_count=25):
    """Solve one bounded command per neighbor for a fixed pre-action reference.

    For each conflicting circle pair, n dot (Vj_observed - Vj_next(command))
    must supply at least rho * n dot u. Only positive required corrections enter
    this hypothesis problem. If the entire target is unreachable, use the
    original observed twist, not an invented partial fulfillment. Neighbor
    steering state is inferred from observed curvature; it is not private state.
    """
    if rho.shape != (len(other),) or not torch.isfinite(rho).all() or ((rho < 0) | (rho > 1)).any():
        raise ValueError('Expected one finite cooperation assumption in [0,1] per neighbor')
    probe = execution_rollout(state, motion, nominal, steering_state, model,
                              horizon=horizon, substep=substep)
    times = probe['times']
    paths = held_twist_rollout(other, twists, times)
    _, other_velocity, _ = circle_twist_kinematics(other, twists, geometry)
    accel = (twists[:, 2].abs()[:, None] * other_velocity.norm(dim=-1))[:, None, :].expand(
        len(other), len(times)-1, geometry['circles']).clone()
    center, velocity, radius = circle_twist_kinematics(state, probe['first_motion'], geometry)
    other_center, _, _ = circle_twist_kinematics(other, twists, geometry)
    normal, correction, kind = orca_projection(
        other_center[:, None, :, :]-center[None, :, None, :],
        velocity[None, :, None, :]-other_velocity[:, None, :, :],
        2*radius+geometry['buffer'], horizon=horizon, dt=model.dt)
    gamma = (normal*correction).sum(-1)
    diagnostics = []
    for j in range(len(other)):
        record = dict(requested_rho=float(rho[j]), achieved_rho=0., applied=False,
                      command=None, inferred_steering=0., reason='rho_zero', target_residual_mps=None)
        diagnostics.append(record)
        active = gamma[j] > 1e-7
        if not bool(rho[j] > 0):
            continue
        if bool((kind[j] == 2).any()):
            record['reason'] = 'initial_buffer_contact'
            continue
        if not bool(active.any()):
            record['reason'] = 'no_required_correction'
            continue
        yaw = other[j, 2]
        longitudinal = twists[j, 0]*yaw.cos()+twists[j, 1]*yaw.sin()
        inferred = (torch.atan((model.l_f+model.l_r)*twists[j, 2]/longitudinal)
                    if abs(float(longitudinal)) > 1e-5 else yaw.new_zeros(()))
        inferred = inferred.clamp(-model.max_steering, model.max_steering)
        record['inferred_steering'] = float(inferred)
        speeds = torch.linspace(0., model.max_speed, speed_count, device=state.device, dtype=state.dtype)
        sign = -1 if longitudinal < 0 else 1
        speeds *= sign
        steering = torch.linspace(max(-model.max_steering, float(inferred)-math.radians(12)),
                                  min(model.max_steering, float(inferred)+math.radians(12)),
                                  steering_count, device=state.device, dtype=state.dtype)
        commands = torch.cat((torch.cartesian_prod(speeds, steering),
                              torch.stack((speeds, inferred.expand_as(speeds)), -1)))
        _, next_motion, _ = execution_step(other[j], twists[j], commands, inferred, model)
        _, candidate_velocity, _ = circle_twist_kinematics(other[j], next_motion, geometry)
        supplied = (normal[j]*(other_velocity[j][None, None, :, :]-candidate_velocity[:, None, :, :])).sum(-1)
        target = rho[j]*gamma[j]
        residual = torch.where(active, supplied-target, torch.full_like(supplied, math.inf)).amin(dim=(-2, -1))
        direction_ok = sign*(next_motion[:, 0]*yaw.cos()+next_motion[:, 1]*yaw.sin()) >= -1e-7
        valid = (residual >= -1e-7) & direction_ok
        if not bool(valid.any()):
            record['reason'] = 'target_unreachable'
            continue
        # Closest reachable twist to the observation; no reward for extra yielding.
        scale = state.new_tensor([model.max_speed, model.max_speed,
                                  model.max_speed/(model.l_f+model.l_r)])
        cost = ((next_motion-twists[j])/scale).square().sum(-1)
        indices = valid.nonzero(as_tuple=False).flatten()
        selected = int(indices[cost[indices].argmin()])
        roll = execution_rollout(other[j], twists[j], commands[selected], inferred, model,
                                 horizon=horizon, substep=substep)
        paths[j] = roll['path']
        offsets, _ = circle_offsets(paths[j, :-1, 2], geometry)
        omega = paths[j, :, 2].diff()/times.diff()
        accel[j] = omega.square()[:, None]*offsets.norm(dim=-1)
        achieved = (supplied[selected][active]/gamma[j][active]).amin().clamp(0, 1)
        record.update(achieved_rho=float(achieved), applied=True,
                      command=commands[selected].tolist(), reason='conditional_executable_hypothesis',
                      target_residual_mps=float(residual[selected]))
    prediction = dict(path=paths, circle_acceleration_bound=accel, times=times)
    # Exact legacy path for zero/invalid/inactive/unreachable assumptions.
    return (prediction if any(x['applied'] for x in diagnostics) else None), diagnostics


@torch.no_grad()
def batched_conditional_neighbors(state, motion, nominal, steering_state, other, twists,
                                  rho, geometry, model, *, horizon=1., substep=.02,
                                  speed_count=21, steering_count=25):
    """Independent directed pairs, each with one command shared by all circles.

    This is the batched version of conditional_neighbors, not a Cartesian
    interaction of every ego with every neighbor in the batch. Reason codes:
    0=zero rho, 1=no correction, 2=initial buffer contact, 3=unreachable, 4=applied.
    Caller chunks pairs to bound candidate-search memory. No real actions change.
    """
    size = len(state)
    if (state.shape != (size, 3) or other.shape != state.shape or motion.shape != state.shape
            or twists.shape != state.shape or nominal.shape != (size, 2)
            or rho.shape != (size,) or not torch.isfinite(rho).all()
            or ((rho < 0) | (rho > 1)).any()):
        raise ValueError('Invalid aligned conditional-neighbor batch')
    ego_roll = execution_rollout(state, motion, nominal, steering_state, model,
                                 horizon=horizon, substep=substep)
    times = ego_roll['times']
    paths = held_twist_rollout(other, twists, times)
    ec, ev, radius = circle_twist_kinematics(state, ego_roll['first_motion'], geometry)
    nc, nv, _ = circle_twist_kinematics(other, twists, geometry)
    accel = (twists[:, 2].abs()[:, None]*nv.norm(dim=-1))[:, None, :].expand(
        size, len(times)-1, geometry['circles']).clone()
    normal, correction, kind = orca_projection(nc[:, None]-ec[:, :, None],
        ev[:, :, None]-nv[:, None], 2*radius+geometry['buffer'], horizon=horizon, dt=model.dt)
    gamma = (normal*correction).sum(-1)
    active = gamma > 1e-7
    contact = (kind == 2).flatten(1).any(-1)
    eligible = (rho > 0) & ~contact & active.flatten(1).any(-1)
    reason = torch.zeros(size, device=state.device, dtype=torch.long)
    reason[(rho > 0) & contact] = 2
    reason[(rho > 0) & ~contact] = 1
    reason[eligible] = 3
    commands_chosen = nominal.new_zeros(size, 2)
    inferred_chosen = rho.new_zeros(size)
    achieved = rho.new_zeros(size)
    applied = torch.zeros_like(eligible)
    ids = eligible.nonzero(as_tuple=False).flatten()
    if ids.numel():
        yaw = other[ids, 2]
        longitudinal = twists[ids, 0]*yaw.cos()+twists[ids, 1]*yaw.sin()
        denominator = torch.where(longitudinal.abs() > 1e-5, longitudinal, torch.ones_like(longitudinal))
        inferred = torch.where(longitudinal.abs() > 1e-5,
            torch.atan((model.l_f+model.l_r)*twists[ids, 2]/denominator), torch.zeros_like(longitudinal))
        inferred = inferred.clamp(-model.max_steering, model.max_steering)
        inferred_chosen[ids] = inferred
        sign = torch.where(longitudinal < 0, -1., 1.)
        speeds = torch.linspace(0., model.max_speed, speed_count, device=state.device,
                                dtype=state.dtype)[None]*sign[:, None]
        low = (inferred-math.radians(12)).clamp_min(-model.max_steering)
        high = (inferred+math.radians(12)).clamp_max(model.max_steering)
        fraction = torch.linspace(0., 1., steering_count, device=state.device, dtype=state.dtype)
        steer = low[:, None]+(high-low)[:, None]*fraction
        commands = torch.stack((speeds[:, :, None].expand(-1, -1, steering_count),
                                steer[:, None, :].expand(-1, speed_count, -1)), -1).flatten(1, 2)
        commands = torch.cat((commands, torch.stack((speeds, inferred[:, None].expand_as(speeds)), -1)), 1)
        _, next_motion, _ = execution_step(other[ids, None], twists[ids, None], commands,
                                           inferred[:, None], model)
        _, cv, _ = circle_twist_kinematics(other[ids, None], next_motion, geometry)
        supplied = (normal[ids, None]*(nv[ids, None, None]-cv[:, :, None])).sum(-1)
        residual = torch.where(active[ids, None], supplied-rho[ids, None, None, None]*gamma[ids, None],
                               torch.full_like(supplied, math.inf)).amin(dim=(-2, -1))
        direction = sign[:, None]*(next_motion[..., 0]*yaw.cos()[:, None]
                                    + next_motion[..., 1]*yaw.sin()[:, None]) >= -1e-7
        valid = (residual >= -1e-7) & direction
        scale = state.new_tensor([model.max_speed, model.max_speed, model.max_speed/(model.l_f+model.l_r)])
        costs = ((next_motion-twists[ids, None])/scale).square().sum(-1).masked_fill(~valid, math.inf)
        selected = costs.argmin(-1)
        feasible = valid.any(-1)
        rows = torch.arange(len(ids), device=state.device)[feasible]
        chosen_ids = ids[feasible]
        if chosen_ids.numel():
            commands_chosen[chosen_ids] = commands[rows, selected[feasible]]
            roll = execution_rollout(other[chosen_ids], twists[chosen_ids], commands_chosen[chosen_ids],
                inferred[feasible], model, horizon=horizon, substep=substep)
            paths[chosen_ids] = roll['path']
            offsets, _ = circle_offsets(paths[chosen_ids, :-1, 2], geometry)
            omega = paths[chosen_ids, :, 2].diff(dim=-1)/times.diff()
            accel[chosen_ids] = omega.square()[..., None]*offsets.norm(dim=-1)
            ratio = supplied[rows, selected[feasible]]/gamma[chosen_ids].clamp_min(1e-30)
            achieved[chosen_ids] = ratio.masked_fill(~active[chosen_ids], math.inf).amin(dim=(-2, -1)).clamp(0, 1)
            applied[chosen_ids] = True
            reason[chosen_ids] = 4
    return dict(path=paths, circle_acceleration_bound=accel, times=times,
                ego_rollout=ego_roll, applied=applied, reason=reason,
                command=commands_chosen, inferred_steering=inferred_chosen, achieved_rho=achieved)
