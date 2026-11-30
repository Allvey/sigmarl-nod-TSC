"""Explicit task-reward profiles, independent of NOD and Safety learning."""
import torch


def vehicle_cbf_violation(positions, velocities, yaws, angular_velocities, *,
                          ego_index, geometry, alpha, normalizer, lookahead):
    """Worst bounded first-order CBF violation, using realized motion only.

    Positions/velocities have shape [..., agents, 2]; angles/rates [..., agents].
    Covering-circle velocities include the observed body yaw rate. No neighbor
    route, requested action or future acceleration enters the calculation.
    h = ||p_j - p_i||^2 - (2*r + buffer)^2 and m = dh/dt + alpha*h.

    Relevance ramps continuously from zero at buffered clearance to one at
    circle contact, using constant-velocity closest approach within lookahead.
    Safe adjacent-lane passes are not penalized merely for decreasing distance.
    This mask and the local linear forecast are heuristics, not a safety filter.
    """
    from utilities.nod_marl.vehicle_geometry import circle_offsets

    offsets, radius = circle_offsets(yaws, geometry)
    centers = positions.unsqueeze(-2) + offsets
    perpendicular = torch.stack((-offsets[..., 1], offsets[..., 0]), dim=-1)
    center_velocities = (velocities.unsqueeze(-2)
                         + angular_velocities[..., None, None] * perpendicular)
    relative = (centers[..., :, None, :, :]
                - centers[..., ego_index, :, :][..., None, :, None, :])
    relative_velocity = (center_velocities[..., :, None, :, :]
                         - center_velocities[..., ego_index, :, :][..., None, :, None, :])
    safe_distance = 2 * radius + geometry["buffer"]
    h = relative.square().sum(-1) - safe_distance ** 2
    h_dot = 2 * (relative * relative_velocity).sum(-1)
    margin = h_dot + alpha * h
    time = (-(relative * relative_velocity).sum(-1)
            / relative_velocity.square().sum(-1).clamp_min(1e-12)).clamp(0., lookahead)
    closest = relative + time.unsqueeze(-1) * relative_velocity
    relevance = ((safe_distance - closest.norm(dim=-1))
                 / max(geometry["buffer"], 1e-6)).clamp(0., 1.)
    violation = relevance * (-margin / normalizer).clamp(0., 1.)
    worst_neighbor = violation.amax(dim=(-2, -1))
    worst_neighbor = worst_neighbor.clone()
    worst_neighbor[..., ego_index] = 0.
    return worst_neighbor.amax(dim=-1)


def cbf_vehicle_reward(progress, boundary_clearance, vehicle_violation,
                       collision_agents, collision_boundary, reached_goal, *,
                       vehicle_weight, testing=False):
    """Distance-profile road/progress terms plus a worst-pair CBF penalty.

    Testing retains the distance profile's sparse reward for comparability.
    This is a local-motion CBF-inspired variant, not upstream's TTCBF/QP reward.
    """
    if testing:
        reward = (progress + reached_goal.to(progress.dtype)
                  - collision_agents.to(progress.dtype)
                  - collision_boundary.to(progress.dtype))
    else:
        near_road = 1. - boundary_clearance.clamp(0., .02) / .02
        reward = progress - .2 * near_road - vehicle_weight * vehicle_violation
    return reward.clamp(-1., 1.)


def sigmarl160_distance_reward(progress, boundary_clearance, neighbor_distances,
                              collision_agents, collision_boundary, reached_goal,
                              *, ego_index, testing=False):
    """Official tag 1.6.0's default `distance` branch, with c2c distances.

    Progress is already weighted by 0.1 by the caller. Training adds only
    linear near-road and near-agent shaping. In upstream testing mode these
    are replaced by goal (+1) and actual collision (-1 per category) terms;
    progress is still added before either branch. No extra speed, time,
    centerline or steering term is active. Final clipping matches upstream.
    """
    if testing:
        reward = (progress + reached_goal.to(progress.dtype)
                  - collision_agents.to(progress.dtype)
                  - collision_boundary.to(progress.dtype))
    else:
        near_road = 1. - boundary_clearance.clamp(0., .02) / .02
        near_agents = 1. - neighbor_distances.clamp(0., .3) / .3
        near_agents = near_agents.clone()
        near_agents[..., ego_index] = 0.
        reward = progress - .2 * near_road - .2 * near_agents.sum(-1)
    return reward.clamp(-1., 1.)
