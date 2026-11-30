"""Explicit task-reward profiles, independent of NOD and Safety learning."""
import torch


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
