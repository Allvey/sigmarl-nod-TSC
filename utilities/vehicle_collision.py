"""Synchronous oriented-box contacts, independent of agent update order."""
import torch

COLLISION_VERSION = "synchronous_sat_v1"


@torch.no_grad()
def predictive_risk(agents, horizon, margin):
    """Soft closing risk from constant-velocity closest approach.

    Circumscribed body circles are conservative; this forecast is a reward
    shaping signal, not a contact flag, safety guarantee or action override.
    Stationary, equal-velocity and separating pairs have zero closing risk.
    """
    positions = torch.stack([a.state.pos for a in agents], 1)
    velocity = torch.stack([a.state.vel for a in agents], 1)
    risk = torch.zeros(positions.shape[:2], device=positions.device)
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            relative_pos = positions[:, j] - positions[:, i]
            relative_vel = velocity[:, j] - velocity[:, i]
            closing = (relative_pos * relative_vel).sum(-1)
            time = (-closing / relative_vel.square().sum(-1).clamp_min(1e-12)).clamp(0, horizon)
            distance = (relative_pos + time[:, None] * relative_vel).norm(dim=-1)
            radius = sum((a.shape.length**2 + a.shape.width**2)**.5 / 2 for a in (agents[i], agents[j])) + margin
            pair = (1 - distance / radius).clamp(0, 1) * (closing < -1e-9)
            risk[:, i] = torch.maximum(risk[:, i], pair)
            risk[:, j] = torch.maximum(risk[:, j], pair)
    return risk


@torch.no_grad()
def vehicle_contacts(agents):
    """SAT for the actual boxes at one common simulation instant.

    Includes touching/containment, without inflating the footprint. No World
    vertices cache is read: the upstream cache is updated one car at a time.
    """
    positions = torch.stack([a.state.pos for a in agents], dim=1)
    yaw = torch.stack([a.state.rot.squeeze(-1) for a in agents], dim=1)
    forward = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
    lateral = torch.stack((-yaw.sin(), yaw.cos()), dim=-1)
    contacts = torch.zeros(*positions.shape[:2], len(agents), dtype=torch.bool, device=positions.device)
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            axes = torch.stack((forward[:, i], lateral[:, i], forward[:, j], lateral[:, j]), dim=1)
            delta = ((positions[:, j] - positions[:, i])[:, None] * axes).sum(-1).abs()
            radius = sum((axes * forward[:, k, None]).sum(-1).abs() * agents[k].shape.length / 2
                         + (axes * lateral[:, k, None]).sum(-1).abs() * agents[k].shape.width / 2
                         for k in (i, j))
            hit = (delta <= radius + 1e-8).all(-1)
            contacts[:, i, j] = hit
            contacts[:, j, i] = hit
    return contacts
