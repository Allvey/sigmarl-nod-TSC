"""Shared, observable vehicle-footprint geometry for safety and NOD.

Each of n equal longitudinal cells of the rectangle is covered by its
circumcircle. Circle-union clearance is conservative: a positive value implies
disjoint rectangles. Constant-velocity predictions keep the observed headings;
they require neither neighbor routes nor intended actions.
"""
import math

import torch


def geometry_options(parameters):
    from utilities.constants import AGENTS
    return dict(
        mode=getattr(parameters, "vehicle_risk_geometry", "center"),
        circles=getattr(parameters, "vehicle_circle_count", 3),
        length=AGENTS["length"], width=AGENTS["width"],
        buffer=getattr(parameters, "vehicle_clearance_buffer", .02),
        scale=getattr(parameters, "vehicle_risk_scale", .1),
    )


def geometry_contract(parameters):
    options = geometry_options(parameters)
    return options if options["mode"] != "center" else None


def circle_offsets(yaw, geometry):
    n = geometry["circles"]
    half_cell = geometry["length"] / (2 * n)
    offsets = torch.linspace(-geometry["length"] / 2 + half_cell,
                             geometry["length"] / 2 - half_cell,
                             n, device=yaw.device, dtype=yaw.dtype)
    direction = torch.stack((yaw.cos(), yaw.sin()), -1)
    radius = math.hypot(half_cell, geometry["width"] / 2)
    return direction.unsqueeze(-2) * offsets[:, None], radius


def circle_relative_positions(relative_position, ego_yaw, neighbor_yaw, geometry):
    ego, radius = circle_offsets(ego_yaw, geometry)
    neighbor, _ = circle_offsets(neighbor_yaw, geometry)
    return (relative_position[..., None, None, :]
            + neighbor.unsqueeze(-3) - ego.unsqueeze(-2)), 2 * radius


def pair_clearance(relative_position, ego_yaw, neighbor_yaw, geometry):
    relative, diameter = circle_relative_positions(
        relative_position, ego_yaw, neighbor_yaw, geometry)
    return relative.norm(dim=-1).amin(dim=(-2, -1)) - diameter


def clearance_risk(clearance, geometry):
    # The safety boundary is exp(-1), as in legacy responsibility labels.
    margin = clearance - geometry["buffer"]
    return torch.exp(-1 - margin.clamp_min(-geometry["scale"]) / geometry["scale"])


def predicted_clearance(relative_position, relative_velocity, ego_yaw,
                        neighbor_yaw, lookahead, geometry):
    """Exact continuous closest approach of every fixed-heading circle pair."""
    relative, diameter = circle_relative_positions(
        relative_position, ego_yaw, neighbor_yaw, geometry)
    velocity = relative_velocity[..., None, None, :]
    time = (-(relative * velocity).sum(-1)
            / velocity.square().sum(-1).clamp_min(1e-12)).clamp(0., lookahead)
    closest = relative + time.unsqueeze(-1) * velocity
    return closest.norm(dim=-1).amin(dim=(-2, -1)) - diameter


def collision_ttc(relative_position, relative_velocity, ego_yaw,
                  neighbor_yaw, lookahead, geometry):
    """First entry into buffered circle contact, infinity for a safe pass."""
    relative, diameter = circle_relative_positions(
        relative_position, ego_yaw, neighbor_yaw, geometry)
    velocity = relative_velocity[..., None, None, :]
    a = velocity.square().sum(-1)
    b = 2 * (relative * velocity).sum(-1)
    c = relative.square().sum(-1) - (diameter + geometry["buffer"]) ** 2
    disc = b.square() - 4 * a * c
    root = (-b - disc.clamp_min(0).sqrt()) / (2 * a.clamp_min(1e-12))
    valid = (a > 1e-12) & (disc >= 0) & (root >= 0) & (root <= lookahead)
    time = torch.where(valid, root, torch.full_like(root, torch.inf))
    return torch.where(c <= 0, 0., time).amin(dim=(-2, -1))


def dense_clearance(positions, yaws, geometry):
    return pair_clearance(positions.unsqueeze(-3) - positions.unsqueeze(-2),
                          yaws.unsqueeze(-1), yaws.unsqueeze(-2), geometry)
