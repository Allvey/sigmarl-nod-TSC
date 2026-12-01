"""Fixed-reference ORCA half-planes pulled back through bicycle kinematics.

Step-one diagnostics only: rho=0, so the ego vehicle takes the full velocity
correction. No learned opinions, PPO updates, or action replacement occur here.
The circle projection in ``orca_projection`` adapts RVO2's Apache-2.0 algorithm
(Copyright 2008 University of North Carolina at Chapel Hill). See
ORCA_LICENSE.txt and https://github.com/sybrenstuvel/Python-RVO2/blob/main/src/Agent.cpp.
Changes: vectorized PyTorch, explicit degeneracy handling, full correction.
"""
from dataclasses import dataclass
import math

import torch

from utilities.nod_marl.vehicle_geometry import circle_offsets


def _finite(value, name):
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite")


def _validate_geometry(geometry):
    if (not isinstance(geometry["circles"], int) or geometry["circles"] < 1
            or geometry["length"] <= 0 or geometry["width"] <= 0
            or geometry["buffer"] < 0
            or not all(math.isfinite(geometry[k]) for k in ("length", "width", "buffer"))):
        raise ValueError("Expected positive footprint dimensions/count and nonnegative buffer")


def bicycle_derivative(state, action, *, l_f, l_r):
    """Same equations as KinematicBicycle.f; action order is (speed, steering).

    Inputs broadcast over leading dimensions, angles in radians, SI units.
    Commands are executed directly, without actuator rate limits or clipping.
    """
    if not (l_f > 0 and l_r > 0 and math.isfinite(l_f + l_r)):
        raise ValueError("Axle distances must be finite and positive")
    speed, steering = action.unbind(-1)
    beta = torch.atan(l_r / (l_f + l_r) * steering.tan())
    yaw = state[..., 2]
    omega = speed * beta.cos() * steering.tan() / (l_f + l_r)
    dx, dy, omega = torch.broadcast_tensors(
        speed * (yaw + beta).cos(), speed * (yaw + beta).sin(), omega)
    return torch.stack((dx, dy, omega), -1)


def circle_kinematics(state, action, geometry, *, l_f, l_r):
    """World circle centers, instantaneous velocities and common circle radius."""
    offsets, radius = circle_offsets(state[..., 2], geometry)
    derivative = bicycle_derivative(state, action, l_f=l_f, l_r=l_r)
    tangent = torch.stack((-offsets[..., 1], offsets[..., 0]), -1)
    velocities = derivative[..., None, :2] + derivative[..., None, 2:3] * tangent
    centers = state[..., None, :2] + offsets
    return centers, velocities, radius


def orca_projection(relative_position, relative_velocity, radius, *, horizon, dt):
    """Outward normal n and signed correction u for a truncated velocity obstacle.

    Position is neighbor minus ego; velocity is ego minus neighbor. The safe
    supporting half-plane is n dot (v_relative - (v_reference + u)) >= 0.
    The cut-off-circle and cone-leg branches follow RVO2. Already buffered
    overlapping circles use the dt recovery branch; this cannot undo overlap.
    kind: 0 cut-off circle, 1 cone leg, 2 overlap recovery.
    """
    if not (math.isfinite(horizon) and math.isfinite(dt) and horizon > 0 and dt > 0
            and math.isfinite(radius) and radius > 0):
        raise ValueError("horizon, dt and combined radius must be finite and positive")
    if relative_position.shape != relative_velocity.shape or relative_position.shape[-1] != 2:
        raise ValueError("Relative positions and velocities must have matching (..., 2) shapes")
    _finite(relative_position, "Relative position")
    _finite(relative_velocity, "Relative velocity")
    eps = torch.finfo(relative_position.dtype).eps * 16
    distance_sq = relative_position.square().sum(-1)
    overlap = distance_sq <= radius * radius
    cutoff_time = torch.where(overlap, torch.full_like(distance_sq, dt),
                              torch.full_like(distance_sq, horizon))
    w = relative_velocity - relative_position / cutoff_time[..., None]
    w_norm = w.norm(dim=-1)
    # At coincident position/velocity there is no distinguished normal. Choose
    # world +x deterministically; otherwise zero w recovers away from neighbor.
    away = -relative_position / distance_sq.sqrt().clamp_min(eps)[..., None]
    fallback = torch.zeros_like(away)
    fallback[..., 0] = 1
    away = torch.where((distance_sq > eps * eps)[..., None], away, fallback)
    unit_w = torch.where((w_norm > eps)[..., None], w / w_norm.clamp_min(eps)[..., None], away)
    circle_u = (radius / cutoff_time - w_norm)[..., None] * unit_w

    leg = (distance_sq - radius * radius).clamp_min(0).sqrt()
    x, y = relative_position.unbind(-1)
    det = x * w[..., 1] - y * w[..., 0]
    left = torch.stack((x * leg - y * radius, x * radius + y * leg), -1)
    right = -torch.stack((x * leg + y * radius, -x * radius + y * leg), -1)
    # Collinear circle pairs must choose the same cone leg. Tiny sin(pi)
    # round-off otherwise sends the front/rear circles to opposite sides.
    side_tolerance = eps * (distance_sq.sqrt() * w_norm).clamp_min(1.)
    direction = torch.where((det > side_tolerance)[..., None], left, right) / distance_sq.clamp_min(eps)[..., None]
    leg_u = (relative_velocity * direction).sum(-1)[..., None] * direction - relative_velocity
    leg_normal = torch.stack((-direction[..., 1], direction[..., 0]), -1)
    dot = (w * relative_position).sum(-1)
    cutoff = (dot < 0) & (dot.square() > radius * radius * w.square().sum(-1))
    use_circle = overlap | cutoff
    normal = torch.where(use_circle[..., None], unit_w, leg_normal)
    correction = torch.where(use_circle[..., None], circle_u, leg_u)
    kind = torch.where(overlap, 2, torch.where(cutoff, 0, 1))
    return normal, correction, kind


@dataclass(frozen=True)
class ActionHalfPlanes:
    """One fixed set of circle-pair constraints, shared by all candidate actions."""
    normal: torch.Tensor  # [neighbor, ego circle, neighbor circle, xy]
    point: torch.Tensor  # full-correction ego velocity at boundary
    correction: torch.Tensor
    kind: torch.Tensor
    ego_reference_velocity: torch.Tensor
    ego_state: torch.Tensor
    geometry: dict
    l_f: float
    l_r: float

    def residuals(self, actions):
        """Signed g in m/s, shape [..., neighbor, ego circle, neighbor circle]."""
        _, velocity, _ = circle_kinematics(
            self.ego_state, actions, self.geometry, l_f=self.l_f, l_r=self.l_r)
        candidate = velocity[..., None, :, None, :]
        return (self.normal * (self.point - candidate)).sum(-1)

    def signed_max(self, actions):
        values = self.residuals(actions)
        if self.normal.shape[0] == 0:
            return torch.full(actions.shape[:-1], -torch.inf, dtype=actions.dtype, device=actions.device)
        return values.amax(dim=(-3, -2, -1))

    def violation(self, actions):
        return self.signed_max(actions).clamp_min(0)


def build_action_halfplanes(ego_state, ego_reference_action, neighbor_states,
                           neighbor_reference_actions, geometry, *, l_f, l_r,
                           horizon=1., dt=.05):
    """Build rho=0 boundaries once from observations, never from candidate action.

    ego state/action: [3]/[2]; neighbors: [N,3]/[N,2]. Neighbor actions here are
    reference *executed* controls, not intended future actions. For a future
    online adapter these must be estimated from observed motion.
    """
    _validate_geometry(geometry)
    if (ego_state.shape != (3,) or ego_reference_action.shape != (2,)
            or neighbor_states.ndim != 2 or neighbor_states.shape[1] != 3
            or neighbor_reference_actions.shape != (neighbor_states.shape[0], 2)):
        raise ValueError("Expected ego [3]/[2], neighbors [N,3]/[N,2]")
    for value in (ego_state, ego_reference_action, neighbor_states, neighbor_reference_actions):
        _finite(value, "State/action")
    ego_state, ego_reference_action, neighbor_states, neighbor_reference_actions = (
        v.detach().clone() for v in (ego_state, ego_reference_action, neighbor_states, neighbor_reference_actions))
    center, velocity, radius = circle_kinematics(
        ego_state, ego_reference_action, geometry, l_f=l_f, l_r=l_r)
    other_center, other_velocity, _ = circle_kinematics(
        neighbor_states, neighbor_reference_actions, geometry, l_f=l_f, l_r=l_r)
    normal, correction, kind = orca_projection(
        other_center[:, None, :, :] - center[None, :, None, :],
        velocity[None, :, None, :] - other_velocity[:, None, :, :],
        2 * radius + geometry["buffer"], horizon=horizon, dt=dt)
    return ActionHalfPlanes(normal, velocity[None, :, None, :] + correction,
                           correction, kind, velocity, ego_state, dict(geometry), l_f, l_r)


def held_action_rollout(state, action, times, *, l_f, l_r):
    """Exact constant-control solution of KinematicBicycle.f, including v=0.

    Returns [..., time, (x,y,yaw)]. This is a diagnostic model rollout, not an
    environment rollout: no contact dynamics, actuator slew or replanning.
    """
    derivative = bicycle_derivative(state, action, l_f=l_f, l_r=l_r)
    angle = derivative[..., 2, None] * times
    # sinc has a stable zero-curvature limit; torch.sinc(x) = sin(pi*x)/(pi*x).
    factor = times * torch.sinc(angle / (2 * math.pi))
    c, s = (angle / 2).cos(), (angle / 2).sin()
    vx, vy = derivative[..., 0, None], derivative[..., 1, None]
    x = state[..., 0, None] + factor * (vx * c - vy * s)
    y = state[..., 1, None] + factor * (vx * s + vy * c)
    yaw = state[..., 2, None] + angle
    return torch.stack((x, y, yaw), -1)


def swept_clearance(ego_state, actions, neighbor_states, neighbor_actions,
                    geometry, *, l_f, l_r, horizon=1., substep=.02):
    """Buffered circle clearance over held-control bicycle arcs.

    A segment's exact linear-interpolation minimum is reduced by
    (M_ego+M_neighbor)*h^2/8, with M=|omega|*|circle_velocity|. The latter bounds
    the relative circle center's second derivative, so ``lower_bound`` is a
    conservative continuous-time clearance under the held-action model.
    ``sampled`` < 0 proves a model collision; lower_bound < 0 alone may simply
    mean that the check was inconclusive. All values include t=0 and the buffer.
    """
    _validate_geometry(geometry)
    if not (math.isfinite(horizon) and math.isfinite(substep) and horizon > 0 and substep > 0):
        raise ValueError("horizon and substep must be finite and positive")
    for value in (ego_state, actions, neighbor_states, neighbor_actions):
        _finite(value, "State/action")
    if neighbor_states.shape[0] == 0:
        inf = torch.full(actions.shape[:-1], torch.inf, dtype=actions.dtype, device=actions.device)
        return dict(sampled=inf, chord=inf, lower_bound=inf)
    intervals = math.ceil(horizon / substep)
    times = torch.linspace(0., horizon, intervals + 1, dtype=actions.dtype, device=actions.device)
    kwargs = dict(l_f=l_f, l_r=l_r)
    ego_path = held_action_rollout(ego_state, actions, times, **kwargs)
    neighbor_path = held_action_rollout(neighbor_states, neighbor_actions, times, **kwargs)
    ego_centers, _, radius = circle_kinematics(
        ego_path, actions[..., None, :], geometry, **kwargs)
    other_centers, _, _ = circle_kinematics(
        neighbor_path, neighbor_actions[:, None, :], geometry, **kwargs)
    relative = (other_centers[... , None, :, :]  # [N,T,1,K,2]
                - ego_centers[..., None, :, :, None, :])  # [...,N,T,K,K,2]
    start = relative[..., :-1, :, :, :]
    change = relative[..., 1:, :, :, :] - start
    fraction = (-(start * change).sum(-1) / change.square().sum(-1).clamp_min(1e-24)).clamp(0, 1)
    chord_distance = (start + fraction[..., None] * change).norm(dim=-1)
    _, ego_velocity, _ = circle_kinematics(ego_state, actions, geometry, **kwargs)
    _, neighbor_velocity, _ = circle_kinematics(neighbor_states, neighbor_actions, geometry, **kwargs)
    ego_m = bicycle_derivative(ego_state, actions, **kwargs)[..., 2].abs()[..., None] * ego_velocity.norm(dim=-1)
    other_m = bicycle_derivative(neighbor_states, neighbor_actions, **kwargs)[..., 2].abs()[:, None] * neighbor_velocity.norm(dim=-1)
    relative_m = ego_m[..., None, :, None] + other_m[:, None, :]
    error = relative_m[..., :, None, :, :] * (horizon / intervals) ** 2 / 8
    threshold = 2 * radius + geometry["buffer"]
    return dict(
        sampled=relative.norm(dim=-1).amin(dim=(-4, -3, -2, -1)) - threshold,
        chord=chord_distance.amin(dim=(-4, -3, -2, -1)) - threshold,
        lower_bound=(chord_distance - error).amin(dim=(-4, -3, -2, -1)) - threshold)
