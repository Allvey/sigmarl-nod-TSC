"""Fixed-reference ORCA half-planes pulled back through bicycle kinematics.

Fixed rho=0 diagnostics: half-plane comparison and held-bicycle trajectory
feasibility with nearest feasible grid-action selection. No learned opinions,
PPO updates or replacement of live environment actions occur here.
The circle projection in ``orca_projection`` adapts RVO2's Apache-2.0 algorithm
(Copyright 2008 University of North Carolina at Chapel Hill). See
ORCA_LICENSE.txt and https://github.com/sybrenstuvel/Python-RVO2/blob/main/src/Agent.cpp.
Changes: vectorized PyTorch, explicit degeneracy handling, full correction.
"""
from dataclasses import dataclass
import math
from typing import Optional

import torch

from utilities.nod_marl.vehicle_geometry import circle_offsets, pair_clearance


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
    derivative = bicycle_derivative(state, action, l_f=l_f, l_r=l_r)
    return circle_twist_kinematics(state, derivative, geometry)


def circle_twist_kinematics(state, twist, geometry):
    """Circle velocities from observed world translation and yaw rate."""
    offsets, radius = circle_offsets(state[..., 2], geometry)
    tangent = torch.stack((-offsets[..., 1], offsets[..., 0]), -1)
    velocities = twist[..., None, :2] + twist[..., None, 2:3] * tangent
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
    return held_twist_rollout(state, derivative, times)


def held_twist_rollout(state, twist, times):
    """Constant body twist, specified by initial world (vx,vy) and yaw rate.

    This observable-motion extrapolation needs no neighbor action or route.
    Translation rotates with the heading; omega=0 gives constant world velocity.
    """
    angle = twist[..., 2, None] * times
    # sinc has a stable zero-curvature limit; torch.sinc(x) = sin(pi*x)/(pi*x).
    factor = times * torch.sinc(angle / (2 * math.pi))
    c, s = (angle / 2).cos(), (angle / 2).sin()
    vx, vy = twist[..., 0, None], twist[..., 1, None]
    x = state[..., 0, None] + factor * (vx * c - vy * s)
    y = state[..., 1, None] + factor * (vx * s + vy * c)
    yaw = state[..., 2, None] + angle
    return torch.stack((x, y, yaw), -1)


def swept_clearance(ego_state, actions, neighbor_states, neighbor_actions,
                    geometry, *, l_f, l_r, horizon=1., substep=.02, neighbor_twist=None):
    """Buffered circle clearance over held-control bicycle arcs.

    A segment's exact linear-interpolation minimum is reduced by
    (M_ego+M_neighbor)*h^2/8, with M=|omega|*|circle_velocity|. The latter bounds
    the relative circle center's second derivative, so ``lower_bound`` is a
    conservative continuous-time clearance under the held-action model.
    ``sampled`` < 0 proves a model collision; lower_bound < 0 alone may simply
    mean that the check was inconclusive. All values include t=0 and the buffer.
    Supply ``neighbor_twist=[N,3]`` and ``neighbor_actions=None`` for observed
    constant-body-twist extrapolation instead of known neighbor held controls.
    """
    _validate_geometry(geometry)
    if not (math.isfinite(horizon) and math.isfinite(substep) and horizon > 0 and substep > 0):
        raise ValueError("horizon and substep must be finite and positive")
    if neighbor_twist is None:
        if neighbor_actions is None or neighbor_actions.shape != (neighbor_states.shape[0], 2):
            raise ValueError('Expected neighbor actions [N,2] or observed twist [N,3]')
    elif neighbor_twist.shape != neighbor_states.shape:
        raise ValueError('Expected observed neighbor twist [N,3]')
    motion = neighbor_actions if neighbor_twist is None else neighbor_twist
    for value in (ego_state, actions, neighbor_states, motion):
        _finite(value, "State/action")
    if neighbor_states.shape[0] == 0:
        inf = torch.full(actions.shape[:-1], torch.inf, dtype=actions.dtype, device=actions.device)
        return dict(sampled=inf, chord=inf, lower_bound=inf)
    intervals = math.ceil(horizon / substep)
    times = torch.linspace(0., horizon, intervals + 1, dtype=actions.dtype, device=actions.device)
    kwargs = dict(l_f=l_f, l_r=l_r)
    ego_path = held_action_rollout(ego_state, actions, times, **kwargs)
    other_twist = (bicycle_derivative(neighbor_states, neighbor_actions, **kwargs)
                   if neighbor_twist is None else neighbor_twist)
    neighbor_path = held_twist_rollout(neighbor_states, other_twist, times)
    ego_centers, _, radius = circle_kinematics(
        ego_path, actions[..., None, :], geometry, **kwargs)
    other_offsets, _ = circle_offsets(neighbor_path[..., 2], geometry)
    other_centers = neighbor_path[..., None, :2] + other_offsets
    relative = (other_centers[... , None, :, :]  # [N,T,1,K,2]
                - ego_centers[..., None, :, :, None, :])  # [...,N,T,K,K,2]
    start = relative[..., :-1, :, :, :]
    change = relative[..., 1:, :, :, :] - start
    fraction = (-(start * change).sum(-1) / change.square().sum(-1).clamp_min(1e-24)).clamp(0, 1)
    chord_distance = (start + fraction[..., None] * change).norm(dim=-1)
    _, ego_velocity, _ = circle_kinematics(ego_state, actions, geometry, **kwargs)
    _, neighbor_velocity, _ = circle_twist_kinematics(neighbor_states, other_twist, geometry)
    ego_m = bicycle_derivative(ego_state, actions, **kwargs)[..., 2].abs()[..., None] * ego_velocity.norm(dim=-1)
    other_m = other_twist[..., 2].abs()[:, None] * neighbor_velocity.norm(dim=-1)
    relative_m = ego_m[..., None, :, None] + other_m[:, None, :]
    error = relative_m[..., :, None, :, :] * (horizon / intervals) ** 2 / 8
    threshold = 2 * radius + geometry["buffer"]
    return dict(
        sampled=relative.norm(dim=-1).amin(dim=(-4, -3, -2, -1)) - threshold,
        chord=chord_distance.amin(dim=(-4, -3, -2, -1)) - threshold,
        lower_bound=(chord_distance - error).amin(dim=(-4, -3, -2, -1)) - threshold)


@dataclass(frozen=True)
class ActionProjection:
    """A retained nominal action, nearest certified grid action, or explicit failure.

    ``action=None`` must not be executed. A missing grid action does not prove
    that the continuous feasible set is empty. Clearance is buffered, in metres;
    cost is the dimensionless normalized squared change in (speed, steering).
    """
    status: str  # kept / projected / no_feasible
    action: Optional[torch.Tensor]  # a single (speed, steering)
    nominal_clearance_lower: float
    nominal_within_bounds: bool
    clearance_lower: Optional[float]
    cost: Optional[float]
    grid_index: Optional[int]  # None for retained off-grid nominal
    reason: str


@dataclass(frozen=True)
class TrajectoryActionSet:
    """Certified grid actions for one frozen, held-control prediction problem.

    Half-planes do not gate membership. Input bounds constrain controls only;
    road boundaries and actuator slew are not represented in this diagnostic.
    """
    ego_state: torch.Tensor
    neighbor_states: torch.Tensor
    neighbor_actions: Optional[torch.Tensor]
    candidates: torch.Tensor
    geometry: dict
    action_low: torch.Tensor
    action_high: torch.Tensor
    cost_scale: torch.Tensor
    clearance_lower: torch.Tensor
    sampled_clearance: torch.Tensor
    feasible: torch.Tensor
    initial_clearance: float
    l_f: float
    l_r: float
    horizon: float
    substep: float
    neighbor_twist: Optional[torch.Tensor] = None

    def within_bounds(self, actions):
        return ((actions >= self.action_low) & (actions <= self.action_high)).all(-1)

    def signed_constraint(self, actions):
        """G_signed=-d_lower, in metres; nonpositive means certified clearance.

        This is a geometric constraint; physical action bounds are checked
        separately. Gradients with respect to candidate actions are retained.
        """
        return -swept_clearance(
            self.ego_state, actions, self.neighbor_states, self.neighbor_actions,
            self.geometry, l_f=self.l_f, l_r=self.l_r,
            horizon=self.horizon, substep=self.substep,
            neighbor_twist=self.neighbor_twist)['lower_bound']

    def violation(self, actions):
        return self.signed_constraint(actions).clamp_min(0)

    def grid_projection_indices(self, nominal_actions, *, chunk_size=256):
        """Nearest certified grid index per nominal action, -1 if none exists.

        The comparison covers every feasible grid point, with stable first-index
        tie breaking. Chunking limits the pairwise cost matrix's memory usage.
        This method searches the grid; ``project`` also checks the exact nominal.
        """
        if nominal_actions.shape[-1] != 2 or chunk_size < 1:
            raise ValueError('Expected (...,2) nominal actions and positive chunk size')
        _finite(nominal_actions, 'Nominal actions')
        valid_ids = self.feasible.nonzero(as_tuple=False).flatten()
        flat = nominal_actions.reshape(-1, 2)
        if valid_ids.numel() == 0:
            return torch.full(nominal_actions.shape[:-1], -1, dtype=torch.long, device=flat.device)
        valid = self.candidates[valid_ids]
        result = []
        for part in flat.split(chunk_size):
            costs = ((part[:, None, :] - valid[None, :, :]) / self.cost_scale).square().sum(-1)
            result.append(valid_ids[costs.argmin(-1)])
        if not result:
            return torch.empty(nominal_actions.shape[:-1], dtype=torch.long, device=flat.device)
        return torch.cat(result).reshape(nominal_actions.shape[:-1])

    def project(self, nominal_action):
        """Preserve an exactly feasible nominal, otherwise minimize over the grid.

        The exact nominal is never snapped to the grid when it is admissible.
        A failed search returns no action, including in current buffer contact.
        """
        if nominal_action.shape != (2,):
            raise ValueError('Expected one nominal (speed, steering) action of shape [2]')
        _finite(nominal_action, 'Nominal action')
        clearance = -float(self.signed_constraint(nominal_action))
        bounded = bool(self.within_bounds(nominal_action))
        if bounded and clearance >= 0:
            return ActionProjection('kept', nominal_action.detach().clone(), clearance,
                                    bounded, clearance, 0., None, 'nominal_certified')
        index = int(self.grid_projection_indices(nominal_action))
        if index < 0:
            reason = ('initial_buffer_contact' if self.initial_clearance < 0
                      else 'grid_has_no_certified_action')
            return ActionProjection('no_feasible', None, clearance, bounded, None, None, None, reason)
        action = self.candidates[index].clone()
        cost = float(((action - nominal_action) / self.cost_scale).square().sum())
        return ActionProjection('projected', action, clearance, bounded,
                                float(self.clearance_lower[index]), cost, index,
                                'nominal_uncertified' if bounded else 'nominal_out_of_bounds')


def build_trajectory_action_set(ego_state, neighbor_states, neighbor_actions,
                                candidates, geometry, *, action_low, action_high,
                                l_f, l_r, horizon=1., substep=.02, chunk_size=512,
                                neighbor_twist=None):
    """Evaluate a bounded candidate grid with the continuous-time arc lower bound.

    Uses the existing circle cover and exact bicycle rollout. Each constraint
    includes all supplied neighbors, with held controls or observed twists. Strict
    d_lower>=0 is used: no negative clearance tolerance is silently accepted.
    """
    _validate_geometry(geometry)
    if (ego_state.shape != (3,) or neighbor_states.ndim != 2 or neighbor_states.shape[1] != 3
            or (neighbor_twist is None and (neighbor_actions is None or
                neighbor_actions.shape != (neighbor_states.shape[0], 2)))
            or (neighbor_twist is not None and neighbor_twist.shape != neighbor_states.shape)
            or candidates.ndim != 2 or candidates.shape[1] != 2
            or action_low.shape != (2,) or action_high.shape != (2,) or chunk_size < 1):
        raise ValueError('Expected ego [3], neighbors [N,3]/[N,2], grid [M,2], bounds [2]')
    for value in (ego_state, neighbor_states, candidates, action_low, action_high,
                  neighbor_actions if neighbor_twist is None else neighbor_twist):
        _finite(value, 'State, action grid and bounds')
    if ((action_low >= action_high).any()
            or action_low[1] <= -math.pi / 2 or action_high[1] >= math.pi / 2):
        raise ValueError('Expected increasing action bounds and steering strictly inside (-pi/2,pi/2)')
    # Validation also covers the empty-grid / empty-neighbor case.
    bicycle_derivative(ego_state, action_low, l_f=l_f, l_r=l_r)
    if not (horizon > 0 and substep > 0 and math.isfinite(horizon + substep)):
        raise ValueError('horizon and substep must be finite and positive')
    ego_state, neighbor_states, candidates, action_low, action_high = (
        value.detach().clone() for value in
        (ego_state, neighbor_states, candidates, action_low, action_high))
    neighbor_actions = neighbor_actions.detach().clone() if neighbor_actions is not None else None
    neighbor_twist = neighbor_twist.detach().clone() if neighbor_twist is not None else None
    checks = [swept_clearance(ego_state, part, neighbor_states, neighbor_actions, geometry,
                             l_f=l_f, l_r=l_r, horizon=horizon, substep=substep,
                             neighbor_twist=neighbor_twist)
              for part in candidates.split(chunk_size) if part.shape[0]]
    lower = torch.cat([check['lower_bound'] for check in checks]) if checks else candidates.new_empty(0)
    sampled = torch.cat([check['sampled'] for check in checks]) if checks else candidates.new_empty(0)
    bounded = ((candidates >= action_low) & (candidates <= action_high)).all(-1)
    cost_scale = torch.maximum(action_low.abs(), action_high.abs())
    initial = float(pair_clearance(neighbor_states[:, :2] - ego_state[:2],
                                  ego_state[2], neighbor_states[:, 2], geometry).amin()
                    - geometry['buffer']) if neighbor_states.shape[0] else math.inf
    return TrajectoryActionSet(ego_state, neighbor_states, neighbor_actions, candidates,
                               dict(geometry), action_low, action_high, cost_scale,
                               lower, sampled, bounded & (lower >= 0), initial,
                               l_f, l_r, horizon, substep, neighbor_twist)
