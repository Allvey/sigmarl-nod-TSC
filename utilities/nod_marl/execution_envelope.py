"""Action checks using this project's bicycle -> force -> VMAS execution map.

The environment is untouched. Certificates concern the specified discrete map
with linear pose interpolation between ticks and observable neighbor twists.
"""
from dataclasses import dataclass
import math

import torch

from utilities.nod_marl.action_envelope import (
    ActionProjection, bicycle_derivative, circle_twist_kinematics, held_twist_rollout,
)
from utilities.nod_marl.vehicle_geometry import circle_offsets

RECOVERY_GUARD_HORIZON = .2
RECOVERY_CLEARANCE_TOL = 1e-5
RECOVERY_RISK_TOL = 1e-8


@dataclass(frozen=True)
class BicycleExecution:
    dt: float
    l_f: float
    l_r: float
    max_speed: float
    max_steering: float
    drag: float
    integration: str = 'rk4'
    rate_limits: bool = False
    max_acceleration: float = 5.
    max_deceleration: float = 5.
    max_steering_rate: float = math.pi / 2
    x_semidim: float = math.inf
    y_semidim: float = math.inf

    def __post_init__(self):
        for name in ('dt', 'l_f', 'l_r', 'max_speed', 'max_steering',
                     'max_acceleration', 'max_deceleration', 'max_steering_rate'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'Invalid execution parameter: {name}')
        if not 0 <= self.drag <= 1 or not self.max_steering < math.pi / 2:
            raise ValueError('Invalid drag/steering bound')
        if self.integration not in ('rk4', 'euler'):
            raise ValueError('Unsupported bicycle integration')
        if self.x_semidim <= 0 or self.y_semidim <= 0:
            raise ValueError('Invalid world bounds')

    @classmethod
    def from_agent(cls, agent, world):
        """Reject unsupported force settings rather than claim a false match."""
        if world._substeps != 1:
            raise ValueError('Execution envelope currently requires VMAS substeps=1')
        for name in ('linear_friction', 'angular_friction'):
            value = getattr(agent, name)
            value = getattr(world, '_' + name) if value is None else value
            if value != 0:
                raise ValueError('Execution envelope requires zero friction')
        if torch.as_tensor(world._gravity).count_nonzero():
            raise ValueError('Execution envelope requires zero gravity')
        if any(getattr(agent, name) is not None for name in
               ('max_f', 'f_range', 'max_t', 't_range', 'v_range')):
            raise ValueError('Unsupported additional force/velocity clipping')
        if agent.collide:
            raise ValueError('Execution envelope assumes no physical contact forces')
        dyn = agent.dynamics
        return cls(dt=float(dyn.dt), l_f=dyn.l_f, l_r=dyn.l_r,
                   max_speed=float(agent.max_speed), max_steering=float(dyn.max_steering_angle),
                   drag=float(world._drag if agent.drag is None else agent.drag),
                   integration=dyn.integration, rate_limits=dyn.rate_limits,
                   max_acceleration=dyn.max_acceleration, max_deceleration=dyn.max_deceleration,
                   max_steering_rate=dyn.max_steering_rate,
                   x_semidim=float(world._x_semidim) if world._x_semidim is not None else math.inf,
                   y_semidim=float(world._y_semidim) if world._y_semidim is not None else math.inf)


def execution_step(state, motion, command, steering_state, model):
    """One VMAS tick; motion=(vx,vy,omega), command=(speed,steering).

    Matches KinematicBicycle.process_action and World._integrate_state with
    one substep, no friction/contact/gravity/additional force limits.
    Inputs broadcast over candidate actions; no simulator state is mutated.
    """
    bound = command.new_tensor([model.max_speed, model.max_steering])
    control = command.clamp(-bound, bound)
    if model.rate_limits:
        heading = torch.stack((state[..., 2].cos(), state[..., 2].sin()), -1)
        signed_speed = torch.where((motion[..., :2] * heading).sum(-1) >= 0, 1., -1.) * motion[..., :2].norm(dim=-1)
        v = signed_speed + (control[..., 0] - signed_speed).clamp(
            -model.max_deceleration * model.dt, model.max_acceleration * model.dt)
        delta = steering_state + (control[..., 1] - steering_state).clamp(
            -model.max_steering_rate * model.dt, model.max_steering_rate * model.dt)
        control = torch.stack(torch.broadcast_tensors(v, delta), -1)
    derivative = lambda s: bicycle_derivative(s, control, l_f=model.l_f, l_r=model.l_r)
    k1 = derivative(state)
    if model.integration == 'rk4':
        k2 = derivative(state + model.dt * k1 / 2)
        k3 = derivative(state + model.dt * k2 / 2)
        k4 = derivative(state + model.dt * k3)
        change = model.dt * (k1 + 2*k2 + 2*k3 + k4) / 6
    else:
        change = model.dt * k1
    # The dynamics' force cancels the OLD velocity, while VMAS first applies
    # drag to it. Consequently the residual -drag*old_motion survives.
    next_motion = change / model.dt - model.drag * motion
    velocity = next_motion[..., :2]
    velocity = velocity * (model.max_speed / velocity.norm(dim=-1).clamp_min(1e-12)).clamp_max(1)[..., None]
    next_motion = torch.cat((velocity, next_motion[..., 2:3]), -1)
    next_pose = state + next_motion * model.dt
    world_bound = command.new_tensor([model.x_semidim, model.y_semidim, math.inf])
    next_pose = next_pose.clamp(-world_bound, world_bound)
    return next_pose, next_motion, control


def execution_rollout(state, motion, commands, steering_state, model, *, horizon=1., substep=.02):
    """Held requested commands, reapplying the execution map each environment tick.

    Between ticks pose is interpolated linearly, including yaw. The resulting
    circle arcs admit an exact acceleration bound |offset|*omega^2.
    """
    if not (math.isfinite(horizon) and math.isfinite(substep)
            and horizon >= model.dt and substep > 0):
        raise ValueError('Prediction horizon must cover at least one environment tick')
    for value in (state, motion, commands, torch.as_tensor(steering_state)):
        if not torch.isfinite(value).all():
            raise ValueError('Execution inputs must be finite')
    shape = torch.broadcast_shapes(state.shape[:-1], motion.shape[:-1], commands.shape[:-1])
    state = state.expand(shape + (3,))
    motion = motion.expand(shape + (3,))
    poses, times = [state], [0.]
    first = first_motion = None
    ticks = math.ceil(horizon / model.dt - 1e-10)
    for tick in range(ticks):
        nxt, next_motion, controls = execution_step(state, motion, commands, steering_state, model)
        if first is None:
            first = nxt
            first_motion = next_motion
        duration = min(model.dt, horizon - tick*model.dt)
        pieces = math.ceil(duration / substep - 1e-10)
        for i in range(1, pieces+1):
            elapsed = duration * i / pieces
            poses.append(state + (nxt-state) * (elapsed / model.dt))
            times.append(tick*model.dt + elapsed)
        state, motion, steering_state = nxt, next_motion, controls[..., 1]
    return dict(path=torch.stack(poses, -2), times=commands.new_tensor(times),
                first_next=first, first_motion=first_motion)


def execution_clearance(state, motion, commands, steering_state, other, twists, geometry,
                        model, *, horizon=1., substep=.02, road_checker=None,
                        neighbor_prediction=None):
    """Swept circle clearance of execution paths and observed neighbor twists."""
    roll = execution_rollout(state, motion, commands, steering_state, model,
                             horizon=horizon, substep=substep)
    path, times = roll['path'], roll['times']
    offsets, radius = circle_offsets(path[..., 2], geometry)
    centers = path[..., None, :2] + offsets
    road_pass = (road_checker(roll['first_next']) if road_checker is not None else
                 torch.ones(commands.shape[:-1], dtype=torch.bool, device=commands.device))
    if not len(other):
        lower = commands.new_full(commands.shape[:-1], math.inf)
        return dict(lower_bound=lower, sampled=lower, road_pass=road_pass, rollout=roll)
    if neighbor_prediction is None:
        neighbor_path = held_twist_rollout(other, twists, times)
    else:
        neighbor_path = neighbor_prediction['path']
        bound = neighbor_prediction['circle_acceleration_bound']
        if (neighbor_path.shape != (len(other), len(times), 3)
                or bound.shape != (len(other), len(times)-1, geometry['circles'])
                or not torch.equal(neighbor_prediction['times'], times)
                or not torch.isfinite(neighbor_path).all() or not torch.isfinite(bound).all()
                or (bound < 0).any()):
            raise ValueError('Invalid conditional neighbor trajectory/bound/time grid')
    other_offsets, _ = circle_offsets(neighbor_path[..., 2], geometry)
    other_centers = neighbor_path[..., None, :2] + other_offsets
    relative = other_centers[..., None, :, :] - centers[..., None, :, :, None, :]
    start = relative[..., :-1, :, :, :]
    change = relative[..., 1:, :, :, :] - start
    fraction = (-(start*change).sum(-1) / change.square().sum(-1).clamp_min(1e-24)).clamp(0, 1)
    chord = (start + fraction[..., None]*change).norm(dim=-1)
    h = times.diff()
    omega = path[..., 2].diff(dim=-1) / h
    ego_m = omega.square()[..., None] * offsets[..., :-1, :, :].norm(dim=-1)
    if neighbor_prediction is None:
        _, other_velocity, _ = circle_twist_kinematics(other, twists, geometry)
        other_m = twists[:, 2].abs()[:, None] * other_velocity.norm(dim=-1)
        relative_m = ego_m[..., None, :, :, None] + other_m[:, None, None, :]
    else:
        relative_m = ego_m[..., None, :, :, None] + bound[:, :, None, :]
    error = relative_m * h.square()[..., None, None] / 8
    threshold = 2*radius + geometry['buffer']
    pair_segment_lower = (chord-error).amin(dim=(-2, -1))-threshold
    return dict(lower_bound=pair_segment_lower.amin(dim=(-2, -1)),
                sampled=relative.norm(dim=-1).amin(dim=(-4, -3, -2, -1))-threshold,
                pair_segment_lower=pair_segment_lower, road_pass=road_pass, rollout=roll)


def recovery_metrics(evaluated, geometry, extra_margin=.005):
    """Ranking surrogates, never a certificate of collision avoidance.

    Each pair/segment has its own swept lower bound. Removing the configured
    buffer gives the covering-circle clearance, not exact rectangle clearance.
    Integrate squared deficits with early-time emphasis. Unlike the global
    minimum, these scores distinguish actions sharing the same initial overlap.
    """
    times = evaluated['rollout']['times']
    shape = evaluated['lower_bound'].shape
    if 'pair_segment_lower' not in evaluated:
        zero = times.new_zeros(shape)
        return dict(physical_risk=zero, buffer_risk=zero,
                    near_profile=times.new_empty(shape + (0, 0)))
    lower = evaluated['pair_segment_lower']
    physical = lower + geometry['buffer']
    weights = times.diff() * torch.exp(-(times[1:] + times[:-1]) / (2*RECOVERY_GUARD_HORIZON))
    weights = weights / weights.sum()
    near = times[:-1] < min(RECOVERY_GUARD_HORIZON, float(times[-1])) - 1e-7
    return dict(physical_risk=((-physical).clamp_min(0).square()*weights).sum(dim=(-2, -1)),
                buffer_risk=((extra_margin-lower).clamp_min(0).square()*weights).sum(dim=(-2, -1)),
                near_profile=physical[..., near])


def project_execution_action(state, motion, nominal, steering_state, other, twists, geometry,
                             model, *, previous=None, road_checker=None, horizon=1., substep=.02,
                             speed_count=21, steering_count=41, extra_margin=.005,
                             max_steering_correction=math.radians(12), continuity_weight=.25,
                             neighbor_prediction=None):
    """Keep an admissible nominal; otherwise search gentle, same-direction actions.

    Positive nominal requests never acquire a reverse command. Nominal and prior
    requested commands define the correction/continuity cost, not a learned head.
    No grid certificate -> guarded, explicitly uncertified risk recovery.
    """
    kwargs = dict(horizon=horizon, substep=substep, road_checker=road_checker,
                  neighbor_prediction=neighbor_prediction)
    check = lambda a: execution_clearance(state, motion, a, steering_state, other, twists,
                                         geometry, model, **kwargs)
    before = check(nominal)
    before_lower = float(before['lower_bound'])
    nominal_road = bool(before['road_pass'])
    scale = nominal.new_tensor([model.max_speed, model.max_steering])
    bounded = bool((nominal.abs() <= scale).all())
    heading = torch.stack((state[2].cos(), state[2].sin()))
    forward_ok = lambda evaluated: ((evaluated['rollout']['first_motion'][..., :2]*heading).sum(-1) >= -1e-7
                                    if nominal[0] >= 0 else
                                    (evaluated['rollout']['first_motion'][..., :2]*heading).sum(-1) <= 1e-7)
    if bounded and before_lower >= extra_margin and nominal_road and bool(forward_ok(before)):
        result = ActionProjection('kept', nominal.clone(), before_lower, True, before_lower,
                                  0., None, 'nominal_certified')
        return result, before, before, None
    brake = minimum_motion_brake(state, motion, nominal[1], steering_state, model)
    # The limits apply to filter-induced steering changes. Original Actor
    # commands are never smoothed/clipped before the nominal check above.
    steering_center = float(nominal[1].clamp(-model.max_steering, model.max_steering))
    steering_low = max(-model.max_steering, steering_center-max_steering_correction)
    steering_high = min(model.max_steering, steering_center+max_steering_correction)
    speeds = torch.linspace(0., model.max_speed, speed_count, device=nominal.device, dtype=nominal.dtype)
    if nominal[0] < 0:
        speeds = -speeds
    steer = torch.linspace(steering_low, steering_high, steering_count,
                           device=nominal.device, dtype=nominal.dtype)
    grid = torch.cartesian_prod(speeds, steer)
    # Include the nominal steering in every speed slice, avoiding needless
    # quantization, and a compensated braking candidate that the grid may miss.
    grid = torch.cat((grid, torch.stack((speeds, nominal[1].clamp(-model.max_steering, model.max_steering).expand_as(speeds)), -1),
                      nominal.clamp(-scale, scale)[None], brake[None]))
    # A compensated brake may have the other sign if the car is already moving
    # backwards. Allow it only as recovery, never as a certified forward projection.
    same_direction = grid[:, 0] >= 0 if nominal[0] >= 0 else grid[:, 0] <= 0
    lower, road, motion_pass, risk_parts = [], [], [], []
    for chunk in grid.split(256):
        evaluated = check(chunk)
        lower.append(evaluated['lower_bound'])
        road.append(evaluated['road_pass'])
        motion_pass.append(forward_ok(evaluated))
        risk_parts.append(recovery_metrics(evaluated, geometry, extra_margin))
    lower, road = torch.cat(lower), torch.cat(road)
    valid = same_direction & torch.cat(motion_pass) & (lower >= extra_margin) & road
    costs = ((grid-nominal)/scale).square().sum(-1)
    if previous is not None:
        costs = costs + continuity_weight * ((grid-previous)/scale).square().sum(-1)
    ids = valid.nonzero(as_tuple=False).flatten()
    if ids.numel():
        index = int(ids[costs[ids].argmin()])
        action = grid[index]
        after = check(action)
        result = ActionProjection('projected', action, before_lower, bounded, float(lower[index]),
                                  float(costs[index]), index,
                                  'nominal_uncertified' if nominal_road else 'nominal_road_contact')
    else:
        metrics = {key: torch.cat([part[key] for part in risk_parts]) for key in risk_parts[0]}
        brake_index = len(grid)-1
        # Do not trade a worse short-term overlap with one neighbor for a gain
        # against another. Outside overlap, require nonnegative circle clearance
        # (up to numerical tolerance), rather than preserving all brake margins.
        baseline = metrics['near_profile'][brake_index].clamp_max(0)
        guard = (metrics['near_profile'] >= baseline-RECOVERY_CLEARANCE_TOL).all(dim=-1).all(dim=-1)
        allowed = road & guard & same_direction & torch.cat(motion_pass)
        allowed[brake_index] = road[brake_index]  # compensated stopping may need a negative request
        ids = allowed.nonzero(as_tuple=False).flatten()
        index = brake_index
        if ids.numel():
            # Lexicographic priorities: physical-circle deficit, buffered deficit,
            # then the existing command/continuity cost. No reward for speed alone.
            for key in ('physical_risk', 'buffer_risk'):
                score = metrics[key]
                ids = ids[score[ids] <= score[ids].min()+RECOVERY_RISK_TOL]
            candidate = int(ids[costs[ids].argmin()])
            physical_gain = metrics['physical_risk'][candidate] < metrics['physical_risk'][brake_index]-RECOVERY_RISK_TOL
            buffer_gain = (metrics['physical_risk'][candidate] <= metrics['physical_risk'][brake_index]+RECOVERY_RISK_TOL
                           and metrics['buffer_risk'][candidate] < metrics['buffer_risk'][brake_index]-RECOVERY_RISK_TOL)
            if physical_gain or buffer_gain or not bool(road[brake_index]):
                index = candidate
        action = grid[index]
        after = check(action)
        moving = index != brake_index
        reason = ('lower_predicted_risk_than_braking' if moving and bool(road[brake_index]) else
                  'road_admissible_risk_recovery' if moving else
                  'braking_lowest_guarded_risk' if bool(road[brake_index]) else
                  'no_road_admissible_recovery')
        after['recovery'] = dict(
            physical_risk=float(metrics['physical_risk'][index]),
            buffer_risk=float(metrics['buffer_risk'][index]),
            brake_physical_risk=float(metrics['physical_risk'][brake_index]),
            brake_buffer_risk=float(metrics['buffer_risk'][brake_index]),
            near_guard_pass=bool(guard[index]), candidates=int(allowed.sum()))
        result = ActionProjection('risk_recovery' if moving else 'emergency_brake', action,
                                  before_lower, bounded, float(after['lower_bound']),
                                  float(costs[index]), index, reason)
    return result, before, after, int(valid.sum())


def minimum_motion_brake(state, motion, steering, steering_state, model):
    """Finite 1-D minimization of actual next-tick translation at fixed steering.

    Zero command is not a stop under VMAS drag. Include a projected cancellation
    candidate as well as a dense speed grid; no exact stop is promised on turns.
    """
    speed = torch.linspace(-model.max_speed, model.max_speed, 257,
                           device=state.device, dtype=state.dtype)
    beta = torch.atan(model.l_r/(model.l_f+model.l_r) * steering.tan())
    direction = torch.stack(((state[2]+beta).cos(), (state[2]+beta).sin()))
    guess = (model.drag * (motion[:2]*direction).sum()).clamp(-model.max_speed, model.max_speed)
    speed = torch.cat((speed, guess.reshape(1)))
    commands = torch.stack((speed, steering.expand_as(speed)), -1)
    _, next_motion, controls = execution_step(state, motion, commands, steering_state, model)
    return controls[next_motion[..., :2].square().sum(-1).argmin()]


def aligned_path_clearance(ego_path, other_path, other_acceleration, times, geometry):
    """Swept lower bound for corresponding trajectory pairs, in metres.

    Shape [pairs,time,pose]. Uses the same chord/curvature bound as
    execution_clearance; neighbors are aligned instead of Cartesian broadcast.
    """
    if (ego_path.shape != other_path.shape or ego_path.shape[-1] != 3
            or other_acceleration.shape != (len(ego_path), len(times)-1, geometry['circles'])):
        raise ValueError('Invalid aligned path/curvature shapes')
    ego_offsets, radius = circle_offsets(ego_path[..., 2], geometry)
    other_offsets, _ = circle_offsets(other_path[..., 2], geometry)
    ego_centers = ego_path[..., None, :2]+ego_offsets
    other_centers = other_path[..., None, :2]+other_offsets
    relative = other_centers[:, :, None]-ego_centers[:, :, :, None]
    start = relative[:, :-1]
    change = relative[:, 1:]-start
    fraction = (-(start*change).sum(-1)/change.square().sum(-1).clamp_min(1e-24)).clamp(0, 1)
    chord = (start+fraction[..., None]*change).norm(dim=-1)
    h = times.diff()
    omega = ego_path[..., 2].diff(dim=-1)/h
    ego_acceleration = omega.square()[..., None]*ego_offsets[:, :-1].norm(dim=-1)
    error = (ego_acceleration[..., :, None]+other_acceleration[..., None, :])*h[None, :, None, None].square()/8
    return (chord-error).amin(dim=(-3, -2, -1))-(2*radius+geometry['buffer'])
