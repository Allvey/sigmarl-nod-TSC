"""Compact, causal policy-Value inputs, with no private neighbor route or action.

All dimensional features are normalized here, before entering the network.
The short geometric forecast is a feature, not a safety certificate or target.
"""
from collections import deque

import torch


NODE_DIM, PAIR_DIM = 13, 16
SIGMARL_NODE_DIM, SIGMARL_PAIR_DIM = 10, 11
HISTORY_SECONDS, LOOKAHEAD = .5, 2.


def cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def body_frame(vector, yaw):
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c*vector[..., 0]+s*vector[..., 1],
                        -s*vector[..., 0]+c*vector[..., 1]), -1)


def signed_body_clearance(vertices, boundary, counts, route_tangent, left):
    """Closest boundary segment per body vertex; positive on the lane side.

    Boundary polylines may run in either direction. Orient their tangents with
    the vehicle's reference path before deciding which side is inside.
    """
    start, delta = boundary[..., :-1, :], boundary[..., 1:, :]-boundary[..., :-1, :]
    length2 = delta.square().sum(-1)
    index = torch.arange(delta.shape[-2], device=delta.device)
    valid = (index < counts.unsqueeze(-1)-1) & (length2 > 1e-12)
    rel = vertices[..., :, None, :]-start[..., None, :, :]
    fraction = ((rel*delta[..., None, :, :]).sum(-1)
                / length2[..., None, :].clamp_min(1e-12)).clamp(0, 1)
    residual = rel-fraction.unsqueeze(-1)*delta[..., None, :, :]
    distance = residual.norm(dim=-1).masked_fill(~valid.unsqueeze(-2), torch.inf)
    closest = distance.argmin(-1)
    oriented = delta * torch.where((delta*route_tangent.unsqueeze(-2)).sum(-1) >= 0, 1., -1.).unsqueeze(-1)
    side = cross(oriented.unsqueeze(-3), residual)
    signed = distance * torch.where(side * (-1 if left else 1) >= 0, 1., -1.)
    selected = signed.gather(-1, closest.unsqueeze(-1)).squeeze(-1).amin(-1)
    if not bool(valid.any(-1).all()):
        raise ValueError('Compact Value requires non-degenerate own road boundaries')
    return selected


class ObservableMotionHistory:
    """Half-second finite differences, only while a directed pair stays visible.

    Generations and per-environment clocks cut histories on respawn/reset.
    Repeated info()/render queries at one state do not advance the history.
    World yaw increments remove rotation of the observer's coordinate frame.
    """

    def __init__(self, dt, sensing_range):
        self.dt, self.sensing_range = dt, sensing_range
        self.frames = deque(maxlen=max(2, round(HISTORY_SECONDS/dt)+1))
        self.result = None

    @torch.no_grad()
    def update(self, pos, vel, yaw, generation, step):
        step = step.reshape(pos.shape[0], -1)[:, 0]
        if self.frames:
            last = self.frames[-1]
            if all(torch.equal(a, b) for a, b in zip(
                    (pos, vel, yaw, generation, step), last[:5])):
                return self.result
        visible = torch.cdist(pos, pos) <= self.sensing_range
        speed = (vel*torch.stack((yaw.cos(), yaw.sin()), -1)).sum(-1)
        n = pos.shape[-2]
        omega = pos.new_zeros(*generation.shape, n)
        accel = torch.zeros_like(omega)
        valid = torch.zeros_like(omega, dtype=torch.bool)
        continuous = visible.clone()
        elapsed = pos.new_zeros(pos.shape[0])
        yaw_sum = torch.zeros_like(yaw)
        newer_yaw, newer_gen, newer_step = yaw, generation, step
        for old in reversed(self.frames):
            op, ov, oy, og, os, seen, old_speed = old
            delta = newer_step-os
            life = ((newer_gen == og) & (generation == og))
            continuous &= (seen & life.unsqueeze(-1) & life.unsqueeze(-2)
                           & (delta == 1)[:, None, None])
            yaw_sum += torch.atan2((newer_yaw-oy).sin(), (newer_yaw-oy).cos())
            elapsed = (step-os).to(pos.dtype)*self.dt
            duration = elapsed[:, None, None].clamp_min(self.dt)
            estimate_w = yaw_sum.unsqueeze(-2).expand_as(omega)/duration
            estimate_a = (speed-old_speed).unsqueeze(-2).expand_as(accel)/duration
            omega = torch.where(continuous, estimate_w, omega)
            accel = torch.where(continuous, estimate_a, accel)
            valid |= continuous
            newer_yaw, newer_gen, newer_step = oy, og, os
        self.frames.append(tuple(x.detach().clone() for x in
                                 (pos, vel, yaw, generation, step, visible, speed)))
        self.result = torch.stack((omega, accel, valid.to(pos.dtype)), -1)
        return self.result


@torch.no_grad()
def scenario_features(scenario):
    """Own route/body data and locally observed directed motion histories."""
    agents, p = scenario.world.agents, scenario.parameters
    pos = torch.stack([a.state.pos for a in agents], -2)
    vel = torch.stack([a.state.vel for a in agents], -2)
    yaw = torch.stack([a.state.rot[:, 0] for a in agents], -1)
    if not hasattr(scenario, '_compact_value_history'):
        scenario._compact_value_history = ObservableMotionHistory(p.dt, p.nod_sensing_range)
    motion = scenario._compact_value_history.update(
        pos, vel, yaw, scenario.nod_agent_generation, scenario.timer.step)
    if getattr(scenario, '_compact_value_feature_motion', None) is motion:
        return scenario._compact_value_features
    ref = scenario.ref_paths_agent_related
    a, b, c = ref.short_term[..., 0, :], ref.short_term[..., 1, :], ref.short_term[..., 2, :]
    ab, bc, ac = b-a, c-b, c-a
    tangent = ab/ab.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    heading_error = torch.atan2(tangent[..., 1], tangent[..., 0])-yaw
    curvature = 2*cross(ab, ac)/(ab.norm(dim=-1)*bc.norm(dim=-1)*ac.norm(dim=-1)).clamp_min(1e-8)
    vertices = scenario.vertices[..., :4, :]
    left = signed_body_clearance(vertices, ref.left_boundary, ref.n_points_left_b, tangent, True)
    right = signed_body_clearance(vertices, ref.right_boundary, ref.n_points_right_b, tangent, False)
    from utilities.constants import AGENTS
    speed, length = AGENTS['max_speed'], AGENTS['length']
    yaw_rate = torch.stack([agent.state.ang_vel[:, 0] for agent in agents], -1)
    index = torch.arange(len(agents), device=pos.device)
    own_accel = motion[:, index, index, 1]
    contact = scenario.collisions.with_agents.any(-1) | scenario.collisions.with_lanelets
    # Eleven base fields: the two intended controls are inserted before contact.
    node = torch.cat((body_frame(vel, yaw)/speed,
                      (yaw_rate*length/speed).unsqueeze(-1),
                      (own_accel*HISTORY_SECONDS/speed).unsqueeze(-1),
                      (cross(tangent, pos-a)/length).unsqueeze(-1),
                      heading_error.sin().unsqueeze(-1), heading_error.cos().unsqueeze(-1),
                      (curvature*length).unsqueeze(-1),
                      (left/length).unsqueeze(-1), (right/length).unsqueeze(-1),
                      contact.to(pos.dtype).unsqueeze(-1)), -1).clamp(-5, 5)
    if getattr(p, 'safety_value_map_route_features', False):
        from .map_route_value import route_pair_features
        scenario._compact_value_map_features = route_pair_features(scenario, pos, vel, yaw)
    scenario._compact_value_feature_motion = motion
    scenario._compact_value_features = (node, motion)
    return node, motion


@torch.no_grad()
def prepare_compact_intents(td, policy):
    """Evaluate deterministic action intentions without sampling or NOD updates.

    prepare_value_successors must first populate successor NOD caches. Force
    cache use on a clone so get_dist cannot advance live recurrent histories.
    TanhNormal here has symmetric VMAS bounds and tanh_loc=False: tanh(loc) is
    its normalized deterministic mode (the same action as ExplorationType.MODE).
    """
    for frame in (td, td.get('next')):
        work = frame.clone()
        work.get(('agents', 'info', 'nod_actor_context_ready')).fill_(True)
        dist = policy.get_dist(work)
        if getattr(dist, 'tanh_loc', False):
            raise ValueError('Compact intent expects TanhNormal with tanh_loc=False')
        loc = work.get(('agents', 'loc'))
        frame.set(('agents', 'info', 'compact_intent'), loc.tanh().detach())


@torch.no_grad()
def compact_state(td, state, parameters):
    from utilities.constants import AGENTS
    from .vehicle_geometry import circle_relative_positions, geometry_options
    from .barrier import aligned_opinions
    info = td.get(('agents', 'info'))
    base = info.get('compact_node_base').detach()
    intent = info.get('compact_intent', None)
    if intent is None:
        loc = td.get(('agents', 'loc'), None)
        if loc is None:
            raise ValueError('Compact Value requires current-policy deterministic action intention')
        intent = loc.detach().tanh()
    state['node'] = torch.cat((base[..., :10], intent.detach(), base[..., 10:]), -1)
    pos, vel = [info.get('nod_world_'+key).detach() for key in ('pos', 'vel')]
    yaw = info.get('nod_world_yaw').detach().reshape(pos.shape[:-1])
    relative = pos.unsqueeze(-3)-pos.unsqueeze(-2)
    velocity = vel.unsqueeze(-3)-vel.unsqueeze(-2)
    ey, ny = yaw.unsqueeze(-1), yaw.unsqueeze(-2)
    d_yaw = ny-ey
    motion = info.get('compact_pair_motion').detach()
    speed, length = AGENTS['max_speed'], AGENTS['length']
    # Continuous closest approach of fixed-heading covering circles. Both
    # vehicles' observed velocities enter; no private plan or future label.
    circles, diameter = circle_relative_positions(relative, ey, ny, geometry_options(parameters))
    cv = velocity[..., None, None, :]
    time = (-(circles*cv).sum(-1)/cv.square().sum(-1).clamp_min(1e-12)).clamp(0, LOOKAHEAD)
    closest = (circles+time.unsqueeze(-1)*cv).norm(dim=-1)-diameter
    flat = closest.flatten(-2)
    which = flat.argmin(-1, keepdim=True)
    minimum = flat.gather(-1, which).squeeze(-1)
    when = time.flatten(-2).gather(-1, which).squeeze(-1)
    clearance = circles.norm(dim=-1).amin((-2, -1))-diameter
    closing = -(relative*velocity).sum(-1)/relative.norm(dim=-1).clamp_min(1e-8)
    available, z = aligned_opinions(td, state)
    variance = info.get('nod_opinion_variance', None)
    uncertainty = torch.ones_like(z)
    if variance is not None:
        ids = info.get('nod_neighbor_indices').long()
        dense = torch.zeros_like(z)
        finite = torch.isfinite(variance) & (variance >= 0)
        normalized = torch.where(finite, variance/(1+variance), 1.)
        dense.scatter_add_(-1, ids, normalized)
        uncertainty = torch.where(available, dense, uncertainty)
    pair = torch.cat((body_frame(relative, ey)/parameters.nod_sensing_range,
                      body_frame(velocity, ey)/speed,
                      d_yaw.sin().unsqueeze(-1), d_yaw.cos().unsqueeze(-1),
                      (motion[..., 0]*length/speed).unsqueeze(-1),
                      (motion[..., 1]*HISTORY_SECONDS/speed).unsqueeze(-1),
                      (clearance/length).unsqueeze(-1), (closing/speed).unsqueeze(-1),
                      (minimum/length).unsqueeze(-1), (when/LOOKAHEAD).unsqueeze(-1),
                      info.get('compact_pair_contact').to(pos.dtype).unsqueeze(-1),
                      motion[..., 2:3], z.unsqueeze(-1), uncertainty.unsqueeze(-1)), -1)
    if getattr(parameters, 'safety_value_map_route_features', False):
        pair = torch.cat((pair, info.get('compact_pair_map_routes').detach()), -1)
    state['pair'] = torch.where(state['mask'].unsqueeze(-1), pair.clamp(-5, 5), 0.)
    return state
