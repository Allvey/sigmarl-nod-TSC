"""Local, map-conditioned motion hypotheses for the shadow Safety Value."""

import math

import torch
from torch.nn.utils.rnn import pad_sequence

from .vehicle_geometry import circle_offsets, geometry_options


HORIZON = 1.0
FEATURE_DIM = 3
MAX_HEADING_ERROR = math.pi / 4
WAYPOINT_SLOTS = 3
WAYPOINT_NEAR_STEP = 4
WAYPOINT_FAR_STEP = 8
WAYPOINT_PREVIEW_STEPS = 32
# Shared near point, three (far x, far y, valid) slots, then two near-point offsets.
WAYPOINT_DIM = 2 + 3 * WAYPOINT_SLOTS + 2 * (WAYPOINT_SLOTS - 1)


def _segments(points):
    start = points[..., :-1, :]
    delta = points[..., 1:, :] - start
    length = delta.norm(dim=-1)
    tangent = delta / length.clamp_min(1e-8).unsqueeze(-1)
    arc_end = length.cumsum(-1)
    return start, tangent, length, arc_end


def _project(position, heading, start, tangent, length):
    offset = position.unsqueeze(-2) - start
    along = torch.minimum((offset * tangent).sum(-1).clamp_min(0), length)
    error = (offset - along.unsqueeze(-1) * tangent).square().sum(-1)
    aligned = (heading.unsqueeze(-2) * tangent).sum(-1) >= math.cos(MAX_HEADING_ERROR)
    return along, error.masked_fill(~aligned | (length <= 1e-8), torch.inf)


def _sample_pose(segments, segment, along, loop, pos, vel, yaw, times):
    """Advance along arc length, transporting the observed lateral/heading offset."""
    start, tangent, length, arc_end = segments
    row = torch.arange(len(pos), device=pos.device)
    initial_tangent = tangent[row, segment]
    projection = start[row, segment] + initial_tangent * along[:, None]
    progress = arc_end[row, segment] - length[row, segment] + along
    total = arc_end[:, -1].clamp_min(1e-8)
    speed = (vel * initial_tangent).sum(-1).clamp_min(0)
    travel = progress[:, None] + speed[:, None] * times
    arc = torch.where(loop[:, None], travel.remainder(total[:, None]), travel)
    index_range = torch.arange(length.shape[-1], device=pos.device)
    last = torch.where(length > 1e-8, index_range, 0).amax(-1)
    index = torch.searchsorted(arc_end, arc.contiguous(), right=True)
    index = torch.minimum(index, last[:, None])
    direction = tangent[row[:, None], index]
    # Keep the terminal tangent on open map snippets so a route end does not
    # create an artificial stop where the map catalog ends.
    distance = arc - (arc_end - length)[row[:, None], index]
    centers = start[row[:, None], index] + distance[..., None] * direction
    rotation = (torch.atan2(direction[..., 1], direction[..., 0])
                - torch.atan2(initial_tangent[:, 1], initial_tangent[:, 0])[:, None])
    offset = pos - projection
    c, s = rotation.cos(), rotation.sin()
    x, y = offset[:, 0, None], offset[:, 1, None]
    points = centers + torch.stack((c * x - s * y, s * x + c * y), -1)
    angles = yaw[:, None] + rotation
    # The forecast starts with the measured pose, even at a segment joint.
    points[:, 0] = pos
    angles[:, 0] = yaw
    return points, angles


def _straight(pos, vel, yaw, times):
    return pos[:, None] + vel[:, None] * times[:, None], yaw[:, None].expand(-1, len(times))


class PublicMapRoutes:
    """Projects observed poses onto all compatible directed routes in the map."""

    def __init__(self, parser, lane_width):
        self.match_radius = lane_width / 2
        self.branch_tolerance = lane_width / 5
        paths, loops, seen = [], [], set()
        catalog = (parser.reference_paths + parser.reference_paths_intersection
                   + parser.reference_paths_merge_in + parser.reference_paths_merge_out)
        for route in catalog:
            line, loop = route["center_line"], bool(route["is_loop"])
            # CPM supplies rotated starting points on the same directed loop.
            lanelets = tuple(route.get("lanelet_IDs", ()))
            if loop and lanelets:
                lanelets = min(lanelets[i:] + lanelets[:i] for i in range(len(lanelets)))
                if lanelets in seen:
                    continue
                seen.add(lanelets)
            if loop and not torch.allclose(line[0], line[-1], atol=1e-5, rtol=0):
                line = torch.cat((line, line[:1]))
            keep = torch.cat((line.new_ones(1, dtype=torch.bool),
                              (line[1:] - line[:-1]).norm(dim=-1) > 1e-8))
            line = line[keep]
            if len(line) >= 2:
                paths.append(line)
                loops.append(loop)
        self.n_routes = len(paths)
        if not paths:
            return
        # Repeat endpoints so padded segments have zero length.
        points = pad_sequence(paths, batch_first=True)
        sizes = torch.tensor([len(line) for line in paths], device=points.device)
        points = torch.where(torch.arange(points.shape[1], device=points.device)[None, :, None]
                             < sizes[:, None, None], points, points[
                                 torch.arange(len(paths), device=points.device), sizes - 1, None])
        self.geometry = _segments(points)
        self.loops = torch.tensor(loops, device=points.device)
        self._index_segments(points)

    def _index_segments(self, points):
        """Index nearby segments once, keeping the rollout cost local."""
        self.origin = points.flatten(end_dim=1).amin(0) - self.match_radius
        self.cell_size = 2 * self.match_radius
        extent = points.flatten(end_dim=1).amax(0) + self.match_radius - self.origin
        nx, ny = (extent / self.cell_size).floor().long().add(1).tolist()
        self.grid_shape = (nx, ny)
        start, tangent, length, _ = self.geometry
        end = start + tangent * length.unsqueeze(-1)
        lower = ((torch.minimum(start, end) - self.match_radius - self.origin)
                 / self.cell_size).floor().long().flatten(0, 1).tolist()
        upper = ((torch.maximum(start, end) + self.match_radius - self.origin)
                 / self.cell_size).floor().long().flatten(0, 1).tolist()
        cells = [[] for _ in range(nx * ny)]
        for segment, ((x0, y0), (x1, y1), nonempty) in enumerate(
                zip(lower, upper, length.flatten().gt(1e-8).tolist())):
            if nonempty:
                for x in range(max(0, x0), min(nx, x1 + 1)):
                    for y in range(max(0, y0), min(ny, y1 + 1)):
                        cells[x * ny + y].append(segment)
        width = max(map(len, cells))
        self.cells = torch.tensor([cell + [-1] * (width - len(cell)) for cell in cells],
                                  device=points.device)

    def _match(self, pos, yaw):
        heading = torch.stack((yaw.cos(), yaw.sin()), -1)
        start, tangent, length, _ = self.geometry
        cell = ((pos - self.origin) / self.cell_size).floor().long()
        nx, ny = self.grid_shape
        inside = ((cell >= 0) & (cell < cell.new_tensor((nx, ny)))).all(-1)
        ids = self.cells[cell[:, 0].clamp(0, nx - 1) * ny + cell[:, 1].clamp(0, ny - 1)]
        route, segment = ids.clamp_min(0) // length.shape[1], ids.clamp_min(0) % length.shape[1]
        along, error = _project(pos, heading, start[route, segment],
                                tangent[route, segment], length[route, segment])
        error = error.masked_fill((ids < 0) | ~inside[:, None], torch.inf)
        closest = error.new_full((len(pos), self.n_routes), torch.inf)
        closest.scatter_reduce_(1, route, error, reduce="amin")
        best = closest.amin(-1, keepdim=True).sqrt()
        admissible = closest <= torch.minimum(best + self.branch_tolerance,
                                              best.new_tensor(self.match_radius)).square()
        # Pick one projection per admissible route, with a stable tie break.
        cell_slot = torch.arange(ids.shape[-1], device=pos.device).expand_as(ids)
        at_minimum = (error == closest.gather(1, route)) & error.isfinite()
        slots = ids.new_full(closest.shape, ids.shape[-1])
        slots.scatter_reduce_(1, route, torch.where(at_minimum, cell_slot, ids.shape[-1]), "amin")
        vehicle, route_id = admissible.nonzero(as_tuple=True)
        slot = slots[vehicle, route_id]
        return (admissible, closest, vehicle, route_id,
                segment[vehicle, slot], along[vehicle, slot])

    def hypotheses(self, pos, vel, yaw, times):
        fallback, fallback_yaw = _straight(pos, vel, yaw, times)
        count = torch.zeros(len(pos), dtype=torch.long, device=pos.device)
        if not self.n_routes:
            return fallback[:, None], fallback_yaw[:, None], (count == 0)[:, None], count

        admissible, _, vehicle, route_id, segment, along = self._match(pos, yaw)
        ranks = admissible.long().cumsum(-1)[vehicle, route_id] - 1
        width = max(1, int(admissible.sum(-1).max()))
        points = fallback[:, None].expand(-1, width, -1, -1).clone()
        angles = fallback_yaw[:, None].expand(-1, width, -1).clone()
        valid = torch.zeros_like(angles[..., 0], dtype=torch.bool)
        if len(vehicle):
            points[vehicle, ranks], angles[vehicle, ranks] = _sample_pose(
                tuple(t[route_id] for t in self.geometry), segment,
                along, self.loops[route_id], pos[vehicle], vel[vehicle],
                yaw[vehicle], times)
            valid[vehicle, ranks] = True
        if width > 1:
            shared_prefix = ((points[:, :, None] - points[:, None, :]).square().sum(-1)
                             .amax(-1) <= (self.match_radius / 5) ** 2)
            heading_delta = angles[:, :, None] - angles[:, None, :]
            shared_prefix &= (heading_delta.cos().amin(-1) >= math.cos(math.pi / 15))
            # Compare only against previously retained candidates since
            # tolerance-based equality itself is not transitive.
            for rank in range(1, width):
                valid[:, rank] &= ~(shared_prefix[:, rank, :rank] & valid[:, :rank]).any(-1)
        count = valid.sum(-1)
        valid[:, 0] |= count == 0
        return points, angles, valid, count

    def waypoints(self, pos, yaw, vehicle_length):
        """Map-only near/far points, with distinct forward corridors and empty slots."""
        shape = (len(pos), WAYPOINT_SLOTS)
        empty = pos.new_zeros(*shape, 2)
        valid = torch.zeros(shape, device=pos.device, dtype=torch.bool)
        if not self.n_routes or not len(pos):
            return empty, empty.clone(), valid
        admissible, closest, vehicle, route, segment, along = self._match(pos, yaw)
        if not len(vehicle):
            return empty, empty.clone(), valid

        start, tangent, length, arc_end = (field[route] for field in self.geometry)
        row = torch.arange(len(route), device=pos.device)
        steps = torch.arange(WAYPOINT_PREVIEW_STEPS + 1, device=pos.device)
        progress = (arc_end - length)[row, segment] + along
        travel = progress[:, None] + steps * (vehicle_length / WAYPOINT_NEAR_STEP)
        total = arc_end[:, -1:]
        loop = self.loops[route, None]
        on_map = loop | (travel <= total + 1e-6)
        arc = torch.where(loop, travel.remainder(total), torch.minimum(travel, total))
        index = torch.searchsorted(arc_end, arc.contiguous(), right=True)
        last = torch.where(length > 1e-8, torch.arange(length.shape[-1], device=pos.device), 0).amax(-1)
        index = torch.minimum(index, last[:, None])
        distance = arc - (arc_end - length)[row[:, None], index]
        samples = start[row[:, None], index] + distance[..., None] * tangent[row[:, None], index]

        # Rank by match error, then available distance and finally catalog order.
        ranks = admissible.long().cumsum(-1)[vehicle, route] - 1
        width = int(admissible.sum(-1).max())
        candidates = pos.new_zeros(len(pos), width, len(steps), 2)
        candidates[vehicle, ranks] = samples
        extent = ranks.new_zeros(len(pos), width)
        extent[vehicle, ranks] = on_map.sum(-1) - 1
        error = pos.new_full(extent.shape, torch.inf)
        error[vehicle, ranks] = closest[vehicle, route]
        order = extent.argsort(dim=-1, descending=True, stable=True)
        order = order.gather(-1, error.gather(-1, order).argsort(dim=-1, stable=True))
        available = extent >= WAYPOINT_FAR_STEP
        chosen = ranks.new_zeros(shape)
        batch = torch.arange(len(pos), device=pos.device)
        for slot in range(WAYPOINT_SLOTS):
            eligible = available.gather(-1, order)
            valid[:, slot] = eligible.any(-1)
            selected = order[batch, eligible.long().argmax(-1)]
            chosen[:, slot] = selected
            common = steps <= torch.minimum(extent, extent[batch, selected, None])[..., None]
            separation = (candidates - candidates[batch, selected, None]).square().sum(-1)
            duplicate = (separation.masked_fill(~common, 0).amax(-1)
                         <= (self.match_radius / 5) ** 2)
            available &= ~duplicate

        paths = candidates[batch[:, None], chosen]
        extent = extent[batch[:, None], chosen]
        # Move the far point past the first useful separation from each other
        # branch, up to the mapped extent and the bounded spatial preview.
        separated = (paths[:, :, None] - paths[:, None, :]).square().sum(-1) >= self.match_radius ** 2
        separated &= valid[:, :, None, None] & valid[:, None, :, None]
        separated &= steps <= torch.minimum(extent[:, :, None], extent[:, None, :])[..., None]
        first = torch.where(separated, steps, len(steps)).amin(-1)
        far_step = first.masked_fill(first == len(steps), 0).amax(-1).clamp_min(WAYPOINT_FAR_STEP)
        far = paths[batch[:, None], torch.arange(WAYPOINT_SLOTS, device=pos.device), far_step]
        return (paths[..., WAYPOINT_NEAR_STEP, :].masked_fill(~valid[..., None], 0.),
                far.masked_fill(~valid[..., None], 0.), valid)


@torch.no_grad()
def route_waypoint_features(scenario, pos, yaw):
    """Encode public map points in each observer's normalized body frame."""
    from utilities.constants import AGENTS, SCENARIOS
    from .compact_value import body_frame

    if not hasattr(scenario, '_value_waypoint_routes'):
        lane_width = SCENARIOS[scenario.parameters.scenario_type]['lane_width']
        scenario._value_waypoint_routes = PublicMapRoutes(scenario.map.parser, lane_width)
    near, far, valid = scenario._value_waypoint_routes.waypoints(
        pos.flatten(0, 1), yaw.flatten(), AGENTS['length'])
    near, far, valid = (tensor.unflatten(0, pos.shape[:2]) for tensor in (near, far, valid))
    scale = scenario.normalizers.pos
    angle = yaw[:, :, None, None]
    near_local = body_frame(near[:, None] - pos[:, :, None, None], angle) / scale
    far_local = body_frame(far[:, None] - pos[:, :, None, None], angle) / scale
    valid = valid[:, None, :, :, None].expand_as(far_local[..., :1])
    slots = torch.cat((far_local, valid), -1).masked_fill(~valid, 0.)
    shared_near = near_local[..., 0, :].masked_fill(~valid[..., 0, :], 0.)
    offsets = (near_local[..., 1:, :] - near_local[..., :1, :]).masked_fill(~valid[..., 1:, :], 0.)
    return torch.cat((shared_near, slots.flatten(-2), offsets.flatten(-2)), -1)


def own_route_pose(path, count, loop, pos, vel, yaw, times, match_radius):
    """Use the observer's chosen route; on a bad match keep observed motion."""
    row = torch.arange(len(pos), device=pos.device)
    last = path[row, count - 1]
    first = path[:, 0]
    has_closure = (last - first).norm(dim=-1) <= 1e-5
    ids = torch.arange(path.shape[1] + 1, device=pos.device)[None]
    route_end = torch.where((loop & ~has_closure)[:, None], first, last)
    path = torch.where((ids < count[:, None]).unsqueeze(-1),
                       torch.cat((path, path[:, -1:]), -2), route_end[:, None])
    segments = _segments(path)
    heading = torch.stack((yaw.cos(), yaw.sin()), -1)
    along, error = _project(pos, heading, *segments[:3])
    best, index = error.min(-1)
    matched = best <= match_radius ** 2
    points, angles = _sample_pose(segments, index, along[row, index], loop, pos, vel, yaw, times)
    fallback, fallback_yaw = _straight(pos, vel, yaw, times)
    return (torch.where(matched[:, None, None], points, fallback),
            torch.where(matched[:, None], angles, fallback_yaw))


@torch.no_grad()
def route_pair_features(scenario, pos, vel, yaw):
    """For i→j, use only i's own route and map hypotheses from j's measured pose."""
    from utilities.constants import AGENTS, SCENARIOS

    p = scenario.parameters
    lane_width = SCENARIOS[p.scenario_type]["lane_width"]
    if not hasattr(scenario, "_compact_value_public_routes"):
        scenario._compact_value_public_routes = PublicMapRoutes(scenario.map.parser, lane_width)
    public_routes = scenario._compact_value_public_routes
    n_envs, n_agents = yaw.shape
    times = torch.linspace(0., HORIZON, math.ceil(HORIZON / p.dt) + 1,
                           device=pos.device, dtype=pos.dtype)
    flat_pos, flat_vel, flat_yaw = pos.flatten(0, 1), vel.flatten(0, 1), yaw.flatten()
    ref = scenario.ref_paths_agent_related
    ego_pos, ego_yaw = own_route_pose(
        ref.long_term.flatten(0, 1), ref.n_points_long_term.flatten().long(),
        ref.is_loop.flatten(), flat_pos, flat_vel, flat_yaw, times, lane_width / 2)
    neighbor_pos, neighbor_yaw, valid, count = public_routes.hypotheses(
        flat_pos, flat_vel, flat_yaw, times)
    geometry = geometry_options(p)
    ego_circle, radius = circle_offsets(ego_yaw, geometry)
    neighbor_circle, _ = circle_offsets(neighbor_yaw, geometry)
    ego_circle = ego_circle + ego_pos.unsqueeze(-2)
    neighbor_circle = neighbor_circle + neighbor_pos.unsqueeze(-2)
    visible = torch.cdist(pos, pos) <= p.nod_sensing_range
    visible &= ~torch.eye(n_agents, dtype=torch.bool, device=pos.device)
    env, ego_id, neighbor_id = visible.nonzero(as_tuple=True)
    ego, neighbor = env * n_agents + ego_id, env * n_agents + neighbor_id
    result = pos.new_zeros(n_envs, n_agents, n_agents, FEATURE_DIM)
    counts = count.new_zeros(n_envs, n_agents, n_agents)
    if len(ego):
        candidate_valid = valid[neighbor]
        separation = (neighbor_circle[neighbor].unsqueeze(-3)
                      - ego_circle[ego, None, :, :, None, :])
        clearance = separation.square().sum(-1).amin((-2, -1)).sqrt() - 2 * radius
        minimum, when = clearance.min(-1)
        closest, route = minimum.masked_fill(~candidate_valid, torch.inf).min(-1, keepdim=True)
        time_fraction = times[when.gather(-1, route).squeeze(-1)] / HORIZON
        hazard_fraction = ((minimum < geometry["buffer"]) & candidate_valid).sum(-1) / candidate_valid.sum(-1)
        result[env, ego_id, neighbor_id] = torch.stack(
            (closest.squeeze(-1) / AGENTS["length"], time_fraction, hazard_fraction), -1)
        counts[env, ego_id, neighbor_id] = count[neighbor]
    return result, counts
