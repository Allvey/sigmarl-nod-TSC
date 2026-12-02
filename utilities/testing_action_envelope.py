"""Testing-only A1 filter with optional local-opinion neighbor hypotheses."""
import csv
import json
import math
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from utilities.nod_marl.action_envelope import held_twist_rollout
from utilities.nod_marl.execution_envelope import (
    BicycleExecution, execution_step, project_execution_action, execution_clearance,
    RECOVERY_GUARD_HORIZON, RECOVERY_CLEARANCE_TOL, RECOVERY_RISK_TOL,
)
from utilities.nod_marl.vehicle_geometry import geometry_options
from utilities.nod_marl.opinion_envelope import cached_cooperation, conditional_neighbors

ENVELOPE_VERSION = 'action_envelope_a1_v3'
OPINION_ENVELOPE_VERSION = 'action_envelope_opinion_v1'


class ObservedYawHistory:
    """Finite-difference yaw only across consecutive visible frames of one life."""
    def __init__(self, dt):
        self.dt = dt
        self.frames = {}
        self.ego_generations = {}

    def update(self, env, ego_generation, step, ids, states, velocities, generations):
        if self.ego_generations.get(env) != ego_generation:
            self.frames = {k: v for k, v in self.frames.items() if k[0] != env}
            self.ego_generations[env] = ego_generation
        twists = torch.cat((velocities, velocities.new_zeros(len(ids), 1)), -1)
        sources = []
        for n, index in enumerate(ids):
            key = (env, index)
            generation = int(generations[n])
            previous = self.frames.get(key)
            source = 'first_observation'
            if previous is not None and previous[0] == generation and previous[1] + 1 == step:
                # Generation changes identify respawns. A displacement check also
                # rejects external teleports without inventing an angular rate.
                displacement = float((states[n, :2] - previous[2][:2]).norm())
                travel = self.dt * max(float(velocities[n].norm()), previous[3])
                if displacement <= travel + .05:
                    difference = states[n, 2] - previous[2][2]
                    twists[n, 2] = torch.atan2(difference.sin(), difference.cos()) / self.dt
                    source = 'consecutive_observed_yaw'
                else:
                    source = 'discontinuity'
            self.frames[key] = (generation, step, states[n].detach().clone(), float(velocities[n].norm()))
            sources.append(source)
        # Do not retain observations of vehicles now outside the sensor set.
        visible = set(ids)
        self.frames = {k: v for k, v in self.frames.items() if k[0] != env or k[1] in visible}
        return twists, sources


class TestingActionEnvelopePolicy(nn.Module):
    """Run the entire original policy, then replace only A1's executed command.

    Neighbors are the locally sensed IDs; their translation and yaw history are
    extrapolated as constant body twists. rho=0 grants no extra neighbor yielding.
    A clearance certificate is conditional on this motion model, not an actual
    traffic safety guarantee. Empty certified grids trigger guarded risk recovery.
    """
    __test__ = False

    def __init__(self, policy, scenario, output_dir, *, priority_module=None,
                 horizon=1., substep=.02, speed_count=21, steering_count=41,
                 opinion=False, fixed_rho=None):
        super().__init__()
        p = scenario.parameters
        if not p.is_testing_mode or p.is_continue_train:
            raise ValueError('Action envelope is available only for testing')
        if not (math.isfinite(horizon) and math.isfinite(substep) and horizon > 0 and substep > 0):
            raise ValueError('horizon/substep must be finite and positive')
        if speed_count < 3 or speed_count % 2 != 1 or steering_count < 3 or steering_count % 2 != 1:
            raise ValueError('Use odd grid counts >=3 (include zero speed/steering)')
        if opinion and fixed_rho is not None:
            raise ValueError('Choose cached opinion or a fixed rho, not both')
        if fixed_rho is not None and not 0 <= fixed_rho <= 1:
            raise ValueError('fixed_rho must be finite and in [0,1]')
        self.use_opinion, self.fixed_rho = opinion, fixed_rho
        self.cooperation_mode = 'online' if opinion else 'fixed' if fixed_rho is not None else 'none'
        self.policy, self.priority_module = policy, priority_module
        self.scenario = scenario
        self.horizon, self.substep = horizon, substep
        self.speed_count, self.steering_count = speed_count, steering_count
        self.geometry = geometry_options(p)
        self.execution = BicycleExecution.from_agent(scenario.world.agents[0], scenario.world)
        if horizon < self.execution.dt:
            raise ValueError('Envelope horizon must cover at least one environment tick')
        self.previous_actions = {}
        self.history = ObservedYawHistory(float(p.dt))
        self.snapshots = {}
        self.counts = Counter()
        self.decision_refs = []
        self.solve_ms = 0.
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._file = (self.output_dir / 'action_envelope.csv').open('w', newline='', buffering=1)
        self.fields = ('env', 'step', 't_sec', 'ego_generation', 'ego_state', 'ego_motion',
                       'ego_steering_state', 'predicted_next_pose', 'predicted_next_motion',
                       'neighbors', 'yaw_sources', 'neighbor_observations',
                       'nominal_speed', 'nominal_steering_rad', 'effective_nominal_speed',
                       'effective_nominal_steering_rad', 'command_speed', 'command_steering_rad',
                       'adopted_speed', 'adopted_steering_rad', 'status', 'reason',
                       'nominal_clearance_lower_m', 'adopted_clearance_lower_m',
                       'nominal_violation_m', 'adopted_violation_m', 'model_certified',
                       'correction_cost', 'feasible_nodes', 'nominal_road_pass',
                       'adopted_road_pass', 'road_guard_active',
                       'recovery_physical_risk', 'recovery_buffer_risk',
                       'brake_physical_risk', 'brake_buffer_risk',
                       'recovery_near_guard_pass', 'recovery_candidates',
                       'cooperation_mode', 'cooperation_neighbors', 'conditional_model_certified',
                       'baseline_adopted_clearance_m', 'baseline_status', 'baseline_command',
                       'conditional_fallback', 'solve_ms')
        self.writer = csv.DictWriter(self._file, fieldnames=self.fields)
        self.writer.writeheader()

    def settings(self):
        model = {key: value if not isinstance(value, float) or math.isfinite(value) else None
                 for key, value in asdict(self.execution).items()}
        return dict(version=ENVELOPE_VERSION if self.cooperation_mode == 'none' else OPINION_ENVELOPE_VERSION,
                    ego_agent=1, rho='cached_(z+1)/2' if self.use_opinion else self.fixed_rho or 0.,
                    cooperation_mode=self.cooperation_mode,
                    conditional_safety='assumes_selected_neighbor_commands_are_executed',
                    missing_or_unreachable_opinion='original_observed_motion',
                    model_certified_semantics='no_extra_yield_observed_twist_model',
                    horizon=self.horizon, substep=self.substep,
                    speed_count=self.speed_count, steering_count=self.steering_count,
                    geometry=self.geometry, neighbor_prediction=(
                        'observed_constant_body_twist' if self.cooperation_mode == 'none' else
                        'observed_twist_with_conditional_bicycle_hypotheses'),
                    first_observation_yaw_rate=0, sensor_range=float(self.scenario.parameters.nod_sensing_range),
                    execution_model=model, extra_clearance_margin_m=.005,
                    max_filter_steering_change_deg=12, continuity_weight=.25,
                    forward_request_allows_reverse_projection=False,
                    recovery='guarded_lexicographic_circle_deficit_reduction',
                    recovery_guard_horizon_s=RECOVERY_GUARD_HORIZON,
                    recovery_clearance_tolerance_m=RECOVERY_CLEARANCE_TOL,
                    recovery_risk_tolerance_m2=RECOVERY_RISK_TOL,
                    recovery_time_weight='exp(-t/guard_horizon), normalized integral',
                    recovery_order=['physical_circle_deficit', 'buffer_deficit', 'command_cost'],
                    road_constraints='next_tick_no_new_contact',
                    certificate='conditional_on_discrete_execution_interpolation_and_neighbor_extrapolation')

    def _road_checker(self, env, state):
        """Match the existing scene's contact definition for the next tick only.

        A full held turn need not follow the route for the entire horizon.
        Already-contacting states do not get trapped behind a no-contact gate.
        """
        from utilities.helper_scenario import get_rectangle_vertices
        from utilities.road_collision import lane_boundary_collision
        physical = getattr(self.scenario, 'road_boundary_collision', None)
        refs = getattr(self.scenario, 'ref_paths_agent_related', None)
        if physical is None and refs is None:
            return None
        if physical is None:
            left = refs.left_boundary[env, 0].detach().clone()
            right = refs.right_boundary[env, 0].detach().clone()

        def collision(poses):
            shape = poses.shape[:-1]
            flat = poses.reshape(-1, 3)
            vertices = get_rectangle_vertices(flat[:, :2], flat[:, 2:3],
                width=self.geometry['width'], length=self.geometry['length'])
            if physical is not None:
                result = physical(vertices)
            else:
                # Chunk the existing boundary intersection routine on long maps.
                result = torch.cat([lane_boundary_collision(
                    chunk, left.to(chunk).expand(len(chunk), -1, -1),
                    right.to(chunk).expand(len(chunk), -1, -1),
                    margin=self.scenario.lane_collision_margin)
                    for chunk in vertices.split(64)])
            return result.reshape(shape)

        if bool(collision(state)):
            return None
        return lambda poses: ~collision(poses)

    def forward(self, td):
        p = self.scenario.parameters
        if p.is_using_prioritized_marl and self.priority_module is not None:
            from utilities.helper_training import prioritized_ap_policy
            td = prioritized_ap_policy(td, self.policy, self.priority_module,
                                      self.scenario.observations.nearing_agents_indices,
                                      p.prioritization_method)
        else:
            td = self.policy(td)
        # Clone: leave all other agents' actions bitwise unchanged.
        actions = td.get(('agents', 'action')).clone()
        positions = td.get(('agents', 'info', 'nod_world_pos'))
        velocities = td.get(('agents', 'info', 'nod_world_vel'))
        # VMAS scalar info may include a trailing singleton feature dimension.
        yaws = td.get(('agents', 'info', 'nod_world_yaw')).reshape(positions.shape[:-1])
        generations = td.get(('agents', 'info', 'nod_ego_generation')).reshape(positions.shape[:-1])
        neighbors = td.get(('agents', 'info', 'nod_neighbor_indices'))
        for env in range(actions.shape[0]):
            started = time.perf_counter()
            step = int(self.scenario.timer.step[env])
            gen = int(generations[env, 0])
            state = torch.cat((positions[env, 0], yaws[env, 0].reshape(1)))
            # Use visibility, not NOD's interaction/approach mask. A currently
            # harmless visible neighbor may be hit by a different candidate turn.
            ids = sorted({int(i) for i in neighbors[env, 0].flatten().tolist()
                          if 0 < int(i) < positions.shape[1] and
                          float((positions[env, int(i)] - state[:2]).norm()) <= p.nod_sensing_range})
            other = torch.cat((positions[env, ids], yaws[env, ids, None]), -1)
            twist, sources = self.history.update(env, gen, step, ids, other,
                                                 velocities[env, ids], generations[env, ids])
            nominal = actions[env, 0].detach().clone()
            if not torch.isfinite(nominal).all():
                raise ValueError('Actor produced non-finite A1 action')
            agent = self.scenario.world.agents[0]
            motion = torch.cat((velocities[env, 0], agent.state.ang_vel[env].reshape(1))).detach().clone()
            steering_state = agent.dynamics.control_state()[env, 1].detach().clone()
            previous = self.previous_actions.get(env)
            previous = (previous[2] if previous is not None and previous[:2] == (gen, step-1)
                        else None)
            road_checker = self._road_checker(env, state)
            baseline = project_execution_action(
                state, motion, nominal, steering_state, other, twist, self.geometry, self.execution,
                previous=previous, road_checker=road_checker, horizon=self.horizon,
                substep=self.substep, speed_count=self.speed_count, steering_count=self.steering_count)
            selected = baseline
            prediction, cooperation = None, []
            conditional_fallback = False
            if self.cooperation_mode != 'none':
                if self.use_opinion:
                    rho, known, z = cached_cooperation(td, positions, generations, ids, env=env)
                else:
                    rho = nominal.new_full((len(ids),), self.fixed_rho)
                    known, z = torch.ones_like(rho, dtype=torch.bool), torch.zeros_like(rho)
                prediction, cooperation = conditional_neighbors(
                    state, motion, nominal, steering_state, other, twist, rho,
                    self.geometry, self.execution, horizon=self.horizon, substep=self.substep)
                for j, record in enumerate(cooperation):
                    record.update(agent=ids[j]+1, opinion_valid=bool(known[j]),
                                  z=float(z[j]) if self.use_opinion and known[j] else None)
                if prediction is not None:
                    conditional = project_execution_action(
                        state, motion, nominal, steering_state, other, twist, self.geometry, self.execution,
                        previous=previous, road_checker=road_checker, horizon=self.horizon,
                        substep=self.substep, speed_count=self.speed_count, steering_count=self.steering_count,
                        neighbor_prediction=prediction)
                    if conditional[0].status in ('kept', 'projected'):
                        selected = conditional
                    else:
                        # Freeze v3 recovery: do not recover against an optimistic prediction.
                        conditional_fallback = True
            result, nominal_check, adopted_check, feasible_nodes = selected
            command = result.action
            status, reason, before, after, cost = (result.status, result.reason,
                result.nominal_clearance_lower, result.clearance_lower, result.cost)
            _, _, effective = execution_step(state, motion, nominal, steering_state, self.execution)
            _, _, adopted = execution_step(state, motion, command, steering_state, self.execution)
            self.previous_actions[env] = (gen, step, command.detach().clone())
            actions[env, 0] = command
            baseline_adopted = (execution_clearance(state, motion, command, steering_state, other, twist,
                self.geometry, self.execution, horizon=self.horizon, substep=self.substep,
                road_checker=road_checker) if selected is not baseline else adopted_check)
            conditional_certified = status in ('kept', 'projected') and after >= .005 and bool(adopted_check['road_pass'])
            certified = conditional_certified and float(baseline_adopted['lower_bound']) >= .005
            conditional_only = conditional_certified and not certified
            if conditional_only:
                status = 'conditional_'+status
            recovery = adopted_check.get('recovery', {})
            elapsed = (time.perf_counter() - started) * 1000
            self.counts[status] += 1
            self.counts['decisions'] += 1
            self.counts['uncertified'] += int(not certified)
            self.counts['nominal_next_road_contact'] += int(not bool(nominal_check['road_pass']))
            self.solve_ms += elapsed
            predicted = adopted_check['rollout']['first_next'].detach().cpu()
            predicted_motion = adopted_check['rollout']['first_motion'].detach().cpu()
            self.decision_refs.append((env, step, gen, status, predicted))
            self.writer.writerow(dict(env=env, step=step, t_sec=step * p.dt, ego_generation=gen,
                ego_state=json.dumps(state.tolist()),
                ego_motion=json.dumps(motion.tolist()), ego_steering_state=float(steering_state),
                predicted_next_pose=json.dumps(predicted.tolist()),
                predicted_next_motion=json.dumps(predicted_motion.tolist()),
                neighbors=';'.join(str(i+1) for i in ids), yaw_sources=';'.join(sources),
                neighbor_observations=json.dumps([
                    dict(agent=i+1, generation=int(generations[env, i]),
                         state=other[n].tolist(), twist=twist[n].tolist())
                    for n, i in enumerate(ids)]),
                nominal_speed=float(nominal[0]), nominal_steering_rad=float(nominal[1]),
                effective_nominal_speed=float(effective[0]), effective_nominal_steering_rad=float(effective[1]),
                command_speed=float(command[0]), command_steering_rad=float(command[1]),
                adopted_speed=float(adopted[0]), adopted_steering_rad=float(adopted[1]),
                status=status, reason=reason, nominal_clearance_lower_m=before,
                adopted_clearance_lower_m=after, nominal_violation_m=max(0., -before),
                adopted_violation_m=max(0., -after), model_certified=certified,
                correction_cost=cost, feasible_nodes=feasible_nodes if feasible_nodes is not None else '',
                nominal_road_pass=bool(nominal_check['road_pass']),
                adopted_road_pass=bool(adopted_check['road_pass']), road_guard_active=road_checker is not None,
                recovery_physical_risk=recovery.get('physical_risk', ''),
                recovery_buffer_risk=recovery.get('buffer_risk', ''),
                brake_physical_risk=recovery.get('brake_physical_risk', ''),
                brake_buffer_risk=recovery.get('brake_buffer_risk', ''),
                recovery_near_guard_pass=recovery.get('near_guard_pass', ''),
                recovery_candidates=recovery.get('candidates', ''),
                cooperation_mode=self.cooperation_mode, cooperation_neighbors=json.dumps(cooperation),
                conditional_model_certified=conditional_certified,
                baseline_adopted_clearance_m=float(baseline_adopted['lower_bound']),
                baseline_status=baseline[0].status, baseline_command=json.dumps(baseline[0].action.tolist()),
                conditional_fallback=conditional_fallback,
                solve_ms=elapsed))
            times = adopted_check['rollout']['times']
            self.snapshots[env] = dict(generation=gen, step=step, status=status, certified=certified,
                nominal=effective.detach().cpu(), adopted=adopted.detach().cpu(),
                before=before, after=after, neighbor_count=len(ids),
                next_speed=float(predicted_motion[:2].norm()),
                recovery=recovery,
                conditional=conditional_only, cooperation=cooperation,
                baseline_clearance=float(baseline_adopted['lower_bound']),
                road_guard=road_checker is not None,
                nominal_path=nominal_check['rollout']['path'].detach().cpu(),
                adopted_path=adopted_check['rollout']['path'].detach().cpu(),
                observed_neighbor_paths=(held_twist_rollout(other, twist, times).detach().cpu()
                                         if prediction is not None and selected is not baseline else []),
                neighbor_paths=(prediction['path'] if prediction is not None and selected is not baseline
                                else held_twist_rollout(other, twist, times)).detach().cpu())
        td.set(('agents', 'action'), actions)
        return td

    def close(self, rollout=None):
        if self._file.closed:
            return
        self._file.close()
        summary = dict(settings=self.settings(), counts=dict(self.counts),
                       mean_solve_ms=self.solve_ms / max(1, self.counts['decisions']),
                       rollout_complete=rollout is not None)
        if rollout is not None:
            # next contains pre-respawn contacts/counters; final world state may
            # already have been reset. These are environment-wide event counts.
            for key in ('testing_vehicle_collision_events', 'testing_road_collision_events'):
                values = rollout.get(('next', 'agents', 'info', key), default=None)
                summary[key] = int(values.max()) if values is not None else None
            for source, target in (('is_collision_with_agents', 'a1_vehicle_contact_frames'),
                                   ('testing_road_contact', 'a1_road_contact_frames')):
                values = rollout.get(('next', 'agents', 'info', source), default=None)
                if values is not None:
                    summary[target] = int(values.select(2, 0).sum())
            # Keep actual successor contacts separate from predicted clearances.
            # Align by rollout index, including the last step without a callback.
            per_env = Counter()
            with (self.output_dir / 'action_envelope_outcomes.csv').open('w', newline='') as file:
                fields = ('env', 'rollout_index', 'step', 'ego_generation', 'status',
                          'vehicle_contact', 'road_contact', 'route_error_m',
                          'prediction_valid', 'position_error_m', 'yaw_error_rad')
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                position_errors, yaw_errors = [], []
                for env, step, gen, status, prediction in self.decision_refs:
                    index = per_env[env]
                    per_env[env] += 1
                    row = dict(env=env, rollout_index=index, step=step,
                               ego_generation=gen, status=status)
                    for source, target in (('is_collision_with_agents', 'vehicle_contact'),
                                           ('testing_road_contact', 'road_contact'),
                                           ('testing_route_error', 'route_error_m')):
                        values = rollout.get(('next', 'agents', 'info', source), default=None)
                        if values is not None:
                            row[target] = float(values[env, index, 0].reshape(-1)[0])
                    actual_pos = rollout.get(('next', 'agents', 'info', 'nod_world_pos'), default=None)
                    actual_yaw = rollout.get(('next', 'agents', 'info', 'nod_world_yaw'), default=None)
                    actual_gen = rollout.get(('next', 'agents', 'info', 'nod_ego_generation'), default=None)
                    valid = (actual_pos is not None and actual_yaw is not None and actual_gen is not None
                             and int(actual_gen[env, index, 0].reshape(-1)[0]) == gen)
                    row['prediction_valid'] = valid
                    if valid:
                        xy = actual_pos[env, index, 0].detach().cpu()
                        yaw = actual_yaw[env, index, 0].detach().cpu().reshape(-1)[0]
                        error = float((prediction[:2]-xy).norm())
                        angle = prediction[2]-yaw
                        yaw_error = float(torch.atan2(angle.sin(), angle.cos()).abs())
                        row.update(position_error_m=error, yaw_error_rad=yaw_error)
                        position_errors.append(error)
                        yaw_errors.append(yaw_error)
                    writer.writerow(row)
                summary['one_step_prediction'] = dict(valid_steps=len(position_errors),
                    position_mean_m=sum(position_errors)/len(position_errors) if position_errors else None,
                    position_max_m=max(position_errors) if position_errors else None,
                    yaw_max_rad=max(yaw_errors) if yaw_errors else None)
        with (self.output_dir / 'action_envelope_summary.json').open('w') as file:
            json.dump(summary, file, indent=2, allow_nan=False)

    def render_geoms(self, env_index):
        """Native VMAS geometry: dashed nominal, solid adopted, thin neighbors."""
        from vmas.simulator import rendering
        snap = self.snapshots.get(env_index)
        if snap is None or int(self.scenario.nod_agent_generation[env_index, 0]) != snap['generation']:
            return []
        geoms = []

        def line(points, color, width):
            geom = rendering.PolyLine(v=points[:, :2], close=False)
            geom.add_attr(rendering.Transform())
            geom.set_color(*color)
            geom.set_linewidth(width)
            geoms.append(geom)

        for path in snap['neighbor_paths']:
            line(path, (.6, .4, .7), 1)
        for path in snap['observed_neighbor_paths']:
            for i in range(0, len(path)-1, 3):
                line(path[i:i+2], (.55, .55, .55), 1)
        for i in range(0, len(snap['nominal_path'])-1, 3):
            line(snap['nominal_path'][i:i+2], (1., .45, 0.), 3)
        adopted_color = ((.0, .6, .65) if snap['conditional'] else
                         (.1, .3, 1.) if snap['certified'] else (.9, .05, .1))
        line(snap['adopted_path'], adopted_color, 3)
        for path, color in ((snap['nominal_path'], (1., .45, 0.)),
                             (snap['adopted_path'], adopted_color)):
            geom = rendering.make_circle(radius=.018, filled=False)
            transform = rendering.Transform()
            transform.set_translation(float(path[-1, 0]), float(path[-1, 1]))
            geom.add_attr(transform)
            geom.set_color(*color)
            geoms.append(geom)
        compact = self.scenario.compact_hud
        height = self.scenario.viewer_size[1]
        font, spacing = (9, 15) if compact else (12, 22)
        clearance = lambda d: 'N/A' if math.isinf(d) else f'{d:+.3f}m'
        assumption = 'rho=0' if self.cooperation_mode == 'none' else 'online z' if self.use_opinion else f'rho={self.fixed_rho:g}'
        lines = [f"A1 envelope {assumption} | {snap['status']} | decision t={snap['step'] * self.scenario.parameters.dt:.2f}s",
                 'Blue: observed-model pass | Cyan: assumes yielding | Red: recovery',
                 f"v {snap['nominal'][0]:.2f}->{snap['adopted'][0]:.2f}m/s; "
                 f"steer {math.degrees(snap['nominal'][1]):+.1f}->{math.degrees(snap['adopted'][1]):+.1f}deg",
                 f"Model clearance {clearance(snap['before'])}->{clearance(snap['after'])}; neighbors={snap['neighbor_count']}",
                 f"VMAS execution v3 | next speed={snap['next_speed']:.2f}m/s | road guard={'next tick' if snap['road_guard'] else 'inactive'}"]
        if self.cooperation_mode != 'none':
            lines.append(f"Adopted: observed clearance={clearance(snap['baseline_clearance'])}; "
                         'purple=assumed neighbor, grey dashed=observed')
            active = [r for r in snap['cooperation'] if r['requested_rho'] > 0]
            for record in active[:3]:
                z = 'N/A' if record['z'] is None else f"{record['z']:+.2f}"
                lines.append(f"A1->A{record['agent']}: z={z}, rho={record['requested_rho']:.2f}, "
                             f"achieved={record['achieved_rho']:.2f} [{record['reason']}]")
        if snap['recovery']:
            risk = snap['recovery']
            lines.append(f"Recovery risk {risk['brake_physical_risk']:.2g}->{risk['physical_risk']:.2g}; "
                         f"buffer {risk['brake_buffer_risk']:.2g}->{risk['buffer_risk']:.2g}; "
                         f"near guard={'pass' if risk['near_guard_pass'] else 'FAIL'}")
        from utilities.map_asset_rendering import overlay_text_rows
        lines = overlay_text_rows(lines, min(640, self.scenario.viewer_size[0] - 24), font)
        # Below the existing upper-left collision counters.
        counter_spacing = 17 if compact else .1 * getattr(self.scenario, 'resolution_factor', 300)
        top = height - 6 * counter_spacing - font - 12
        for i, text in enumerate(lines):
            geom = rendering.TextLine(text=text, x=12, y=top - i*spacing,
                                      font_size=font)
            geom.add_attr(rendering.Transform())
            geom.set_color(0., 0., 0.)
            geoms.append(geom)
        return geoms
