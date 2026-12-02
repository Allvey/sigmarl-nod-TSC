"""Read-only, post-rollout comparison of held-command forecasts and execution.

Prediction inputs are current cached local observations and the sampled action.
Future world poses/contact labels are used only as evaluation targets. Absence
of contact under a replanning policy is not proof that a held-action forecast
was a false alarm. Sampled actual clearance is not a continuous-time certificate.
"""
import csv
import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch
from tensordict import TensorDict

from .nod_marl.action_envelope import held_twist_rollout, circle_twist_kinematics
from .nod_marl.barrier import aligned_opinions
from .nod_marl.envelope_training import visible_pairs, observed_yaw_rates
from .nod_marl.execution_envelope import BicycleExecution, aligned_path_clearance
from .nod_marl.opinion_envelope import batched_conditional_neighbors
from .nod_marl.vehicle_geometry import geometry_options, pair_clearance

AUDIT_VERSION = 'prediction_audit_v1'
ROOT_FIELDS = ('nod_world_pos', 'nod_world_vel', 'nod_world_yaw', 'nod_ego_generation',
               'nod_neighbor_indices', 'nod_neighbor_generation', 'nod_edge_mask',
               'action_envelope_yaw_rate', 'action_envelope_control')
CACHE_FIELDS = ('nod_actor_edge_context', 'nod_actor_edge_mask', 'nod_actor_context_ready',
                'nod_opinion_active')
NEXT_FIELDS = ('nod_world_pos', 'nod_world_vel', 'nod_world_yaw', 'nod_ego_generation',
               'testing_pair_contact', 'testing_road_contact')


def _safe_json(value):
    if isinstance(value, dict):
        return {k: _safe_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe_json(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _pose(info):
    p = info['nod_world_pos']
    return torch.cat((p, info['nod_world_yaw'].reshape(*p.shape[:-1], 1)), -1)


def _events(contacts, road, generation, done, dt):
    """One event per unordered rising pair; a new life ends old contacts."""
    b, steps, n = generation.shape
    events, road_events = [], 0
    for env in range(b):
        previous = torch.zeros(n, n, dtype=torch.bool)
        previous_road = torch.zeros(n, dtype=torch.bool)
        for t in range(steps):
            if t:
                same = generation[env, t] == generation[env, t-1]
                previous &= same[:, None] & same[None, :] & ~done[env, t-1]
                previous_road &= same & ~done[env, t-1]
            current = torch.triu(contacts[env, t] | contacts[env, t].T, diagonal=1)
            for i, j in (current & ~previous).nonzero(as_tuple=False).tolist():
                events.append(dict(id=len(events)+1, env=env, outcome_index=t,
                                   time_s=(t+1)*dt, pair=[i+1, j+1], forecasts=[]))
            road_events += int((road[env, t] & ~previous_road).sum())
            previous, previous_road = current.clone(), road[env, t].clone()
    return events, road_events


class EnvelopePredictionAudit:
    """No policy calls, action replacement, parameter updates or RNG draws."""
    def __init__(self, output_dir, model, geometry, sensing_range, *, horizon=1., substep=.02,
                 chunk_size=128):
        self.output_dir = Path(output_dir)
        self.model, self.geometry, self.sensing_range = model, geometry, sensing_range
        ticks = round(horizon/model.dt)
        if ticks < 1 or abs(ticks*model.dt-horizon) > 1e-6 or substep <= 0 or chunk_size < 1:
            raise ValueError('Audit horizon must be a positive whole number of environment ticks')
        self.horizon, self.substep, self.chunk_size = horizon, substep, chunk_size
        self.windows = sorted({k for k in (1, round(.25/model.dt), round(.5/model.dt), ticks)
                               if 1 <= k <= ticks})

    @classmethod
    def from_scenario(cls, scenario, output_dir, *, horizon=1.):
        models = [BicycleExecution.from_agent(a, scenario.world) for a in scenario.world.agents]
        if any(m != models[0] for m in models[1:]):
            raise ValueError('Prediction audit requires homogeneous vehicle dynamics')
        return cls(output_dir, models[0], geometry_options(scenario.parameters),
                   scenario.parameters.nod_sensing_range, horizon=horizon,
                   substep=scenario.parameters.action_envelope_substep,
                   chunk_size=scenario.parameters.action_envelope_chunk_size)

    def settings(self):
        return dict(version=AUDIT_VERSION, model=asdict(self.model), geometry=self.geometry,
                    sensing_range=self.sensing_range, horizon=self.horizon, substep=self.substep,
                    chunk_size=self.chunk_size, windows_s=[k*self.model.dt for k in self.windows],
                    action_changes=False, forecast='current_local_observations_only')

    def _inputs(self, rollout):
        if len(rollout.batch_size) != 2 or not rollout.batch_size[1]:
            raise ValueError('Prediction audit needs ordered [environment,time] transitions')
        result = TensorDict({}, batch_size=rollout.batch_size)
        for prefix, names in [(('agents', 'info'), ROOT_FIELDS),
                              (('next', 'agents', 'info'), NEXT_FIELDS)]:
            for name in names:
                value = rollout.get(prefix+(name,), default=None)
                if value is None:
                    raise ValueError(f'Missing audit field {name}; rerun main_testing with --audit-envelopes')
                result.set(prefix+(name,), value.detach().cpu().clone())
        for name in CACHE_FIELDS:
            value = rollout.get(('agents', 'info', name), default=None)
            if value is not None:
                result.set(('agents', 'info', name), value.detach().cpu().clone())
        for key in [('agents', 'action'), ('next', 'done')]:
            result.set(key, rollout.get(key).detach().cpu().clone())
        return result

    @torch.no_grad()
    def run(self, rollout):
        td = self._inputs(rollout)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # A compact replay allows subsequent analysis without another simulation.
        torch.save(dict(settings=self.settings(), rollout=td), self.output_dir/'audit_inputs.pth')
        info, following = td['agents', 'info'], td['next', 'agents', 'info']
        state, actual = _pose(info), _pose(following)
        b, steps, n = state.shape[:3]
        dt = self.model.dt
        gen = info['nod_ego_generation'].reshape(b, steps, n)
        next_gen = following['nod_ego_generation'].reshape_as(gen)
        done = td['next', 'done'].reshape(b, steps, -1).any(-1)
        contacts = following['testing_pair_contact'].bool().reshape(b, steps, n, n)
        contacts = contacts | contacts.transpose(-1, -2)
        road = following['testing_road_contact'].bool().reshape(b, steps, n)
        events, road_events = _events(contacts, road, next_gen, done, dt)
        wanted = {}
        for event in events:
            for length in self.windows:
                t = event['outcome_index']+1-length
                for ego, neighbor in [event['pair'], event['pair'][::-1]]:
                    ref = dict(ego=ego, neighbor=neighbor, decision_index=t,
                               decision_time_s=t*dt, horizon_s=length*dt,
                               status='before_record_start' if t < 0 else 'not_visible_at_decision')
                    event['forecasts'].append(ref)
                    if t >= 0:
                        wanted[event['env'], t, ego-1, neighbor-1, length] = ref

        visible = visible_pairs(state[..., :2], info['nod_neighbor_indices'].long(), self.sensing_range)
        rates, history_valid, _ = observed_yaw_rates(info, visible, done, dt)
        flat_state = state.flatten(0, 1)
        flat_vel = info['nod_world_vel'].flatten(0, 1)
        own_rate = info['action_envelope_yaw_rate'].reshape(b*steps, n, 1)
        motion = torch.cat((flat_vel, own_rate), -1)
        steer = info['action_envelope_control'].reshape(b*steps, n, 2)[..., 1]
        action = td['agents', 'action'].reshape(b*steps, n, 2)
        flat_gen = gen.flatten(0, 1)
        current = dict(g=state.new_zeros(b*steps, n, n+2),
                       valid=torch.ones(b*steps, n, n+2, dtype=torch.bool),
                       other_gen=flat_gen[:, None, :].expand(b*steps, n, n))
        known, z = aligned_opinions(td.reshape(-1), current)
        rho = torch.where(known, (z+1)/2, torch.zeros_like(z))
        speed = info['nod_world_vel'].norm(dim=-1)
        next_speed = following['nod_world_vel'].norm(dim=-1)
        finite = torch.isfinite(state).all(-1) & torch.isfinite(actual).all(-1)
        transition = ((gen == next_gen) & finite
                      & ((actual[..., :2]-state[..., :2]).norm(dim=-1)
                         <= dt*torch.maximum(speed, next_speed)+.05))
        joined = torch.ones_like(transition)
        joined[:, 1:] = ((gen[:, 1:] == next_gen[:, :-1])
                        & ((state[:, 1:, :, :2]-actual[:, :-1, :, :2]).norm(dim=-1) < 1e-4)
                        & ~done[:, :-1, None])
        # Counts are overlapping forecast windows, not independent episodes.
        stats = {k: defaultdict(list) for k in self.windows}
        fields = ['env', 'decision_index', 'decision_time_s', 'ego', 'neighbor', 'horizon_s',
                  'ego_generation', 'neighbor_generation', 'opinion_known', 'z', 'rho',
                  'hypothesis_applied', 'hypothesis_reason', 'yaw_history_valid',
                  'observed_steps', 'complete', 'censor_reason', 'initial_clearance_m',
                  'predicted_conditional_lower_m', 'predicted_observed_lower_m',
                  'actual_sampled_min_clearance_m', 'actual_pair_contact',
                  'predicted_violation', 'contact_after_predicted_clear',
                  'predicted_only_under_replanning', 'ego_endpoint_error_m',
                  'neighbor_observed_endpoint_error_m', 'neighbor_conditional_endpoint_error_m']
        pairs = visible.reshape(b*steps, n, n).nonzero(as_tuple=False)
        with (self.output_dir/'prediction_pairs.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for chunk in pairs.split(self.chunk_size):
                if not len(chunk):
                    continue
                frame, ego, neighbor = chunk.unbind(-1)
                env, start = frame//steps, frame % steps
                other = flat_state[frame, neighbor]
                twists = torch.cat((flat_vel[frame, neighbor],
                                    rates.reshape(b*steps, n, n)[frame, ego, neighbor, None]), -1)
                forecast = batched_conditional_neighbors(flat_state[frame, ego], motion[frame, ego],
                    action[frame, ego], steer[frame, ego], other, twists, rho[frame, ego, neighbor],
                    self.geometry, self.model, horizon=self.horizon, substep=self.substep)
                paths, times = forecast['ego_rollout']['path'], forecast['times']
                observed = held_twist_rollout(other, twists, times)
                _, velocity, _ = circle_twist_kinematics(other, twists, self.geometry)
                observed_bound = (twists[:, 2].abs()[:, None]*velocity.norm(dim=-1))[:, None, :].expand(
                    -1, len(times)-1, -1)
                ticks = torch.arange(1, max(self.windows)+1)
                index = start[:, None]+ticks[None]-1
                in_range = index < steps
                index = index.clamp_max(steps-1)
                eg, ng = ego[:, None], neighbor[:, None]
                valid = (in_range & transition[env[:, None], index, eg]
                         & transition[env[:, None], index, ng]
                         & (gen[env[:, None], index, eg] == gen[env, start, ego, None])
                         & (gen[env[:, None], index, ng] == gen[env, start, neighbor, None]))
                valid[:, 1:] &= (joined[env[:, None], index[:, 1:], eg]
                                 & joined[env[:, None], index[:, 1:], ng])
                valid = valid.long().cumprod(1).bool()
                actual_ego = actual[env[:, None], index, eg]
                actual_neighbor = actual[env[:, None], index, ng]
                sampled = pair_clearance(actual_neighbor[..., :2]-actual_ego[..., :2],
                    actual_ego[..., 2], actual_neighbor[..., 2], self.geometry)-self.geometry['buffer']
                initial = pair_clearance(other[:, :2]-flat_state[frame, ego, :2],
                    flat_state[frame, ego, 2], other[:, 2], self.geometry)-self.geometry['buffer']
                actual_contact = contacts[env[:, None], index, eg, ng] & valid
                for length in self.windows:
                    end = int((times-length*dt).abs().argmin())
                    conditional = aligned_path_clearance(paths[:, :end+1], forecast['path'][:, :end+1],
                        forecast['circle_acceleration_bound'][:, :end], times[:end+1], self.geometry)
                    baseline = aligned_path_clearance(paths[:, :end+1], observed[:, :end+1],
                        observed_bound[:, :end], times[:end+1], self.geometry)
                    complete = valid[:, length-1]
                    actual_min = torch.minimum(initial, sampled[:, :length].masked_fill(
                        ~valid[:, :length], float('inf')).amin(-1))
                    for j in range(len(chunk)):
                        e, t, i, o = [int(x) for x in (env[j], start[j], ego[j], neighbor[j])]
                        count = int(valid[j, :length].sum())
                        full = bool(complete[j])
                        row = dict(env=e, decision_index=t, decision_time_s=t*dt, ego=i+1,
                            neighbor=o+1, horizon_s=length*dt, ego_generation=int(gen[e, t, i]),
                            neighbor_generation=int(gen[e, t, o]), opinion_known=bool(known[frame[j], i, o]),
                            z=float(z[frame[j], i, o]) if known[frame[j], i, o] else None,
                            rho=float(rho[frame[j], i, o]), hypothesis_applied=bool(forecast['applied'][j]),
                            hypothesis_reason=int(forecast['reason'][j]),
                            yaw_history_valid=bool(history_valid[e, t, i, o]), observed_steps=count,
                            complete=full, censor_reason='' if full else (
                                'rollout_end' if count == steps-t else 'trajectory_break'),
                            initial_clearance_m=float(initial[j]),
                            predicted_conditional_lower_m=float(conditional[j]),
                            predicted_observed_lower_m=float(baseline[j]),
                            actual_sampled_min_clearance_m=float(actual_min[j]),
                            actual_pair_contact=bool(actual_contact[j, :length].any()),
                            predicted_violation=bool(conditional[j] < .005),
                            contact_after_predicted_clear=bool(conditional[j] >= .005
                                                              and actual_contact[j, :length].any()),
                            predicted_only_under_replanning=(bool(conditional[j] < .005
                                and actual_min[j] >= .005 and not actual_contact[j, :length].any())
                                if full else None),
                            ego_endpoint_error_m=float((paths[j, end, :2]-actual_ego[j, length-1, :2]).norm()) if full else None,
                            neighbor_observed_endpoint_error_m=float((observed[j, end, :2]-actual_neighbor[j, length-1, :2]).norm()) if full else None,
                            neighbor_conditional_endpoint_error_m=float((forecast['path'][j, end, :2]-actual_neighbor[j, length-1, :2]).norm()) if full else None)
                        writer.writerow(row)
                        s = stats[length]
                        s['all'].append(1)
                        s['censored'].append(int(not full))
                        s['contact_after_predicted_clear'].append(int(row['contact_after_predicted_clear']))
                        if full:
                            for name in ('predicted_violation', 'actual_pair_contact',
                                         'predicted_only_under_replanning', 'ego_endpoint_error_m',
                                         'neighbor_observed_endpoint_error_m', 'neighbor_conditional_endpoint_error_m'):
                                s[name].append(row[name])
                            if row['hypothesis_applied']:
                                s['conditional_applied_error_delta_m'].append(
                                    row['neighbor_conditional_endpoint_error_m']-row['neighbor_observed_endpoint_error_m'])
                        ref = wanted.get((e, t, i, o, length))
                        if ref is not None:
                            ref.update(row, status='complete' if full else 'censored')
                            grid = torch.arange(count+1, dtype=times.dtype)*dt
                            ids = (times[:, None]-grid[None]).abs().argmin(0)
                            ref['paths'] = dict(ego_held=paths[j, ids].tolist(),
                                neighbor_observed=observed[j, ids].tolist(),
                                neighbor_conditional=forecast['path'][j, ids].tolist(),
                                ego_actual=torch.cat((flat_state[frame[j], ego[j]][None], actual_ego[j, :count])).tolist(),
                                neighbor_actual=torch.cat((other[j][None], actual_neighbor[j, :count])).tolist())
        summary = dict(settings=_safe_json(self.settings()), frames=steps, environments=b, agents=n,
                       vehicle_contact_events=len(events), road_contact_events=road_events, windows={})
        for length, values in stats.items():
            record = dict(forecasts=len(values['all']), complete=len(values['ego_endpoint_error_m']),
                          censored=sum(values['censored']),
                          contacts_after_predicted_clear_in_valid_prefix=sum(values['contact_after_predicted_clear']))
            for name, numbers in values.items():
                if name in {'all', 'censored', 'contact_after_predicted_clear'}:
                    continue
                record[name+'_mean'] = mean(numbers) if numbers else None
            summary['windows'][f'{length*dt:g}'] = record
        summary['notes'] = [
            'Future states are audit targets only; predictions use pre-action observations.',
            'Actual clearance is sampled at environment ticks, not a continuous-time certificate.',
            'Predicted-only under replanning is not a false-positive label for held-action counterfactuals.',
            'Censored windows are excluded from endpoint error and complete-window proportions.',
            'Forecasts overlap in time and are directed; contact events count unordered pairs.',
            'No road prediction is evaluated; road contacts are reported separately.']
        (self.output_dir/'prediction_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
        report = dict(summary=summary, events=events)
        payload = json.dumps(report, allow_nan=False).replace('<', '\\u003c')
        (self.output_dir/'prediction_events.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        template = Path(__file__).with_name('envelope_prediction_audit_view.html').read_text()
        (self.output_dir/'prediction_audit.html').write_text(template.replace('__AUDIT_JSON__', payload))
        return summary


def replay_prediction_audit(input_path, output_dir):
    saved = torch.load(input_path, map_location='cpu')
    p = saved['settings']
    audit = EnvelopePredictionAudit(output_dir, BicycleExecution(**p['model']), p['geometry'],
        p['sensing_range'], horizon=p['horizon'], substep=p['substep'], chunk_size=p['chunk_size'])
    return audit.run(saved['rollout'])
