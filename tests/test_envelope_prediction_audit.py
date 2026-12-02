"""Causal forecasts, pair attribution and reset censoring without policy runs."""
import csv
import json
import math
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from utilities.envelope_prediction_audit import EnvelopePredictionAudit, _events, replay_prediction_audit
from utilities.nod_marl.execution_envelope import BicycleExecution, execution_step

G = dict(circles=3, length=.16, width=.08, buffer=.02)
M = BicycleExecution(.05, .08, .08, 1., math.radians(35), .25)


def trajectory(steps=22, *, z=None, replan=False):
    state = torch.tensor([[-.2, 0., 0.], [0., -.2, math.pi/2]], dtype=torch.float64)
    motion = torch.tensor([[.4, 0., 0.], [0., .2, 0.]], dtype=torch.float64)
    control = torch.tensor([[.5, 0.], [.25, 0.]], dtype=torch.float64)
    poses, motions, successors, next_motions, controls = [], [], [], [], []
    for t in range(steps):
        poses.append(state); motions.append(motion)
        requested = control.clone()
        if replan and t > 0:
            requested[0, 0] = 0.
        state, motion, _ = execution_step(state, motion, requested, control[:, 1], M)
        successors.append(state); next_motions.append(motion); controls.append(requested)
    pose, nxt = torch.stack(poses)[None], torch.stack(successors)[None]
    velocity, nvelocity = torch.stack(motions)[None], torch.stack(next_motions)[None]
    info = dict(nod_world_pos=pose[..., :2], nod_world_yaw=pose[..., 2],
        nod_world_vel=velocity[..., :2], nod_ego_generation=torch.zeros(1, steps, 2, dtype=torch.long),
        nod_neighbor_indices=torch.tensor([[[[1], [0]]]]).repeat(1, steps, 1, 1),
        nod_neighbor_generation=torch.zeros(1, steps, 2, 1, dtype=torch.long),
        nod_edge_mask=torch.ones(1, steps, 2, 1, dtype=torch.bool),
        action_envelope_yaw_rate=velocity[..., 2],
        action_envelope_control=control[None, None].repeat(1, steps, 1, 1))
    if z is not None:
        info.update(nod_actor_edge_context=torch.full((1, steps, 2, 1, 1), z, dtype=torch.float64),
            nod_actor_edge_mask=torch.ones(1, steps, 2, 1, dtype=torch.bool),
            nod_actor_context_ready=torch.ones(1, steps, 2, 1, dtype=torch.bool),
            nod_opinion_active=torch.ones(1, steps, 2, 1, dtype=torch.bool))
    following = dict(nod_world_pos=nxt[..., :2], nod_world_yaw=nxt[..., 2],
        nod_world_vel=nvelocity[..., :2], nod_ego_generation=info['nod_ego_generation'].clone(),
        testing_pair_contact=torch.zeros(1, steps, 2, 2, dtype=torch.bool),
        testing_road_contact=torch.zeros(1, steps, 2, dtype=torch.bool))
    return TensorDict({'agents': {'info': info, 'action': torch.stack(controls)[None]},
        'next': {'agents': {'info': following}, 'done': torch.zeros(1, steps, 1, dtype=torch.bool)}},
        batch_size=[1, steps])


def audit(td, output, **kwargs):
    result = EnvelopePredictionAudit(output, M, G, .8, chunk_size=4, **kwargs).run(td)
    with (output/'prediction_pairs.csv').open() as f:
        rows = list(csv.DictReader(f))
    return result, rows


def row_at(rows, t=0, ego=1, horizon=1.):
    return next(r for r in rows if int(r['decision_index']) == t and int(r['ego']) == ego
                and abs(float(r['horizon_s'])-horizon) < 1e-6)


def test_held_command_matches_execution_and_missing_opinion_matches_baseline(tmp_path):
    td = trajectory()
    before = td.clone(); rng = torch.get_rng_state().clone()
    result, rows = audit(td, tmp_path)
    for r in rows:
        assert r['predicted_conditional_lower_m'] == r['predicted_observed_lower_m']
        if r['complete'] == 'True':
            assert float(r['ego_endpoint_error_m']) < 1e-10
            assert float(r['neighbor_observed_endpoint_error_m']) < 1e-10
    assert result['windows']['1']['complete'] == 6
    assert torch.equal(rng, torch.get_rng_state())
    for key in td.keys(True, True):
        assert torch.equal(td[key], before[key])
    html = (tmp_path/'prediction_audit.html').read_text()
    assert '__AUDIT_JSON__' not in html and '本车实际执行' in html
    embedded = html.split('<script id="audit-data" type="application/json">')[1].split('</script>')[0]
    assert json.loads(embedded)['summary'] == result
    assert replay_prediction_audit(tmp_path/'audit_inputs.pth', tmp_path/'replayed') == result


def test_future_replanning_changes_errors_but_not_current_forecast(tmp_path):
    _, held = audit(trajectory(), tmp_path/'held')
    _, replanned = audit(trajectory(replan=True), tmp_path/'replanned')
    original, changed = row_at(held), row_at(replanned)
    assert original['predicted_conditional_lower_m'] == changed['predicted_conditional_lower_m']
    assert float(changed['ego_endpoint_error_m']) > .2
    assert float(row_at(replanned, horizon=.05)['ego_endpoint_error_m']) < 1e-10
    assert float(changed['neighbor_observed_endpoint_error_m']) < 1e-10


def test_unfulfilled_cooperation_hypothesis_has_larger_neighbor_error(tmp_path):
    _, rows = audit(trajectory(z=1.), tmp_path)
    first = row_at(rows)
    assert first['hypothesis_applied'] == 'True' and first['opinion_known'] == 'True'
    assert float(first['neighbor_conditional_endpoint_error_m']) > .01
    assert float(first['neighbor_observed_endpoint_error_m']) < 1e-10
    assert float(first['predicted_conditional_lower_m']) > float(first['predicted_observed_lower_m'])


@pytest.mark.parametrize('kind', ['generation', 'teleport', 'done'])
def test_reset_windows_are_censored_and_terminal_contact_is_retained(tmp_path, kind):
    td = trajectory(steps=22)
    if kind == 'generation':
        td['agents', 'info', 'nod_ego_generation'][0, 5:, 1] = 1
        td['next', 'agents', 'info', 'nod_ego_generation'][0, 5:, 1] = 1
    elif kind == 'teleport':
        td['agents', 'info', 'nod_world_pos'][0, 5:, 1, 0] += 2.
        td['next', 'agents', 'info', 'nod_world_pos'][0, 5:, 1, 0] += 2.
    else:
        td['next', 'done'][0, 4] = True
    td['next', 'agents', 'info', 'testing_pair_contact'][0, 4, 0, 1] = True
    td['next', 'agents', 'info', 'testing_pair_contact'][0, 4, 1, 0] = True
    result, rows = audit(td, tmp_path)
    r = row_at(rows)
    assert r['complete'] == 'False' and r['observed_steps'] == '5'
    assert r['ego_endpoint_error_m'] == '' and r['censor_reason'] == 'trajectory_break'
    assert r['actual_pair_contact'] == 'True'
    assert result['vehicle_contact_events'] == 1
    event = json.loads((tmp_path/'prediction_events.json').read_text())['events'][0]
    assert event['pair'] == [1, 2] and event['time_s'] == .25
    lead = next(f for f in event['forecasts'] if f['horizon_s'] == .25 and f['ego'] == 1)
    assert lead['status'] == 'complete' and len(lead['paths']['ego_actual']) == 6


def test_pair_events_are_specific_deduplicated_and_life_aware():
    contacts = torch.zeros(1, 4, 3, 3, dtype=torch.bool)
    contacts[0, :3, 0, 1] = True
    contacts[0, 2, 1, 2] = True
    generations = torch.zeros(1, 4, 3, dtype=torch.long)
    generations[0, 1:, 0] = 1
    events, road = _events(contacts, torch.zeros(1, 4, 3, dtype=torch.bool),
                          generations, torch.zeros(1, 4, dtype=torch.bool), .05)
    assert [e['pair'] for e in events] == [[1, 2], [1, 2], [2, 3]]
    assert [e['outcome_index'] for e in events] == [0, 1, 2] and road == 0


def test_no_visible_neighbors_writes_empty_report_and_preserves_events(tmp_path):
    td = trajectory(steps=2)
    td['agents', 'info', 'nod_neighbor_indices'].fill_(-1)
    td['next', 'agents', 'info', 'testing_pair_contact'][0, 1, 0, 1] = True
    result, rows = audit(td, tmp_path)
    assert rows == [] and result['vehicle_contact_events'] == 1
    assert all(v['complete'] == 0 and v['forecasts'] == 0 for v in result['windows'].values())
    event = json.loads((tmp_path/'prediction_events.json').read_text())['events'][0]
    assert {f['status'] for f in event['forecasts']} == {'before_record_start', 'not_visible_at_decision'}


def test_missing_pair_labels_fail_with_rerun_instruction(tmp_path):
    td = trajectory(steps=2)
    td.del_(('next', 'agents', 'info', 'testing_pair_contact'))
    with pytest.raises(ValueError, match='rerun main_testing with --audit-envelopes'):
        audit(td, tmp_path)


def test_contact_targets_do_not_change_predictions_or_contaminate_other_pairs(tmp_path):
    td = trajectory(steps=2)
    td['next', 'agents', 'info', 'testing_pair_contact'][0, 0, 1, 1] = True
    result, rows = audit(td, tmp_path)
    assert result['vehicle_contact_events'] == 0
    assert all(r['actual_pair_contact'] == 'False' for r in rows)


def test_native_testing_metadata_supports_audit_without_training_penalty(tmp_path, monkeypatch):
    from utilities.helper_training import Parameters
    from utilities.mappo_cavs import mappo_cavs
    monkeypatch.setenv('WANDB_MODE', 'disabled')
    p = Parameters.from_json('configs/current/action_envelope/03_geometric_gate_control.json')
    p.is_load_model = True; p.is_continue_train = False; p.is_testing_mode = True
    p.is_save_eval_results = False; p.is_real_time_rendering = False
    p.where_to_save = str(Path(p.training_init_checkpoint).parent)+'/'
    p.num_vmas_envs = 2; p.max_steps = 8; p.frames_per_batch = 16
    p.testing_envelope_audit = True
    p.is_using_action_envelope_training = False
    threads = torch.get_num_threads(); torch.set_num_threads(1)
    env = None
    try:
        env, policy, _, _ = mappo_cavs(p)
        with torch.no_grad():
            td = env.rollout(3, policy, break_when_any_done=False)
        assert td['next', 'agents', 'info', 'testing_pair_contact'].shape == (2, 3, 4, 4)
        assert td['agents', 'info', 'action_envelope_control'].shape == (2, 3, 4, 2)
        result = EnvelopePredictionAudit.from_scenario(env.scenario, tmp_path).run(td)
        assert result['agents'] == 4 and result['environments'] == 2 and result['frames'] == 3
        assert result['windows']['0.05']['complete'] > 0
        # At one tick the held command has not yet differed from the real action.
        assert result['windows']['0.05']['ego_endpoint_error_m_mean'] < 1e-5
    finally:
        if env is not None: env.close()
        torch.set_num_threads(threads)


@pytest.mark.parametrize('horizon', [.01, .11, 0., -1.])
def test_horizon_requires_whole_environment_ticks(tmp_path, horizon):
    with pytest.raises(ValueError, match='whole number'):
        EnvelopePredictionAudit(tmp_path, M, G, .8, horizon=horizon)
