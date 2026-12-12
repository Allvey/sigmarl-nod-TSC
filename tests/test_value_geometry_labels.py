"""Independent physical labels, isolated backups, and mixed sequence fitting."""
import copy

import pytest
import torch

from utilities.helper_training import Parameters
from utilities.nod_marl.dgppo import dgppo_targets
from utilities.nod_marl.safety_value import (
    SafetyValueManager, geometry_labels, stratified_sequence_batches, observed_risk_window,
    grouped_value_mse, pair_future_targets, pair_window_targets,
    future_pair_sample_pools, future_pair_fit_batches,
    paired_first_entry_events, pair_first_entry_targets,
    pair_peak_targets, peak_pair_samples, sample_peak_pair_anchors,
)
from test_compact_value import make_compact_td
from test_dgppo_minimal import states


CONFIG = 'configs/current/policy_rollout_safety/10_independent_geometry_value_100.json'
PAIR_CONFIG = 'configs/current/policy_rollout_safety/11_pair_window_1s_value_100.json'
LOWER_BOUND_CONFIG = 'configs/current/policy_rollout_safety/12_pair_window_1s_lower_bound_200.json'
FUTURE_CONFIG = 'configs/current/policy_rollout_safety/15_pair_future_5step_sigmarl_obs_200.json'
FUTURE_MSE_CONFIG = 'configs/current/policy_rollout_safety/16_pair_future_5step_sigmarl_mse_200.json'
FUTURE_EVENT_CONFIG = 'configs/current/policy_rollout_safety/17_pair_future_5step_event_sampling_200.json'
FIRST_ENTRY_CONFIG = 'configs/current/policy_rollout_safety/18_pair_first_entry_10step_200.json'
PEAK_CONFIG = 'configs/current/policy_rollout_safety/19_pair_peak_10step_200.json'
PAIR_DGPPO_CONFIG = 'configs/current/policy_rollout_safety/22_pair_dgppo_lambda_200.json'
PAIR_OPPOSING_CONFIG = 'configs/current/policy_rollout_safety/23_pair_dgppo_opposing_hard_negatives_200.json'
WAYPOINT_CONFIG = 'configs/current/policy_rollout_safety/20_pair_peak_route_waypoints_200.json'
WAYPOINT_SCHEDULE_CONFIG = 'configs/current/policy_rollout_safety/20_pair_peak_route_waypoints_500.json'
ROAD_CONFIG = 'configs/current/policy_rollout_safety/29_v19_road_value_100.json'


def test_waypoint_warm_start_and_matched_peak_comparison(tmp_path):
    from scripts.evaluate_cbf_safety_value_refit import pair_window_scores

    p = Parameters.from_json(WAYPOINT_CONFIG)
    original = Parameters.from_dict(dict(p.to_dict(), safety_value_route_waypoints=False))
    before = SafetyValueManager(original, 32, ('agents', 'observation'))
    after = SafetyValueManager(p, 32, ('agents', 'observation'))
    path = tmp_path / 'before.pth'
    torch.save(before.checkpoint_state(), path)
    assert not after.load_if_available(path)
    assert after.load_if_available(path, expand_waypoints=True)
    assert not after.optimizer.state
    assert after.model.edge[0].weight[:, 11:].eq(0).all()

    td = make_compact_td()[:, :1].expand(1, 20).clone()
    key = ('agents', 'info', 'sigmarl_value_route_waypoints')
    waypoints = torch.zeros(1, 20, 3, 3, 15)
    waypoints[..., :4] = .25
    waypoints[..., 4] = 1.
    td.set(key, waypoints)
    td.set(('agents', 'info', 'sigmarl_value_node'), torch.zeros(1, 20, 3, 10))
    td.set(('agents', 'info', 'sigmarl_value_pair'), torch.zeros(1, 20, 3, 3, 11))
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(1, 20, 1, dtype=torch.bool))
    old_state, new_state = before.state(td), after.state(td)
    torch.testing.assert_close(new_state['pair'][..., :11], old_state['pair'])
    torch.testing.assert_close(new_state['pair'][..., 11:][new_state['mask']],
                               waypoints[new_state['mask']])
    assert new_state['pair'][~new_state['mask']].eq(0).all()
    torch.testing.assert_close(after.model(new_state), before.model(old_state))
    scores = pair_window_scores(before, after, td)
    assert scores['after']['safe'].numel() > 0
    torch.testing.assert_close(scores['after']['safe'], scores['before']['safe'])
    torch.testing.assert_close(scores['after']['map_routes']['single']['safe'], scores['after']['safe'])
    torch.save(after.checkpoint_state(), path)
    assert after.load_if_available(path)


def test_pair_future_uses_only_the_exact_successor_and_keeps_terminal_physics():
    current, following = states(
        [[[[-.4, -.4]], [[.8, .4]], [[.7, .3]], [[.2, .2]], [[.1, .1]], [[.9, .9]]]],
        [[[[.8, .4]], [[.7, .3]], [[.2, .2]], [[.1, .1]], [[-1.8, -.2]], [[.7, .7]]]],
    )
    done = torch.tensor([[False, False, False, False, True, False]])
    y, valid = pair_future_targets(current, following, done, 5)
    assert valid[0, 0, 0].all() and not valid[0, 1:].any()
    torch.testing.assert_close(y[0, 0, 0], y.new_tensor([-1.8, -.2]))

    following['other_gen'][0, 2, 0, 0] = 1
    following['valid'][0, 3, 0, 1] = False
    y, valid = pair_future_targets(current, following, done, 5)
    assert not valid.any() and not y.any()
    y, valid = pair_future_targets(current, following, done, 7)
    assert not valid.any() and not y.any()


def test_first_entry_uses_first_hit_not_peak_and_masks_censored_negatives():
    observed = torch.tensor([-.6, -.2, .15, .9, -2., -2.]).reshape(1, 6, 1, 1)
    current, following = states(torch.full_like(observed, -.5), observed)
    done = torch.tensor([[False, False, False, True, False, False]])
    y, valid, hits, _ = pair_first_entry_targets(current, following, done, 3)
    torch.testing.assert_close(y.flatten(), y.new_tensor([.15, .15, .15, .9, 0., 0.]))
    assert hits.flatten().tolist() == [2, 2, 2, 3, -1, -1]
    assert valid.flatten().tolist() == [True, True, True, True, False, False]

    following['other_gen'][:, 1] = 1
    y, valid, hits, _ = pair_first_entry_targets(current, following, done, 3)
    assert not valid[0, :2].any() and hits[0, :2].eq(-1).all()


def test_first_entry_pairs_match_earliest_warnings_to_preceding_safe_roots():
    g = torch.full((1, 19, 2, 4), -.3)
    g[:, :15] = torch.linspace(-1., -.1, 15)[None, :, None, None]
    g[:, 15] = .15
    gn = torch.cat((g[:, 1:], g[:, -1:]), dim=1)
    current, following = states(g, gn)
    for state in (current, following):
        state['valid'][..., -2:] = False
        state['valid'][..., :2] &= ~torch.eye(2, dtype=torch.bool)
    done = torch.zeros(1, 19, dtype=torch.bool)
    done[:, 14] = True  # The hit is the final observable physical state.
    y, valid, first_hit, links = pair_first_entry_targets(current, following, done, 10)
    paired, count = paired_first_entry_events(current, valid, first_hit, links, 5,
                                            torch.Generator().manual_seed(1))
    assert count == len(paired) == 1  # The pair's two observation directions are one event.
    coords = paired[0]
    assert coords[:, 1].tolist() == [5, 6, 7, 8, 9, 4, 3, 2, 1, 0]
    assert coords[:, 2:].unique(dim=0).shape[0] == 1
    torch.testing.assert_close(y[tuple(coords[:5].T)], y.new_full((5,), .15))
    torch.testing.assert_close(y[tuple(coords[5:].T)], current['g'][0, [14, 13, 12, 11, 10], 0, 1])
    assert valid[0, 13, 0, 1] and not valid[0, 15, 0, 1]


def test_pair_peak_retains_terminal_max_and_excludes_current_and_reset_frames():
    successor = torch.tensor([-.6, -.2, -.4, .05, .9, 4., -2., -2.]).reshape(1, 8, 1, 1)
    current, following = states(torch.full_like(successor, -.5), successor)
    current['g'][:, 0] = 3.
    done = torch.tensor([[False, False, False, False, True, False, False, False]])
    following['other_gen'][:, 5] = 1  # Reset successor must not count.
    y, valid, hits, _, steps = pair_peak_targets(current, following, done, 3)
    torch.testing.assert_close(y.flatten(), y.new_tensor([-.2, .05, .9, .9, .9, 0., 0., 0.]))
    assert valid.flatten().tolist() == [True, True, True, True, True, False, False, False]
    assert hits.flatten().tolist() == [-1, 3, 3, 3, 4, -1, -1, -1]
    assert steps.flatten().tolist() == [3, 3, 3, 2, 1, 0, 2, 1]


def test_pair_peak_sampling_uses_only_clean_tracks_and_keeps_unpaired_warnings():
    g = torch.full((2, 24, 3, 3), -1.)
    g[:, :, 0, 1] = g[:, :, 1, 0] = -.2
    g[:, :, 0, 2] = g[:, :, 2, 0] = -.3
    gn = g.clone()
    gn[0, 15, 0, 1] = gn[0, 15, 1, 0] = .1
    gn[0, 17, 0, 1] = gn[0, 17, 1, 0] = .5
    gn[1, 1, 0, 1] = gn[1, 1, 1, 0] = .2
    current, following = states(g, gn)
    for state in current, following:
        state['valid'] &= ~torch.eye(3, dtype=torch.bool)
    done = torch.zeros(2, 24, dtype=torch.bool)
    y, valid, hits, links, _ = pair_peak_targets(current, following, done, 10)
    rng = torch.Generator().manual_seed(4)
    pools = peak_pair_samples(current, following, done, y, valid, hits, links, .4, rng)
    warning, matched, independent = sample_peak_pair_anchors(pools, rng)
    assert (warning[:, 0] == 1).sum() == 2  # No available negative before this event.
    assert matched[:, 0].eq(0).all()
    assert y[tuple(warning.T)].gt(0).all() and y[tuple(matched.T)].le(0).all()
    assert y[tuple(independent.T)].le(0).all()
    assert not (torch.sort(independent[:, 2:], dim=-1).values == torch.tensor([0, 1])).all(-1).any()
    assert (independent[:, 2:] == 0).any(-1).any()  # Independent near-safe remains represented.
    assert (independent[:, 2:] != 0).all(-1).any()
    assert len(independent) == (len(warning) + len(matched) + 1) // 3
    assert torch.cat((warning, matched, independent)).unique(dim=0).shape[0] == sum(map(len, (warning, matched, independent)))


def test_opposing_hard_negatives_require_a_clearance_match_and_complete_safe_window():
    from utilities.nod_marl.safety_value import matched_opposing_safe_anchors

    g = torch.full((2, 26, 3, 3), -.3)
    g[0, 1, 0, 2] = -.9  # Starting clearance differs too much from the warning.
    next_g = g.clone()
    next_g[1, 15, 0, 2] = .1  # Safe at 0.5 s, but the longer window catches a violation.
    current, following = states(g, next_g)
    done = torch.zeros(2, 26, dtype=torch.bool)
    target = g.clone()
    target[0, 2, 0, 2] = .1  # The lambda target would fit this as positive.
    yaw = torch.zeros(2, 26, 3)
    yaw[..., 2] = torch.pi
    warnings = torch.tensor([[0, 6, 0, 1]])
    candidates = torch.tensor([[0, 0, 0, 2], [0, 1, 0, 2], [0, 2, 0, 2],
                               [0, 3, 0, 1], [0, 8, 0, 2], [1, 0, 0, 2]])
    mask = matched_opposing_safe_anchors(
        current, following, done, target, warnings, candidates, yaw, 20, .4)
    assert torch.equal(mask.nonzero(), candidates[:1])


def test_opposing_hard_negatives_replace_independent_anchors_without_changing_budget():
    base = Parameters.from_json(PAIR_DGPPO_CONFIG)
    config = Parameters.from_json(PAIR_OPPOSING_CONFIG)
    assert config.to_dict() == dict(base.to_dict(), where_to_save=config.where_to_save,
                                    safety_value_pair_opposing_hard_negatives=True)
    assert Parameters.from_dict(config.to_dict()).to_dict() == config.to_dict()
    with pytest.raises(ValueError, match='at least one second'):
        Parameters.from_dict(dict(config.to_dict(), safety_value_rollout_steps=19))

    anchors = torch.tensor([[0, frame, 0, 1] for frame in range(48)])
    pools = anchors.split(12)
    priority = torch.zeros(1, 48, 2, 2, dtype=torch.bool)
    priority[tuple(pools[2].T)] = True
    baseline = sample_peak_pair_anchors(pools, torch.Generator().manual_seed(4))
    preferred = sample_peak_pair_anchors(
        pools, torch.Generator().manual_seed(4), opposing_near_safe=priority)
    assert all(torch.equal(a, b) for a, b in zip(baseline[:2], preferred[:2]))
    assert len(baseline[2]) == len(preferred[2]) == 8
    assert priority[tuple(baseline[2].T)].sum() == 4
    assert priority[tuple(preferred[2].T)].sum() == 6
    assert preferred[2].unique(dim=0).shape[0] == len(preferred[2])

    empty_priority = torch.zeros_like(priority)
    fallback = sample_peak_pair_anchors(
        pools, torch.Generator().manual_seed(4), opposing_near_safe=empty_priority)
    assert all(torch.equal(a, b) for a, b in zip(baseline, fallback))


def test_pair_peak_run_fits_three_classes_and_compares_to_first_entry():
    p = Parameters.from_json(PEAK_CONFIG)
    p.safety_value_num_epochs = 1
    manager = SafetyValueManager(p, 32, ('agents', 'observation'))
    assert manager.loss_contract['pair_event_ratio'] == [3, 3, 2]
    assert manager.contract['horizon_steps'] == 10
    td = make_compact_td()[:, :1].expand(1, 19).clone()
    info = td['agents', 'info']
    info.set('sigmarl_value_node', torch.zeros(1, 19, 3, 10))
    info.set('sigmarl_value_pair', torch.zeros(1, 19, 3, 3, 11))
    pos = info['nod_world_pos']
    pos[..., 1, 0] = .35
    pos[..., 2, :] = pos.new_tensor([0., .60])
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(1, 19, 1, dtype=torch.bool))
    td['next', 'agents', 'info', 'nod_world_pos'][:, 14, 1] = pos[:, 14, 0]
    td['next', 'done'][:, 14] = True
    fit = manager.train_on_rollout(td)
    assert fit['optimizer_updates'] == 1
    assert fit['learning_rate'] == p.safety_value_lr
    assert fit['pair_peak_fit_warning'] == fit['pair_peak_fit_matched_safe'] == 5
    assert fit['pair_peak_fit_independent_safe'] == 3  # Nearest discrete quota.
    from scripts.evaluate_cbf_safety_value_refit import pair_window_scores
    old = SafetyValueManager(Parameters.from_json(FIRST_ENTRY_CONFIG), 32, ('agents', 'observation'))
    scores = pair_window_scores(old, manager, td)
    assert scores['before']['warning'].numel() == scores['after']['warning'].numel() == 20
    assert scores['before']['safe'].numel() == scores['after']['safe'].numel() > 0


def test_road_peak_warm_start_fits_only_road_readout(tmp_path):
    p = Parameters.from_json(ROAD_CONFIG)
    assert Parameters.from_dict(p.to_dict()).safety_value_train_road_head
    p.safety_value_num_epochs = 1
    observation_key = ('agents', 'observation')
    pair = SafetyValueManager(Parameters.from_json(PEAK_CONFIG), 32, observation_key)
    road = SafetyValueManager(p, 32, observation_key)
    path = tmp_path / 'pair.pth'
    torch.save(pair.checkpoint_state(), path)
    assert road.load_if_available(path)
    assert road.contract['road_head']['horizon_steps'] == 10

    td = make_compact_td()[:, :1].expand(1, 21).clone()
    info = td['agents', 'info']
    info.set('sigmarl_value_node', torch.zeros(1, 21, 3, 10))
    info.set('sigmarl_value_pair', torch.zeros(1, 21, 3, 3, 11))
    info['safety_margins'][..., 1] = -.5
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(1, 21, 1, dtype=torch.bool))
    successors = td['next', 'agents', 'info', 'safety_margins']
    successors[:, 13, 0, 1] = .15
    successors[:, 14, 0, 1] = .6
    td['next', 'done'][:, 14] = True
    td.set('safety_normal_env', torch.ones(1, 21, dtype=torch.bool))

    state, following = road.state(td), road.state(td['next'])
    assert state['valid'][..., -2].all() and not state['valid'][..., :-2].any()
    assert not state['valid'][..., -1].any()
    y, valid, *_ = pair_peak_targets(state, following, td['next', 'done'], 10)
    assert y[0, 5, 0, -2] == pytest.approx(.6)
    assert not valid[0, 15, :, -2].any()

    before, _ = pair.predict(td)
    metrics = road.train_on_rollout(td)
    after, _ = road.predict(td)
    assert metrics['optimizer_updates'] == 1
    assert metrics['normal_road_early_warning_count'] > 0
    assert metrics['road_target_nonpositive_count'] > 0
    assert 'pair_peak_fit_warning' not in metrics
    assert not torch.equal(before[..., -2], after[..., -2])
    assert torch.equal(before[..., :-2], after[..., :-2])
    for name, weight in road.model.state_dict().items():
        if not name.startswith('local_head.'):
            assert torch.equal(weight, pair.model.state_dict()[name]), name
    torch.save(road.checkpoint_state(), path)
    assert road.load_if_available(path)
    assert not pair.load_if_available(path)


def test_pair_dgppo_refit_preserves_sampling_and_compares_control_signals(monkeypatch):
    from scripts.evaluate_cbf_safety_value_refit import pair_window_scores, summarize_pair_windows
    from utilities.nod_marl import dgppo

    old = Parameters.from_json(PEAK_CONFIG)
    p = Parameters.from_json(PAIR_DGPPO_CONFIG)
    assert p.to_dict() == dict(old.to_dict(), safety_value_label_mode='pair_dgppo_lambda',
                               where_to_save=p.where_to_save)
    assert p.nod_training_mode == 'value_only' and p.nod_freeze_training
    assert not p.is_using_safety_constraint and p.safety_value_fresh_init
    old.safety_value_num_epochs = p.safety_value_num_epochs = 1
    obs = ('agents', 'observation')
    before = SafetyValueManager(old, 32, obs)
    after = SafetyValueManager(p, 32, obs)
    assert after.contract['target'] == 'max_lambda_own_pair'
    assert after.contract['heads'] == before.contract['heads'] == 'pair_clearance'

    td = make_compact_td()[:, :1].expand(1, 36).clone()
    info = td['agents', 'info']
    info.set('sigmarl_value_node', torch.zeros(1, 36, 3, 10))
    info.set('sigmarl_value_pair', torch.zeros(1, 36, 3, 3, 11))
    pos = info['nod_world_pos']
    pos[..., 1, 0] = .35
    pos[..., 2, :] = pos.new_tensor([0., .13])
    info['nod_world_yaw'][..., 2] = torch.pi
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(1, 36, 1, dtype=torch.bool))
    td['next', 'agents', 'info', 'nod_world_pos'][:, 14, 1] = pos[:, 14, 0]
    td['next', 'done'][:, 14] = True
    for manager in (before, after):
        with torch.no_grad():
            manager.model.pair_head[-1].weight.zero_()
            manager.model.pair_head[-1].bias.fill_(-.05)

    recorded = {}

    def record_targets(current, following, next_value, done, gamma, gae_lambda, *, independent):
        assert independent
        target, valid, observed, steps = dgppo_targets(
            current, following, next_value, done, gamma, gae_lambda, independent=independent)
        recorded.update(target=target, valid=valid)
        return target, valid, observed, steps

    monkeypatch.setattr(dgppo, 'dgppo_targets', record_targets)
    old_fit = before.train_on_rollout(td)
    new_fit = after.train_on_rollout(td)
    assert new_fit['dgppo_target'] == 1 and new_fit['optimizer_updates'] == 1
    for group in ('warning', 'matched_safe', 'independent_safe'):
        assert new_fit[f'pair_peak_fit_{group}'] == old_fit[f'pair_peak_fit_{group}'] > 0
    current, following, done = after.state(td), after.state(td['next']), td['next', 'done']
    peak, valid, *_ = pair_peak_targets(current, following, done, 10)
    assert valid[0, 3, 0, 1] and peak[0, 3, 0, 1] < 0  # Entry is twelve steps away.
    target = recorded['target']
    assert target[0, 3, 0, 1] > 0 and target[0, 14, 0, 1] > 0
    assert target[0, 15, 0, 1] < 0 and target[0, 3, 0, 2] < 0
    assert not recorded['valid'][..., -2:].any()

    with torch.no_grad():
        for manager, score in ((before, -.05), (after, .05)):
            manager.model.pair_head[-1].weight.zero_()
            manager.model.pair_head[-1].bias.fill_(score)
    scores = pair_window_scores(before, after, td)
    combined, _ = summarize_pair_windows({101: scores}, .01)
    old_value = combined['before']['control_diagnostics']['value']
    new_value = combined['after']['control_diagnostics']['value']
    assert old_value['entry_events'] == new_value['entry_events'] == 1
    assert old_value['entry_events_warned'] == 0 and new_value['entry_events_warned'] == 1
    assert new_value['median_lead_seconds_detected'] == pytest.approx(.75)
    assert new_value['opposing_nearby_safe_count'] > 0
    assert new_value['opposing_nearby_safe_alarm_rate'] == 1.
    assert combined['after']['control_diagnostics']['residual']['matched_alarm'] is not None


def test_residual_calibration_uses_one_strict_threshold_on_unseen_seeds():
    from scripts.evaluate_cbf_safety_value_refit import calibrate_residual_threshold

    def model(opposing):
        return dict(
            entries=dict(index=torch.tensor([0, 0, 1]), lead_seconds=torch.tensor([.6, .2, .4]),
                         count=2),
            control_diagnostics=dict(residual=dict(
                warning=torch.tensor([1., 2., .5]),
                safe=torch.tensor([0., .5, 1., 2.]),
                nearby_safe=torch.tensor(opposing),
                opposing_nearby_safe=torch.tensor(opposing),
            )),
        )

    calibration = {101: dict(before=model([1., 1., -1., -1.]), after=model([2., 1., 1., 1.]))}
    heldout = {404: dict(before=model([1., -1., -1., -1.]), after=model([9., 7., 5., -1.]))}
    report = calibrate_residual_threshold(calibration, heldout)
    assert report['threshold'] == 1.
    assert report['calibration']['after_calibrated']['opposing_nearby_safe_alarm_rate'] == .25
    result = report['heldout']['after_calibrated']
    assert result['opposing_nearby_safe_alarm_rate'] == .75
    assert result['early_warning_recall'] == pytest.approx(1 / 3)
    assert result['entry_events_warned'] == 1
    assert result['median_lead_seconds_detected'] == pytest.approx(.2)
    assert result['mean_lead_seconds_including_missed'] == pytest.approx(.1)
    with pytest.raises(ValueError, match='disjoint'):
        calibrate_residual_threshold(calibration, calibration)


def test_waypoint_cosine_schedule_tracks_rollouts_and_resumes_adam(tmp_path):
    p = Parameters.from_json(WAYPOINT_SCHEDULE_CONFIG)
    assert p.n_iters == 500
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    with pytest.raises(ValueError, match='cosine schedule'):
        Parameters.from_dict(dict(p.to_dict(), safety_value_lr_decay_rollouts=0))
    p.safety_value_num_epochs = 1
    manager = SafetyValueManager(p, 32, ('agents', 'observation'))
    td = make_compact_td()[:, :1].expand(1, 19).clone()
    info = td['agents', 'info']
    info.set('sigmarl_value_node', torch.zeros(1, 19, 3, 10))
    info.set('sigmarl_value_pair', torch.zeros(1, 19, 3, 3, 11))
    info.set('sigmarl_value_route_waypoints', torch.zeros(1, 19, 3, 3, 15))
    info['nod_world_pos'][..., 1, 0] = .35
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(1, 19, 1, dtype=torch.bool))

    # A rollout without warning examples still advances the schedule.
    manager.rollouts = 99
    hold = manager.train_on_rollout(td)
    assert hold['optimizer_updates'] == 0 and hold['learning_rate'] == pytest.approx(3e-4)
    assert manager.rollouts == 100

    td['next', 'agents', 'info', 'nod_world_pos'][:, 14, 1] = info['nod_world_pos'][:, 14, 0]
    td['next', 'done'][:, 14] = True
    start_decay = manager.train_on_rollout(td)
    assert start_decay['optimizer_updates'] == 1 and 2e-4 < start_decay['learning_rate'] < 3e-4
    manager.rollouts = 249
    path = tmp_path / 'scheduled_value.pth'
    torch.save(manager.checkpoint_state(), path)
    resumed = SafetyValueManager(p, 32, ('agents', 'observation'))
    assert resumed.load_if_available(path, load_optimizer=True)
    assert resumed.rollouts == 249 and resumed.optimizer.state
    assert resumed.train_on_rollout(td)['learning_rate'] == pytest.approx(2e-4)
    for rollout in (400, 401, 500):
        resumed.rollouts = rollout - 1
        assert resumed.train_on_rollout(td)['learning_rate'] == pytest.approx(1e-4)
        assert resumed.optimizer.param_groups[0]['lr'] == pytest.approx(1e-4)


def test_first_entry_fit_skips_unpaired_rollouts_and_matches_new_eval_target():
    p = Parameters.from_json(FIRST_ENTRY_CONFIG)
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    p.safety_value_num_epochs = 1
    manager = SafetyValueManager(p, 32, ('agents', 'observation'))
    td = make_compact_td()[:, :1].expand(1, 19).clone()
    info = td['agents', 'info']
    info.set('sigmarl_value_node', torch.zeros(1, 19, 3, 10))
    info.set('sigmarl_value_pair', torch.zeros(1, 19, 3, 3, 11))
    pos = info['nod_world_pos']
    pos[..., 1, 0] = .35
    pos[..., 2, :] = pos.new_tensor([0., .60])
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(1, 19, 1, dtype=torch.bool))
    skipped = manager.train_on_rollout(td)
    assert skipped['optimizer_updates'] == skipped['pair_entry_fit_negative'] == 0
    td['next', 'agents', 'info', 'nod_world_pos'][:, 14, 1] = pos[:, 14, 0]
    td['next', 'done'][:, 14] = True
    fit = manager.train_on_rollout(td)
    assert fit['optimizer_updates'] == fit['pair_entry_paired_events'] == 1
    assert fit['pair_entry_fit_positive'] == fit['pair_entry_fit_negative'] == 5
    from scripts.evaluate_cbf_safety_value_refit import pair_window_scores
    old = SafetyValueManager(Parameters.from_json(FUTURE_EVENT_CONFIG), 32, ('agents', 'observation'))
    scores = pair_window_scores(old, manager, td)
    assert scores['before']['warning'].numel() == scores['after']['warning'].numel() == 20
    assert scores['before']['safe'].numel() == scores['after']['safe'].numel() > 0


def test_future_pair_sampling_keeps_event_quotas_and_merges_both_pair_directions():
    g = torch.full((1, 9, 3, 5), -2.)
    current, _ = states(g)
    current['g'][:, :, 0, 1] = current['g'][:, :, 1, 0] = -.2
    current['g'][:, :, 1, 2] = current['g'][:, :, 2, 1] = -.2
    target = current['g'].clone()
    target[:, :, 0, 1] = target[:, :, 1, 0] = .1
    valid = current['valid']
    valid[..., -2:] = False
    valid[..., :3] &= ~torch.eye(3, dtype=torch.bool)
    done = torch.zeros(1, 9, dtype=torch.bool)
    done[:, 2] = True  # The same world slots begin a new event.
    current['ego_gen'][:, 6:, 1, :] = 1  # Another event on vehicle respawn.
    generator = torch.Generator().manual_seed(6)
    pos, near, regular, early_mask, close_mask = future_pair_sample_pools(
        current, target, valid, done, .4, generator)
    assert len(pos) == len(near) == 3
    assert sorted((pos[:, 1] // 3).tolist()) == [0, 1, 2]
    batches = list(future_pair_fit_batches(pos, near, regular, 2, generator))
    assert len(batches) == 2 and sum(map(len, batches)) == 12
    for coords in batches:
        assert early_mask[tuple(coords.T)].sum() == close_mask[tuple(coords.T)].sum() == len(coords) // 4
    assert torch.cat(batches).unique(dim=0).shape[0] == 12
    assert not list(future_pair_fit_batches(pos[:0], near, regular, 2, generator))


@pytest.mark.parametrize('config', [FUTURE_CONFIG, FUTURE_MSE_CONFIG, FUTURE_EVENT_CONFIG])
def test_pair_future_config_trains_exact_targets_and_logs_persistence(monkeypatch, config):
    p = Parameters.from_json(config)
    stratified = p.safety_value_loss_mode == 'stratified_mse'
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    p.safety_value_num_epochs = 1
    p.safety_value_minibatch_size = 12
    manager = SafetyValueManager(p, 32, ('agents', 'observation'))
    assert manager.contract['target'] == 'observed_pair_future_clearance'
    assert manager.contract['horizon_steps'] == 5
    assert manager.loss_contract['bootstrap'] is None

    def unexpected_bootstrap(*args):
        pytest.fail('Future clearance must not evaluate successor Value')

    monkeypatch.setattr(manager, 'transition_values', unexpected_bootstrap)
    td = make_compact_td()[:, :1].expand(2, 6).clone()
    info = td['agents', 'info']
    info.set('sigmarl_value_node', torch.zeros(2, 6, 3, 10))
    info.set('sigmarl_value_pair', torch.zeros(2, 6, 3, 3, 11))
    pos = info['nod_world_pos']
    pos[..., 1, 0] = .35
    pos[..., 2, :] = pos.new_tensor([0., .60])
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(2, 6, 1, dtype=torch.bool))
    td['next', 'agents', 'info', 'nod_world_pos'][:, -1, 1] = pos[:, -1, 0]
    td.set('safety_normal_env', torch.tensor([True, False])[:, None].expand(2, 6))
    current = manager.state(td)
    assert current['g'][0, 0, 0, 2] < -1
    y, mask = pair_future_targets(current, manager.state(td['next']), td['next', 'done'], 5)
    with torch.no_grad():
        expected_loss = .5 * (manager.model(current)[mask] - y[mask]).square().mean().item()
    metrics = manager.train_on_rollout(td)
    assert metrics['optimizer_updates'] == 1
    assert metrics['pair_samples'] == 2 * 2 * 6
    assert metrics['pair_future_seconds'] == .25
    assert metrics['pair_future_mae_m'] == pytest.approx(metrics['prefit_target_mae'] * p.vehicle_risk_scale)
    assert metrics['pair_persistence_mae_m'] > 0
    assert 'road_samples' not in metrics and 'collision_samples' not in metrics
    assert ('normal_pair_samples' in metrics) == stratified
    assert ('challenge_pair_samples' in metrics) == stratified
    if p.safety_value_pair_event_sampling:
        assert manager.loss_contract['sequence_batches'] == 'whole_history_sampled_pair_anchors'
        assert metrics['pair_early_events'] == 2
        assert metrics['pair_event_fit_samples'] == 8
        assert metrics['pair_event_fit_early_fraction'] == .25
        from scripts.evaluate_cbf_safety_value_refit import pair_window_scores
        ref = SafetyValueManager(Parameters.from_json(FUTURE_MSE_CONFIG), 32, ('agents', 'observation'))
        scores = pair_window_scores(ref, manager, td)
        assert scores['before']['warning'].numel() == scores['after']['warning'].numel() == 4
        assert scores['before']['safe'].numel() == scores['after']['safe'].numel() == 20
    elif not stratified:
        assert manager.loss_contract['sequence_batches'] == 'shuffled_sequences_no_replacement'
        assert metrics['training_loss'] == pytest.approx(expected_loss)


def test_pair_window_keeps_signed_per_neighbor_peaks_and_terminal_physics():
    current, following = states(
        [[[[.2, -.4]], [[-.7, -.5]], [[.9, .9]]]],
        [[[[-.7, -.5]], [[1.5, -.3]], [[.9, .9]]]],
    )
    done = torch.tensor([[False, True, False]])
    y, valid, steps, incomplete, dropped = pair_window_targets(current, following, done, 2)
    torch.testing.assert_close(y[0, 0, 0], torch.tensor([1., -.3], dtype=y.dtype))
    assert valid[0, 0, 0].all() and not valid[0, 1:].any()
    assert steps[0, 1, 0, 0] == 1
    assert incomplete[0, 1, 0, 0] and dropped[0, 1, 0, 0]
    assert not dropped[0, 1, 0, 1]
    assert y[0, 1, 0, 0] == 1.
    following['g'][0, 1, 0, 0] = -.6
    y, *_ = pair_window_targets(current, following, done, 2)
    assert y[0, 0, 0, 0] == pytest.approx(.2)


@pytest.mark.parametrize('break_kind', ['visibility', 'respawn', 'between_transitions'])
def test_pair_window_drops_broken_pairs_without_using_their_future_risk(break_kind):
    current, following = states(
        [[[[-.5, -.5]], [[.8, -.4]], [[-.9, -.3]]]],
        [[[[.2, -.4]], [[.9, -.3]], [[.9, -.2]]]],
    )
    if break_kind == 'visibility':
        following['valid'][0, 1, 0, 0] = False
    elif break_kind == 'respawn':
        following['other_gen'][0, 1, 0, 0] = 1
    else:
        current['other_gen'][0, 1, 0, 0] = following['other_gen'][0, 1, 0, 0] = 1
    y, valid, steps, incomplete, dropped = pair_window_targets(
        current, following, torch.zeros(1, 3), 2)
    assert not valid[0, 0, 0, 0]
    assert incomplete[0, 0, 0, 0] and dropped[0, 0, 0, 0]
    assert steps[0, 0, 0, 0] == 1
    assert y[0, 0, 0, 0] == pytest.approx(.2)
    assert valid[0, 0, 0, 1] and y[0, 0, 0, 1] == pytest.approx(-.3)


@pytest.mark.parametrize('use_bounds', [False, True])
def test_pair_window_training_keeps_complete_diagnostics(monkeypatch, use_bounds):
    p = Parameters.from_json(LOWER_BOUND_CONFIG if use_bounds else PAIR_CONFIG)
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    p.safety_value_num_epochs = 1
    p.safety_value_minibatch_size = 42
    manager = SafetyValueManager(p, 32, ('agents', 'observation'))
    assert manager.pair_window_steps == 20
    assert manager.contract['target'] == 'observed_pair_peak'
    assert manager.loss_contract['bootstrap'] is None

    def unexpected_bootstrap(*args):
        pytest.fail('The window targets must not evaluate successor Value')

    monkeypatch.setattr(manager, 'transition_values', unexpected_bootstrap)
    td = make_compact_td()[:, :1].expand(2, 21).clone()
    td[('agents', 'info', 'safety_margins')].fill_(1.)
    pos = td.get(('agents', 'info', 'nod_world_pos'))
    pos[..., 1, 0] = .35
    pos[..., 2, :] = pos.new_tensor([0., .60])
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(2, 21, 1, dtype=torch.bool))
    successor_pos = td.get(('next', 'agents', 'info', 'nod_world_pos'))
    successor_pos[:, -1, 1] = successor_pos[:, -1, 0]
    td.set('safety_normal_env', torch.tensor([True, False])[:, None].expand(2, 21))
    assert not manager.state(td)['valid'][..., -2:].any()
    metrics = manager.train_on_rollout(td)
    assert metrics['optimizer_updates'] == 1
    assert metrics['pair_samples'] == 2 * 2 * 6
    assert metrics['pair_window_seconds'] == 1.
    assert metrics['pair_incomplete_window_count'] == 2 * 19 * 6
    assert 'road_samples' not in metrics and 'collision_samples' not in metrics
    assert all(param not in manager.optimizer.state for param in manager.model.local_head.parameters())
    if use_bounds:
        assert metrics['pair_lower_bound_samples'] == 2 * 19 * 2
        assert metrics['pair_lower_bound_early_warning_samples'] == metrics['pair_lower_bound_samples']
        assert metrics['fit_samples'] == metrics['pair_samples'] + metrics['pair_lower_bound_samples']
        from scripts.evaluate_cbf_safety_value_refit import pair_window_scores
        before = SafetyValueManager(Parameters.from_json(PAIR_CONFIG), 32, ('agents', 'observation'))
        scores = pair_window_scores(before, manager, td)
        assert scores['before']['warning'].numel() == scores['after']['warning'].numel() == 4
        assert scores['before']['safe'].numel() == scores['after']['safe'].numel() == 20
    else:
        assert 'pair_lower_bound_samples' not in metrics


def test_censored_positive_has_one_sided_gradient_and_exact_label_stays_symmetric():
    pred = torch.tensor([[[0., .7, .7, 0., 0.]]], requires_grad=True)
    target = torch.tensor([[[.3, .3, .3, 0., 0.]]])
    valid = torch.tensor([[[True, True, True, False, False]]])
    bounds = torch.tensor([[[True, True, False, False, False]]])
    loss = grouped_value_mse(pred, target, valid, .5, lower_bound_mask=bounds)
    loss.backward()
    torch.testing.assert_close(pred.grad[0, 0, :3], torch.tensor([-.3, 0., .4]) / 3)


def test_matched_alarm_rate_interpolates_ties_and_handles_empty_windows():
    from scripts.evaluate_cbf_safety_value_refit import matched_alarm_point
    scores = {'safe': torch.tensor([.1, .5, .5, .9]),
              'warning': torch.tensor([.2, .5, .8])}
    point = matched_alarm_point(scores, .375)
    assert point['threshold'] == .5 and point['tie_fraction'] == .25
    assert point['safe_window_alarm_rate'] == .375
    assert point['early_warning_recall'] == pytest.approx(1.25 / 3)
    assert matched_alarm_point({**scores, 'safe': torch.tensor([])}, .01) is None


def test_motion_breakdown_stops_at_pair_violation_and_wraps_yaw():
    from scripts.evaluate_cbf_safety_value_refit import pair_motion_groups

    td = make_compact_td()
    info = td.get(('agents', 'info'))
    info['nod_world_yaw'][0, 0, 0] = 3.13
    info['nod_world_vel'][..., 0] = .7
    td.set('next', td.clone())
    next_info = td.get(('next', 'agents', 'info'))
    next_info['nod_world_yaw'][0, :, 0] = -3.13
    next_info['nod_world_yaw'][0, :, 1] = .4
    next_info['nod_world_vel'][0, 1, 1, 0] = .3
    next_g = torch.full((1, 2, 3, 5), -.1)
    next_g[0, 0, 0, 1] = .1
    groups, direction = pair_motion_groups(td, next_g, 2)
    assert groups['turn_only'][0, 0, 0, 1]
    assert groups['turn_and_slow'][0, 0, 2, 1]
    assert groups['neither'][0, 0, 2, 0]
    assert torch.stack(tuple(groups.values())).sum(dim=0).eq(1).all()
    assert direction[0, 0, 0, 1] == 1.
    assert direction[0, 0, 2, 0] == 0.


def test_turn_cues_use_available_history_and_respect_terminal_resets():
    from scripts.evaluate_cbf_safety_value_refit import turn_cue_groups

    td = make_compact_td()
    info = td.get(('agents', 'info'))
    info['nod_world_yaw'][0, 1, 1] = .05
    info['compact_pair_motion'][0, 1, 0, 1] = torch.tensor([-.4, 0., 1.])
    td.set(('next', 'done'), torch.zeros(1, 2, 1, dtype=torch.bool))
    p = Parameters.from_json(PAIR_CONFIG)
    manager = SafetyValueManager(p, 32, ('agents', 'observation'))
    current = manager.state(td)
    direction = torch.ones(1, 2, 3, 3)
    groups = turn_cue_groups(td, current, direction, p.dt)
    assert groups['observed_average_15deg_s']['opposed'][0, 1, 0, 1]
    assert groups['last_step_15deg_s']['history_missing'][0, 0, 0, 1]
    assert groups['last_step_15deg_s']['aligned'][0, 1, 0, 1]
    td[('next', 'done')][0, 0] = True
    groups = turn_cue_groups(td, current, direction, p.dt)
    assert groups['last_step_15deg_s']['history_missing'][0, 1, 0, 1]


def test_motion_summary_uses_the_pooled_threshold_for_each_group():
    from scripts.evaluate_cbf_safety_value_refit import summarize_pair_windows

    scores = dict(warning=torch.tensor([.9, .5]), safe=torch.tensor([.8, .1]))
    motion = {'turn_only': {'warning': scores['warning'][:1], 'safe': scores['safe'][1:]}}
    model_scores = {**scores, 'motion': motion}
    combined, per_seed = summarize_pair_windows({101: {'before': model_scores, 'after': model_scores}}, .5)
    assert per_seed[101]['after']['counts'] == {'warning': 2, 'safe': 2}
    assert combined['after']['motion']['turn_only']['at_pooled_threshold'] == {
        'early_warning_recall': 1., 'safe_window_alarm_rate': 0.,
    }


def test_sign_gap_and_clipping_preserve_physical_boundary():
    g = torch.tensor([-3., -.001, 0., .001, 3.])
    h = geometry_labels(g, .5)
    torch.testing.assert_close(h, torch.tensor([-1., -.501, -.5, .501, 1.]))
    assert torch.equal(g > 0, h > 0)


def test_independent_backup_matches_bruteforce_lambda_and_no_cross_head_leak():
    torch.manual_seed(29)
    g = torch.rand(1, 5, 2, 4, dtype=torch.float64)*2-1
    current, following = states(g)
    nxt = torch.rand_like(g)*2-1
    gamma, lam = .99, .95
    y, valid, *_ = dgppo_targets(current, following, nxt, torch.zeros(1, 5), gamma, lam,
                                 independent=True)
    expected = torch.zeros_like(y)
    for t in range(5):
        for n in range(1, 6-t):
            v = nxt[:, t+n-1]
            for k in reversed(range(t, t+n)):
                v = torch.maximum(g[:, k], (1-gamma)*g[:, k]+gamma*v)
            w = lam**(n-1) * (1 if n == 5-t else 1-lam)
            expected[:, t] += w*v
    torch.testing.assert_close(y, expected)
    changed = {k: v.clone() for k, v in current.items()}
    changed['g'][..., -2] = 10.
    cy, *_ = dgppo_targets(changed, following, nxt, torch.zeros(1, 5), gamma, lam,
                           independent=True)
    torch.testing.assert_close(y[..., 0], cy[..., 0])
    assert valid.all()


def test_floor_uses_transformed_physics_and_stops_at_identity_change():
    g = geometry_labels(torch.full((1, 4, 1, 3), -.1), .5)
    gn = g.clone(); gn[:, 2, :, 0] = .501
    current, following = states(g, gn)
    done = torch.zeros(1, 4)
    _, valid, *_ = dgppo_targets(current, following, -torch.ones_like(g), done, .99, .95,
                                 independent=True)
    floor, _ = observed_risk_window(current, following, valid, done, .99, 3)
    assert floor[0, 0, 0, 0] == pytest.approx(.99**3*.501)
    following['other_gen'][:, 1, :, 0] += 1
    _, valid, *_ = dgppo_targets(current, following, -torch.ones_like(g), done, .99, .95,
                                 independent=True)
    floor, _ = observed_risk_window(current, following, valid, done, .99, 3)
    assert floor[0, 0, 0, 0] == 0.


def test_sequence_batches_cover_all_trajectories_with_exact_source_ratio():
    normal = (torch.arange(32) < 24)[:, None].expand(32, 128)
    gen = torch.Generator().manual_seed(7)
    batches = stratified_sequence_batches(normal, 4, gen)
    assert len(batches) == 8
    assert torch.equal(torch.cat(batches).sort().values, torch.arange(32))
    assert all(normal[b, 0].sum() == 3 for b in batches)
    with pytest.raises(ValueError, match='divid'):
        stratified_sequence_batches(normal, 5, gen)


def test_new_config_and_checkpoint_contract(tmp_path):
    p = Parameters.from_json(CONFIG)
    assert p.n_iters == 100 and p.safety_value_positive_loss_fraction == .5
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    new = SafetyValueManager(p, 32, ('agents', 'observation'))
    assert new.model.local_head[-1].out_features == 1
    old_p = Parameters.from_json('configs/current/policy_rollout_safety/09_attention_gru_value_100.json')
    old = SafetyValueManager(old_p, 32, ('agents', 'observation'))
    path = tmp_path/'old.pth'; torch.save(old.checkpoint_state(), path)
    assert not new.load_if_available(path)
    invalid = copy.deepcopy(p.to_dict()); invalid['is_using_safety_constraint'] = True
    with pytest.raises(ValueError):
        Parameters.from_dict(invalid)


def test_fitting_masks_reserved_channel_and_uses_mixed_full_sequences():
    p = Parameters.from_json(CONFIG)
    p.safety_value_num_epochs = 1
    p.safety_value_rollout_steps = 2
    p.safety_value_minibatch_size = 4  # two whole trajectories
    manager = SafetyValueManager(p, 32, ('agents', 'observation'))
    td = make_compact_td().expand(2, 2).clone()
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(2, 2, 1, dtype=torch.bool))
    td.set('safety_normal_env', torch.tensor([[True, True], [False, False]]))
    state = manager.state(td)
    assert not state['valid'][..., -1].any()
    torch.testing.assert_close(state['g'], geometry_labels(state['physical_g'], .5))
    assert manager.model(state)[..., -1].eq(0).all()
    metrics = manager.train_on_rollout(td)
    assert metrics['optimizer_updates'] == 1
    assert metrics['collision_samples'] == 0
    assert metrics['collision_head_enabled'] == 0
    assert metrics['recurrent_sequence_training'] == 1
    assert all(torch.isfinite(x).all() for x in manager.model.parameters())


def test_comparison_aligns_physics_across_label_scales():
    from scripts.evaluate_cbf_safety_value_refit import compare_rollout
    old_p = Parameters.from_json('configs/current/policy_rollout_safety/09_attention_gru_value_100.json')
    new_p = Parameters.from_json(CONFIG)
    old = SafetyValueManager(old_p, 32, ('agents', 'observation'))
    new = SafetyValueManager(new_p, 32, ('agents', 'observation'))
    td = make_compact_td()
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(1, 2, 1, dtype=torch.bool))
    counts = compare_rollout(old, new, td)
    # Removed heads must yield no compared samples, not a perfect safety score.
    assert all(bucket['count'] == 0 for bucket in counts['collision'].values())
    assert sum(bucket['count'] for bucket in counts['pair'].values()) > 0
