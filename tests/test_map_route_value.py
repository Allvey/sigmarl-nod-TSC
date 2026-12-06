from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.test_compact_value import make_compact_td
from utilities.helper_training import Parameters
from utilities.nod_marl.map_route_value import (
    PublicMapRoutes, own_route_pose, route_pair_features, route_waypoint_features,
)
from utilities.nod_marl.safety_value import SafetyValueManager


CONFIG = Path('configs/current/policy_rollout_safety/13_pair_window_1s_map_routes_200.json')


def route(*points, loop=False):
    return {"center_line": torch.tensor(points, dtype=torch.float32), "is_loop": loop}


def catalog(*paths):
    return SimpleNamespace(reference_paths=list(paths), reference_paths_intersection=[],
                           reference_paths_merge_in=[], reference_paths_merge_out=[])


def test_map_forecast_keeps_distinct_reachable_branches_and_falls_back():
    straight = route((-1., 0.), (0., 0.), (1., 0.))
    turn = route((-1., 0.), (0., 0.), (.15, .20), (.15, .9))
    opposite = route((1., .1), (-1., .1))
    model = PublicMapRoutes(catalog(straight, turn, straight, opposite), .15)
    pos = torch.tensor([[-.2, .01], [-.8, 0.], [.2, .1], [3., 3.]])
    vel = torch.tensor([[.5, 0.], [.5, 0.], [-.5, 0.], [0., .4]])
    yaw = torch.tensor([0., 0., torch.pi, 0.])
    points, angles, valid, count = model.hypotheses(pos, vel, yaw, torch.linspace(0, 1, 21))
    assert count.tolist() == [2, 1, 1, 0]
    torch.testing.assert_close(points[0, valid[0], 0], pos[0].expand(2, -1))
    torch.testing.assert_close(angles[0, valid[0], 0], yaw[0].expand(2))
    assert points[0, valid[0], -1, 1].amax() > .2
    torch.testing.assert_close(points[-1, valid[-1], -1], (pos[-1] + vel[-1])[None])


def test_waypoints_reach_beyond_shared_approach_and_do_not_invent_routes():
    routes = catalog(
        route((-.8, 0.), (0., 0.), (.8, 0.)),
        route((-.8, 0.), (0., 0.), (0., .8)),
        route((-.8, 0.), (0., 0.), (0., -.8)),
        route((-.8, 0.), (0., 0.), (.8, 0.)),  # same branch
    )
    model = PublicMapRoutes(routes, .15)
    pos = torch.tensor([[-.4, 0.], [2., 2.], [.72, 0.], [-.4, 0.]])
    near, far, valid = model.waypoints(pos, torch.tensor([0., 0., 0., torch.pi]), .16)
    assert valid.sum(-1).tolist() == [3, 0, 0, 0]
    torch.testing.assert_close(near[0], torch.tensor([[-.24, 0.]]).expand(3, 2))
    assert far[0, 1, 1] > .04 and far[0, 2, 1] < -.04
    assert near[1:].eq(0).all() and far[1:].eq(0).all()


def test_waypoint_encoding_preserves_two_distinct_near_points_and_zeroes_padding():
    model = PublicMapRoutes(catalog(route((-1., -.02), (1., -.02)),
                                    route((-1., .02), (1., .02))), .15)
    scenario = SimpleNamespace(_value_waypoint_routes=model, normalizers=SimpleNamespace(pos=2.))
    pos = torch.tensor([[[.1, 1.], [-.3, 0.], [3., 3.]]])
    yaw = torch.tensor([[torch.pi / 2, 0., 0.]])
    features = route_waypoint_features(scenario, pos, yaw)
    pair = features[0, 0, 1]
    torch.testing.assert_close(pair[:2], torch.tensor([-.51, .12]))
    torch.testing.assert_close(pair[11:13], torch.tensor([.02, 0.]), atol=1e-6, rtol=0)
    assert pair[[4, 7, 10]].tolist() == [1., 1., 0.]
    assert pair[8:11].eq(0).all() and pair[13:].eq(0).all()
    assert features[0, 0, 2].eq(0).all()


def test_own_route_can_continue_through_loop_seam():
    path = torch.tensor([[[0., 0.], [1., 0.], [1., 1.], [0., 1.]]])
    position = torch.tensor([[0., .2]])
    points, _ = own_route_pose(path, torch.tensor([4]), torch.tensor([True]), position,
                               torch.tensor([[0., -.5]]), torch.tensor([-torch.pi / 2]),
                               torch.linspace(0, 1, 11), .2)
    torch.testing.assert_close(points[:, -1], torch.tensor([[.3, 0.]]), atol=1e-6, rtol=0)


def test_pair_uses_only_own_route_and_neighbor_hypotheses():
    straight = route((-1., 0.), (-.15, 0.), (1., 0.))
    turn = route((-1., 0.), (-.15, 0.), (-.15, .9))
    references = SimpleNamespace(
        long_term=torch.tensor([[[[-.6, .25], [.3, .25], [.9, .25]],
                                 [[-1., 0.], [-.15, 0.], [1., 0.]],
                                 [[3., 0.], [4., 0.], [5., 0.]]]]),
        n_points_long_term=torch.tensor([[3, 3, 3]]),
        is_loop=torch.tensor([[False, False, False]]),
    )
    scenario = SimpleNamespace(parameters=Parameters.from_json(CONFIG),
                               map=SimpleNamespace(parser=catalog(straight, turn)),
                               ref_paths_agent_related=references)
    pos = torch.tensor([[[-.15, .25], [-.4, 0.], [3.3, 0.]]])
    vel = torch.tensor([[[0., 0.], [.5, 0.], [0., 0.]]])
    yaw = torch.zeros(1, 3)
    original, counts = route_pair_features(scenario, pos, vel, yaw)
    assert counts[0, 0, 1] == 2
    assert original[0, 0, 1, 0] < 0
    assert original[0, 0, 1, 2] == pytest.approx(.5)
    assert original[0, 0, 2].eq(0).all()
    references.long_term[:, 1] = turn["center_line"]
    references.is_loop[:, 1] = True
    changed, _ = route_pair_features(scenario, pos, vel, yaw)
    torch.testing.assert_close(original[:, 0, 1], changed[:, 0, 1])


def test_map_features_change_only_value_inputs_and_compare_on_same_rollout(tmp_path):
    from scripts.evaluate_cbf_safety_value_refit import pair_window_scores, summarize_pair_windows

    p = Parameters.from_json(CONFIG)
    assert Parameters.from_dict(p.to_dict()).safety_value_map_route_features
    old_p = Parameters.from_json(CONFIG.with_name('12_pair_window_1s_lower_bound_200.json'))
    before = SafetyValueManager(old_p, 13, ('agents', 'observation'))
    after = SafetyValueManager(p, 13, ('agents', 'observation'))
    td = make_compact_td()[:, :1].expand(1, 20).clone()
    routes = torch.full((1, 20, 3, 3, 3), .25)
    td.set(('agents', 'info', 'compact_pair_map_routes'), routes)
    td.set(('agents', 'info', 'compact_pair_map_route_count'), torch.ones(1, 20, 3, 3))
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(1, 20, 1, dtype=torch.bool))
    old_state, new_state = before.state(td), after.state(td)
    assert after.model.edge[0].in_features == 19
    torch.testing.assert_close(old_state['pair'], new_state['pair'][..., :16])
    torch.testing.assert_close(new_state['pair'][..., 16:][new_state['mask']],
                               routes[new_state['mask']])
    for field in ('g', 'valid', 'mask', 'ego_gen', 'other_gen'):
        torch.testing.assert_close(new_state[field], old_state[field])
    scores = pair_window_scores(before, after, td)
    assert scores["before"]["safe"].numel() == scores["after"]["safe"].numel() > 0
    torch.testing.assert_close(before.model(old_state), after.model(new_state))
    combined, _ = summarize_pair_windows({101: scores}, .01)
    assert combined["after"]["map_routes"]["single"]["counts"] == combined["after"]["counts"]
    path = tmp_path / 'old.pth'
    torch.save(before.checkpoint_state(), path)
    assert not after.load_if_available(path)
    torch.save(after.checkpoint_state(), path)
    assert after.load_if_available(path)
