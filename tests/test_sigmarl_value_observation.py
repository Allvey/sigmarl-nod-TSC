from pathlib import Path

import torch
from torchrl.envs.libs.vmas import VmasEnv

from scenarios.road_traffic import ScenarioRoadTraffic
from scripts.evaluate_cbf_safety_value_refit import pair_window_scores
from tests.test_compact_value import make_compact_td
from utilities.helper_training import Parameters
from utilities.nod_marl.safety_value import SafetyValueManager

CONFIG_DIR = Path('configs/current/policy_rollout_safety')
SIGMARL = CONFIG_DIR / '14_pair_window_1s_sigmarl_obs_200.json'
MAP_ROUTES = CONFIG_DIR / '13_pair_window_1s_map_routes_200.json'


def test_sigmarl_value_reuses_actor_observation_and_preserves_world_slots():
    parameters = Parameters.from_json(SIGMARL)
    scenario = ScenarioRoadTraffic()
    scenario.parameters = parameters
    env = VmasEnv(scenario=scenario, num_envs=2, max_steps=4, device='cpu',
                  continuous_actions=True, n_agents=parameters.n_agents)
    try:
        td = env.rollout(3)
        for frame in (td, td['next']):
            info = frame['agents', 'info']
            node, pair = info['sigmarl_value_node'], info['sigmarl_value_pair']
            assert node.shape[-2:] == (4, 10)
            assert pair.shape[-3:] == (4, 4, 11)
            observation = frame['agents', 'observation']
            torch.testing.assert_close(node, observation[..., :10])
            # The Actor sees its nearest two slots. The Value gets every slot
            # before applying its own range mask.
            diagonal = torch.eye(4, dtype=torch.bool)
            nearest = pair[..., -1].masked_fill(diagonal, torch.inf).topk(2, largest=False).indices
            actor_pairs = pair.gather(-2, nearest.unsqueeze(-1).expand(*nearest.shape, 11))
            torch.testing.assert_close(actor_pairs.flatten(-2), observation[..., 10:])
            assert 'compact_node_base' not in info.keys()
    finally:
        env.close()


def test_sigmarl_value_scores_same_physical_windows_with_map_value(tmp_path):
    p = Parameters.from_json(SIGMARL)
    old_p = Parameters.from_json(MAP_ROUTES)
    assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    old_settings = old_p.to_dict()
    differences = {key for key, value in p.to_dict().items() if old_settings[key] != value}
    assert differences == {'safety_value_input_mode', 'safety_value_map_route_features', 'where_to_save'}
    key = ('agents', 'observation')
    before, after = SafetyValueManager(old_p, 32, key), SafetyValueManager(p, 32, key)
    td = make_compact_td()[:, :1].expand(1, 20).clone()
    td.set(('agents', 'info', 'compact_pair_map_routes'), torch.zeros(1, 20, 3, 3, 3))
    td.set(('agents', 'info', 'sigmarl_value_node'), torch.randn(1, 20, 3, 10))
    td.set(('agents', 'info', 'sigmarl_value_pair'), torch.randn(1, 20, 3, 3, 11))
    td.set('next', td.clone())
    td.set(('next', 'done'), torch.zeros(1, 20, 1, dtype=torch.bool))

    state = after.state(td)
    assert state['pair'][~state['mask']].eq(0).all()
    for field in ('g', 'valid', 'mask', 'ego_gen', 'other_gen'):
        torch.testing.assert_close(state[field], before.state(td)[field])
    assert after.model.node[0].in_features == 10
    assert after.model.edge[0].in_features == 11
    scores = pair_window_scores(before, after, td, motion_breakdown=True)
    assert scores['before']['safe'].numel() == scores['after']['safe'].numel() > 0

    path = tmp_path / 'value.pth'
    torch.save(after.checkpoint_state(), path)
    assert after.load_if_available(path)
    assert not before.load_if_available(path)
