"""Physical road semantics and causal policy-Value training interfaces."""
import copy
import json
from pathlib import Path

import pytest
import torch
from tensordict.nn import TensorDictModule, TensorDictSequential

from utilities.helper_training import Parameters
from utilities.nod_marl.policy import NODActorInputModule
from utilities.nod_marl.safety_value import SafetyValueManager, DeterministicSafetySampler
from utilities.nod_marl.trainer import NODOpinionManager
from utilities.nod_marl.value_context import prepare_value_successors, CACHE_KEYS
from utilities.road_collision import RoadBoundaryCollision
from test_road_collision_margin import geometry
from test_safety_value import physical_td


CONFIG = 'configs/current/policy_rollout_safety/'


def test_two_stages_and_compatible_value_contracts(tmp_path):
    a = Parameters.from_json(CONFIG+'01_joint.json')
    b = Parameters.from_json(CONFIG+'02_control.json')
    assert a.n_agents == b.n_agents == 8
    assert a.seed == b.seed == 5080868027432654403
    assert a.n_iters == 250 and b.n_iters == 70
    assert a.training_init_checkpoint is None and not a.is_load_model
    assert b.training_init_checkpoint == a.where_to_save+'final'
    assert not a.nod_freeze_training and b.nod_freeze_training
    assert not a.is_using_safety_constraint and b.is_using_safety_constraint
    assert not a.is_using_action_envelope_training and not b.is_using_action_envelope_training
    assert b.dgppo_opinion_ramp and b.dgppo_alpha_span == 2
    assert a.road_safety_geometry == b.road_safety_geometry == 'physical'
    for p in (a, b):
        assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    va, vb = [SafetyValueManager(p, 4, ('agents', 'observation')) for p in (a, b)]
    assert va.contract == vb.contract
    old = copy.deepcopy(a); old.safety_value_opinion_context = False
    assert SafetyValueManager(old, 4, ('agents', 'observation')).contract != va.contract
    from utilities.nod_marl.dgppo import safety_ramp
    vb.barrier_fit_batches = 0
    assert safety_ramp(vb) == pytest.approx(.1)
    vb.barrier_fit_batches = 9
    assert safety_ramp(vb) == 1.
    checkpoint = tmp_path/'value.pth'
    torch.save(vb.checkpoint_state(), checkpoint)
    loaded = SafetyValueManager(b, 4, ('agents', 'observation'))
    assert loaded.load_if_available(checkpoint, load_optimizer=False)
    assert safety_ramp(loaded) == 1.  # HUD preserves the recorded training ramp.


def test_curb_clearance_collision_and_island_share_geometry():
    outer = [[-1., -.18], [1., -.18], [1., .18], [-1., .18]]
    road = RoadBoundaryCollision([[outer]])
    bodies, _, _ = geometry([0., .08, .15, .4], [0.]*4)
    d = road.clearance(bodies)
    assert d[0] == pytest.approx(.14) and d[1] == pytest.approx(.06)
    assert torch.equal(d <= 0, road(bodies))
    island = [[-.02, -.02], [.02, -.02], [.02, .02], [-.02, .02]]
    assert RoadBoundaryCollision([[outer, island]]).clearance(bodies[:1]).item() < 0
    for scene in ('CPM_mixed', 'CPM_entire', 'intersection_1', 'intersection_2',
                  'intersection_3', 'on_ramp_1', 'roundabout_1', 'roundabout_realistic', 'bottleneck_1'):
        asset = RoadBoundaryCollision.from_scenario(scene)
        assert torch.isfinite(asset.start).all()


def test_value_context_is_identity_aligned_detached_and_does_not_change_physics():
    p = Parameters.from_json(CONFIG+'01_joint.json')
    manager = SafetyValueManager(p, 4, ('agents', 'observation'))
    td = physical_td()
    info = td['agents', 'info']
    shape = info['nod_neighbor_indices'].shape
    info['nod_actor_edge_context'] = torch.randn(*shape, 72, requires_grad=True)
    info['nod_actor_edge_mask'] = info['nod_edge_mask'].clone()
    info['nod_actor_context_ready'] = torch.ones(*shape[:-1], 1, dtype=torch.bool)
    info['nod_neighbor_generation'] = torch.zeros_like(info['nod_neighbor_indices'])
    info['nod_world_yaw'] = torch.zeros(*shape[:-1], 1)
    a = manager.state(td)
    changed = td.clone()
    changed['agents', 'info', 'nod_actor_edge_context'] *= -1
    b = manager.state(changed)
    torch.testing.assert_close(a['g'], b['g'])
    assert not torch.equal(a['pair'], b['pair'])
    assert not a['pair'].requires_grad
    manager.model(a).sum().backward()
    assert info['nod_actor_edge_context'].grad is None
    permuted = td.clone()
    for name in ('nod_neighbor_indices', 'nod_neighbor_generation', 'nod_pair_features',
                 'nod_actor_edge_context', 'nod_actor_edge_mask', 'nod_edge_mask'):
        x = permuted['agents', 'info', name]
        permuted['agents', 'info', name] = x.flip(-2 if name in (
            'nod_pair_features', 'nod_actor_edge_context') else -1)
    torch.testing.assert_close(a['pair'], manager.state(permuted)['pair'])
    missing = td.clone()
    missing['agents', 'info', 'nod_neighbor_generation'] += 1
    assert not manager.state(missing)['pair'][..., 20:].any()


def make_native():
    from torchrl.envs.libs.vmas import VmasEnv
    from scenarios.road_traffic import ScenarioRoadTraffic
    p = Parameters.from_json(CONFIG+'01_joint.json')
    p.n_agents = 3; p.safety_value_num_envs = 2; p.safety_value_rollout_steps = 4
    scenario = ScenarioRoadTraffic(); scenario.parameters = p
    nod = NODOpinionManager(p); scenario.nod_manager = nod
    env = VmasEnv(scenario=scenario, num_envs=2, continuous_actions=True,
                  max_steps=8, device='cpu', n_agents=p.n_agents)
    raw = env.reset()
    dim = raw['agents', 'observation'].shape[-1]
    module = NODActorInputModule(observation_key=('agents', 'observation'),
        base_observation_dim=dim, nod_manager=nod, action_dim=2,
        message_dim=4, message_hidden_dim=8)
    def action(obs):
        out = obs.new_zeros(*obs.shape[:-1], 2); out[..., 0] = .3
        return out
    policy = TensorDictSequential(module, TensorDictModule(action,
        in_keys=[('agents', 'observation')], out_keys=[('agents', 'action')]))
    return p, scenario, env, policy, nod, dim


def test_native_successor_cache_and_private_sampler_preserve_collection_state():
    threads = torch.get_num_threads(); torch.set_num_threads(1)
    p, scenario, env, policy, nod, dim = make_native()
    sampler = None
    try:
        td = env.rollout(4, policy, break_when_any_done=False)
        online, responsibility = nod.online_state, nod.responsibility_state
        rng = torch.get_rng_state().clone()
        root = td['agents', 'info', 'nod_actor_edge_context'].clone()
        prepare_value_successors(td, policy)
        assert nod.online_state is online and nod.responsibility_state is responsibility
        assert torch.equal(torch.get_rng_state(), rng)
        torch.testing.assert_close(td['agents', 'info', 'nod_actor_edge_context'], root)
        torch.testing.assert_close(td['next', 'agents', 'info', 'nod_actor_edge_context'][:, :-1], root[:, 1:])
        assert td['next', 'agents', 'info', 'nod_actor_context_ready'][:, -1].all()
        again = td.clone()
        prepare_value_successors(again, policy)
        for key in CACHE_KEYS:
            torch.testing.assert_close(again['next', 'agents', 'info', key], td['next', 'agents', 'info', key])
        manager = SafetyValueManager(p, dim, ('agents', 'observation'))
        state = manager.state(td)
        metrics = manager.train_on_rollout(td)
        assert metrics and manager.updates > 0
        # A reset breaks cache transfer, rather than borrowing a newborn's history.
        reset = td.clone()
        reset['agents', 'info', 'nod_ego_generation'][:, 1] += 1
        prepare_value_successors(reset, policy)
        assert not reset['next', 'agents', 'info', 'nod_actor_context_ready'][:, 0].any()
        # Shadow sampler uses the same causal preparation on an independent env.
        sampler = DeterministicSafetySampler(p, policy, nod, manager)
        shadow, _ = sampler.collect()
        assert shadow['next', 'agents', 'info', 'nod_actor_context_ready'][:, -1].all()
        assert nod.online_state is online
        # Stored physical margin agrees with the exact body used by collision counting.
        expected = ((p.safety_boundary_margin-scenario.distances.boundaries)/p.safety_road_scale).clamp_min(-1)
        torch.testing.assert_close(td['next', 'agents', 'info', 'safety_margins'][:, -1, :, 1], expected)
        assert torch.equal(scenario.road_boundary_collision(scenario.vertices), scenario.collisions.with_lanelets)
    finally:
        if sampler is not None:
            sampler.close()
        env.close(); torch.set_num_threads(threads)


def test_final_bundle_can_initialize_the_second_stage(tmp_path, monkeypatch):
    """One tiny optimizer batch per stage; no production checkpoint is touched."""
    from utilities.mappo_cavs import mappo_cavs
    monkeypatch.setenv('WANDB_MODE', 'disabled')
    import utilities.mappo_cavs as runtime
    monkeypatch.setattr(runtime, 'wandb', None)
    threads = torch.get_num_threads(); torch.set_num_threads(1)
    try:
        for stage in ('01_joint', '02_control'):
            p = Parameters.from_json(CONFIG+stage+'.json')
            p.n_agents = 2; p.n_iters = 1; p.num_epochs = 1
            p.frames_per_batch = 8; p.minibatch_size = 4
            p.num_vmas_envs = 2; p.max_steps = 4; p.total_frames = 8
            p.nod_num_epochs = 1; p.nod_sequence_length = 4
            p.nod_sequence_minibatch_size = 2
            p.safety_value_num_envs = 2; p.safety_value_rollout_steps = 4
            p.safety_value_num_epochs = 1; p.safety_value_minibatch_size = 4
            p.where_to_save = str(tmp_path/stage)+'/'
            if stage == '02_control':
                p.training_init_checkpoint = str(tmp_path/'01_joint/final')
            env, _, _, _ = mappo_cavs(p)
            env.close()
            data = json.loads((tmp_path/stage/'final_data.json').read_text())
            assert data['checkpoint_selection']['weights_timing'] == 'after_final_optimization'
            assert data['parameters']['safety_value_opinion_context']
            for kind in ('policy', 'critic', 'nod', 'safety_value'):
                assert (tmp_path/stage/f'final_{kind}.pth').is_file()
        before = torch.load(tmp_path/'01_joint/final_nod.pth')['model']
        after = torch.load(tmp_path/'02_control/final_nod.pth')['model']
        for key in before:
            torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)
        metrics = data['safety_value_metrics_list'][0]
        # A clear tiny rollout need not violate a constraint; the training
        # mechanism must nevertheless be enabled with the intended ramp.
        assert metrics['barrier_ready'] == metrics['barrier_enabled'] == 1.
        assert metrics['barrier_weight'] == pytest.approx(.02)
        assert metrics['opinion_alpha_effective_span'] == pytest.approx(.2)
    finally:
        torch.set_num_threads(threads)
