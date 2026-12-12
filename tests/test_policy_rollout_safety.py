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


def test_task_only_restores_original_cbf_training_configuration():
    original = Parameters.from_json('configs/current/ppo_cbf_vehicle.json')
    task = Parameters.from_json(CONFIG+'00_ppo.json')
    # Compare resolved defaults too: a disabled-module default must not silently
    # change task rewards, observations, termination, PPO or initialization.
    assert {key for key, value in task.to_dict().items()
            if value != original.to_dict()[key]} == {'where_to_save'}
    assert task.where_to_save != original.where_to_save
    assert task.road_safety_geometry == 'legacy'
    assert not task.is_using_nod_opinion and not task.is_using_nod_actor
    assert not task.is_using_safety_value_shadow and not task.is_using_safety_constraint


def test_v19_cbf_three_stage_configuration():
    directory = Path('configs/current/v19_cbf_three_stage')
    task, auxiliary, control = (
        Parameters.from_json(directory / name) for name in (
            '01_cbf_ppo.json', '02_nod_pair_value.json', '03_actor_gated.json'
        )
    )
    original = Parameters.from_json('configs/current/ppo_cbf_vehicle.json').to_dict()
    assert {key for key, value in task.to_dict().items() if value != original[key]} == {'where_to_save'}
    assert (task.n_iters, auxiliary.n_iters, control.n_iters) == (250, 500, 60)
    assert auxiliary.training_init_checkpoint == task.where_to_save
    assert auxiliary.training_init_checkpoint_kind == 'best'
    assert auxiliary.nod_training_mode == 'auxiliary_only' and not auxiliary.nod_freeze_training
    assert auxiliary.nod_auxiliary_training_iters == 30
    assert auxiliary.safety_value_fresh_init and not auxiliary.is_using_safety_constraint
    assert auxiliary.safety_value_lr == 3e-4 and auxiliary.safety_value_lr_min is None
    assert control.training_init_checkpoint == auxiliary.where_to_save + 'final'
    assert control.nod_freeze_training and control.safety_value_actor_finetune
    assert control.is_using_safety_constraint and control.dgppo_task_mode == 'gated'
    assert control.dgppo_alpha == 10 and not control.dgppo_opinion_alpha
    auxiliary_value, control_value = (
        SafetyValueManager(p, 4, ('agents', 'observation')) for p in (auxiliary, control)
    )
    assert auxiliary_value.contract == control_value.contract
    assert auxiliary_value.loss_contract == control_value.loss_contract

    adaptive = Parameters.from_json(directory / '03_actor_gated_opinion_alpha.json')
    fixed_config = control.to_dict()
    assert {key for key, value in adaptive.to_dict().items() if value != fixed_config[key]} == {
        'dgppo_opinion_alpha', 'dgppo_opinion_max_variance', 'where_to_save',
    }
    assert adaptive.dgppo_opinion_alpha and adaptive.dgppo_alpha_source == 'opinion'
    assert adaptive.dgppo_opinion_max_variance == 1.0
    adaptive_value = SafetyValueManager(adaptive, 4, ('agents', 'observation'))
    assert adaptive_value.contract == control_value.contract
    assert adaptive_value.loss_contract == control_value.loss_contract


def test_two_stages_and_compatible_value_contracts(tmp_path):
    a = Parameters.from_json(CONFIG+'01_auxiliary.json')
    b = Parameters.from_json(CONFIG+'02_control.json')
    assert a.n_agents == b.n_agents == 4
    assert a.seed == b.seed == 5080868027432654403
    assert a.n_iters == 30 and b.n_iters == 20
    task = Parameters.from_json(CONFIG+'00_ppo.json')
    assert a.training_init_checkpoint == task.where_to_save+'reward3.00'
    assert not a.is_load_model
    assert b.training_init_checkpoint == a.where_to_save+'final'
    assert not a.nod_freeze_training and b.nod_freeze_training
    assert not a.is_using_safety_constraint and b.is_using_safety_constraint
    assert a.is_using_safety_value_shadow and b.is_using_safety_value_shadow
    assert a.nod_training_mode == 'auxiliary_only'
    assert b.nod_training_mode == 'joint' and not b.safety_value_fresh_init
    assert a.safety_control_mode == b.safety_control_mode == 'dgppo'
    assert b.safety_barrier_warmup_batches == b.n_iters == 20
    assert not a.is_using_action_envelope_training and not b.is_using_action_envelope_training
    assert b.dgppo_opinion_ramp and b.dgppo_alpha_span == 2
    assert a.road_safety_geometry == b.road_safety_geometry == 'legacy'
    for p in (a, b):
        for key in ('scenario_name', 'scenario_type', 'cpm_scenario_probabilities',
                    'n_agents', 'dt', 'seed', 'reward_profile', 'road_safety_geometry',
                    'vehicle_circle_count', 'vehicle_clearance_buffer', 'cbf_reward_alpha',
                    'cbf_reward_normalizer', 'cbf_reward_lookahead', 'cbf_reward_vehicle_weight',
                    'control_rate_limits', 'control_continuity_weight',
                    'is_observe_distance_to_boundaries', 'is_observe_distance_to_center_line',
                    'frames_per_batch', 'max_steps', 'gamma', 'lmbda', 'clip_epsilon'):
            assert getattr(p, key) == getattr(task, key), key
    for p in (a, b):
        assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    va, vb = [SafetyValueManager(p, 4, ('agents', 'observation')) for p in (a, b)]
    assert va.contract == vb.contract  # Reuse weights; the target floor changes.
    assert va.loss_contract != vb.loss_contract
    assert va.observed_floor_steps == 10 and vb.observed_floor_steps == 40
    assert b.safety_value_challenging_fraction == .25
    assert b.safety_value_start_lookback == 40 and b.safety_value_successful_interactions
    assert b.where_to_save.endswith('/02_value_warmup_critical/')
    from utilities.nod_marl.safety_value import SafetyStartBuffer
    assert b.safety_value_num_envs == 32 and SafetyStartBuffer(b).normal_envs == 24
    from utilities.nod_marl.finetune import actor_warmup_frozen
    for count in (0, 10, 100):
        va.barrier_fit_batches = count
        assert actor_warmup_frozen(a, va)
    # Production stops after 20 fits: every collection/update iteration starts
    # below the warmup threshold, so no control update occurs in this run.
    for count in range(b.n_iters):
        vb.barrier_fit_batches = count
        assert actor_warmup_frozen(b, vb)
    vb.barrier_fit_batches = b.n_iters
    assert not actor_warmup_frozen(b, vb)
    old = copy.deepcopy(b); old.safety_value_opinion_context = False
    assert SafetyValueManager(old, 4, ('agents', 'observation')).contract != vb.contract
    from utilities.nod_marl.dgppo import safety_ramp
    vb.barrier_fit_batches = 20
    assert safety_ramp(vb) == pytest.approx(.1)
    vb.barrier_fit_batches = 29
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


def test_control_continues_completed_warmup_without_repeating_it():
    warm = Parameters.from_json(CONFIG+'02_control.json')
    p = Parameters.from_json(CONFIG+'03_control.json')
    assert p.n_iters == 60 and p.safety_barrier_warmup_batches == 0
    assert p.training_init_checkpoint == warm.where_to_save+'final'
    assert p.training_init_continue_value_sampling and p.nod_freeze_training
    assert not p.safety_value_fresh_init and not p.is_load_model
    assert p.where_to_save.endswith('/03_control_critical/')
    changed = {k for k, v in p.to_dict().items() if v != warm.to_dict()[k]}
    assert changed == {'n_iters', 'total_frames', 'safety_barrier_warmup_batches', 'training_init_checkpoint',
                       'training_init_continue_value_sampling', 'where_to_save'}
    from utilities.nod_marl.finetune import actor_warmup_frozen
    from utilities.nod_marl.dgppo import safety_ramp
    manager = SafetyValueManager(p, 4, ('agents', 'observation'))
    assert not actor_warmup_frozen(p, manager)
    assert safety_ramp(manager) == pytest.approx(.1)
    manager.barrier_fit_batches = 9
    assert safety_ramp(manager) == 1.


@pytest.mark.parametrize('kwargs', [dict(training_init_continue_value_sampling='yes'),
    dict(training_init_continue_value_sampling=True),
    dict(training_init_continue_value_sampling=True, training_init_checkpoint='unused')])
def test_invalid_value_sampling_continuation(kwargs):
    with pytest.raises(ValueError, match='Continuing Value sampling'):
        Parameters(**kwargs)


def test_value_context_is_identity_aligned_detached_and_does_not_change_physics():
    p = Parameters.from_json(CONFIG+'02_control.json')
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
    # Keep exercising the optional physical-road implementation independently
    # of the production branch, which now restores legacy task-road semantics.
    p.road_safety_geometry = 'physical'
    p.safety_boundary_margin = .005
    p.safety_road_scale = .05
    p.is_using_safety_value_shadow = True
    p.safety_control_mode = 'dgppo'
    p.safety_value_loss_mode = 'grouped_mse'
    p.safety_value_observed_floor_seconds = .5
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
    """Tiny base -> auxiliary -> control run; production checkpoints untouched."""
    from utilities.mappo_cavs import mappo_cavs
    monkeypatch.setenv('WANDB_MODE', 'disabled')
    import utilities.mappo_cavs as runtime
    monkeypatch.setattr(runtime, 'wandb', None)
    original_load = SafetyValueManager.load_if_available
    sampling_continuations = []
    def record_load(manager, path, **kwargs):
        loaded = original_load(manager, path, **kwargs)
        if kwargs.get('continue_sampler'):
            source = torch.load(path)
            assert loaded and manager.start_buffer_state is not None
            assert manager.start_buffer_state['contract'] == source['start_buffer_state']['contract']
            torch.testing.assert_close(manager.sampler_state['torch'], source['sampler_state']['torch'])
            sampling_continuations.append(str(path))
        return loaded
    monkeypatch.setattr(SafetyValueManager, 'load_if_available', record_load)
    from utilities.nod_marl import compact_value
    original_prepare = compact_value.prepare_compact_intents
    intent_calls = []
    def checked_intents(td, policy):
        rng = torch.get_rng_state().clone()
        module = next(m for m in policy.modules() if isinstance(m, NODActorInputModule))
        online = module.nod_manager.online_state
        responsibility = module.nod_manager.responsibility_state
        original_prepare(td, policy)
        assert module.nod_manager.online_state is online
        assert module.nod_manager.responsibility_state is responsibility
        torch.testing.assert_close(torch.get_rng_state(), rng, atol=0, rtol=0)
        torch.testing.assert_close(td.get(('agents', 'info', 'compact_intent')),
                                   td.get(('agents', 'loc')).tanh(), atol=1e-7, rtol=1e-6)
        replay = td.clone()
        replay.get(('agents', 'info', 'nod_actor_context_ready')).fill_(True)
        distribution = policy.get_dist(replay)
        from utilities.constants import AGENTS
        import math
        ranges = torch.tensor([AGENTS['max_speed'], math.radians(AGENTS['max_steering'])])
        torch.testing.assert_close(distribution.mode/ranges,
                                   td.get(('agents', 'info', 'compact_intent')), atol=1e-7, rtol=1e-6)
        intent_calls.append(True)
    monkeypatch.setattr(compact_value, 'prepare_compact_intents', checked_intents)
    threads = torch.get_num_threads(); torch.set_num_threads(1)
    try:
        for stage in ('00_ppo', '01_auxiliary', '02_control', '03_control', '04_value_refit',
                      '05_compact_value', '06_attention_value', '07_attention_gru_value'):
            p = Parameters.from_json(CONFIG+stage+'.json')
            p.n_agents = 2; p.n_iters = 1; p.num_epochs = 1
            p.frames_per_batch = 8; p.minibatch_size = 4
            p.num_vmas_envs = 2; p.max_steps = 4; p.total_frames = 8
            p.nod_num_epochs = 1; p.nod_sequence_length = 4
            p.nod_sequence_minibatch_size = 2
            p.safety_value_num_envs = 2; p.safety_value_rollout_steps = 4
            p.safety_value_num_epochs = 1; p.safety_value_minibatch_size = 4
            p.where_to_save = str(tmp_path/stage)+'/'
            if stage == '01_auxiliary':
                p.training_init_checkpoint = str(tmp_path/'00_ppo/final')
            elif stage == '02_control':
                p.training_init_checkpoint = str(tmp_path/'01_auxiliary/final')
                p.safety_barrier_warmup_batches = 1
                p.n_iters = 2; p.total_frames = 16
            elif stage == '03_control':
                p.training_init_checkpoint = str(tmp_path/'02_control/final')
            elif stage in ('04_value_refit', '05_compact_value', '06_attention_value', '07_attention_gru_value'):
                p.training_init_checkpoint = str(tmp_path/'03_control/final')
            env, _, _, _ = mappo_cavs(p)
            env.close()
            if stage == '00_ppo':
                assert not list((tmp_path/stage).glob('*_nod.pth'))
                assert not list((tmp_path/stage).glob('*_safety_value.pth'))
                continue
            data = json.loads((tmp_path/stage/'final_data.json').read_text())
            assert data['checkpoint_selection']['weights_timing'] == 'after_final_optimization'
            assert data['parameters']['safety_value_opinion_context'] == (stage not in ('05_compact_value', '06_attention_value', '07_attention_gru_value'))
            for kind in ('policy', 'critic', 'nod'):
                assert (tmp_path/stage/f'final_{kind}.pth').is_file()
            value_path = tmp_path/stage/'final_safety_value.pth'
            assert value_path.is_file()
            if stage in ('05_compact_value', '06_attention_value', '07_attention_gru_value'):
                saved = torch.load(value_path)
                assert saved['contract']['input_mode'] == 'compact_v1'
                assert saved['model']['node.0.weight'].shape[1] == 13
                assert saved['model']['edge.0.weight'].shape[1] == 16
                if stage in ('06_attention_value', '07_attention_gru_value'):
                    assert saved['contract']['neighbor_pooling']['mode'] == 'masked_additive_attention'
                    # This two-car smoke run has at most one visible neighbor:
                    # its softmax weight is always one, so selection need not
                    # learn. Multi-neighbor learning is covered separately.
                    assert torch.isfinite(saved['model']['attention.2.weight']).all()
                if stage == '07_attention_gru_value':
                    assert saved['contract']['history']['type'] == 'own_value_gru'
                    assert data['safety_value_metrics_list'][0]['recurrent_sequence_training'] == 1.
                    assert data['safety_value_metrics_list'][0]['optimizer_updates'] == 2.
                for kind in ('policy', 'critic'):
                    source = torch.load(tmp_path/f'03_control/final_{kind}.pth')
                    fixed = torch.load(tmp_path/stage/f'final_{kind}.pth')
                    assert all(torch.equal(source[k], fixed[k]) for k in source)
                source = torch.load(tmp_path/'03_control/final_nod.pth')['model']
                fixed = torch.load(tmp_path/stage/'final_nod.pth')['model']
                assert all(torch.equal(source[k], fixed[k]) for k in source)
                from scripts.evaluate_cbf_safety_value_refit import evaluate_seed
                mini_config = tmp_path/'compact_config.json'
                mini_config.write_text(json.dumps(p.to_dict()))
                reference_stage = '04_value_refit' if stage == '05_compact_value' else '05_compact_value'
                counts = evaluate_seed(mini_config, value_path, 101,
                                       tmp_path/reference_stage/'final_safety_value.pth')
                assert set(counts) == {'pair', 'road', 'collision'}
            if stage == '01_auxiliary':
                metrics = data['safety_value_metrics_list'][0]
                assert metrics['barrier_enabled'] == 0.
                assert metrics['auxiliary_only_actor_frozen'] == 1.
                assert metrics['actor_updates'] == 0.
                assert 'sampling_seconds' in metrics and 'training_loss' in metrics
                source = torch.load(tmp_path/'00_ppo/final_critic.pth')
                fixed = torch.load(tmp_path/stage/'final_critic.pth')
                for key in source:
                    torch.testing.assert_close(source[key], fixed[key], atol=0, rtol=0)
        before = torch.load(tmp_path/'01_auxiliary/final_nod.pth')['model']
        after = torch.load(tmp_path/'02_control/final_nod.pth')['model']
        for key in before:
            torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)
        refit = data['safety_value_metrics_list'][0]
        assert refit['stratified_mse'] == refit['value_only_actor_frozen'] == 1.
        assert refit['actor_updates'] == 0.
        assert refit['optimizer_updates'] > 0 and 'postfit_normal_pair_target_positive_recall' in refit
        for kind in ('policy', 'critic'):
            source = torch.load(tmp_path/f'03_control/final_{kind}.pth')
            fixed = torch.load(tmp_path/f'04_value_refit/final_{kind}.pth')
            assert all(torch.equal(source[k], fixed[k]) for k in source)
        data = json.loads((tmp_path/'03_control/final_data.json').read_text())
        control = data['safety_value_metrics_list'][0]
        assert control['barrier_ready'] == control['barrier_enabled'] == 1.
        assert control['finetune_actor_frozen'] == 0. and control['finetune_ppo_updates'] > 0.
        assert control['barrier_weight'] == pytest.approx(.02)
        assert control['opinion_alpha_effective_span'] == pytest.approx(.2)
        assert sampling_continuations == [str(tmp_path/'02_control/final_safety_value.pth'),
                                          str(tmp_path/'03_control/final_safety_value.pth')]
        assert len(intent_calls) == 9  # Three candidates: Actor / Value / comparison rollouts.
        after = torch.load(tmp_path/'03_control/final_nod.pth')['model']
        for key in before:
            torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)
        data = json.loads((tmp_path/'02_control/final_data.json').read_text())
        warmup = data['safety_value_metrics_list'][0]
        assert warmup['finetune_actor_frozen'] == 1.
        assert warmup['barrier_ready'] == warmup['actor_updates'] == 0.
        metrics = data['safety_value_metrics_list'][1]
        assert metrics['finetune_actor_frozen'] == 0.
        # A clear tiny rollout need not violate a constraint; the training
        # mechanism must nevertheless be enabled with the intended ramp.
        assert metrics['barrier_ready'] == metrics['barrier_enabled'] == 1.
        assert metrics['barrier_weight'] == pytest.approx(.02)
        assert metrics['opinion_alpha_effective_span'] == pytest.approx(.2)
        assert warmup['normal_env_count'] == warmup['challenge_env_count'] == 1.
        assert warmup['window_seconds'] == 2.
        assert 'normal_window_pair_early_warning_recall' in warmup
        assert 'challenge_window_pair_early_warning_recall' in warmup
    finally:
        torch.set_num_threads(threads)
