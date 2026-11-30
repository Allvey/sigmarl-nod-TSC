"""Safe adjacent traffic, real conflicts, actuator bounds and PPO gradients."""
import copy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from utilities.helper_training import Parameters
from utilities.kinematic_bicycle import KinematicBicycle
from utilities.control_continuity import control_continuity_loss
from utilities.nod_marl.vehicle_geometry import (
    geometry_options, pair_clearance, predicted_clearance, collision_ttc,
)
from utilities.nod_marl.interaction import build_directed_interactions
from utilities.nod_marl.counterfactual import build_responsibility_evidence, build_counterfactual_labels
from utilities.nod_marl.trainer import NODOpinionManager
from utilities.nod_marl.safety_value import SafetyValueManager, value_state
from utilities.nod_marl.safety import safety_margins


def parameters(**kwargs):
    return Parameters(vehicle_risk_geometry="multi_circle", nod_observation_mode="local_kinematics",
                      nod_label_mode="responsibility", is_observe_ref_path_other_agents=False,
                      **kwargs)


def pair_data(lateral=.177):
    pos = torch.tensor([[[[-.3, 0.], [.3, lateral]]]])
    vel = torch.tensor([[[[.5, 0.], [-.5, 0.]]]])
    yaw = torch.tensor([[[0., math.pi]]])
    gen = torch.zeros(1, 1, 2, dtype=torch.long)
    ids = torch.tensor([[[[1], [0]]]])
    return pos, vel, yaw, gen, ids, torch.ones_like(ids, dtype=torch.bool)


def test_safe_adjacent_pass_not_conflict_or_negative_evidence():
    p = parameters(); geometry = geometry_options(p)
    pos, vel, yaw, gen, ids, mask = pair_data()
    old, _ = build_responsibility_evidence(pos, vel, gen, ids, mask,
                    dt=.05, lookahead=1., safe_distance=.2, max_age=2.)
    assert old["active"].all() and (old["evidence"] == -1).all()
    new, _ = build_responsibility_evidence(pos, vel, gen, ids, mask,
                    dt=.05, lookahead=1., safe_distance=.2, max_age=2., geometry=geometry, yaws=yaw)
    assert not new["active"].any() and not new["evidence"].any()
    data = build_directed_interactions(pos[:, 0], vel[:, 0], yaw[:, 0],
        torch.full((1, 2, 3, 2), float('nan')), 0, sensing_range=.8,
        interaction_distance=.48, ttc_limit=2., conflict_radius=.08,
        max_speed=1., observation_mode='local_kinematics', geometry=geometry)
    assert data['edge_mask'].all()  # visible does not mean conflicting
    assert not data['conflict_valid'].any() and (data['ttc'] == 2.).all()
    model = NODOpinionManager(p).model
    assert not model.risk_components(data['features']).any()
    # Passing at the closest longitudinal position is physically safe too.
    passing = torch.tensor([[[0., 0.], [0., .177]]])
    margin = safety_margins(passing, torch.ones(1, 2), torch.zeros(1, 2).bool(),
                            .25, .01, geometry=geometry, yaws=yaw[:, 0])
    assert (margin[..., 0] < 0).all()


@pytest.mark.parametrize('heading,position,velocity', [
    (math.pi, [.6, 0.], [-1., 0.]),
    (math.pi/2, [.3, -.3], [0., 1.]),
])
def test_real_oncoming_and_crossing_conflicts_retained(heading, position, velocity):
    geometry = geometry_options(parameters())
    relative = torch.tensor([position]); speed = torch.tensor([velocity]) - torch.tensor([[1., 0.]])
    ego = torch.zeros(1); neighbor = torch.tensor([heading])
    clearance = predicted_clearance(relative, speed, ego, neighbor, 1., geometry)
    assert (clearance < geometry['buffer']).all()
    ttc = collision_ttc(relative, speed, ego, neighbor, 1., geometry)
    assert torch.isfinite(ttc).all() and (ttc > 0).all()


def test_footprint_is_symmetric_rotation_invariant_and_covers_front_corners():
    geometry = geometry_options(parameters())
    position = torch.tensor([[.15, .04]])
    a = torch.tensor([.2]); b = torch.tensor([1.1])
    reference = pair_clearance(position, a, b, geometry)
    torch.testing.assert_close(reference, pair_clearance(-position, b, a, geometry))
    angle = .7; matrix = torch.tensor([[math.cos(angle), -math.sin(angle)],
                                     [math.sin(angle), math.cos(angle)]])
    torch.testing.assert_close(reference, pair_clearance(position @ matrix.T, a+angle, b+angle, geometry))
    # Two parallel rectangles overlapping at the front must never have positive clearance.
    assert pair_clearance(torch.tensor([[.15, .07]]), torch.zeros(1), torch.zeros(1), geometry) < 0


def test_future_labels_reward_yield_and_ignore_safe_adjacent_traffic():
    geometry = geometry_options(parameters())
    t = torch.arange(15) * .1
    pos = torch.zeros(1, 15, 2, 2); vel = torch.zeros_like(pos)
    pos[0, :, 0, 0] = t * .2; vel[0, :, 0, 0] = .2
    pos[0, :, 1, 0] = .6; vel[0, 0, 1, 0] = -.4
    yaw = torch.zeros(1, 15, 2); yaw[..., 1] = math.pi
    gen = torch.zeros(1, 15, 2, dtype=torch.long)
    ids = torch.tensor([[[[1], [0]]] * 15]); mask = torch.ones_like(ids).bool()
    kwargs = dict(horizon=10, dt=.1, safe_distance=.2, label_slope=12., label_margin=.02,
                  mode='responsibility', reference_seconds=2., geometry=geometry, yaws=yaw)
    labels = build_counterfactual_labels(pos, vel, gen, ids, mask, **kwargs)
    assert labels['valid'][0, 0, 0, 0] and labels['label'][0, 0, 0, 0] > .9
    pos[..., 1, 1] = .177
    labels = build_counterfactual_labels(pos, vel, gen, ids, mask, **kwargs)
    assert not labels['valid'].any() and not labels['online_evidence'].any()


def test_geometry_checkpoint_mismatch_rejected_both_directions():
    p = parameters(is_using_safety_value_shadow=True)
    new = NODOpinionManager(p)
    old_p = copy.deepcopy(p); old_p.vehicle_risk_geometry = 'center'
    old = NODOpinionManager(old_p)
    assert not new.load_checkpoint(old.checkpoint_state())
    assert not old.load_checkpoint(new.checkpoint_state())
    assert NODOpinionManager(p).load_checkpoint(new.checkpoint_state())
    assert SafetyValueManager(p, 4, ('agents', 'observation')).contract != (
        SafetyValueManager(old_p, 4, ('agents', 'observation')).contract)


def test_actuator_bounds_and_partial_reset():
    dynamics = KinematicBicycle(SimpleNamespace(dt=.05), .08, .08, .08, .6,
                                rate_limits=True, max_acceleration=5.,
                                max_deceleration=6., max_steering_rate=1.)
    dynamics.agent = SimpleNamespace(state=SimpleNamespace(rot=torch.zeros(2, 1), vel=torch.zeros(2, 2)))
    speed, steer = dynamics.limit_control(torch.ones(2), torch.ones(2)*.6)
    torch.testing.assert_close(speed, torch.full((2,), .25))
    torch.testing.assert_close(steer, torch.full((2,), .05))
    dynamics.agent.state.vel[:, 0] = .8
    speed, steer = dynamics.limit_control(torch.zeros(2), -torch.ones(2)*.6)
    torch.testing.assert_close(speed, torch.full((2,), .5))
    torch.testing.assert_close(steer, torch.zeros(2))
    dynamics.limit_control(torch.zeros(2), torch.ones(2)*.6)
    dynamics.reset(0)
    assert not dynamics._has_control[0] and dynamics._has_control[1]
    assert dynamics._steering[0] == 0 and dynamics._steering[1] > 0


def test_continuity_loss_has_actor_gradient_and_excludes_reset_and_emergency():
    p = parameters(control_rate_limits=True, control_continuity_weight=.02)
    action = torch.tensor([[[1., .4], [1., .4], [1., .4]]], requires_grad=True)
    previous = torch.zeros_like(action, requires_grad=True)
    td = TensorDict({'agents': {'info': {'control_state': previous,
                    'control_continuity_valid': torch.tensor([[True, False, False]])}}}, [1])
    loss = control_continuity_loss(action, td, p); loss.backward()
    assert action.grad[0, 0].abs().sum() > 0
    assert not action.grad[0, 1:].any() and previous.grad is None
    td['agents', 'info', 'control_continuity_valid'].zero_()
    assert control_continuity_loss(action, td, p) == 0


def test_new_environment_schema_online_nod_and_value_without_training():
    from torchrl.envs.libs.vmas import VmasEnv
    from scenarios.road_traffic import ScenarioRoadTraffic
    p = parameters(n_agents=2, scenario_type='intersection_3', control_rate_limits=True,
                   control_continuity_weight=.02, is_using_deadlock_critic=False,
                   is_using_safety_value_shadow=True, is_challenging_initial_state_buffer=False,
                   is_apply_mask=False, n_nearing_agents_observed=1)
    scenario = ScenarioRoadTraffic(); scenario.parameters = p
    env = VmasEnv(scenario=scenario, num_envs=2, continuous_actions=True,
                  max_steps=16, device='cpu', n_agents=2)
    try:
        td = env.reset()
        nod = NODOpinionManager(p)
        assert torch.isfinite(nod.online_step(td)['opinion']).all()
        value = SafetyValueManager(p, td['agents', 'observation'].shape[-1], ('agents', 'observation'))
        assert torch.isfinite(value.state(td)['g']).all()
        assert not td['agents', 'info', 'control_continuity_valid'].any()
        for _ in range(2):
            td['agents', 'action'] = torch.tensor([1., 0.]).expand(2, 2, 2)
            td = env.step(td)['next']
            assert torch.isfinite(nod.online_step(td)['opinion']).all()
        # Partial respawn clears steering memory only for that car/environment.
        scenario.world.agents[0].dynamics._steering.fill_(.3)
        scenario.reset_world_at(env_index=0, agent_index=torch.tensor(0))
        assert scenario.world.agents[0].dynamics._steering[0] == 0
        assert scenario.world.agents[0].dynamics._steering[1] == pytest.approx(.3)
    finally:
        env.close()


def test_new_configs_scratch_handoff_and_parameter_roundtrip():
    root = Path(__file__).resolve().parents[1] / 'configs/current/footprint_control'
    joint = Parameters.from_json(str(root/'01_joint.json'))
    control = Parameters.from_json(str(root/'02_control.json'))
    assert joint.training_init_checkpoint is None and not joint.nod_freeze_training
    assert control.training_init_checkpoint == joint.where_to_save + 'final'
    assert control.nod_freeze_training and control.safety_barrier_warmup_batches == 20
    for p in (joint, control):
        assert p.n_agents == 8 and p.seed == 5080868027432654403
        assert p.vehicle_risk_geometry == 'multi_circle' and p.control_rate_limits
        assert Parameters.from_dict(p.to_dict()).to_dict() == p.to_dict()
    legacy = Parameters.from_dict({})
    assert legacy.vehicle_risk_geometry == 'center' and not legacy.control_rate_limits
    assert legacy.control_continuity_weight == 0


def test_footprint_supervision_consumes_wrapped_yaws_and_updates_variance():
    p = parameters(n_agents=2, nod_variance_supervision='evidence_error',
                   nod_sequence_length=15, nod_num_epochs=1, nod_counterfactual_horizon=10,
                   nod_fixed_evidence_mapping=True, nod_max_log_sigma=math.log(2))
    time = torch.arange(15) * .05
    pos = torch.zeros(1, 15, 2, 2); vel = torch.zeros_like(pos)
    pos[0, :, 0, 0] = time*.2; vel[0, :, 0, 0] = .2
    pos[0, :, 1, 0] = .38; vel[0, 0, 1, 0] = -.4
    yaw = torch.zeros(1, 15, 2); yaw[..., 1] = math.pi
    geometry = geometry_options(p)
    pair = [build_directed_interactions(pos.reshape(-1, 2, 2), vel.reshape(-1, 2, 2),
        yaw.reshape(-1, 2), torch.zeros(15, 2, 3, 2), i, sensing_range=.8,
        interaction_distance=.48, ttc_limit=2., conflict_radius=.08, max_speed=1.,
        observation_mode='local_kinematics', geometry=geometry) for i in range(2)]
    info = {
        'nod_pair_features': torch.stack([x['features'] for x in pair], 1).unsqueeze(0),
        'nod_edge_mask': torch.stack([x['edge_mask'] for x in pair], 1).unsqueeze(0),
        'nod_neighbor_indices': torch.stack([x['neighbor_indices'] for x in pair], 1).unsqueeze(0),
        'nod_world_pos': pos, 'nod_world_vel': vel, 'nod_world_yaw': yaw.unsqueeze(-1),
        'nod_ego_generation': torch.zeros(1, 15, 2, 1, dtype=torch.long),
        'nod_neighbor_generation': torch.zeros(1, 15, 2, 1, dtype=torch.long),
    }
    manager = NODOpinionManager(p)
    before = manager.model.likelihood_head[-1].bias.detach().clone()
    metrics = manager.train_on_rollout(TensorDict({'agents': {'info': info}}, [1, 15]))
    assert metrics['optimizer_updates'] > 0
    assert torch.isfinite(torch.tensor(metrics['loss']))
    assert not torch.equal(before, manager.model.likelihood_head[-1].bias)
