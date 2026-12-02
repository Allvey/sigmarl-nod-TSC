"""Conditional motion is executable, identity aligned, and never an unconditional certificate."""
import json
import math

import pytest
import torch
from tensordict import TensorDict

from utilities.nod_marl.action_envelope import circle_twist_kinematics, orca_projection
from utilities.nod_marl.execution_envelope import (
    BicycleExecution, execution_rollout, execution_clearance, project_execution_action,
)
from utilities.nod_marl.opinion_envelope import cached_cooperation, conditional_neighbors

G = dict(circles=3, length=.16, width=.08, buffer=.02)
M = BicycleExecution(dt=.05, l_f=.08, l_r=.08, max_speed=1.,
                      max_steering=math.radians(35), drag=.25)
T = lambda x: torch.tensor(x, dtype=torch.float64)


def crossing():
    return (T([-.2, 0., 0.]), T([.4, 0., 0.]), T([.5, 0.]), T(0.),
            T([[0., -.2, math.pi/2]]), T([[0., .2, 0.]]))


def test_one_executable_command_satisfies_all_active_circle_targets():
    s, v, a, steer, other, twists = crossing()
    prediction, records = conditional_neighbors(s, v, a, steer, other, twists, T([.5]), G, M)
    record = records[0]
    assert record['applied'] and record['achieved_rho'] >= .5
    roll = execution_rollout(other[0], twists[0], T(record['command']), T(record['inferred_steering']), M)
    torch.testing.assert_close(prediction['path'][0], roll['path'], atol=0., rtol=0.)
    ego = execution_rollout(s, v, a, steer, M)
    center, velocity, radius = circle_twist_kinematics(s, ego['first_motion'], G)
    oc, ov, _ = circle_twist_kinematics(other, twists, G)
    normal, correction, _ = orca_projection(oc[:, None]-center[None, :, None],
        velocity[None, :, None]-ov[:, None], 2*radius+G['buffer'], horizon=1., dt=M.dt)
    _, cv, _ = circle_twist_kinematics(other[0], roll['first_motion'], G)
    supplied = (normal[0]*(ov[0][None]-cv[None])).sum(-1)
    gamma = (normal[0]*correction[0]).sum(-1)
    assert (supplied[gamma > 1e-7] >= .5*gamma[gamma > 1e-7]-1e-7).all()


def test_opinion_changes_feasibility_but_does_not_justify_baseline_certificate():
    args = crossing()
    base = project_execution_action(*args, G, M)
    prediction, _ = conditional_neighbors(*args, T([1.]), G, M)
    conditional = project_execution_action(*args, G, M, neighbor_prediction=prediction)
    assert base[0].status == 'projected' and conditional[0].status == 'kept'
    assert conditional[0].cost < base[0].cost
    baseline = execution_clearance(args[0], args[1], conditional[0].action, args[3], args[4], args[5], G, M)
    assert conditional[2]['lower_bound'] >= .005 and baseline['lower_bound'] < 0


@pytest.mark.parametrize('kind', ['zero', 'unreachable', 'adjacent', 'cleared', 'overlap', 'empty'])
def test_unapplied_hypotheses_retain_exact_legacy_prediction(kind):
    s, v, a, steer, other, twists = crossing()
    if kind == 'unreachable':
        s[0], other[0, 1], twists[0, 1] = -.35, -.35, .4
    elif kind == 'adjacent':
        s, other, twists = T([-.3, 0., 0.]), T([[.3, .22, math.pi]]), T([[-.4, 0., 0.]])
    elif kind == 'cleared':
        other[0, 1] = .35
    elif kind == 'overlap':
        other[0] = s
    elif kind == 'empty':
        other, twists = other[:0], twists[:0]
    rho = torch.full((len(other),), 0. if kind == 'zero' else 1., dtype=s.dtype)
    prediction, _ = conditional_neighbors(s, v, a, steer, other, twists, rho, G, M)
    assert prediction is None
    base = project_execution_action(s, v, a, steer, other, twists, G, M)
    repeat = project_execution_action(s, v, a, steer, other, twists, G, M, neighbor_prediction=prediction)
    assert base[0].status == repeat[0].status
    assert torch.equal(base[0].action, repeat[0].action)


def test_conditional_swept_bound_is_below_fine_sampled_clearance():
    s, v, a, steer, other, twists = crossing()
    prediction, records = conditional_neighbors(s, v, a, steer, other, twists, T([.5]), G, M)
    coarse = execution_clearance(s, v, a, steer, other, twists, G, M, neighbor_prediction=prediction)
    fine_prediction, _ = conditional_neighbors(s, v, a, steer, other, twists, T([.5]), G, M, substep=.001)
    fine = execution_clearance(s, v, a, steer, other, twists, G, M,
                              neighbor_prediction=fine_prediction, substep=.001)
    assert float(coarse['lower_bound']) <= float(fine['sampled'])+1e-10
    broken = dict(prediction, times=prediction['times']+.01)
    with pytest.raises(ValueError, match='conditional'):
        execution_clearance(s, v, a, steer, other, twists, G, M, neighbor_prediction=broken)


def opinion_cache():
    # Neighbor order intentionally reversed for ego 0.
    ids = torch.tensor([[[2, 1], [0, 2], [0, 1]]])
    z = T([[[.8, -.4], [0., 0.], [0., 0.]]])
    mask = torch.ones(1, 3, 2, dtype=torch.bool)
    info = dict(nod_neighbor_indices=ids, nod_actor_edge_context=z[..., None],
        nod_actor_edge_mask=mask.clone(), nod_opinion_active=mask.clone(),
        nod_actor_context_ready=torch.ones(1, 3, 1, dtype=torch.bool),
        nod_neighbor_generation=torch.zeros(1, 3, 2, dtype=torch.long), nod_edge_mask=mask.clone())
    return TensorDict({'agents': {'info': info}}, batch_size=[1])


@pytest.mark.parametrize('invalid', [None, 'generation', 'inactive', 'missing', 'duplicate', 'nan', 'not_ready'])
def test_cached_opinions_align_by_identity_and_fall_back_for_invalid_edges(invalid):
    td = opinion_cache()
    pos, gen = torch.zeros(1, 3, 2), torch.zeros(1, 3, dtype=torch.long)
    info = td['agents', 'info']
    if invalid == 'generation':
        gen[0, 2] = 1
    elif invalid == 'inactive':
        info['nod_opinion_active'][0, 0, 0] = False
    elif invalid == 'missing':
        del info['nod_actor_edge_context']
    elif invalid == 'duplicate':
        info['nod_neighbor_indices'][0, 0, 1] = 2
    elif invalid == 'nan':
        info['nod_actor_edge_context'][0, 0, 0, 0] = math.nan
    elif invalid == 'not_ready':
        info['nod_actor_context_ready'][0, 0, 0] = False
    rho, known, z = cached_cooperation(td, pos, gen, [1, 2])
    if invalid is None:
        torch.testing.assert_close(rho, T([.3, .9]).float())
        assert known.all()
    else:
        assert rho[1] == 0 and not known[1]


def test_fixed_state_diagnostic_exposes_conditional_pass_and_all_four_cases(tmp_path):
    from scripts.visualize_opinion_envelope import generate
    page = generate(tmp_path)
    data = json.loads((tmp_path/'opinion_envelope.json').read_text())
    assert len(data['cases']) == 4 and '__DATA__' not in page.read_text()
    panels = data['cases'][0]['panels']
    assert panels[0]['status'] == 'projected' and panels[-1]['status'] == 'conditional_kept'
    assert panels[-1]['baseline_clearance'] < 0 < panels[-1]['clearance']
    assert all(not p['diagnostics'][0]['applied'] for p in data['cases'][1]['panels'])
