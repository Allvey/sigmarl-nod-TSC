"""Fixed-state stage-4 diagnostics; no checkpoint, training or simulator rollout."""
import argparse
import json
import math
from pathlib import Path
import webbrowser

import torch

from utilities.nod_marl.action_envelope import held_twist_rollout
from utilities.nod_marl.execution_envelope import (
    BicycleExecution, execution_clearance, project_execution_action,
)
from utilities.nod_marl.opinion_envelope import conditional_neighbors

GEOMETRY = dict(circles=3, length=.16, width=.08, buffer=.02)
MODEL = BicycleExecution(dt=.05, l_f=.08, l_r=.08, max_speed=1.,
                         max_steering=math.radians(35), drag=.25)


def cases():
    return [
        dict(name='路口：邻车可提供缓解', ego=[-.2, 0., 0.], motion=[.4, 0., 0.],
             other=[[0., -.2, math.pi/2]], twist=[[0., .2, 0.]]),
        dict(name='相邻车道会车：无需合作修正', ego=[-.3, 0., 0.], motion=[.4, 0., 0.],
             other=[[.3, .22, math.pi]], twist=[[-.4, 0., 0.]]),
        dict(name='对称交叉：合作目标不可达时回退', ego=[-.35, 0., 0.], motion=[.4, 0., 0.],
             other=[[0., -.35, math.pi/2]], twist=[[0., .4, 0.]]),
        dict(name='邻车已离开冲突区', ego=[-.3, 0., 0.], motion=[.4, 0., 0.],
             other=[[0., .35, math.pi/2]], twist=[[0., .4, 0.]]),
    ]


@torch.no_grad()
def generate(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    t = lambda x: torch.tensor(x, dtype=torch.float64)
    nominal, steering = t([.5, 0.]), t(0.)
    speeds = torch.linspace(0., 1., 21, dtype=torch.float64)
    angles = torch.linspace(-math.radians(12), math.radians(12), 41, dtype=torch.float64)
    grid = torch.cartesian_prod(speeds, angles)
    records = []
    for case in cases():
        state, motion, other, twist = [t(case[k]) for k in ('ego', 'motion', 'other', 'twist')]
        args = (state, motion, nominal, steering, other, twist, GEOMETRY, MODEL)
        base = project_execution_action(*args)
        base_grid = execution_clearance(state, motion, grid, steering, other, twist, GEOMETRY, MODEL)
        panels = []
        for rho in (0., .5, 1.):
            prediction, info = conditional_neighbors(*args[:6], t([rho]), GEOMETRY, MODEL)
            result = project_execution_action(*args, neighbor_prediction=prediction) if prediction else base
            fallback = result[0].status not in ('kept', 'projected') and prediction is not None
            if fallback:
                result = base
            selected, before, after, _ = result
            adopted_base = execution_clearance(state, motion, selected.action, steering,
                                               other, twist, GEOMETRY, MODEL)
            evaluated = execution_clearance(state, motion, grid, steering, other, twist,
                GEOMETRY, MODEL, neighbor_prediction=prediction if not fallback else None)
            heading = t([state[2].cos(), state[2].sin()])
            forward = (evaluated['rollout']['first_motion'][..., :2]*heading).sum(-1) >= -1e-7
            base_pass = (base_grid['lower_bound'] >= .005) & forward
            assumed_pass = (evaluated['lower_bound'] >= .005) & forward
            conditional = bool(after['lower_bound'] >= .005 and adopted_base['lower_bound'] < .005)
            times = after['rollout']['times']
            panels.append(dict(rho=rho, diagnostics=info, fallback=fallback,
                status=('conditional_' if conditional else '')+selected.status,
                action=selected.action.tolist(), cost=selected.cost,
                clearance=float(after['lower_bound']), baseline_clearance=float(adopted_base['lower_bound']),
                grid_lower=evaluated['lower_bound'].tolist(), baseline_lower=base_grid['lower_bound'].tolist(),
                grid_class=torch.where(assumed_pass, torch.where(base_pass, 1, 2), 0).tolist(),
                passed=int(assumed_pass.sum()), conditional_nodes=int((assumed_pass & ~base_pass).sum()),
                ego_path=after['rollout']['path'].tolist(), nominal_path=before['rollout']['path'].tolist(),
                observed_paths=held_twist_rollout(other, twist, times).tolist(),
                assumed_paths=(prediction['path'] if prediction and not fallback else
                               held_twist_rollout(other, twist, times)).tolist(),
                times=times.tolist()))
        records.append(dict(name=case['name'], panels=panels))
    payload = dict(cases=records, geometry=GEOMETRY, speeds=speeds.tolist(), angles=angles.tolist())
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    (output_dir/'opinion_envelope.json').write_text(raw, encoding='utf-8')
    template = Path(__file__).resolve().parents[1]/'utilities/nod_marl/opinion_envelope_view.html'
    page = output_dir/'opinion_envelope.html'
    page.write_text(template.read_text(encoding='utf-8').replace('__DATA__', raw), encoding='utf-8')
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='outputs/diagnostics/action_envelope_step4')
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    page = generate(args.output_dir)
    print(page.resolve())
    if args.open:
        webbrowser.open(page.resolve().as_uri())


if __name__ == '__main__':
    main()
