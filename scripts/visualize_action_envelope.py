"""Step 1: deterministic rho=0 bicycle/ORCA action-space diagnostics.

    python -m scripts.visualize_action_envelope --open

No checkpoint, environment, training or learned opinions are used. Every grid
action is checked independently against the same reference half-planes and
against its held-control bicycle trajectory.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import webbrowser

import torch

from utilities.constants import AGENTS
from utilities.nod_marl.action_envelope import build_action_halfplanes, swept_clearance


ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-8


def diagnostic_cases():
    return [
        dict(id="adjacent_pass", label="相邻车道会车", road="parallel",
             ego=[-.3, 0, 0], neighbors=[[.3, .177, math.pi]],
             reference=[.5, 0], other=[[.5, 0]], selected=[.5, 0], expected=[True, True]),
        dict(id="head_on", label="同车道迎面接近", road="single",
             ego=[-.3, 0, 0], neighbors=[[.3, 0, math.pi]],
             reference=[.5, 0], other=[[.5, 0]], selected=[.5, 0], expected=[False, False]),
        dict(id="lane_intrusion", label="转向侵入邻道", road="parallel",
             ego=[-.3, 0, 0], neighbors=[[.3, .177, math.pi]],
             reference=[.5, 0], other=[[.5, 0]], selected=[.5, math.radians(15)], expected=[False, False]),
        dict(id="neighbor_cleared", label="邻车已驶离冲突区", road="crossing",
             ego=[-.3, 0, 0], neighbors=[[0, .3, math.pi / 2]],
             reference=[.5, 0], other=[[.5, 0]], selected=[.5, 0], expected=[True, True]),
        dict(id="front_sweep", label="弯道车头扫掠", road="single",
             ego=[0, 0, 0], neighbors=[[.25, .25, 0]],
             reference=[.5, 0], other=[[0, 0]], selected=[.3, math.radians(23)], expected=[True, False]),
    ]


def generate(output, *, horizon=1., substep=.02, speed_count=41, steering_count=71):
    if speed_count < 3 or steering_count < 3:
        raise ValueError("Each action-grid axis must contain at least 3 points")
    tensor = lambda x: torch.tensor(x, dtype=torch.float64)
    geometry = dict(circles=3, length=AGENTS['length'], width=AGENTS['width'], buffer=.02)
    axles = dict(l_f=AGENTS['l_f'], l_r=AGENTS['l_r'])
    speeds = torch.linspace(0., AGENTS['max_speed'], speed_count, dtype=torch.float64)
    steerings = torch.linspace(-math.radians(AGENTS['max_steering']),
                              math.radians(AGENTS['max_steering']), steering_count, dtype=torch.float64)
    actions = torch.cartesian_prod(speeds, steerings)
    payload = dict(geometry=geometry, axles=axles, horizon=horizon, substep=substep,
                   rho=0, dt=.05, tolerance=TOLERANCE,
                   speeds=speeds.tolist(), steerings=steerings.tolist(), cases=[])
    summaries, rows = [], []
    for case in diagnostic_cases():
        ego, neighbors = tensor(case['ego']), tensor(case['neighbors'])
        reference, other = tensor(case['reference']), tensor(case['other'])
        planes = build_action_halfplanes(ego, reference, neighbors, other, geometry,
                                         horizon=horizon, dt=.05, **axles)
        signed = planes.signed_max(actions)
        sweep = swept_clearance(ego, actions, neighbors, other, geometry,
                                horizon=horizon, substep=substep, **axles)
        hp_ok, arc_ok = signed <= TOLERANCE, sweep['lower_bound'] >= -TOLERANCE
        # 0 both pass; 1 both reject; 2 half-plane passes but arc uncertified;
        # 3 half-plane rejects although arc is certified under the model.
        status = torch.where(hp_ok, torch.where(arc_ok, 0, 2), torch.where(arc_ok, 3, 1))
        selected = tensor(case['selected'])
        g = float(planes.signed_max(selected))
        checked = swept_clearance(ego, selected, neighbors, other, geometry,
                                   horizon=horizon, substep=substep, **axles)
        observed = [g <= TOLERANCE, float(checked['lower_bound']) >= -TOLERANCE]
        summary = dict(case=case['id'], selected_speed=case['selected'][0],
                       selected_steering_deg=math.degrees(case['selected'][1]),
                       selected_g_mps=g, selected_violation_mps=max(0., g),
                       selected_clearance_lower_m=float(checked['lower_bound']),
                       selected_sampled_clearance_m=float(checked['sampled']),
                       halfplane_pass=observed[0], trajectory_certified=observed[1],
                       expected=case['expected'], expectation_matched=observed == case['expected'],
                       grid_count=len(actions), combined_pass_count=int((hp_ok & arc_ok).sum()),
                       halfplane_only_count=int((hp_ok & ~arc_ok).sum()),
                       arc_only_count=int((~hp_ok & arc_ok).sum()))
        summaries.append(summary)
        for i, action in enumerate(actions):
            rows.append(dict(case=case['id'], speed_mps=float(action[0]), steering_rad=float(action[1]),
                             steering_deg=math.degrees(float(action[1])), signed_g_mps=float(signed[i]),
                             violation_mps=max(0., float(signed[i])),
                             clearance_lower_m=float(sweep['lower_bound'][i]),
                             sampled_clearance_m=float(sweep['sampled'][i]),
                             halfplane_pass=bool(hp_ok[i]), trajectory_certified=bool(arc_ok[i]),
                             combined_pass=bool(hp_ok[i] & arc_ok[i]), category=int(status[i])))
        payload['cases'].append(dict(case,
            normals=planes.normal.tolist(), plane_points=planes.point.tolist(),
            status=status.tolist(), g=[round(float(x), 7) for x in signed],
            lower=[round(float(x), 7) for x in sweep['lower_bound']],
            sampled=[round(float(x), 7) for x in sweep['sampled']], summary=summary))
    output.mkdir(parents=True, exist_ok=True)
    template = ROOT / 'utilities/nod_marl/action_envelope_view.html'
    serialized = json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('</', '<\\/')
    html = template.read_text(encoding='utf-8').replace('__ACTION_ENVELOPE_DATA__', serialized)
    (output / 'action_envelope_inline.html').write_text(html, encoding='utf-8')
    standalone = (
        '<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>车辆动作约束 · 固定 ρ=0</title>'
        '<style>:root{color-scheme:light dark}body{background:Canvas;color:CanvasText;'
        'margin:20px auto;padding:0 16px;max-width:1120px}</style></head><body>\n'
        + html + '\n</body></html>\n')
    (output / 'action_envelope.html').write_text(standalone, encoding='utf-8')
    summary = dict(rho=0, geometry=geometry, axles=axles, horizon=horizon,
                   substep=substep, reference_dt=.05, action_domain='forward speed and steering; no rate limits',
                   trajectory_model='held bicycle controls; neighbor holds reference controls',
                   all_expectations_matched=all(x['expectation_matched'] for x in summaries), cases=summaries)
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    with (output / 'action_grid.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/diagnostics/action_envelope_step1')
    parser.add_argument('--horizon', type=float, default=1.)
    parser.add_argument('--substep', type=float, default=.02)
    parser.add_argument('--speed-count', type=int, default=41)
    parser.add_argument('--steering-count', type=int, default=71)
    parser.add_argument('--open', action='store_true', help='Open the generated diagnostic in your browser')
    args = parser.parse_args()
    result = generate(args.output, horizon=args.horizon, substep=args.substep,
                      speed_count=args.speed_count, steering_count=args.steering_count)
    print('case                 half-plane  bicycle arc     g (m/s)   lower clearance (m)')
    for case in result['cases']:
        print(f"{case['case']:22s} {str(case['halfplane_pass']):>8s} {str(case['trajectory_certified']):>12s}"
              f" {case['selected_g_mps']:+11.5f} {case['selected_clearance_lower_m']:+15.5f}")
    print(f"Diagnostic expectations matched: {result['all_expectations_matched']}")
    print(f"Output: {args.output.resolve()}")
    if args.open:
        webbrowser.open((args.output / 'action_envelope.html').resolve().as_uri())
    if args.horizon == 1. and not result['all_expectations_matched']:
        raise SystemExit('Diagnostic outcomes changed; inspect summary.json (expectations use the default horizon).')


if __name__ == '__main__':
    main()
