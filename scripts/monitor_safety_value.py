"""Watch local Value training metrics without W&B or network access."""
import argparse
import json
import math
from pathlib import Path


PANELS = (
    ("safety_value/training_loss", "Value training loss\n↓ Lower is better (same objective)"),
    ("safety_value/prefit_target_mae", "Pre-update target MAE\n↓ Lower is better (same label scale)"),
    ("safety_value/normal_window_pair_early_warning_recall", "Pair early-warning recall\n↑ Higher is better"),
    ("safety_value/normal_window_collision_early_warning_recall", "Contact early-warning recall\n↑ Higher is better"),
    ("safety_value/normal_window_pair_observed_safe_positive_rate", "Pair: safe-window positive fraction\n↓ Usually lower; assess with recall"),
    ("safety_value/normal_window_collision_observed_safe_positive_rate", "Contact: safe-window positive fraction\n↓ Usually lower; assess with recall"),
)

PAIR_WINDOW_PANELS = (
    (PANELS[0][0], "Pair Value training loss\n↓ Lower is better"),
    (PANELS[1][0], "Pair pre-update MAE\n↓ Lower is better"),
    ("safety_value/normal_pair_early_warning_recall", "Ordinary starts: early-warning recall\n↑ Higher is better"),
    ("safety_value/challenge_pair_early_warning_recall", "Critical starts: early-warning recall\n↑ Higher is better"),
    ("safety_value/normal_pair_observed_safe_positive_rate", "Ordinary starts: safe-window alarm fraction\n↓ Assess with recall"),
    ("safety_value/pair_current_unsafe_recall", "Already unsafe: recall\n↑ Higher is better"),
)

PAIR_FUTURE_PANELS = (
    PAIR_WINDOW_PANELS[0],
    ('safety_value/pair_future_mae_m', 'Future clearance MAE [m]\n↓ Lower is better'),
    ('safety_value/pair_persistence_mae_m', 'Current-clearance baseline MAE [m]\nModel MAE should be lower'),
    ('safety_value/pair_early_warning_recall', 'Future-entry recall\n↑ Higher is better'),
    ('safety_value/pair_target_positive_recall', 'Future-unsafe recall\n↑ Higher is better'),
    ('safety_value/pair_observed_safe_positive_rate', 'Future-safe alarm fraction\n↓ Assess with recall'),
)
ROAD_PEAK_PANELS = (
    (PANELS[0][0], 'Road Value training loss\n↓ Lower is better'),
    ('safety_value/road_peak_mae', 'Peak road margin MAE\n↓ Lower is better'),
    ('safety_value/road_persistence_mae', 'Current road margin baseline MAE\nModel MAE should be lower'),
    ('safety_value/normal_road_early_warning_recall', 'Road-entry recall\n↑ Higher is better'),
    ('safety_value/normal_road_observed_safe_positive_rate',
     'Safe-window alarm fraction\n↓ Assess with recall'),
    ('safety_value/normal_road_early_warning_count', 'Road-entry recall denominator [samples]'),
)
ROAD_SPLIT_KEYS = {key for key, _ in ROAD_PEAK_PANELS[3:]}
VALUE_LR_KEY = 'safety_value/learning_rate'


def read_metrics(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # The trainer may still be writing the last line.
            continue
    return rows


def metric_series(rows, key, count_key=None):
    selected = [r for r in rows if key in r]
    return ([r["iteration"] for r in selected],
            [r[key] if count_key is None or r.get(count_key, 1) > 0 else math.nan for r in selected])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Training output directory")
    parser.add_argument("--interval", type=float, default=5., help="Refresh interval in seconds")
    parser.add_argument("--once", action="store_true", help="Save a PNG snapshot without opening a window")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    import matplotlib
    if args.once:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(12, 9), constrained_layout=True)
    path = args.run_dir / "training_metrics.jsonl"
    if not args.once:
        plt.ion()
        plt.show(block=False)
    while True:
        rows = read_metrics(path)
        panels = PANELS
        pair_seconds = rows[-1].get("safety_value/pair_window_seconds") if rows else None
        future_seconds = rows[-1].get('safety_value/pair_future_seconds') if rows else None
        entry_seconds = rows[-1].get('safety_value/pair_entry_seconds') if rows else None
        peak_seconds = rows[-1].get('safety_value/pair_peak_seconds') if rows else None
        road_seconds = rows[-1].get('safety_value/road_peak_seconds') if rows else None
        if road_seconds is not None:
            panels = ROAD_PEAK_PANELS
        elif peak_seconds is not None:
            panels = (PAIR_FUTURE_PANELS[0],
                      ('safety_value/pair_future_mae_m', 'Peak clearance MAE [m]\n↓ Lower is better'),
                      PAIR_FUTURE_PANELS[2], PAIR_FUTURE_PANELS[3],
                      ('safety_value/pair_peak_fit_conflict_fraction', 'Conflict-related training fraction\nTarget 0.75'),
                      PAIR_FUTURE_PANELS[-1])
        elif entry_seconds is not None:
            panels = (*PAIR_FUTURE_PANELS[:4],
                      ('safety_value/pair_entry_paired_events', 'Paired first-entry events [count]'),
                      PAIR_FUTURE_PANELS[-1])
        elif future_seconds is not None:
            panels = PAIR_FUTURE_PANELS
            if 'safety_value/pair_event_fit_early_fraction' in rows[-1]:
                panels = (*panels[:4],
                          ('safety_value/pair_event_fit_early_fraction', 'Pre-warning labels: training fraction'),
                          panels[-1])
        elif pair_seconds is not None:
            panels = PAIR_WINDOW_PANELS
        elif rows and rows[-1].get('safety_value/collision_head_enabled') == 0:
            panels = tuple((key.replace('_collision_', '_road_'),
                            title.replace('Contact', 'Road')) for key, title in PANELS)
        if panels[-1][0] == PAIR_FUTURE_PANELS[-1][0] and any(VALUE_LR_KEY in row for row in rows):
            panels = (*panels[:-1], (VALUE_LR_KEY, 'Safety Value learning rate'))
        for ax, (key, title) in zip(axes.flat, panels):
            ax.clear()
            count_key = None
            if (key == 'safety_value/training_loss' and (entry_seconds is not None or peak_seconds is not None)
                    or key == 'safety_value/pair_peak_fit_conflict_fraction'):
                count_key = 'safety_value/optimizer_updates'
            elif key.endswith('_early_warning_recall'):
                count_key = key.replace('_early_warning_recall', '_early_warning_count')
            elif key.endswith('_target_positive_recall'):
                count_key = key.replace('_target_positive_recall', '_target_positive_count')
            elif key.endswith('_observed_safe_positive_rate'):
                count_key = key.replace('_observed_safe_positive_rate', '_observed_safe_count')
            elif key.endswith('_current_unsafe_recall'):
                count_key = key.replace('_current_unsafe_recall', '_current_unsafe_count')
            rounds, values = metric_series(rows, key, count_key)
            split_road = road_seconds is not None and key in ROAD_SPLIT_KEYS
            if split_road:
                ax.plot(rounds, values, marker='o', markersize=4, label='Ordinary starts')
                challenge_key = key.replace('/normal_road_', '/challenge_road_')
                challenge_count = count_key.replace('/normal_road_', '/challenge_road_') if count_key else None
                challenge_rounds, challenge_values = metric_series(rows, challenge_key, challenge_count)
                ax.plot(challenge_rounds, challenge_values, marker='.', markersize=4,
                        label='Risk-enriched starts')
                ax.legend(loc='best', fontsize=8)
                if rounds and not any(math.isfinite(v) for v in values):
                    ax.text(.02, .08, 'Ordinary starts: N/A', transform=ax.transAxes, fontsize=8)
            else:
                ax.plot(rounds, values, marker='.', markersize=3)
            if not split_road and rounds and not any(math.isfinite(v) for v in values):
                ax.text(.5, .5, 'N/A: no eligible samples', ha='center', transform=ax.transAxes)
            ax.set_title(title)
            ax.set_xlabel("Training round")
            ax.grid(alpha=.25)
            if "fraction" in title or ("recall" in title and not key.endswith('_count')):
                ax.set_ylim((-.025, 1.025) if split_road else (0, 1))
                ax.set_ylabel("Fraction (0–1)")
            if key == VALUE_LR_KEY:
                ax.set_title(f'{title}\nLatest {values[-1]:.3g}')
                ax.yaxis.set_major_formatter('{x:.2e}')
        latest = rows[-1]["iteration"] if rows else 0
        note = (f"Pair diagnostics: observed peak over {pair_seconds:g} s. Complete windows only."
                if pair_seconds is not None else
                "Safe-window positives: finite-horizon proxy, not a strict false-positive rate.")
        if future_seconds is not None:
            note = f'Pair diagnostics: clearance at +{future_seconds:g} s. Complete pair histories only.'
            if 'safety_value/pair_early_events' in rows[-1]:
                events = rows[-1]['safety_value/pair_early_events']
                near = rows[-1]['safety_value/pair_near_safe_events']
                note += f' Round {latest}: {events:g} early-entry and {near:g} near-safe pair events.'
        if entry_seconds is not None:
            pairs = rows[-1]['safety_value/pair_entry_paired_events']
            candidates = rows[-1]['safety_value/pair_entry_candidate_events']
            note = f'First entry within {entry_seconds:g} s. Round {latest}: {pairs:g}/{candidates:g} events paired.'
        if road_seconds is not None:
            ordinary = rows[-1].get('safety_value/normal_road_early_warning_count', 0.)
            challenge = rows[-1].get('safety_value/challenge_road_early_warning_count', 0.)
            note = (f'Road margin peak over {road_seconds:g} s. Round {latest}: '
                    f'{ordinary:g} ordinary and {challenge:g} risk-enriched early-warning samples.\n'
                    'Pre-fit training diagnostics.')
        elif peak_seconds is not None:
            counts = [rows[-1][f'safety_value/pair_peak_fit_{name}']
                      for name in ('warning', 'matched_safe', 'independent_safe')]
            note = (f'Peak over {peak_seconds:g} s. Round {latest}: '
                    f'{counts[0]:g} warnings, {counts[1]:g} matched safe, {counts[2]:g} independent safe.')
        if rows and "safety_value/pair_lower_bound_samples" in rows[-1]:
            count = rows[-1]["safety_value/pair_lower_bound_samples"]
            early = rows[-1]["safety_value/pair_lower_bound_early_warning_samples"]
            note += f" Round {latest}: {count:g} lower bounds ({early:g} early-warning)."
        fig.suptitle(f"{args.run_dir.name} | Round {latest}" +
                     ("" if rows else " | Waiting for local metrics...") +
                     f"\n{note}"
                     "\nGaps indicate rounds with no eligible samples (N/A).",
                     fontsize=11)
        if args.once:
            if not rows:
                parser.error(f"No metrics yet: {path}")
            output = args.run_dir / "training_curves_live.png"
            fig.savefig(output, dpi=150)
            print(output)
            break
        fig.canvas.draw_idle()
        plt.pause(args.interval)
        if not plt.fignum_exists(fig.number):
            break
    plt.close(fig)


if __name__ == "__main__":
    main()
