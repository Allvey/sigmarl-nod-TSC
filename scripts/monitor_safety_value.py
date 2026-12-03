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
        if rows and rows[-1].get('safety_value/collision_head_enabled') == 0:
            panels = tuple((key.replace('_collision_', '_road_'),
                            title.replace('Contact', 'Road')) for key, title in PANELS)
        for ax, (key, title) in zip(axes.flat, panels):
            ax.clear()
            selected = [r for r in rows if key in r]
            count_key = None
            if key.endswith('_early_warning_recall'):
                count_key = key.replace('_early_warning_recall', '_early_warning_count')
            elif key.endswith('_observed_safe_positive_rate'):
                count_key = key.replace('_observed_safe_positive_rate', '_observed_safe_count')
            values = [r[key] if count_key is None or r.get(count_key, 1) > 0
                      else math.nan for r in selected]
            ax.plot([r["iteration"] for r in selected], values, marker='.', markersize=3)
            if selected and not any(math.isfinite(v) for v in values):
                ax.text(.5, .5, 'N/A: no eligible samples', ha='center', transform=ax.transAxes)
            ax.set_title(title)
            ax.set_xlabel("Training round")
            ax.grid(alpha=.25)
            if "fraction" in title or "recall" in title:
                ax.set_ylim(0, 1)
                ax.set_ylabel("Fraction (0–1)")
        latest = rows[-1]["iteration"] if rows else 0
        fig.suptitle(f"{args.run_dir.name} | Round {latest}" +
                     ("" if rows else " | Waiting for local metrics...") +
                     "\nSafe-window positives: finite-horizon proxy, not a strict false-positive rate."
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
