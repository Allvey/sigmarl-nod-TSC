#!/usr/bin/env python3
"""Plot the actual canonical scene and its uniformly scaled Gazebo geometry."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon
import numpy as np

from deployment.gazebo.configuration import load_config
from deployment.gazebo.local_junction import prepare
from deployment.gazebo.policy_contract import footprint, json_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/current/cpm_single_lane/preview")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.4))
    fig.subplots_adjust(left=.06, right=.99, bottom=.08, top=.84, wspace=.16)
    summary = {}
    for ax, name, title in zip(axes, ("native", "scaled"),
                               ("VMAS training / CPM native scale", "Gazebo / space x3, time x15")):
        config, geometry = prepare(load_config(ROOT / "deployment/gazebo/config" / ("cpm_single_lane_" + name + ".json")))
        ax.set_facecolor("#355944")
        ax.add_collection(PolyCollection(geometry["road_triangles"], facecolor="#666a70", edgecolor="none", antialiased=False))
        for mark in geometry["markings"]:
            line = np.array(mark["points"])
            ax.plot(*line.T, color="white" if mark["style"] == "solid" else "#ffe16b",
                    lw=1.7, ls="-" if mark["style"] == "solid" else "--")
        for car in config["cars"]:
            route = geometry["routes"]["intersection"][car["route_index"]]
            line = np.asarray(route["center_line"])
            ax.plot(*line.T, color=car["color"], lw=1.7, alpha=.75,
                    label=car["name"] + " / " + route["approach"] + " / " + route["maneuver"])
            ax.add_patch(Polygon(footprint([car["x"], car["y"], car["yaw"]],
                                          config["vehicle"]["length"], config["vehicle"]["width"]),
                                 facecolor=car["color"], edgecolor="black", lw=.9, zorder=5))
            ax.text(car["x"], car["y"] + config["lane_width"] * .8, car["name"],
                    ha="center", color="white", fontsize=8, zorder=6)
        for tag in config["ground_tags"]:
            ax.plot(tag["x"], tag["y"], "s", color="white", markeredgecolor="black", ms=6)
        limit = config["arena_size"][0] / 2
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="x (m)", ylabel="y (m)")
        ax.set_aspect("equal")
        ax.grid(alpha=.1)
        v = config["vehicle"]
        ax.set_title(title + f"\nvehicle {v['length']:.2f} x {v['width']:.2f} m; lane {config['lane_width']:.2f} m",
                     fontsize=11, pad=10)
        ax.legend(loc="lower center", fontsize=8, framealpha=.9)
        summary[name] = {"geometry_sha256": json_sha256(geometry), "vehicle_size_m": [v["length"], v["width"]],
                         "lane_width_m": config["lane_width"], "activity_bounds": geometry["activity_bounds"]}
    fig.suptitle("CPM_mixed_single_lane: one lane per direction / three vehicles\n"
                 "Training: random approaches, turns and spawn points (CPM_mixed rule). Shown: one fixed deployment setup.", fontsize=12)
    for suffix in ("png", "pdf"):
        fig.savefig(args.output / ("scene_preview." + suffix), dpi=180, bbox_inches="tight")
    plt.close(fig)
    (args.output / "scene_dimensions.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(args.output / "scene_preview.png")


if __name__ == "__main__":
    main()
