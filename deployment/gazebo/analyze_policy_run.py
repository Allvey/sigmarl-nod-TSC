#!/usr/bin/python3
"""Save measured trajectory/route-error plots and metrics for a bounded policy run."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def route_errors(points, route):
    route = np.asarray(route)
    vectors = np.diff(route, axis=0)
    diff = np.asarray(points)[:, None, :] - route[None, :-1, :]
    fraction = np.clip((diff * vectors).sum(-1) / (vectors ** 2).sum(-1), 0, 1)
    projections = route[None, :-1, :] + fraction[..., None] * vectors
    return np.linalg.norm(np.asarray(points)[:, None, :] - projections, axis=-1).min(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    geometry = json.loads((root / "generated/ros2/cpm_map.json").read_text())
    metadata = json.loads((root / "generated/ros2/arena_metadata.json").read_text())
    status = json.loads((args.run / "policy_status.json").read_text())
    manifest = json.loads((args.run / "policy_manifest.json").read_text())
    trace = [json.loads(line) for line in (args.run / "policy_trace.jsonl").read_text().splitlines()]
    baseline = ([json.loads(line) for line in (args.baseline / "policy_trace.jsonl").read_text().splitlines()]
                if args.baseline else [])
    if not trace:
        raise SystemExit("Run has no measured trajectory")
    figure, (arena, errors) = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    for triangle in geometry["road_triangles"]:
        arena.fill(*np.asarray(triangle).T, color="#ededed", linewidth=0)
    for marking in geometry["markings"]:
        arena.plot(*np.asarray(marking["points"]).T, color="#777777", lw=0.8,
                   linestyle="--" if marking["style"] == "dashed" else "-")
    result = {key: status.get(key) for key in ("frames", "fault", "guard_details", "stop_reason", "completed", "stop_verified")}
    result["last_request_elapsed_sim_s"] = trace[-1]["request"]["stamp"] - trace[0]["request"]["stamp"]
    if status.get("elapsed_sim_s") is not None:
        result["elapsed_sim_s_including_stop"] = status["elapsed_sim_s"]
    result["max_inference_ms"] = max(frame["response"].get("inference_ms", 0) for frame in trace)
    result["cars"] = {}
    colors = ("#1864ab", "#c92a2a", "#e67700", "#7048e8")
    for car, color in zip(metadata["cars"], colors):
        name = car["name"]
        states = np.array([frame["request"]["states"][name] for frame in trace])
        route = geometry["routes"]["intersection"][manifest["route_indices"][name]]["center_line"]
        xy = states[:, :2]
        distances = route_errors(xy, route)
        timestamps = np.array([frame["request"]["stamp"] for frame in trace]) - trace[0]["request"]["stamp"]
        arena.plot(*np.asarray(route).T, color=color, lw=1, linestyle=":", alpha=0.65)
        arena.plot(*xy.T, color=color, lw=2, label=name + " " + manifest["vehicle_routes"][name]["maneuver"])
        arena.scatter(*xy[0], color=color, marker="o", s=25)
        arena.scatter(*status["states"][name][:2], color=color, marker="s", s=30)
        errors.plot(timestamps, distances * 100, color=color, label=name)
        if baseline:
            old_xy = np.array([frame["request"]["states"][name][:2] for frame in baseline])
            arena.plot(*old_xy.T, color=color, linestyle="--", lw=1.5, alpha=0.65)
        result["cars"][name] = {"max_route_error_m": float(distances.max()),
                                "last_route_error_m": float(distances[-1]),
                                "distance_travelled_m": float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
                                "last_normalized_speed": float(np.linalg.norm(states[-1, 3:5]) * manifest["time_scale"] / manifest["space_scale"])}
    arena.set(xlabel="World x (m)", ylabel="World y (m)",
              title="Measured trajectories" + (" (dashed = baseline)" if baseline else ""),
              xlim=(-2.65, 2.65), ylim=(-2.65, 2.65), aspect="equal")
    arena.legend(loc="upper left", fontsize=8)
    errors.set(xlabel="Simulation time since first request (s)", ylabel="Distance to route (cm)", title="Measured route deviation")
    errors.grid(alpha=0.25)
    errors.legend()
    figure.savefig(args.run / "trajectory_comparison.png", dpi=160)
    (args.run / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
