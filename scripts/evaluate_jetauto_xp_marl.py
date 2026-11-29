#!/usr/bin/env python3
"""Freeze a checkpoint and measure passage, contact, stops and reward components."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--stochastic-actions", action="store_true")
    parser.add_argument("--final-checkpoint", action="store_true")
    parser.add_argument("--reward-version", choices=("cpm_original", "jetauto_reward_v2", "jetauto_reward_v3"))
    args = parser.parse_args()
    if args.steps < 2 or args.num_envs < 1 or args.seed < 0:
        parser.error("steps >= 2, num-envs >= 1 and seed >= 0 are required")
    from baselines.original_sigmarl.runtime import launch_worker, validate_method
    from utilities.sota_evaluation import select_best_checkpoint
    import torch
    from utilities.jetauto_evaluation import summarize_rollout
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    source = args.model_path.resolve()
    output = (args.output or source / "evaluation" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    snapshot = output / "snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        try:
            _, metadata, prefix = select_best_checkpoint(source)
            raw_metadata = metadata.read_bytes()
            data = json.loads(raw_metadata)
            blobs = {suffix: (source / (prefix + "_" + suffix + ".pth")).read_bytes()
                     for suffix in ("policy", "critic", "priority_policy", "priority_critic")}
            final_blobs = ({suffix: (source / ("final_" + suffix + ".pth")).read_bytes()
                            for suffix in blobs} if args.final_checkpoint else {})
            validate_method(data["parameters"], "xp_marl")
            if data["parameters"]["scenario_type"] != "CPM_mixed_jetauto":
                parser.error("This evaluator requires the JetAuto junction checkpoint")
            break
        except (FileNotFoundError, json.JSONDecodeError):
            continue
    else:
        raise RuntimeError("Could not snapshot a complete live checkpoint")
    for suffix, blob in blobs.items():
        (snapshot / (prefix + "_" + suffix + ".pth")).write_bytes(blob)
    for suffix, blob in final_blobs.items():
        (snapshot / ("final_" + suffix + ".pth")).write_bytes(blob)
    selected = snapshot / metadata.name
    selected.write_bytes(raw_metadata)
    for name in ("baseline_provenance.json", "scene_contract.json"):
        if (source / name).is_file():
            (snapshot / name).write_bytes((source / name).read_bytes())
    command = ["rollout", "--method", "xp_marl", "--metadata", str(selected),
               "--scenario", "CPM_mixed_jetauto", "--num-agents", "3", "--num-envs", str(args.num_envs),
               "--steps", str(args.steps), "--seed", str(args.seed), "--observation-noise", "off",
               "--output", str(output / "rollout.pth"),
               "--provenance-output", str(output / "evaluation_provenance.json")]
    if not args.stochastic_actions:
        command.append("--deterministic")
    if args.reward_version:
        command += ["--reward-version", args.reward_version]
    if args.final_checkpoint:
        command.append("--final-checkpoint")
    launch_worker(command)
    provenance = json.loads((output / "evaluation_provenance.json").read_text())
    report = summarize_rollout(torch.load(output / "rollout.pth"), provenance["scene_assets"])
    report.update(checkpoint="final" if args.final_checkpoint else prefix, source_model=str(source), seed=args.seed,
                  reward_version=provenance["scene_assets"]["reward_version"],
                  vehicle_collision_version=provenance["scene_assets"]["vehicle_collision_version"],
                  deterministic_actions=not args.stochastic_actions)
    (output / "safety_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print("Report: " + str(output / "safety_summary.json"), flush=True)


if __name__ == "__main__":
    main()
