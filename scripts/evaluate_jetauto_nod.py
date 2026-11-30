#!/usr/bin/env python3
"""Freeze and evaluate JetAuto NOD checkpoints using deterministic Actor actions."""
import argparse
from datetime import datetime
import hashlib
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
    args = parser.parse_args()
    if args.steps < 2 or args.num_envs < 1 or args.seed < 0:
        parser.error("steps >= 2, num-envs >= 1, seed >= 0 are required")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import torch
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from utilities.helper_training import SaveData
    import utilities.mappo_cavs as training
    from utilities.sota_evaluation import select_best_checkpoint
    from utilities.jetauto_evaluation import summarize_rollout
    from baselines.original_sigmarl.instrumentation import instrument_scenario

    torch.set_num_threads(1)
    source = args.model_path.resolve()
    output = (args.output or source / "evaluation" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    if (output / "rollout.pth").exists():
        parser.error("Output already contains a rollout; choose a fresh --output directory")
    snapshot = output / "snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        try:
            _, metadata, best_prefix = select_best_checkpoint(source)
            blob = metadata.read_bytes()
            data = json.loads(blob)
            raw = data["parameters"]
            if raw.get("scenario_type") not in ("CPM_mixed_jetauto", "CPM_mixed_single_lane") or not raw.get("is_using_nod_actor"):
                parser.error("This evaluator requires a local-junction NOD checkpoint")
            prefix = "final" if args.final_checkpoint else best_prefix
            paths = [source / (prefix + "_" + name + ".pth")
                     for name in ("policy", "critic", "nod", "safety_value")]
            before = [(p.stat().st_mtime_ns, p.stat().st_size) for p in paths]
            weights = {p.name: p.read_bytes() for p in paths}
            if before != [(p.stat().st_mtime_ns, p.stat().st_size) for p in paths]:
                continue
            break
        except (FileNotFoundError, json.JSONDecodeError):
            continue
    else:
        raise RuntimeError("Checkpoint is incomplete or being updated; retry after its save finishes")
    # The loader scans reward names even when loading final weights. A metadata
    # sidecar is retained; final weights are also copied under its reward name.
    (snapshot / metadata.name).write_bytes(blob)
    for name, weight in weights.items():
        (snapshot / name).write_bytes(weight)
        if prefix == "final":
            (snapshot / (best_prefix + name[len("final"):])).write_bytes(weight)
    for name in ("scene_contract.json", "stage_complete.json"):
        if (source / name).is_file():
            (snapshot / name).write_bytes((source / name).read_bytes())
    contract = json.loads((snapshot / "scene_contract.json").read_text())
    p = SaveData.from_dict(data).parameters
    p.where_to_save = str(snapshot) + os.sep
    p.is_load_model, p.is_continue_train = True, False
    p.is_load_final_model = args.final_checkpoint
    p.is_testing_mode, p.is_save_eval_results = True, False
    p.is_load_out_td = p.is_add_noise = p.is_real_time_rendering = p.is_save_simulation_video = False
    p.is_using_deadlock_critic = False
    p.num_vmas_envs, p.max_steps, p.frames_per_batch = args.num_envs, args.steps, args.num_envs * args.steps
    p.seed = args.seed
    training.ScenarioRoadTraffic = instrument_scenario(training.ScenarioRoadTraffic)
    env = None
    try:
        env, policy, _, _ = training.mappo_cavs(p)
        env.set_seed(args.seed)
        env.scenario.nod_manager.reset_online_state()
        mode = ExplorationType.RANDOM if args.stochastic_actions else ExplorationType.MODE
        with torch.no_grad(), set_exploration_type(mode):
            td = env.rollout(max_steps=args.steps - 1, policy=policy,
                             auto_cast_to_device=True, break_when_any_done=False)
        report = summarize_rollout(td, contract)
        report.update(source_model=str(source), checkpoint=prefix, seed=args.seed,
                      deterministic_actions=not args.stochastic_actions,
                      reward_version=contract["reward_version"],
                      vehicle_collision_version=contract["vehicle_collision_version"],
                      mean_route_error_physical_m=float(td["next", "agents", "info", "distance_ref"].mean()
                                                       * env.scenario.normalizers.distance_ref * contract["space_scale"]),
                      runtime_backend="current_nod", live_training_modified=False,
                      weight_sha256={name: hashlib.sha256(weight).hexdigest() for name, weight in weights.items()})
        torch.save(td.cpu(), output / "rollout.pth")
        (output / "safety_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        print("Report: " + str(output / "safety_summary.json"), flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
