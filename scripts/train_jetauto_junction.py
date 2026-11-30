#!/usr/bin/env python3
"""Train the Gazebo-layout JetAuto scene, or run a bounded two-batch validation."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def train_xp_marl(args, parser):
    from baselines.original_sigmarl.runtime import launch_worker
    if args.seed is not None:
        parser.error("Original XP-MARL uses its fixed training seed 0; --seed is currently for NOD runs")
    default_config = ("config_jetauto_junction_xp_marl_finetune.json" if args.init_model_path
                      else "config_jetauto_junction_xp_marl.json")
    config = args.config or ROOT / "configs/current" / default_config
    raw = json.loads(config.read_text())
    if raw.get("scenario_type") != "CPM_mixed_jetauto" or not raw.get("is_using_prioritized_marl"):
        parser.error("XP-MARL requires the JetAuto prioritized-training configuration")
    if args.smoke:
        raw.update(n_iters=2, frames_per_batch=64, max_steps=16, num_epochs=1, minibatch_size=32)
    kind = "xp_marl_smoke" if args.smoke else ("xp_marl_finetune" if args.init_model_path else "xp_marl")
    output = args.output or ROOT / "outputs/current/jetauto_junction" / kind / datetime.now().strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("*_policy.pth")):
        parser.error("Output already contains weights; choose a fresh --output directory")
    raw["where_to_save"] = str(output.resolve()) + os.sep
    effective = output / "launch_config.json"
    effective.write_text(json.dumps(raw, indent=2) + "\n")
    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    if args.smoke:
        os.environ["WANDB_MODE"] = "disabled"
    print("XP-MARL output: " + str(output.resolve()), flush=True)
    command = ["train", "--method", "xp_marl", "--config", str(effective.resolve()),
               "--reward-version", args.reward_version]
    if args.init_model_path:
        command += ["--init-model-path", str(args.init_model_path.resolve())]
    launch_worker(command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("nod", "xp_marl"), default="nod")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Only 2 batches / 128 team frames; not a usable trained policy")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--reward-version", choices=("cpm_original", "jetauto_reward_v2", "jetauto_reward_v3"),
                        default="cpm_original")
    parser.add_argument("--init-model-path", type=Path, help="XP-MARL only: reuse navigation Actors; reset both Critics")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.init_model_path and args.method != "xp_marl":
        parser.error("--init-model-path currently requires --method xp_marl")
    if args.method == "xp_marl":
        train_xp_marl(args, parser)
        return
    import torch
    from utilities.helper_training import Parameters
    from utilities.mappo_cavs import mappo_cavs
    from utilities.parse_gazebo_junction import ParseGazeboJunction
    from utilities.jetauto_reward import reward_contract
    from utilities.vehicle_collision import COLLISION_VERSION
    from utilities.constants import SCENARIOS
    from deployment.gazebo.policy_contract import json_sha256
    torch.set_num_threads(args.threads)
    parameters = Parameters.from_json(args.config or ROOT / "configs/current/config_jetauto_junction_scratch.json")
    if parameters.scenario_type not in ("CPM_mixed_jetauto", "CPM_mixed_single_lane"):
        parser.error("This launcher requires a supported local junction scene")
    if parameters.scenario_type == "CPM_mixed_single_lane" and args.reward_version != "cpm_original":
        parser.error("The CPM single-lane scene uses the original CPM reward")
    parameters.jetauto_reward_version = args.reward_version
    if args.seed is not None:
        parameters.seed = args.seed
    if args.smoke:
        parameters.n_iters = 2
        parameters.frames_per_batch = 64
        parameters.total_frames = 128
        parameters.num_vmas_envs = 4
        parameters.max_steps = 16
        parameters.num_epochs = 1
        parameters.minibatch_size = 32
        parameters.safety_value_num_envs = 2
        parameters.safety_value_rollout_steps = 16
        parameters.safety_value_minibatch_size = 32
        parameters.safety_barrier_warmup_batches = 1
        parameters.nod_update_interval = 1
        parameters.nod_num_epochs = 1
        parameters.nod_sequence_length = 8
        parameters.nod_counterfactual_horizon = 2
    kind = "smoke" if args.smoke else "scratch"
    group = "cpm_single_lane" if parameters.scenario_type == "CPM_mixed_single_lane" else "jetauto_junction"
    output = args.output or ROOT / "outputs/current" / group / kind / datetime.now().strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("*_policy.pth")):
        parser.error("Output already contains weights; choose a fresh --output directory")
    parameters.where_to_save = str(output.resolve()) + os.sep
    os.environ.setdefault("WANDB_MODE", "offline")
    if args.smoke:
        os.environ["WANDB_MODE"] = "disabled"
    source = ParseGazeboJunction(parameters.scenario_type)
    layout = SCENARIOS[parameters.scenario_type]
    space, temporal = layout["space_scale"], layout["time_scale"]
    contract = {"scenario_type": parameters.scenario_type, "smoke_only": args.smoke,
                "reward_version": args.reward_version, "reward_contract": reward_contract(args.reward_version),
                "vehicle_collision_version": COLLISION_VERSION,
                "space_scale": space, "time_scale": temporal,
                "vehicle_size_physical_m": [source.config["vehicle"][key] for key in ("length", "width")],
                "vehicle_size_model_m": [layout["vehicle"][key] for key in ("length", "width")],
                "lane_width_physical_m": source.config["lane_width"],
                "physical_vehicle_parameters": source.config["vehicle"],
                "sampling": "CPM_mixed: random route, point index [6, N//2), random speed, 1.2*body-diagonal separation, exit respawn",
                "geometry_sha256": json_sha256(source.geometry), "resolved_deployment_profile": source.config,
                "actuator_integration_physical_s": .05,
                "curb_tolerance_physical_m": layout["lane_collision_margin"] * space,
                "dynamics": "native_rk4_world_drag_0.25" if group == "cpm_single_lane" else "gazebo_planar_actuator"}
    contract["policy_numerics"] = {"actor_loc_limit": parameters.actor_loc_limit,
                                  "actor_scale_min": parameters.actor_scale_min,
                                  "ppo_target_kl": parameters.ppo_target_kl}
    (output / "scene_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    print("Training output: " + str(output.resolve()), flush=True)
    print(f"PPO numerics: loc_limit={parameters.actor_loc_limit}, scale_min={parameters.actor_scale_min}, "
          f"scratch_target_kl={parameters.ppo_target_kl}, finetune_target_kl={parameters.safety_finetune_target_kl}", flush=True)
    env = None
    try:
        env, *_ = mappo_cavs(parameters)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
