#!/usr/bin/env python3
"""Two-stage NOD/DGPPO training on the Gazebo-layout VMAS JetAuto junction."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def prepare_stage(run_dir, stage, smoke=False):
    from deployment.gazebo.policy_contract import json_sha256
    from utilities.parse_gazebo_junction import ParseGazeboJunction
    from utilities.jetauto_reward import reward_contract

    name = {"navigation": "00_navigation", "joint": "01_joint", "control": "02_control"}[stage]
    run_dir = Path(run_dir).resolve()
    output = run_dir / name
    if list(output.glob("*.pth")):
        raise FileExistsError("Stage already contains weights; choose a fresh --run-dir: " + str(output))
    parameters = json.loads((ROOT / "configs/current/jetauto_error_scale" / (name + ".json")).read_text())
    parameters["where_to_save"] = str(output) + "/"
    if stage == "control":
        source = run_dir / "01_joint"
        complete = source / "stage_complete.json"
        if not complete.is_file():
            raise FileNotFoundError("Joint stage has not completed successfully: " + str(complete))
        if json.loads(complete.read_text()).get("smoke_only") != smoke:
            raise ValueError("Both stages must use the same smoke/formal mode; do not train from smoke weights")
        for suffix in ("policy", "critic", "nod", "safety_value"):
            path = source / ("final_" + suffix + ".pth")
            if not path.is_file():
                raise FileNotFoundError("Complete the joint stage first; missing " + str(path))
        contract = json.loads((source / "scene_contract.json").read_text())
        parser = ParseGazeboJunction()
        expected = {"scenario_type": "CPM_mixed_jetauto", "reward_version": "cpm_original",
                    "space_scale": 3., "time_scale": 15., "smoke_only": smoke,
                    "vehicle_size_physical_m": [.302, .26],
                    "lane_width_physical_m": parser.config["lane_width"],
                    "geometry_sha256": json_sha256(parser.geometry),
                    "reward_contract": reward_contract("cpm_original"),
                    "policy_numerics": {key: parameters[key] for key in
                                        ("actor_loc_limit", "actor_scale_min", "ppo_target_kl")}}
        for key, value in expected.items():
            if contract.get(key) != value:
                raise ValueError("Joint checkpoint contract differs for " + key)
        parameters["training_init_checkpoint"] = str(source / "final")
    output.mkdir(parents=True, exist_ok=True)
    effective = output / "launch_config.json"
    effective.write_text(json.dumps(parameters, indent=2) + "\n")
    return effective, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Use the same experiment directory for joint and control stages")
    parser.add_argument("--stage", choices=("navigation", "joint", "control"), required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Two batches per stage to validate wiring only")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    try:
        effective, output = prepare_stage(args.run_dir, args.stage, smoke=args.smoke)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.error(str(error))
    command = [sys.executable, str(ROOT / "scripts/train_jetauto_junction.py"),
               "--method", "nod", "--config", str(effective), "--output", str(output),
               "--threads", str(args.threads), "--reward-version", "cpm_original"]
    if args.smoke:
        command.append("--smoke")
    print("VMAS JetAuto NOD/DGPPO stage: " + args.stage + " -> " + str(output), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    (output / "stage_complete.json").write_text(json.dumps({
        "stage": args.stage, "smoke_only": args.smoke,
        "launch_config_sha256": hashlib.sha256(effective.read_bytes()).hexdigest(),
        "reward_version": "cpm_original"}, indent=2) + "\n")


if __name__ == "__main__":
    main()
