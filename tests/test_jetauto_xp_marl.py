"""Isolated original XP-MARL on the shared JetAuto environment."""
import json
import os
from pathlib import Path
import subprocess
import sys

from baselines.original_sigmarl.runtime import verify_upstream, UPSTREAM

ROOT = Path(__file__).resolve().parents[1]


def test_original_xp_marl_trains_priority_networks_in_jetauto_scene(tmp_path):
    before = verify_upstream()
    result = subprocess.run([sys.executable, str(ROOT / "scripts/train_jetauto_junction.py"),
                             "--method", "xp_marl", "--smoke", "--output", str(tmp_path)],
                            cwd=ROOT, env=dict(os.environ, WANDB_MODE="disabled"),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    provenance = json.loads((tmp_path / "baseline_provenance.json").read_text())
    assert provenance["runtime_backend"] == "xpmarl_1_2_0"
    assert Path(provenance["trainer_source"]) == UPSTREAM / "utilities/mappo_cavs.py"
    assert Path(provenance["helper_source"]) == UPSTREAM / "utilities/helper_training.py"
    assert provenance["scene_assets"]["scenario"] == "CPM_mixed_jetauto"
    assert provenance["scene_assets"]["reward_version"] == "cpm_original"
    assert provenance["scene_assets"]["vehicle_collision_version"] == "synchronous_sat_v1"
    vehicle = provenance["scene_assets"]["resolved_deployment_profile"]["vehicle"]
    assert [vehicle["length"], vehicle["width"]] == [.302, .26]
    assert provenance["scene_assets"]["resolved_deployment_profile"]["lane_width"] == .675
    for suffix in ("policy", "critic", "priority_policy", "priority_critic"):
        assert (tmp_path / ("final_" + suffix + ".pth")).is_file()
    assert not list(tmp_path.glob("*_nod.pth"))
    assert not list(tmp_path.glob("*_safety_value.pth"))
    saved = json.loads(next(tmp_path.glob("reward*_data.json")).read_text())["parameters"]
    assert saved["n_agents"] == 3
    assert saved["scenario_type"] == "CPM_mixed_jetauto"
    assert saved["is_using_prioritized_marl"] and saved["prioritization_method"] == "marl"
    assert not any(k.startswith(("nod_", "safety_", "dgppo_")) for k in saved)
    metadata = next(tmp_path.glob("reward*_data.json"))
    replay = subprocess.run([sys.executable, str(ROOT / "baselines/original_sigmarl/worker.py"),
                            "rollout", "--method", "xp_marl", "--metadata", str(metadata),
                            "--scenario", "CPM_mixed_jetauto", "--num-agents", "3", "--num-envs", "2",
                            "--steps", "8", "--seed", "101", "--deterministic",
                            "--output", str(tmp_path / "rollout.pth"),
                            "--provenance-output", str(tmp_path / "replay_provenance.json")],
                           cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                           capture_output=True, text=True, timeout=60)
    assert replay.returncode == 0, replay.stdout + replay.stderr
    replay_source = json.loads((tmp_path / "replay_provenance.json").read_text())
    assert replay_source["num_agents"] == 3
    assert replay_source["loaded_nod_modules"] == []
    assert replay_source["scene_assets"]["environment_adapter"] == "shared_cpm_original"
    assert replay_source["checkpoint_kind"] == "best_training_reward"
    from utilities.jetauto_evaluation import summarize_rollout
    import torch
    report = summarize_rollout(torch.load(tmp_path / "rollout.pth"), replay_source["scene_assets"])
    assert report["reward_reconstruction_max_error"] < 1e-6
    replay_final = subprocess.run([sys.executable, str(ROOT / "baselines/original_sigmarl/worker.py"),
                            "rollout", "--method", "xp_marl", "--metadata", str(metadata),
                            "--scenario", "CPM_mixed_jetauto", "--num-agents", "3", "--num-envs", "2",
                            "--steps", "8", "--seed", "101", "--deterministic", "--final-checkpoint",
                            "--output", str(tmp_path / "final_rollout.pth"),
                            "--provenance-output", str(tmp_path / "final_replay_provenance.json")],
                           cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                           capture_output=True, text=True, timeout=60)
    assert replay_final.returncode == 0, replay_final.stdout + replay_final.stderr
    assert json.loads((tmp_path / "final_replay_provenance.json").read_text())["checkpoint_kind"] == "final"
    telemetry = [json.loads(line) for line in (tmp_path / "training_safety_metrics.jsonl").read_text().splitlines()]
    assert telemetry and all(row["reward_version"] == "cpm_original" for row in telemetry)
    assert all(row["reward_collision"] <= 0 for row in telemetry)
    # A changed objective may initialize the Actors, but cannot inherit the old
    # Critics' value scale or compare against the source reward as its best score.
    warm = tmp_path / "warm"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/train_jetauto_junction.py"),
                             "--method", "xp_marl", "--smoke", "--init-model-path", str(tmp_path),
                             "--output", str(warm)], cwd=ROOT,
                            env=dict(os.environ, WANDB_MODE="disabled"),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    warm_record = json.loads((warm / "baseline_provenance.json").read_text())
    assert warm_record["training_kind"] == "actor_warm_start_reset_critics"
    assert warm_record["scene_assets"]["reward_version"] == "cpm_original"
    import hashlib
    for suffix in ("policy", "priority_policy"):
        original = tmp_path / (warm_record["initialization"]["checkpoint"] + "_" + suffix + ".pth")
        assert hashlib.sha256(original.read_bytes()).hexdigest() == warm_record["initialization"]["source_sha256"][suffix]
    for suffix in ("critic", "priority_critic"):
        original = torch.load(warm / "initialization" / (warm_record["initialization"]["checkpoint"] + "_" + suffix + ".pth"))
        fresh = torch.load(warm / "initialization" / ("reset_" + suffix + ".pth"))
        assert original.keys() == fresh.keys()
        assert all(original[k].shape == fresh[k].shape for k in original)
        assert any(not torch.equal(original[k], fresh[k]) for k in original)
    assert list(warm.glob("reward*_data.json"))
    assert not list(warm.glob("reward-1000.00*"))
    assert verify_upstream() == before
