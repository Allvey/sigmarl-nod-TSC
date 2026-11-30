"""Two-stage handoff on the actual Gazebo-layout VMAS scene."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from scripts.train_jetauto_staged import prepare_stage

ROOT = Path(__file__).resolve().parents[1]


def test_stage_configs_preserve_training_schedule_with_jetauto_geometry():
    for stage in ("01_joint", "02_control"):
        reference = json.loads((ROOT / "configs/current/error_scale_scratch" / (stage + ".json")).read_text())
        new = json.loads((ROOT / "configs/current/jetauto_error_scale" / (stage + ".json")).read_text())
        differences = {key for key in reference if reference[key] != new[key]}
        allowed = {"n_agents", "scenario_type", "where_to_save", "training_init_checkpoint"}
        assert differences <= allowed
        assert new["n_agents"] == 3 and new["scenario_type"] == "CPM_mixed_jetauto"
        assert new["nod_update_interval"] == (1 if stage == "01_joint" else 10)
        assert new["nod_message_lr"] == (2e-4 if stage == "01_joint" else 5e-5)
        assert new["nod_freeze_training"] == (stage == "02_control")
        assert new["actor_loc_limit"] == 3.
        assert new["actor_scale_min"] == .05
        assert new["ppo_target_kl"] == .01


def test_control_requires_successful_joint_stage(tmp_path):
    with pytest.raises(FileNotFoundError, match="has not completed"):
        prepare_stage(tmp_path, "control")
    joint = tmp_path / "01_joint"
    joint.mkdir()
    (joint / "stage_complete.json").write_text(json.dumps({"smoke_only": True}))
    with pytest.raises(ValueError, match="same smoke/formal mode"):
        prepare_stage(tmp_path, "control", smoke=False)


def test_both_stages_train_load_and_freeze_nod(tmp_path):
    for stage in ("joint", "control"):
        result = subprocess.run([sys.executable, str(ROOT / "scripts/train_jetauto_staged.py"),
                                 "--run-dir", str(tmp_path), "--stage", stage, "--smoke", "--threads", "2"],
                                cwd=ROOT, env=dict(os.environ, WANDB_MODE="disabled"),
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
    source, target = tmp_path / "01_joint", tmp_path / "02_control"
    for folder in (source, target):
        for suffix in ("policy", "critic", "nod", "safety_value"):
            assert (folder / ("final_" + suffix + ".pth")).is_file()
        assert json.loads((folder / "stage_complete.json").read_text())["smoke_only"]
        contract = json.loads((folder / "scene_contract.json").read_text())
        assert contract["scenario_type"] == "CPM_mixed_jetauto"
        assert contract["reward_version"] == "cpm_original"
        assert contract["vehicle_size_physical_m"] == [.302, .26]
        assert contract["policy_numerics"] == {
            "actor_loc_limit": 3., "actor_scale_min": .05, "ppo_target_kl": .01}
    first = torch.load(source / "final_nod.pth", map_location="cpu")
    second = torch.load(target / "final_nod.pth", map_location="cpu")
    assert all(torch.equal(value, second["model"][key]) for key, value in first["model"].items())
    record = json.loads(next(target.glob("reward*_data.json")).read_text())
    assert record["parameters"]["training_init_checkpoint"] == str(source / "final")
    metrics = record["safety_value_metrics_list"]
    assert metrics[0]["finetune_actor_frozen"] == 1.
    assert metrics[1]["finetune_actor_frozen"] == 0.
    assert metrics[1]["finetune_ppo_updates"] > 0
    assert all(value["training_frozen"] == 1 for value in record["nod_metrics_list"])
    # A mismatch must be rejected before creating the second-stage output.
    original = json.loads((source / "scene_contract.json").read_text())
    original["reward_version"] = "jetauto_reward_v3"
    (source / "scene_contract.json").write_text(json.dumps(original))
    # Check the contract using an independent root with the same source files.
    audit = tmp_path / "audit"
    audit.mkdir()
    (audit / "01_joint").symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="reward_version"):
        prepare_stage(audit, "control", smoke=True)
