"""Navigation first: Safety Value/NOD learn without rewriting PPO advantages."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.train_jetauto_staged import prepare_stage
from utilities.helper_training import Parameters

ROOT = Path(__file__).resolve().parents[1]


def test_navigation_changes_only_the_two_safety_feedback_flags():
    directory = ROOT / "configs/current/jetauto_error_scale"
    joint = json.loads((directory / "01_joint.json").read_text())
    navigation = json.loads((directory / "00_navigation.json").read_text())
    assert {key for key in joint if joint[key] != navigation[key]} == {
        "is_using_safety_constraint", "dgppo_opinion_alpha", "where_to_save"}
    p = Parameters.from_dict(navigation)
    assert p.scenario_type == "CPM_mixed_jetauto" and p.n_agents == 3
    assert not p.is_using_safety_constraint and not p.dgppo_opinion_alpha
    assert p.is_using_safety_value_shadow and p.is_using_nod_actor and p.is_using_nod_opinion
    assert not p.nod_freeze_training and p.nod_update_interval == 1
    assert p.safety_training_mode == "scratch"
    assert p.ppo_target_kl == .01 and p.actor_loc_limit == 3.


def test_navigation_trains_independent_learners_and_evaluates_deterministic_actions(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "scripts/train_jetauto_staged.py"),
                             "--run-dir", str(tmp_path), "--stage", "navigation", "--smoke", "--threads", "2"],
                            cwd=ROOT, env=dict(os.environ, WANDB_MODE="disabled"),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    model = tmp_path / "00_navigation"
    data = json.loads(next(model.glob("reward*_data.json")).read_text())
    assert json.loads((model / "stage_complete.json").read_text())["stage"] == "navigation"
    p = data["parameters"]
    assert not p["is_using_safety_constraint"] and p["safety_barrier_warmup_batches"] == 1
    values = data["safety_value_metrics_list"]
    assert values[1]["barrier_fit_batches"] >= 1
    assert all(x["barrier_enabled"] == x["barrier_active"] == 0 for x in values)
    assert any(x["ppo_updates"] > 0 for x in values)
    assert all(x["optimizer_updates"] > 0 for x in values)
    # A short batch with no valid interacting pairs has no supervised labels.
    assert any(x["optimizer_updates"] > 0 for x in data["nod_metrics_list"])
    assert all(x["training_frozen"] == 0 for x in data["nod_metrics_list"])
    for final in (False, True):
        output = tmp_path / ("eval_final" if final else "eval_best")
        command = [sys.executable, str(ROOT / "scripts/evaluate_jetauto_nod.py"),
                   "--model-path", str(model), "--output", str(output),
                   "--num-envs", "2", "--steps", "8", "--seed", "101"]
        if final:
            command.append("--final-checkpoint")
        result = subprocess.run(command, cwd=ROOT,
                                env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                                capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        report = json.loads((output / "safety_summary.json").read_text())
        assert report["deterministic_actions"] and report["runtime_backend"] == "current_nod"
        assert report["reward_version"] == "cpm_original"
        assert report["steps_each"] == 7 and report["environments"] == 2
        assert report["reward_reconstruction_max_error"] < 1e-6
        assert 0 <= report["stopped_agent_fraction_below_002_mps"] <= 1
        if final:
            assert report["checkpoint"] == "final"
    # Completing navigation does not silently authorize the old safety stage.
    with pytest.raises(FileNotFoundError, match="Joint stage has not completed"):
        prepare_stage(tmp_path, "control", smoke=True)
