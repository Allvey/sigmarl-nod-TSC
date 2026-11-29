"""Optional JetAuto Actor warm start with fresh Critics for a changed objective."""
import hashlib
import json
from pathlib import Path
import re


def prepare_initialization(source, output, raw, scene_assets):
    from baselines.original_sigmarl.runtime import validate_method
    import torch
    source, output = Path(source).resolve(), Path(output)
    pattern = re.compile(r"reward(-?\d+(?:\.\d+)?)_data\.json$")
    for _ in range(10):
        try:
            candidates = [(float(m.group(1)), p) for p in source.glob("reward*_data.json")
                          if (m := pattern.fullmatch(p.name))]
            if not candidates:
                raise FileNotFoundError("No source checkpoint metadata: " + str(source))
            _, metadata = max(candidates)
            data = json.loads(metadata.read_text())
            prefix = metadata.name[:-len("_data.json")]
            blobs = {suffix: (source / (prefix + "_" + suffix + ".pth")).read_bytes()
                     for suffix in ("policy", "critic", "priority_policy", "priority_critic")}
            break
        except (FileNotFoundError, json.JSONDecodeError):
            continue
    else:
        raise RuntimeError("Could not freeze the initialization checkpoint")
    previous = data["parameters"]
    validate_method(previous, "xp_marl")
    fields = ("scenario_type", "n_agents", "dt", "n_points_short_term", "n_nearing_agents_observed",
              "is_ego_view", "is_observe_vertices", "is_observe_distance_to_agents",
              "is_observe_distance_to_boundaries", "is_observe_distance_to_center_line",
              "is_observe_ref_path_other_agents", "prioritization_method")
    if any(previous.get(key) != raw.get(key) for key in fields):
        raise ValueError("Initialization observation/action/scene contract differs from this run")
    provenance = json.loads((source / "baseline_provenance.json").read_text())
    old_assets = provenance["scene_assets"]
    if any(old_assets.get(key) != scene_assets.get(key) for key in (
            "vehicle_model_m", "lane_width_model_m", "space_scale", "time_scale")):
        raise ValueError("Initialization geometry/vehicle contract differs from this run")
    archive = output / "initialization"
    archive.mkdir(parents=True, exist_ok=True)
    (archive / metadata.name).write_text(json.dumps(data, indent=2) + "\n")
    source_hashes = {}
    reset_hashes = {}
    for suffix, blob in blobs.items():
        (archive / (prefix + "_" + suffix + ".pth")).write_bytes(blob)
        source_hashes[suffix] = hashlib.sha256(blob).hexdigest()
    # A sentinel below any 128-step return, never reported as achieved reward.
    # Upstream's ordinary first improved checkpoint removes these seed files.
    sentinel_value = -max(1000., 5. * raw["max_steps"] + 1.)
    sentinel = f"reward{sentinel_value:.2f}"
    for suffix in ("policy", "priority_policy"):
        (output / (sentinel + "_" + suffix + ".pth")).write_bytes(blobs[suffix])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        for suffix in ("critic", "priority_critic"):
            old = torch.load(archive / (prefix + "_" + suffix + ".pth"), map_location="cpu")
            fresh = {}
            for key, value in old.items():
                if key.endswith("weight") and value.ndim == 2:
                    layer = torch.nn.Linear(value.shape[1], value.shape[0], dtype=value.dtype)
                    fresh[key] = layer.weight.detach().clone()
                    fresh[key[:-len("weight")] + "bias"] = layer.bias.detach().clone()
            if fresh.keys() != old.keys():
                raise ValueError("Unsupported Critic state; refusing to reuse old-objective values")
            reset_path = archive / ("reset_" + suffix + ".pth")
            torch.save(fresh, reset_path)
            reset_blob = reset_path.read_bytes()
            reset_hashes[suffix] = hashlib.sha256(reset_blob).hexdigest()
            (output / (sentinel + "_" + suffix + ".pth")).write_bytes(reset_blob)
    return {"source": str(source), "checkpoint": prefix, "source_sha256": source_hashes,
            "initializer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "actors": "exact policy and priority_policy weights",
            "critics": "fresh nn.Linear initialization, seed 0; no old reward values",
            "optimizer": "fresh", "reset_critic_sha256": reset_hashes,
            "sentinel_reward": sentinel_value, "source_reward_used_for_selection": False,
            "reward_objective_changed": old_assets.get("reward_contract") != scene_assets.get("reward_contract")}
