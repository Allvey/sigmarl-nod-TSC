"""Traffic outcomes and reward decomposition; contact samples are not episodes."""
import torch


def summarize_rollout(td, scene_assets):
    info = td["next", "agents", "info"]
    hit = info["evaluation_vehicle_contact"].squeeze(-1).bool()
    road = info["testing_road_contact"].squeeze(-1).bool()
    exits = info["testing_exit_reached"].squeeze(-1).bool()
    entry = info["testing_entry_contact"].squeeze(-1).bool()
    scale = scene_assets["space_scale"] / scene_assets["time_scale"]
    speed = info["evaluation_world_vel"].norm(dim=-1) * scale
    generation = info["evaluation_generation"].squeeze(-1)
    stopped = speed < .02
    streak = torch.zeros_like(stopped[:, 0], dtype=torch.long)
    longest = 0
    for step in range(td.shape[1]):
        if step:
            streak = torch.where(generation[:, step] == generation[:, step-1], streak, 0)
        streak = torch.where(stopped[:, step], streak + 1, 0)
        longest = max(longest, int(streak.max()))
    components = {key[len("reward_component_"):]: value.squeeze(-1)
                  for key, value in info.items() if key.startswith("reward_component_")}
    reward = td["next", "agents", "reward"].squeeze(-1)
    summary = {
        "environments": td.shape[0], "steps_each": td.shape[1],
        "vehicle_contact_environment_steps": int(hit.any(-1).sum()),
        "vehicle_contact_agent_frequency": float(hit.float().mean()),
        "environments_with_vehicle_contact": int(hit.any(-1).any(-1).sum()),
        "road_contact_agent_samples": int(road.sum()),
        "safe_exit_contacts": int((exits & ~hit & ~road).sum()),
        "entry_contacts": int(entry.sum()),
        "mean_physical_speed_mps": float(speed.mean()),
        "stopped_agent_fraction_below_002_mps": float(stopped.float().mean()),
        "longest_stopped_streak_steps_within_one_lifetime": longest,
        "reward_per_agent_step": float(reward.mean()),
        "mean_reward_components": {key: float(value.mean()) for key, value in components.items()},
        "metric_definition": "Contacts are time samples, not episode failure probabilities. Stops use a 0.02 m/s threshold.",
    }
    if components:
        reconstruction = sum(value for key, value in components.items() if key != "total")
        summary["reward_reconstruction_max_error"] = float((reconstruction - reward).abs().max())
    return summary
