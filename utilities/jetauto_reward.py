"""Versioned JetAuto environment rewards shared by NOD and isolated XP-MARL.

The mixin adapts environment rewards while preserving the pinned algorithm.
New runs use the original CPM reward. V2/V3 remain available for historical
checkpoint replay and explicit comparisons.
"""
import json
from pathlib import Path
import torch

REWARD_VERSION = "cpm_original"
V3_REWARD_VERSION = "jetauto_reward_v3"
SUPPORTED_VERSIONS = (REWARD_VERSION, "jetauto_reward_v2", V3_REWARD_VERSION)
SCENE = "CPM_mixed_jetauto"
SCENES = (SCENE, "CPM_mixed_single_lane")


def reward_contract(version=REWARD_VERSION):
    if version not in SUPPORTED_VERSIONS:
        raise ValueError("Unsupported JetAuto reward version: " + str(version))
    if version == "cpm_original":
        return {"version": version,
                "progress": "weighted displacement dot unnormalized short reference vectors / (policy_speed * dt)",
                "progress_coefficient": .1, "velocity_coefficient": .05,
                "reverse_velocity_multiplier": 2., "forward_time_coefficient": .05,
                "safe_exit_bonus": 0., "vehicle_collision_cost": 1., "road_collision_cost": 1.,
                "collision_terms_additive": True, "near_boundary_coefficient": -.2,
                "near_agents_coefficient": -.2, "reference_error_coefficient": -.02,
                "steering_change_coefficient": -.02, "predictive_risk_cost_per_step": 0.,
                "speed_normalizer": "policy command limit (1.0), not actuator capacity (2.5)",
                "clip": [-1., 1.]}
    if version == "jetauto_reward_v2":
        return {"version": version, "progress": "delta_s / (command_speed * dt)",
                "velocity_bonus": True, "forward_time_bonus": True, "clip": [-1., 1.]}
    return {"version": version, "progress_budget_per_spawn": .5, "safe_exit_bonus": .5,
            "collision_cost": 2., "clock_cost_per_step": .002,
            "predictive_horizon_physical_s": 1.5, "predictive_margin_physical_m": .03,
            "predictive_risk_cost_per_step": .05,
            "velocity_bonus": False, "forward_time_bonus": False,
            "progress": "0.5 * delta_s / remaining_route_length_at_spawn",
            "clip": [-5., 1.]}


def saved_reward_contract(directory):
    """Keep the exact saved coefficients, including early V3 pilot contracts."""
    for name in ("scene_contract.json", "baseline_provenance.json"):
        path = Path(directory) / name
        if path.is_file():
            data = json.loads(path.read_text())
            version = data.get("reward_version", data.get("scene_assets", {}).get("reward_version"))
            if version:
                reward_contract(version)  # Reject silently mislabelled versions.
                contract = data.get("reward_contract", data.get("scene_assets", {}).get("reward_contract"))
                if contract is not None:
                    if contract.get("version") != version:
                        raise ValueError("Saved reward version and contract disagree")
                    return contract
                return reward_contract(version)
    return None


def saved_reward_version(directory, default="jetauto_reward_v2"):
    contract = saved_reward_contract(directory)
    return contract["version"] if contract else default


def project_arclength(points, counts, position):
    """Nearest point on each unpadded polyline: signed coordinate and unit tangent.

    Subdividing an existing segment leaves both outputs unchanged. Repeated and
    padded points cannot win the nearest-segment search.
    """
    vectors = points[:, 1:] - points[:, :-1]
    lengths = vectors.norm(dim=-1)
    valid = (torch.arange(vectors.shape[1], device=points.device)[None]
             < counts[:, None] - 1) & (lengths > 1e-8)
    if not valid.any(dim=1).all():
        raise ValueError("Reward reference path must contain a nonzero segment")
    fraction = ((position[:, None] - points[:, :-1]) * vectors).sum(-1)
    fraction = (fraction / lengths.square().clamp_min(1e-16)).clamp(0, 1)
    projected = points[:, :-1] + fraction[..., None] * vectors
    distance = (projected - position[:, None]).square().sum(-1)
    index = distance.masked_fill(~valid, float("inf")).argmin(-1)
    batch = torch.arange(points.shape[0], device=points.device)
    arc_start = torch.cat((torch.zeros_like(lengths[:, :1]),
                           lengths[:, :-1].cumsum(-1)), dim=-1)
    arc = (arc_start + fraction * lengths)[batch, index]
    tangent = vectors[batch, index] / lengths[batch, index, None]
    return arc, tangent


def motion_terms(scene, agent, index, *, legacy=False):
    previous = scene.state_buffer.get_latest()[:, index, :2]
    original = getattr(scene, "jetauto_reward_version", REWARD_VERSION) == "cpm_original"
    if legacy or original:
        vectors = scene.ref_paths_agent_related.short_term[:, index] - previous[:, None]
        progress = (((agent.state.pos - previous)[:, None] * vectors).sum(-1)
                    @ scene.rewards.weighting_ref_directions)
        velocity = (agent.state.vel[:, None] * vectors).sum(-1).mean(-1)
        speed_scale = agent.max_speed if legacy else float(agent.u_range[0])
    else:
        refs = scene.ref_paths_agent_related
        points, counts = refs.long_term[:, index], refs.n_points_long_term[:, index]
        old_arc, _ = project_arclength(points, counts, previous)
        new_arc, tangent = project_arclength(points, counts, agent.state.pos)
        progress = new_arc - old_arc
        velocity = (agent.state.vel * tangent).sum(-1)
        if getattr(scene, "jetauto_reward_version", REWARD_VERSION) == V3_REWARD_VERSION:
            # point_id is the fixed spawn point, not the nearest-point cursor.
            # A full forward traversal earns <= .5 irrespective of sampling,
            # speed, route length, or the evaluation horizon.
            lengths = (points[:, 1:] - points[:, :-1]).norm(dim=-1)
            arc = torch.cat((torch.zeros_like(lengths[:, :1]), lengths.cumsum(-1)), -1)
            batch = torch.arange(points.shape[0], device=points.device)
            spawn = refs.point_id[:, index].long()
            remaining = arc[batch, counts.long() - 1] - arc[batch, spawn]
            remaining = remaining.clamp_min(agent.shape.length)
            contract = scene.jetauto_reward_contract
            return {"progress": contract["progress_budget_per_spawn"] * progress / remaining,
                    "velocity": torch.zeros_like(progress),
                    "time": torch.full_like(progress, -contract["clock_cost_per_step"])}
        # Actuator capacity (2.5) is not the policy's command range (1).
        speed_scale = float(agent.u_range[0])
        if speed_scale <= 0:
            raise ValueError("Reward command speed scale must be positive")
    return {
        "progress": progress / (speed_scale * scene.world.dt) * scene.rewards.progress,
        "velocity": torch.where(velocity > 0, 1, 2) * velocity / speed_scale * scene.rewards.higth_v,
        "time": torch.where(velocity > 0, 1, -1) * agent.state.vel.norm(dim=-1)
                / speed_scale * scene.penalties.time,
    }


class JetAutoRewardMixin:
    """Environment-only corrections; other maps continue using their old reward."""

    def _init_params(self, batch_dim, device, **kwargs):
        super()._init_params(batch_dim, device, **kwargs)
        if self.parameters.scenario_type in SCENES:
            saved = None
            if not hasattr(self, "jetauto_reward_version"):
                if getattr(self.parameters, "is_load_model", False):
                    saved = saved_reward_contract(self.parameters.where_to_save)
                    self.jetauto_reward_version = saved["version"] if saved else (
                        REWARD_VERSION if self.parameters.scenario_type == "CPM_mixed_single_lane" else "jetauto_reward_v2")
                else:
                    self.jetauto_reward_version = getattr(self.parameters, "jetauto_reward_version", REWARD_VERSION)
            if not hasattr(self, "jetauto_reward_contract"):
                self.jetauto_reward_contract = saved or reward_contract(self.jetauto_reward_version)
            if self.parameters.scenario_type == "CPM_mixed_single_lane" and self.jetauto_reward_version != REWARD_VERSION:
                raise ValueError("The CPM single-lane scene uses the original CPM reward")
            if self.jetauto_reward_version == "cpm_original":
                # All original default coefficients. Normalizers and distance
                # thresholds retain their original geometry-dependent formulas.
                for key, value in (("progress", .1), ("higth_v", .05), ("reach_goal", 0.)):
                    getattr(self.rewards, key).fill_(value)
                for key, value in (("near_boundary", -.2), ("near_other_agents", -.2),
                                   ("deviate_from_ref_path", -.02), ("change_steering", -.02),
                                   ("collide_with_agents", -1.), ("collide_with_boundaries", -1.),
                                   ("time", .05)):
                    getattr(self.penalties, key).fill_(value)
            self._vehicle_risk = torch.zeros(batch_dim, self.n_agents, device=device)
            self.reward_components = {key: torch.zeros(batch_dim, self.n_agents, device=device)
                                      for key in ("progress", "velocity", "time", "goal", "collision",
                                                  "risk", "other_penalties", "clip_adjustment", "total")}
            self._reward_log = None
            self._reward_metric_sums = {}
            self._reward_metric_calls = 0

    def _update_state_before_rewarding(self, agent, agent_index):
        result = super()._update_state_before_rewarding(agent, agent_index)
        if self.parameters.scenario_type in SCENES and agent_index == 0:
            # File loading also works inside the isolated upstream utilities
            # namespace, without importing the NOD project's other modules.
            import importlib.util
            from pathlib import Path
            if not hasattr(self, "_synchronous_vehicle_contacts"):
                spec = importlib.util.spec_from_file_location(
                    "shared_vehicle_collision", Path(__file__).with_name("vehicle_collision.py"))
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self._synchronous_vehicle_contacts = module.vehicle_contacts
                self._predictive_vehicle_risk = module.predictive_risk
            self.collisions.with_agents.copy_(self._synchronous_vehicle_contacts(self.world.agents))
            if self.jetauto_reward_contract.get("predictive_risk_cost_per_step", 0) > 0:
                dynamics = self.world.agents[0].dynamics
                contract = self.jetauto_reward_contract
                self._vehicle_risk.copy_(self._predictive_vehicle_risk(
                    self.world.agents, contract["predictive_horizon_physical_s"] / dynamics.time_scale,
                    contract["predictive_margin_physical_m"] / dynamics.space_scale))
        return result

    def reset_world_at(self, env_index=None, agent_index=None):
        partial = self.parameters.scenario_type in SCENES and agent_index is not None
        if partial:
            # Official upstream clears the whole ring even for a single-car
            # reset. Preserve it before delegating, then patch just this car.
            history = self.state_buffer.buffer.clone()
            pointer, size = self.state_buffer.pointer, self.state_buffer.valid_size
            agent_index = torch.as_tensor(agent_index, device=self.world.device)
        result = super().reset_world_at(env_index=env_index, agent_index=agent_index)
        if partial:
            self.state_buffer.buffer.copy_(history)
            self.state_buffer.pointer, self.state_buffer.valid_size = pointer, size
            index = int(agent_index)
            agent = self.world.agents[index]
            refs = self.ref_paths_agent_related
            # Patch the latest slot for this vehicle only. Advancing/clearing the
            # entire ring here would erase the other vehicles' genuine movement.
            latest = self.state_buffer.get_latest()
            latest[env_index, index] = torch.cat((
                agent.state.pos[env_index], agent.state.rot[env_index],
                agent.state.vel[env_index], refs.scenario_id[env_index, index].view(1),
                refs.path_id[env_index, index].view(1), refs.point_id[env_index, index].view(1)))
        return result

    def reward(self, agent):
        if self.parameters.scenario_type not in SCENES:
            return super().reward(agent)
        index = self.world.agents.index(agent)
        # Capture before the inherited reward advances history and references.
        old = motion_terms(self, agent, index, legacy=True)
        new = motion_terms(self, agent, index)
        super().reward(agent)
        # The base returns a clamped copy. Replace components in its raw total
        # first, then clamp once; correcting the clipped value loses penalties.
        self.rew.add_(sum(new.values()) - sum(old.values()))
        contact = self.collisions.with_agents[:, index].any(-1) | self.collisions.with_lanelets[:, index]
        goal = self.collisions.with_exit_segments[:, index] * self.rewards.reach_goal
        collision = (self.collisions.with_agents[:, index].any(-1) * self.penalties.collide_with_agents
                     + self.collisions.with_lanelets[:, index] * self.penalties.collide_with_boundaries)
        risk = torch.zeros_like(goal)
        if self.jetauto_reward_version == V3_REWARD_VERSION:
            # Replace the inherited terminal terms before clipping; simply
            # increasing its penalty would be erased by the old [-1,1] clip.
            raw_progress = new["progress"]
            new["progress"] = torch.where(contact, torch.zeros_like(raw_progress), raw_progress)
            self.rew.sub_(goal + collision)
            self.rew.sub_(torch.where(contact, raw_progress, 0.))
            goal = (self.collisions.with_exit_segments[:, index] & ~contact
                    & (new["progress"] > 0)).float() * self.jetauto_reward_contract["safe_exit_bonus"]
            collision = contact.float() * -self.jetauto_reward_contract["collision_cost"]
            risk = (-self._vehicle_risk[:, index] * self.jetauto_reward_contract.get("predictive_risk_cost_per_step", 0)
                    * ~contact)
            self.rew.add_(goal + collision + risk)
        # Passive, per-agent diagnostics for tests and reward decomposition.
        if not hasattr(self, "motion_reward_components"):
            self.motion_reward_components = {
                key: torch.zeros(self.world.batch_dim, self.n_agents, device=self.world.device)
                for key in new}
        for key, value in new.items():
            self.motion_reward_components[key][:, index] = value
        if not torch.isfinite(self.rew).all():
            raise ValueError("Non-finite JetAuto reward")
        limits = self.jetauto_reward_contract["clip"]
        result = self.rew.clamp(*limits)
        terms = dict(new, goal=goal, collision=collision, risk=risk)
        terms["other_penalties"] = self.rew - sum(terms.values())
        terms["clip_adjustment"] = result - self.rew
        terms["total"] = result
        for key, value in terms.items():
            self.reward_components[key][:, index] = value.detach()
        if index == self.n_agents - 1:
            self._record_training_metrics()
        return result

    def _record_training_metrics(self):
        """Passive training-only JSONL telemetry, separate from PPO observations."""
        if (getattr(self.parameters, "is_testing_mode", False)
                or not getattr(self, "reward_telemetry_enabled", True)):
            return
        if self._reward_log is None:
            destination = Path(self.parameters.where_to_save)
            destination.mkdir(parents=True, exist_ok=True)
            self._reward_log = str(destination / "training_safety_metrics.jsonl")
        values = {"vehicle_contact_agent_frequency": self.collisions.with_agents.any(-1).float().mean(),
                  "vehicle_contact_environment_frequency": self.collisions.with_agents.any(-1).any(-1).float().mean(),
                  "road_contact_agent_frequency": self.collisions.with_lanelets.float().mean(),
                  "safe_exits_per_team_step": (self.collisions.with_exit_segments
                      & ~self.collisions.with_agents.any(-1) & ~self.collisions.with_lanelets).float().sum(-1).mean(),
                  "entry_contacts_per_team_step": self.collisions.with_entry_segments.float().sum(-1).mean()}
        values.update({"reward_" + key: value.mean() for key, value in self.reward_components.items()})
        for key, value in values.items():
            self._reward_metric_sums[key] = self._reward_metric_sums.get(key, 0.) + float(value)
        self._reward_metric_calls += 1
        # Exactly one nominal collector batch (apart from initial spec probes).
        interval = max(1, int(self.parameters.frames_per_batch) // self.world.batch_dim)
        if self._reward_metric_calls % interval == 0:
            record = {"reward_version": self.jetauto_reward_version,
                      "metric_scope": "primary_environment_steps_including_spec_checks",
                      "team_frames_seen": self._reward_metric_calls * self.world.batch_dim,
                      "samples_in_window": interval * self.world.batch_dim,
                      **{key: value / interval for key, value in self._reward_metric_sums.items()}}
            window = record["samples_in_window"]
            record.update(
                vehicle_contact_environment_steps=round(record["vehicle_contact_environment_frequency"] * window),
                vehicle_contact_agent_samples=round(record["vehicle_contact_agent_frequency"] * window * self.n_agents),
                road_contact_agent_samples=round(record["road_contact_agent_frequency"] * window * self.n_agents),
                safe_exit_contacts=round(record["safe_exits_per_team_step"] * window))
            with open(self._reward_log, "a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            self._reward_metric_sums.clear()

    def info(self, agent):
        info = super().info(agent)
        if self.parameters.scenario_type in SCENES:
            index = self.world.agents.index(agent)
            for key, value in self.reward_components.items():
                info["reward_component_" + key] = value[:, index].clone()
        return info
