# Copyright (c) 2024, Chair of Embedded Software (Informatik 11) - RWTH Aachen University.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# Add project root to system path
import os
import sys

current_dir = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

from datetime import datetime
import torch
import numpy as np
from termcolor import colored, cprint

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import matplotlib

# Use Type 1 fonts (vector fonts) for IEEE paper submission
matplotlib.rcParams["pdf.fonttype"] = 42  # Use Type 42 (TrueType) fonts

matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.serif"] = ["Times New Roman"]

from vmas.simulator.utils import save_video

# Scientific plotting
import scienceplots  # Do not remove (https://github.com/garrettj403/SciencePlots)

plt.rcParams.update(
    {"figure.dpi": "100"}
)  # Avoid DPI problem (https://github.com/garrettj403/SciencePlots/issues/60)
plt.style.use(
    ["science", "ieee"]
)  # The science + ieee styles for IEEE papers (can also be one of 'ieee' and 'science' )
# print(plt.style.available) # List all available style

import time
import json
import csv
import math
import tempfile
from types import SimpleNamespace
from pathlib import Path

from torchrl.envs.utils import ExplorationType, set_exploration_type

from utilities.mappo_cavs import mappo_cavs
from utilities.helper_training import (
    SaveData,
    find_the_highest_reward_among_all_models,
    get_model_name,
)

from utilities.constants import SCENARIOS, AGENTS

from utilities.colors import Color, colors
from utilities.sota_evaluation import select_best_checkpoint
from baselines.original_sigmarl.runtime import BACKENDS, launch_worker, resolve_backend
from baselines.scenario_assets import scene_asset_record
from baselines.tsc.runtime import DEFAULT_TSC_PROJECT, launch_worker as launch_tsc_worker


def _compute_low_ttc_exposure_percent(positions, velocities, headings, threshold_s):
    """Return the percentage of frames with a low-TTC pair in each simulation.

    Project each pair of vehicle rectangles onto their four separating axes.
    At fixed headings and velocities, the first common time in all four
    projection-overlap intervals is the pair's TTC in seconds.
    """
    num_agents = positions.shape[-2]
    if num_agents < 2:
        return positions.new_zeros(positions.shape[0])

    first, second = torch.triu_indices(
        num_agents, num_agents, offset=1, device=positions.device
    )
    flat_positions = positions.reshape(-1, num_agents, 2)
    flat_velocities = velocities.reshape(-1, num_agents, 2)
    flat_headings = headings.reshape(-1, num_agents)
    half_extents = positions.new_tensor((AGENTS["length"] / 2, AGENTS["width"] / 2))
    exposed = torch.zeros(
        flat_positions.shape[0], dtype=torch.bool, device=positions.device
    )

    # Bound the memory used by pairwise projections independently of rollout length.
    for start in range(0, flat_positions.shape[0], 512):
        frames = slice(start, start + 512)
        frame_headings = flat_headings[frames]
        cos_heading, sin_heading = frame_headings.cos(), frame_headings.sin()
        forward = torch.stack((cos_heading, sin_heading), dim=-1)
        lateral = torch.stack((-sin_heading, cos_heading), dim=-1)
        axes = torch.stack((forward, lateral), dim=-2)
        first_axes, second_axes = axes[:, first], axes[:, second]
        pair_axes = torch.cat((first_axes, second_axes), dim=-2)
        projected_first = (pair_axes @ first_axes.transpose(-2, -1)).abs()
        projected_second = (pair_axes @ second_axes.transpose(-2, -1)).abs()
        radius = (projected_first + projected_second) @ half_extents

        relative_pos = flat_positions[frames, second] - flat_positions[frames, first]
        relative_vel = flat_velocities[frames, second] - flat_velocities[frames, first]
        offset = (pair_axes @ relative_pos.unsqueeze(-1)).squeeze(-1)
        speed = (pair_axes @ relative_vel.unsqueeze(-1)).squeeze(-1)

        stationary = speed.abs() <= 1e-8
        divisor = speed.masked_fill(stationary, 1.0)
        t1 = (-radius - offset) / divisor
        t2 = (radius - offset) / divisor
        enter = torch.minimum(t1, t2).masked_fill(stationary, -torch.inf).amax(dim=-1)
        leave = torch.maximum(t1, t2).masked_fill(stationary, torch.inf).amin(dim=-1)
        ttc = enter.clamp_min(0)
        separated = (stationary & (offset.abs() > radius)).any(dim=-1)
        exposed[frames] = (~separated & (ttc <= leave) & (ttc < threshold_s)).any(dim=-1)

    return exposed.reshape(positions.shape[:2]).float().mean(dim=1) * 100.0


def _compute_trajectory_jerk_rms(velocities, generations, dt):
    """Return RMS world-frame jerk magnitude in m/s³ per environment.

    Pool valid vehicle-time samples. All three velocity snapshots must belong to
    the same generation, excluding both individual and whole-environment resets.
    """
    if velocities.shape[1] < 3:
        return velocities.new_full((velocities.shape[0],), float("nan"))

    generations = generations.reshape(velocities.shape[:-1])
    same_vehicle = generations[:, 1:] == generations[:, :-1]
    valid = same_vehicle[:, 1:] & same_vehicle[:, :-1]
    jerk = velocities.diff(n=2, dim=1) / dt**2
    squared_magnitude = jerk.square().sum(dim=-1).masked_fill(~valid, 0)
    counts = valid.sum(dim=(1, 2))
    rms = (squared_magnitude.sum(dim=(1, 2)) / counts.clamp_min(1)).sqrt()
    return rms.masked_fill(counts == 0, float("nan"))


def _compute_exit_throughput(info, dt):
    """Successful route exits per simulated second, independently per environment.

    Use pre-reset event snapshots rather than counting respawns. Loop routes have
    no comparable route-exit throughput and are reported as unavailable.
    """
    generations = info.get("evaluation_generation", None)
    if generations is None:
        generations = info["nod_ego_generation"]
    shape = generations.shape[:3]
    generations = generations.reshape(shape)
    loops = info["testing_route_is_loop"].reshape(shape).bool()
    exits = info["testing_exit_reached"].reshape(shape).bool()
    exits = exits & ~(
        loops
        | info.get("evaluation_vehicle_contact", info["is_collision_with_agents"]).reshape(shape).bool()
        | info["testing_road_contact"].reshape(shape).bool()
        | info["testing_entry_contact"].reshape(shape).bool()
    )
    new_exits = exits.clone()
    same_generation = generations[:, 1:] == generations[:, :-1]
    new_exits[:, 1:] &= ~(exits[:, :-1] & same_generation)
    throughput = new_exits.sum(dim=(1, 2)).float() / (shape[1] * dt)
    return throughput.masked_fill(loops.flatten(start_dim=1).any(dim=1), float("nan"))


class TimedPolicy:
    """
    Wrap a policy callable and measure only its forward-call wall time.
    Environment stepping, rendering, logging, and metric computation are excluded.
    """

    def __init__(self, policy):
        self.policy = policy
        self.total_time_s = 0.0
        self.num_calls = 0
        self.latencies_s = []
        self._sync_cuda = self._uses_cuda(policy)

    @staticmethod
    def _uses_cuda(policy):
        try:
            return any(param.is_cuda for param in policy.parameters())
        except AttributeError:
            return torch.cuda.is_available()

    def __call__(self, tensordict):
        if self._sync_cuda:
            torch.cuda.synchronize()

        start = time.perf_counter()
        out = self.policy(tensordict)

        if self._sync_cuda:
            torch.cuda.synchronize()

        latency_s = time.perf_counter() - start
        self.total_time_s += latency_s
        self.latencies_s.append(latency_s)
        self.num_calls += 1
        return out

    def __getattr__(self, name):
        return getattr(self.policy, name)


class Evaluation:
    """
    A class for handling the evaluation of simulation outputs.
    """

    def __init__(self, **kwargs):
        """
        Initializes the Evaluation object with model paths and titles for rendering.

        Args:
        model_paths (list): List of paths to the model directories.
        where_to_save_eva_results (str): Where to save evaluation results.
        render_titles (list): Titles for rendering the plots.
        video_names (list): Video names.
        """
        self.scenario_type = kwargs.pop("scenario_type", None)

        self.agent_width = AGENTS["width"]

        self.max_speed = AGENTS["max_speed_achievable"]  # Maximum achievable speed

        self.model_paths = kwargs.pop("model_paths", None)

        self.where_to_save_eva_results = kwargs.pop(
            "where_to_save_eva_results", "outputs"
        )

        self.is_show_different_collisions = kwargs.pop(
            "is_show_different_collisions", True
        )

        self.collision_efficiency_penalty = kwargs.pop(
            "collision_efficiency_penalty", 2.0
        )
        self.collision_smoothness_penalty = kwargs.pop(
            "collision_smoothness_penalty", 1.0
        )

        self.x_tick_label_rotation = kwargs.pop("x_tick_label_rotation", 0)

        self.fig_sizes = kwargs.pop(
            "fig_sizes",
            {
                "episode_reward": (3.8, 4.3),
                "collision_rate": (3.5, 2.0),
                "centerline_deviation": (3.5, 2.0),
                "average_speed": (3.5, 2.0),
                "smoothness": (3.5, 2.0),
            },
        )

        self.y_limits = kwargs.pop(
            "y_limits",
            {
                "episode_reward": [-2, 10],
                "collision_rate": [0, 100],
                "centerline_deviation": [0, 100],
                "average_speed": [0, 100],
                "smoothness": [0, 100],
            },
        )

        self.smoothness_beta = kwargs.pop("smoothness_beta", 0.5)
        self.u_lon_max = kwargs.pop("u_lon_max", 1.0)
        self.u_steer_max = kwargs.pop("u_steer_max", 1.0)

        self.where_to_save_logging = kwargs.pop("where_to_save_logging", "log.txt")

        self.fitst_model_index = kwargs.pop("fitst_model_index", 1)

        self.legends = kwargs.pop("legends", None)
        self.render_titles = kwargs.pop("render_titles", None)
        self.num_simulations_per_model = kwargs.pop("num_simulations_per_model", 32)
        self.num_agents = kwargs.pop("num_agents", 15)
        self.simulation_steps = kwargs.pop("simulation_steps", 15)
        self.is_measure_policy_inference_time = kwargs.pop(
            "is_measure_policy_inference_time", False
        )
        self.evaluation_seed = kwargs.pop("evaluation_seed", None)
        self.deterministic_actions = kwargs.pop("deterministic_actions", False)
        self.observation_noise = kwargs.pop("observation_noise", None)
        self.reuse_cached_rollouts = kwargs.pop("reuse_cached_rollouts", True)
        self.save_rollout_cache = kwargs.pop("save_rollout_cache", True)
        self.export_machine_readable = kwargs.pop("export_machine_readable", False)
        self.checkpoint_kind = kwargs.pop("checkpoint_kind", "best")
        if self.checkpoint_kind not in {"best", "final"}:
            raise ValueError("checkpoint_kind must be best or final")
        self.ttc_threshold_seconds = kwargs.pop("ttc_threshold_seconds", None)
        self.measure_trajectory_jerk = kwargs.pop("measure_trajectory_jerk", False)
        self.measure_centerline_deviation = kwargs.pop("measure_centerline_deviation", True)
        self.measure_throughput = kwargs.pop("measure_throughput", False)

        self.is_render = kwargs.pop("is_render", True)
        self.is_save_simulation_video = kwargs.pop("is_save_simulation_video", False)
        self.video_names = kwargs.pop("video_names", None)

        self.idx_our = kwargs.pop("idx_our", None)
        if self.idx_our is None:
            # The reference method is first unless explicitly selected. An
            # upstream baseline directory may itself contain the word "our".
            self.idx_our = 0

        print(f"Index of our model: {self.idx_our}")

        self.parameters = None  # This will be set when loading model parameters

        self.saved_data = None

        self.num_models = len(self.model_paths)
        self.model_backends = kwargs.pop("model_backends", ["current"] * self.num_models)
        if len(self.model_backends) != self.num_models or any(
            backend not in BACKENDS for backend in self.model_backends
        ):
            raise ValueError("model_backends must match model_paths and use known runtimes")
        self.resolved_model_backends = list(self.model_backends)
        self.tsc_project = Path(kwargs.pop("tsc_project", DEFAULT_TSC_PROJECT)).resolve()
        self.runtime_provenance = [{} for _ in self.model_paths]

        self.x_ticks = kwargs.pop(
            "x_ticks", [f"$M_{{{idx}}}$" for idx in range(0, self.num_models)]
        )

        self.labels = [m.split("/")[-2] for m in self.model_paths]
        self.selected_checkpoint_prefixes = []

    def _load_parameters(self):
        """
        Load the metadata belonging to the selected policy checkpoint.

        Official SigmaRL/XP-MARL metadata predates NOD and the safety modules.
        Parameters.from_dict fills new defaults, so those additions must be
        disabled explicitly to preserve the published Actor architecture.
        """
        model_dir = Path(self.model_i_path)
        if self.checkpoint_kind == "final":
            path_to_json_file, checkpoint_prefix = model_dir / "final_data.json", "final"
            for path in (path_to_json_file, model_dir / "final_policy.pth"):
                if not path.is_file():
                    raise FileNotFoundError(f"Missing final checkpoint file: {path}")
        else:
            _, path_to_json_file, checkpoint_prefix = select_best_checkpoint(model_dir)
        with path_to_json_file.open("r", encoding="utf-8") as file:
            data = json.load(file)
        self.saved_data = SaveData.from_dict(data)
        self.parameters = self.saved_data.parameters
        raw_parameters = data.get("parameters", data)
        self.resolved_model_backends[self.model_i] = resolve_backend(
            self.model_backends[self.model_i], raw_parameters
        )
        if self.checkpoint_kind == "final" and self.resolved_model_backends[self.model_i] != "current":
            raise ValueError("Final checkpoint evaluation requires the current runtime")
        self.selected_checkpoint_metadata = path_to_json_file
        if "is_using_nod_opinion" not in raw_parameters:
            self.parameters.is_using_nod_opinion = False
            self.parameters.is_using_nod_actor = False
            self.parameters.is_using_safety_critic = False
            self.parameters.is_using_safety_value_shadow = False
            self.parameters.is_using_safety_constraint = False
            self.parameters.is_using_deadlock_critic = False
            self.parameters.nod_freeze_training = False
            self.parameters.safety_control_mode = "legacy_q"
        self.selected_checkpoint_prefix = checkpoint_prefix

    def _adjust_parameters(self):
        # Adjust parameters
        # Checkpoints and rollout caches belong to the selected evaluation folder,
        # even when its training JSON still points to the original output path.
        self.parameters.where_to_save = os.path.join(self.model_i_path, "")
        self.parameters.scenario_type = self.scenario_type
        if self.evaluation_seed is not None:
            self.parameters.seed = int(self.evaluation_seed)
        if self.observation_noise is not None:
            self.parameters.is_add_noise = bool(self.observation_noise)
        self.parameters.is_testing_mode = True
        self.parameters.is_real_time_rendering = False
        self.parameters.is_save_eval_results = True
        self.parameters.is_load_model = True
        self.parameters.is_load_final_model = self.checkpoint_kind == "final"
        self.parameters.is_load_out_td = True
        self.parameters.n_agents = self.num_agents
        self.parameters.max_steps = self.simulation_steps

        self.parameters.is_save_simulation_video = self.is_save_simulation_video

        if self.is_render or self.parameters.is_save_simulation_video:
            # Only one env is needed if video should be shown or saved
            self.parameters.num_vmas_envs = 1
            self.parameters.is_load_out_td = False
        else:
            # Otherwise run multiple parallel envs and average the evaluation results
            self.parameters.num_vmas_envs = self.num_simulations_per_model
        self.parameters.frames_per_batch = (
            self.parameters.max_steps * self.parameters.num_vmas_envs
        )

        # The two parameters below are only used in training. Set them to False so that they do not effect testing
        self.parameters.is_prb = False
        self.parameters.is_challenging_initial_state_buffer = False

        self.parameters.is_visualize_short_term_path = False
        self.parameters.is_visualize_lane_boundary = False
        self.parameters.is_visualize_extra_info = False
        self.parameters.render_title = self.render_titles[self.model_i]

    def _evaluate_model_i(self):
        """
        Evaluate a model.
        """
        out_td = self._get_simulation_outputs()

        if self.measure_throughput:
            self.vehicle_throughput[self.model_idx, :] = _compute_exit_throughput(
                out_td["next", "agents", "info"], self.parameters.dt
            )
        if self.ttc_threshold_seconds is not None:
            info = out_td["next", "agents", "info"]
            headings = info.get("evaluation_world_rot", None)
            if headings is None:
                headings = info["rot"] * math.tau  # RoadTraffic normalizes yaw by 2π.
            self.low_ttc_exposure[self.model_idx, :] = _compute_low_ttc_exposure_percent(
                info["evaluation_world_pos"] if "evaluation_world_pos" in info.keys() else info["nod_world_pos"],
                info["evaluation_world_vel"] if "evaluation_world_vel" in info.keys() else info["nod_world_vel"],
                headings,
                self.ttc_threshold_seconds,
            )
        if self.measure_trajectory_jerk:
            info = out_td["next", "agents", "info"]
            self.trajectory_jerk_rms[self.model_idx, :] = _compute_trajectory_jerk_rms(
                info["evaluation_world_vel"] if "evaluation_world_vel" in info.keys() else info["nod_world_vel"],
                info["evaluation_generation"] if "evaluation_generation" in info.keys() else info["nod_ego_generation"],
                self.parameters.dt,
            )

        positions = out_td["agents", "info", "pos"]
        velocities = out_td["agents", "info", "vel"]
        is_collision_with_agents = out_td[
            "agents", "info", "is_collision_with_agents"
        ].bool()
        is_collision_with_lanelets = out_td[
            "agents", "info", "is_collision_with_lanelets"
        ].bool()

        is_collide = is_collision_with_agents | is_collision_with_lanelets

        num_steps = positions.shape[1]

        v_norm = velocities.norm(dim=-1)

        ever_collide = is_collide.squeeze(-1).any(dim=1)
        safe_mask = ~ever_collide

        safe_counts_agents = safe_mask.sum(dim=-1)
        has_safe = safe_counts_agents > 0

        uncond_mean_speed = v_norm.mean(dim=(1, 2))

        safe_sum = (v_norm * safe_mask.unsqueeze(1)).sum(dim=(1, 2))
        safe_denom = safe_counts_agents * num_steps
        safe_mean_speed = safe_sum / torch.clamp_min(safe_denom, 1)

        mean_speed = torch.where(has_safe, safe_mean_speed, uncond_mean_speed)

        self.average_speed[self.model_idx, :] = mean_speed
        self.collision_rate_with_agents[self.model_idx, :] = (
            is_collision_with_agents.squeeze(-1).any(dim=-1).sum(dim=-1) / num_steps
        )
        self.collision_rate_with_lanelets[self.model_idx, :] = (
            is_collision_with_lanelets.squeeze(-1).any(dim=-1).sum(dim=-1) / num_steps
        )
        if self.measure_centerline_deviation:
            distance_ref = out_td["agents", "info", "distance_ref"]
            self.distance_ref_average[self.model_idx, :] = distance_ref.squeeze(-1).mean(
                dim=(-2, -1)
            )

        actions = out_td["agents", "action"]
        u_lon = actions[..., 0]
        u_steer = actions[..., 1]
        du_lon = u_lon[:, 1:, :] - u_lon[:, :-1, :]
        du_steer = u_steer[:, 1:, :] - u_steer[:, :-1, :]
        du_lon_norm = (du_lon.abs() / self.u_lon_max).clamp(0.0, 1.0)
        du_steer_norm = (du_steer.abs() / self.u_steer_max).clamp(0.0, 1.0)
        beta = self.smoothness_beta
        jerk = beta * du_lon_norm + (1.0 - beta) * du_steer_norm
        jerk_mean = jerk.mean(dim=(1, 2))
        jerk_lon_mean = du_lon_norm.mean(dim=(1, 2))
        jerk_steer_mean = du_steer_norm.mean(dim=(1, 2))
        smoothness_score = jerk_mean.clamp(0.0, 1.0) * 100.0
        smoothness_lon_score = jerk_lon_mean.clamp(0.0, 1.0) * 100.0
        smoothness_lat_score = jerk_steer_mean.clamp(0.0, 1.0) * 100.0
        self.smoothness[self.model_idx, :] = smoothness_score
        self.smoothness_lon[self.model_idx, :] = smoothness_lon_score
        self.smoothness_lat[self.model_idx, :] = smoothness_lat_score

    def _get_simulation_outputs(self):
        backend = self.resolved_model_backends[self.model_i]
        if backend != "current":
            return self._get_original_baseline_outputs(backend)
        self.runtime_provenance[self.model_i] = {
            "runtime_backend": "current", "trainer": "utilities.mappo_cavs",
            "scene_assets": scene_asset_record(self.scenario_type),
        }
        if self.parameters.is_load_final_model:
            self.parameters.model_name = "final"
        else:
            self.parameters.episode_reward_mean_current = (
                find_the_highest_reward_among_all_models(self.model_i_path)
            )
            self.parameters.model_name = get_model_name(parameters=self.parameters)
        path_eval_out_td = (
            self.parameters.where_to_save
            + self.parameters.model_name
            + f"_out_td_{self.parameters.scenario_type}.pth"
        )
        # Load simulation outputs if exist; otherwise run simulation.
        # Measuring inference time requires a fresh rollout, because cached
        # TensorDicts do not execute the policy.
        should_load_cached_out_td = (
            self.reuse_cached_rollouts
            and os.path.exists(path_eval_out_td)
            and (not self.is_render)
            and (not self.is_measure_policy_inference_time)
        )
        if should_load_cached_out_td:
            cprint("[INFO] Simulation outputs exist and will be loaded.", "grey")
            out_td = torch.load(path_eval_out_td)
        else:
            env, policy, priority_module, _ = mappo_cavs(parameters=self.parameters)
            if self.evaluation_seed is not None:
                # Apply the same protocol as the isolated upstream workers;
                # environment checks and network construction consume RNG state.
                env.set_seed(int(self.evaluation_seed))
            rollout_policy = (
                TimedPolicy(policy)
                if self.is_measure_policy_inference_time
                else policy
            )

            cprint("[INFO] Run simulation...", "grey")
            sim_begin = time.time()
            exploration_type = (
                ExplorationType.MODE
                if self.deterministic_actions
                else ExplorationType.RANDOM
            )

            if self.parameters.is_save_simulation_video:
                with torch.no_grad(), set_exploration_type(exploration_type):
                    out_td, frame_list = env.rollout(
                        max_steps=self.parameters.max_steps - 1,
                        policy=rollout_policy,
                        priority_module=priority_module,
                        callback=lambda env, _: env.render(
                            mode="rgb_array", visualize_when_rgb=False
                        ),  # mode \in {"human", "rgb_array"}
                        auto_cast_to_device=True,
                        break_when_any_done=False,
                        is_save_simulation_video=self.parameters.is_save_simulation_video,
                    )
                sim_end = time.time() - sim_begin

                save_video(
                    f"{self.model_i_path}{self.video_names[self.model_i]}_{self.scenario_type}",
                    frame_list,
                    fps=1 / self.parameters.dt,
                )
                print(
                    colored(f"[INFO] Video saved under ", "grey"),
                    colored(f"{self.model_i_path}.", "blue"),
                )
            else:
                with torch.no_grad(), set_exploration_type(exploration_type):
                    out_td = env.rollout(
                        max_steps=self.parameters.max_steps - 1,
                        policy=rollout_policy,
                        priority_module=priority_module,
                        callback=(lambda env, _: env.render(mode="human"))
                        if self.is_render
                        else None,  # mode should be one of {"human", "rgb_array"}
                        auto_cast_to_device=True,
                        break_when_any_done=False,
                        is_save_simulation_video=False,
                    )
                sim_end = time.time() - sim_begin

            if self.is_measure_policy_inference_time:
                self._record_policy_inference_time(rollout_policy)

            if self.save_rollout_cache:
                torch.save(out_td, path_eval_out_td)
                print(colored("[INFO] Simulation outputs saved.", "grey"))

            # print(
            #     colored(
            #         f"[INFO] Total execution time for {self.parameters.num_vmas_envs} simulations (each has {self.parameters.max_steps} steps): {sim_end:.3f} sec.",
            #         "blue",
            #     )
            # )
            # print(
            #     colored(
            #         f"[INFO] One-step execution time {(sim_end / self.parameters.num_vmas_envs / self.parameters.max_steps):.4f} sec.",
            #         "blue",
            #     )
            # )

        return out_td

    def _get_original_baseline_outputs(self, backend):
        """Collect in an isolated baseline process; share only metrics/plots."""
        method = "xp_marl" if backend == "xpmarl_1_2_0" else "sigmarl"
        with tempfile.TemporaryDirectory(prefix="sigmarl_original_") as temporary:
            output = Path(temporary) / "rollout.pth"
            provenance = Path(temporary) / "runtime.json"
            args = ([] if backend == "tsc_external" else ["rollout", "--method", method]) + [
                "--metadata", str(self.selected_checkpoint_metadata.resolve()),
                "--output", str(output), "--provenance-output", str(provenance),
                "--scenario", self.scenario_type,
                "--num-agents", str(self.num_agents),
                "--num-envs", str(self.parameters.num_vmas_envs),
                "--steps", str(self.simulation_steps),
                "--observation-noise", (
                    "checkpoint" if self.observation_noise is None
                    else "on" if self.observation_noise else "off"
                ),
            ]
            if self.evaluation_seed is not None:
                args += ["--seed", str(self.evaluation_seed)]
            if self.deterministic_actions:
                args.append("--deterministic")
            if self.is_measure_policy_inference_time:
                args.append("--measure-inference-time")
            if self.is_render:
                args.append("--render")
            if self.is_save_simulation_video:
                video = Path(self.where_to_save_eva_results) / (self.video_names[self.model_i] + ".mp4")
                args += ["--video-output", str(video.resolve())]
            if backend == "tsc_external":
                launch_tsc_worker(args, project=self.tsc_project)
            else:
                launch_worker(args)
            out_td = torch.load(output, map_location=self.parameters.device)
            record = json.loads(provenance.read_text())
        self.runtime_provenance[self.model_i] = record
        if self.is_measure_policy_inference_time:
            latencies = record.pop("policy_latencies_s")
            self._record_policy_inference_time(SimpleNamespace(
                latencies_s=latencies, total_time_s=sum(latencies), num_calls=len(latencies),
            ))
        return out_td

    def _record_policy_inference_time(self, timed_policy):
        total_s = float(timed_policy.total_time_s)
        num_calls = int(timed_policy.num_calls)
        num_agent_calls = max(
            1, num_calls * self.parameters.num_vmas_envs * self.num_agents
        )
        latency_ms = np.asarray(timed_policy.latencies_s, dtype=float) * 1000.0
        if latency_ms.size > 0:
            ms_per_call = float(latency_ms.mean())
            ms_per_call_std = float(latency_ms.std(ddof=0))
            ms_per_call_p95 = float(np.percentile(latency_ms, 95))
        else:
            ms_per_call = float("nan")
            ms_per_call_std = float("nan")
            ms_per_call_p95 = float("nan")
        us_per_agent_call = total_s / num_agent_calls * 1_000_000.0

        self.policy_inference_total_s[self.model_idx] = total_s
        self.policy_inference_num_calls[self.model_idx] = float(num_calls)
        self.policy_inference_ms_per_call[self.model_idx] = ms_per_call
        self.policy_inference_ms_per_call_std[self.model_idx] = ms_per_call_std
        self.policy_inference_ms_per_call_p95[self.model_idx] = ms_per_call_p95
        self.policy_inference_us_per_agent_call[self.model_idx] = us_per_agent_call

        cprint(
            "[TIME] Policy inference only: "
            f"total={total_s:.6f}s, calls={num_calls}, "
            f"ms/call mean={ms_per_call:.4f}, "
            f"std={ms_per_call_std:.4f}, "
            f"p95={ms_per_call_p95:.4f}, "
            f"us/agent-call={us_per_agent_call:.4f}",
            "blue",
        )

    @staticmethod
    def smooth_data(data, window_size=5):
        """
        Smooths the data using a simple moving average.

        Args:
            data: The input data to smooth.
            window_size (int): The size of the smoothing window.

        Returns:
            numpy.ndarray: The smoothed data.
        """
        if len(data) < window_size:
            return np.asarray(data).copy()
        smoothed = np.convolve(data, np.ones(window_size) / window_size, mode="valid")
        return np.concatenate((data[: window_size - 1], smoothed))

    def plot(self):
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Check if the directory exists
        if not os.path.exists(self.where_to_save_eva_results):
            os.makedirs(self.where_to_save_eva_results)
            print(f"[INFO] Directory '{self.where_to_save_eva_results}' was created.")
        else:
            print(
                f"[INFO] Directory '{self.where_to_save_eva_results}' already exists."
            )
        ###############################
        ## Fig 1 - Episode reward
        ###############################
        data_np = [reward.cpu().numpy() for reward in self.episode_reward]
        fig = plt.figure(figsize=self.fig_sizes["episode_reward"])

        for i, rewards in enumerate(data_np):
            # Original data with transparency
            plt.plot(
                rewards, color=colors[i], alpha=0.2, linestyle="-", linewidth=0.2
            )

            # Smoothed data
            smoothed_reward = self.smooth_data(rewards)
            plt.plot(
                smoothed_reward,
                label=self.legends[i],
                color=colors[i],
                linestyle="-",
                linewidth=0.8,
            )

        plt.xlim([0, max(1, max(len(rewards) for rewards in data_np))])
        plt.xlabel("Episode")
        plt.ylabel("Reward")

        plt.legend(
            bbox_to_anchor=(0.5, 1.88),
            loc="upper center",
            fontsize=9,
            ncol=1,
            handleheight=0.7,
            handletextpad=0.5,
            labelspacing=0.3,
        )
        # plt.legend(loc='lower right', fontsize="small", ncol=4)
        # plt.legend(bbox_to_anchor=(1, 0.5), loc='center right', fontsize=fontsize)

        plt.ylim(
            self.y_limits["episode_reward"],
        )
        plt.tight_layout(
            rect=[0, 0, 1, 1]
        )  # Adjust the layout to make space for the legend on the right
        plt.subplots_adjust(top=0.4)  # Adjust top value to make space for the legend

        # Save figure
        if self.parameters.is_save_eval_results:
            path_save_eval_fig = f"{self.where_to_save_eva_results}/{self.timestamp}_{self.parameters.scenario_type}_episode_reward.pdf"
            plt.savefig(
                path_save_eval_fig,
                format="pdf",
                bbox_inches="tight",
                pad_inches=0,
                dpi=300,
            )
            path_save_eval_fig = f"{self.where_to_save_eva_results}/{self.timestamp}_{self.parameters.scenario_type}_episode_reward.png"
            plt.savefig(
                path_save_eval_fig,
                format="png",
                bbox_inches="tight",
                pad_inches=0,
                dpi=600,
            )
            print(
                colored(f"[INFO] A fig has been saved under", "black"),
                colored(f"{path_save_eval_fig}", "blue"),
            )

        plt.close(fig)

        ###############################
        ## Fig 2 - collision rate [%]
        ###############################
        if not self.is_show_different_collisions:
            self._boxplot(
                figsize=self.fig_sizes["collision_rate"],
                data=self.collision_rate_sum,
                y_limits=self.y_limits["collision_rate"],
                y_label=r"Collision rate [$\%$]",
                fig_name="collision_rate",
            )
        else:
            self._plot_collision_breakdown(
                self.collision_rate_sum,
                self.collision_rate_with_agents,
                self.collision_rate_with_lanelets,
                y_label=r"Collision rate [$\%$]",
                fig_name="collision_rate",
                y_limits=self.y_limits["collision_rate"],
            )

        ###############################
        ## Fig 3 - relative centerline deviation [%]
        ###############################
        if self.measure_centerline_deviation:
            self._boxplot(
                figsize=self.fig_sizes["centerline_deviation"],
                data=self.distance_ref_average,
                y_limits=self.y_limits["centerline_deviation"],
                y_label=r"Relative centerline deviation [$\%$]",
                fig_name="deviation_average",
            )

        if self.measure_throughput:
            self._boxplot(
                figsize=self.fig_sizes.get("throughput", self.fig_sizes["average_speed"]),
                data=self.vehicle_throughput.detach().cpu(),
                y_limits=self.y_limits.get("throughput", [0, None]),
                y_label=r"Exit throughput [vehicles/s] $\uparrow$",
                fig_name="vehicle_throughput",
                value_unit=" vehicles/s",
            )

        ###############################
        ## Fig 4 - relative average velocity [%]
        ###############################
        self._boxplot(
            figsize=self.fig_sizes["average_speed"],
            data=self.average_speed,
            y_limits=self.y_limits["average_speed"],
            y_label=r"Rel. avg. spd. [$\%$]",
            fig_name="average_speed",
        )

        self._boxplot(
            figsize=self.fig_sizes["smoothness"],
            data=self.smoothness,
            y_limits=self.y_limits["smoothness"],
            y_label=r"Action change [$\%$] $\downarrow$",
            fig_name="smoothness",
        )

        if self.ttc_threshold_seconds is not None:
            self._plot_low_ttc_exposure()
        if self.measure_trajectory_jerk:
            self._boxplot(
                figsize=self.fig_sizes["smoothness"],
                data=self.trajectory_jerk_rms.detach().cpu(),
                y_limits=[0, None],
                y_label=r"Trajectory jerk RMS [m/s$^3$] $\downarrow$",
                fig_name="trajectory_jerk_rms",
                value_unit=r" m/s$^3$",
            )

    def _plot_low_ttc_exposure(self):
        self._boxplot(
            figsize=self.fig_sizes["collision_rate"],
            data=self.low_ttc_exposure.detach().cpu(),
            y_limits=[0, 100],
            y_label=rf"TTC $< {self.ttc_threshold_seconds:g}$ s exposure [$\%$] $\downarrow$",
            fig_name="low_ttc_exposure",
        )

    def _boxplot(self, figsize, data, y_label, fig_name, y_limits, *, value_unit=r"$\%$"):
        fig, ax = plt.subplots(figsize=figsize)

        samples = [row[np.isfinite(row)] for row in data.numpy()]
        positions = np.arange(1, self.num_models + 1)
        has_data = np.array([row.size > 0 for row in samples])

        # Plot a horizontal line indicating the median of our model
        if has_data[self.idx_our]:
            our_samples = samples[self.idx_our]
            median_our = np.median(our_samples)
            ax.axhline(y=median_our, color="black", linestyle="--", alpha=0.3)
            ax.text(
                positions[self.idx_our],
                our_samples.max(),
                f"Our: {median_our:.2f}{value_unit}",
                ha="center",
                va="bottom",
                fontsize="small",
                color="grey",
            )

        if has_data.any():
            ax.violinplot(
                dataset=[row for row in samples if row.size],
                positions=positions[has_data],
                showmeans=False,
                showmedians=True,
            )
        for position in positions[~has_data]:
            ax.text(position, 0.5, "N/A", transform=ax.get_xaxis_transform(), ha="center")
        self._configure_metric_xaxis(ax)
        ax.set_ylabel(y_label)

        if y_limits:
            bottom, top = y_limits
            if top is None:
                auto_bottom, auto_top = ax.get_ylim()
                lower = auto_bottom if bottom is None else bottom
                top = auto_top + 0.15 * (auto_top - lower)
            ax.set_ylim(bottom=bottom, top=top)

        ax.xaxis.set_minor_locator(ticker.NullLocator())  # Make minor x-ticks invisible
        ax.grid(True, which="major", axis="x", linestyle="--", linewidth=0.1)
        ax.grid(True, which="both", axis="y", linestyle="--", linewidth=0.1)

        plt.tight_layout()
        if getattr(self.parameters, "is_save_eval_results", True):
            self._save_metric_figure(fig, fig_name)
        plt.close(fig)

    def _plot_collision_breakdown(
        self, total, with_agents, with_lanelets, *, y_label, fig_name,
        y_limits, value_unit=r"$\%$",
    ):
        """Render the shared total/vehicle/boundary collision distributions."""
        fig, ax = plt.subplots(figsize=self.fig_sizes["collision_rate"])
        positions = np.arange(1, self.num_models + 1)
        datasets = [data.detach().cpu().numpy() for data in (total, with_agents, with_lanelets)]
        our_samples = datasets[0][self.idx_our]
        our_samples = our_samples[np.isfinite(our_samples)]
        if our_samples.size:
            ax.axhline(y=np.median(our_samples), color="black", linestyle="--", alpha=0.3)
            ax.text(
                positions[self.idx_our], our_samples.max(),
                f"Our: {np.median(our_samples):.2f}{value_unit}",
                ha="center", va="bottom", fontsize="small", color="grey",
            )
        legend_handles = []
        for data, offset, color, alpha in zip(
            datasets, (-0.2, 0, 0.2),
            (Color.red100, Color.blue100, Color.green100), (0.5, 0.15, 0.15),
        ):
            samples = [row[np.isfinite(row)] for row in data]
            has_data = np.array([row.size > 0 for row in samples])
            handle = matplotlib.patches.Patch(facecolor=color, alpha=alpha)
            if has_data.any():
                parts = ax.violinplot(
                    dataset=[row for row in samples if row.size],
                    positions=positions[has_data] + offset,
                    showmeans=False, showmedians=True, widths=0.2,
                )
                self.custom_violinplot_color(parts, color, Color.black100, alpha)
                handle = parts["bodies"][0]
            legend_handles.append(handle)
        for position, samples in zip(positions, datasets[0]):
            if not np.isfinite(samples).any():
                ax.text(position, 0.5, "N/A", transform=ax.get_xaxis_transform(), ha="center")
        self._configure_metric_xaxis(ax)
        bottom, top = y_limits
        if top is None:
            auto_bottom, auto_top = ax.get_ylim()
            lower = auto_bottom if bottom is None else bottom
            top = auto_top + 0.15 * (auto_top - lower)
        ax.set_ylim(bottom=bottom, top=top)
        ax.set_ylabel(y_label)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.grid(True, which="major", axis="x", linestyle="--", linewidth=0.1)
        ax.grid(True, which="both", axis="y", linestyle="--", linewidth=0.1)
        ax.legend(
            legend_handles, ["Total", "Agent-agent", "Agent-boundary"],
            loc="upper right", fontsize=8,
        )
        plt.tight_layout()
        if getattr(self.parameters, "is_save_eval_results", True):
            self._save_metric_figure(fig, fig_name)
        plt.close(fig)

    def _configure_metric_xaxis(self, ax):
        """Use the same one-based coordinates as all metric distributions."""
        ax.set_xticks(np.arange(1, self.num_models + 1))
        ax.set_xticklabels(
            self.x_ticks, rotation=self.x_tick_label_rotation,
            ha="center", fontsize="small",
        )
        ax.set_xlim(0.5, self.num_models + 0.5)

    def _save_metric_figure(self, fig, fig_name):
        for extension, dpi in (("pdf", 300), ("png", 600)):
            path = (
                f"{self.where_to_save_eva_results}/{self.timestamp}_"
                f"{self.parameters.scenario_type}_{fig_name}.{extension}"
            )
            fig.savefig(path, format=extension, bbox_inches="tight", pad_inches=0.01, dpi=dpi)
        print(colored(f"[INFO] A fig has been saved under {path}", "blue"))

    def _init_eva_matrices(self):
        """
        Initialize evaluation matrices.
        """
        self.average_speed = torch.zeros(
            (self.num_models, self.parameters.num_vmas_envs),
            device=self.parameters.device,
            dtype=torch.float32,
        )
        self.collision_rate_with_agents = torch.zeros(
            (self.num_models, self.parameters.num_vmas_envs),
            device=self.parameters.device,
            dtype=torch.float32,
        )
        self.collision_rate_with_lanelets = torch.zeros(
            (self.num_models, self.parameters.num_vmas_envs),
            device=self.parameters.device,
            dtype=torch.float32,
        )
        if self.measure_centerline_deviation:
            self.distance_ref_average = torch.zeros_like(self.average_speed)
        if self.measure_throughput:
            self.vehicle_throughput = torch.full_like(self.average_speed, float("nan"))
        self.smoothness = torch.zeros(
            (self.num_models, self.parameters.num_vmas_envs),
            device=self.parameters.device,
            dtype=torch.float32,
        )
        self.smoothness_lon = torch.zeros(
            (self.num_models, self.parameters.num_vmas_envs),
            device=self.parameters.device,
            dtype=torch.float32,
        )
        self.smoothness_lat = torch.zeros(
            (self.num_models, self.parameters.num_vmas_envs),
            device=self.parameters.device,
            dtype=torch.float32,
        )
        if self.ttc_threshold_seconds is not None:
            self.low_ttc_exposure = torch.zeros_like(self.average_speed)
        if self.measure_trajectory_jerk:
            self.trajectory_jerk_rms = torch.full_like(self.average_speed, float("nan"))
        # Checkpoints may have partial histories or different training budgets.
        self.episode_reward = [torch.empty(0) for _ in range(self.num_models)]
        self.policy_inference_total_s = torch.full(
            (self.num_models,), float("nan"), dtype=torch.float64
        )
        self.policy_inference_num_calls = torch.zeros(
            (self.num_models,), dtype=torch.float64
        )
        self.policy_inference_ms_per_call = torch.full(
            (self.num_models,), float("nan"), dtype=torch.float64
        )
        self.policy_inference_ms_per_call_std = torch.full(
            (self.num_models,), float("nan"), dtype=torch.float64
        )
        self.policy_inference_ms_per_call_p95 = torch.full(
            (self.num_models,), float("nan"), dtype=torch.float64
        )
        self.policy_inference_us_per_agent_call = torch.full(
            (self.num_models,), float("nan"), dtype=torch.float64
        )

    def run_evaluation(self):
        """
        Main method to run evaluation over all provided model paths.
        """
        self.model_idx = 0

        for model_i in range(self.num_models):
            print("------------------------------------------")
            print(
                colored("-- [INFO] Model ", "black"),
                colored(f"{model_i + 1}", "blue"),
                colored(f"({self.legends[model_i]})", color="grey"),
            )
            print("------------------------------------------")

            self.model_i = model_i
            self.model_i_path = self.model_paths[model_i]

            self._load_parameters()
            self._adjust_parameters()
            self.selected_checkpoint_prefixes.append(
                self.selected_checkpoint_prefix
            )

            if self.model_idx == 0:
                self._init_eva_matrices()  # Only need to be done once

            self.episode_reward[self.model_idx] = torch.tensor(
                self.saved_data.episode_reward_mean_list or [], dtype=torch.float32
            )

            self._evaluate_model_i()

            self.model_idx += 1

        if not self.parameters.is_save_simulation_video:
            self.compute_performance_metrics()
            self.plot()
            if self.export_machine_readable:
                self._export_metrics()

    def _export_metrics(self):
        """Write the paper metrics as per-run CSV and aggregate JSON files."""
        output_dir = Path(self.where_to_save_eva_results)
        output_dir.mkdir(parents=True, exist_ok=True)
        metric_tensors = {
            "agent_agent_collision_rate_percent": self.collision_rate_with_agents,
            "agent_lanelet_collision_rate_percent": self.collision_rate_with_lanelets,
            "total_collision_rate_percent": self.collision_rate_sum,
            "average_speed_percent": self.average_speed,
            "average_speed_penalized_percent": self.average_speed_penalized,
            "action_change_percent": self.smoothness,
            "action_change_penalized_percent": self.smoothness_penalized,
            "longitudinal_action_change_percent": self.smoothness_lon,
            "lateral_action_change_percent": self.smoothness_lat,
        }
        if self.measure_centerline_deviation:
            metric_tensors["centerline_deviation_percent"] = self.distance_ref_average
        if self.measure_throughput:
            metric_tensors["throughput_vehicles_per_second"] = self.vehicle_throughput
        if self.ttc_threshold_seconds is not None:
            metric_tensors["low_ttc_exposure_percent"] = self.low_ttc_exposure
        if self.measure_trajectory_jerk:
            metric_tensors["trajectory_jerk_rms_m_per_s3"] = self.trajectory_jerk_rms
        metric_samples = {
            name: values.detach().cpu().float() for name, values in metric_tensors.items()
        }
        rows = []
        for model_index, label in enumerate(self.legends):
            for simulation_index in range(self.parameters.num_vmas_envs):
                row = {
                    "model_index": model_index,
                    "label": label,
                    "model_path": os.path.abspath(self.model_paths[model_index]),
                    "checkpoint": self.selected_checkpoint_prefixes[model_index],
                    "runtime_backend": self.resolved_model_backends[model_index],
                    "simulation_index": simulation_index,
                }
                for name, values in metric_samples.items():
                    sample = values[model_index, simulation_index].item()
                    row[name] = sample if math.isfinite(sample) else None
                rows.append(row)

        csv_path = output_dir / "metrics_runs.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        aggregate = []
        for model_index, label in enumerate(self.legends):
            metrics = {}
            for name, values in metric_samples.items():
                samples = values[model_index]
                valid_samples = samples[torch.isfinite(samples)]
                metric = dict.fromkeys(("mean", "std", "min", "max"))
                if valid_samples.numel():
                    metric.update(
                        mean=valid_samples.mean().item(),
                        std=valid_samples.std(unbiased=False).item(),
                        min=valid_samples.min().item(),
                        max=valid_samples.max().item(),
                    )
                if valid_samples.numel() != samples.numel():
                    metric["num_valid_simulations"] = valid_samples.numel()
                metrics[name] = metric
            aggregate.append(
                {
                    "model_index": model_index,
                    "label": label,
                    "model_path": os.path.abspath(self.model_paths[model_index]),
                    "checkpoint": self.selected_checkpoint_prefixes[model_index],
                    "runtime": self.runtime_provenance[model_index],
                    "runtime_backend": self.resolved_model_backends[model_index],
                    "metrics": metrics,
                }
            )
        result = {
            "metric_source": "utilities.evaluation_base.Evaluation",
            "protocol": {
                "scenario": self.scenario_type,
                "num_agents": self.num_agents,
                "simulation_steps": self.simulation_steps,
                "num_simulations_per_model": self.parameters.num_vmas_envs,
                "evaluation_seed": self.evaluation_seed,
                "seed_application": "after_model_construction_before_rollout",
                "deterministic_actions": self.deterministic_actions,
                "observation_noise_override": self.observation_noise,
                "reuse_cached_rollouts": self.reuse_cached_rollouts,
                "scene_assets": scene_asset_record(self.scenario_type),
            },
            "models": aggregate,
        }
        if self.ttc_threshold_seconds is not None:
            result["protocol"]["ttc_threshold_seconds"] = self.ttc_threshold_seconds
        if self.measure_throughput:
            result["protocol"]["throughput_definition"] = (
                "Successful route-exit arrivals / actual recorded environment seconds; "
                "collision and entry resets excluded; null for environments containing loop routes"
            )
        json_path = output_dir / "metrics_summary.json"
        with json_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
        print(colored(f"[INFO] Metrics saved: {json_path}", "blue"))

    def compute_performance_metrics(
        self, is_remove_max_min: bool = False, is_relative_values: bool = True
    ):
        """
        This function computes the three performance metrices related to safety, lane following, and traffic efficienty.
        """
        if is_relative_values:
            # Use relative values
            if self.measure_centerline_deviation:
                self.distance_ref_average = (
                    self.distance_ref_average / self.agent_width * 100
                )
            self.average_speed = self.average_speed / self.max_speed * 100

        self.collision_rate_with_agents = self.collision_rate_with_agents * 100
        self.collision_rate_with_lanelets = self.collision_rate_with_lanelets * 100

        self.collision_rate_sum = (
            self.collision_rate_with_agents[:] + self.collision_rate_with_lanelets[:]
        )

        # Collision rate [%]
        self.CR_AA_avg = self.collision_rate_with_agents.mean(dim=-1)
        self.CR_AL_avg = self.collision_rate_with_lanelets.mean(dim=-1)
        self.CR_total_avg = self.collision_rate_sum.mean(dim=-1)

        # Relative centerline deviation [%]
        if self.measure_centerline_deviation:
            self.CD_avg = self.distance_ref_average.mean(dim=-1)

        # Relative average speed [%]
        self.AS_avg = self.average_speed.mean(dim=-1)

        self.SM_avg = self.smoothness.mean(dim=-1)
        self.SM_lon_avg = self.smoothness_lon.mean(dim=-1)
        self.SM_lat_avg = self.smoothness_lat.mean(dim=-1)

        penalty_eff = getattr(self, "collision_efficiency_penalty", 0.0)
        if penalty_eff != 0.0:
            penalty_tensor_eff = torch.zeros_like(self.average_speed)
            has_collision_env = self.collision_rate_sum > 0
            penalty_tensor_eff[has_collision_env] = (
                penalty_eff * self.collision_rate_sum[has_collision_env]
            )
            self.average_speed_penalized = self.average_speed - penalty_tensor_eff
            self.AS_penalized_avg = self.average_speed_penalized.mean(dim=-1)
        else:
            self.average_speed_penalized = self.average_speed
            self.AS_penalized_avg = self.AS_avg

        penalty_sm = getattr(self, "collision_smoothness_penalty", 0.0)
        beta = self.smoothness_beta
        if penalty_sm != 0.0:
            penalty_tensor_sm = torch.zeros_like(self.smoothness)
            has_collision_env = self.collision_rate_sum > 0
            penalty_tensor_sm[has_collision_env] = (
                penalty_sm * self.collision_rate_sum[has_collision_env]
            )
            self.smoothness_lon_penalized = self.smoothness_lon + penalty_tensor_sm
            self.smoothness_lat_penalized = self.smoothness_lat + penalty_tensor_sm
            self.SM_lon_penalized_avg = self.smoothness_lon_penalized.mean(dim=-1)
            self.SM_lat_penalized_avg = self.smoothness_lat_penalized.mean(dim=-1)
        else:
            self.smoothness_lon_penalized = self.smoothness_lon
            self.smoothness_lat_penalized = self.smoothness_lat
            self.SM_lon_penalized_avg = self.SM_lon_avg
            self.SM_lat_penalized_avg = self.SM_lat_avg

        self.smoothness_penalized = (
            beta * self.smoothness_lon_penalized
            + (1.0 - beta) * self.smoothness_lat_penalized
        )
        self.SM_penalized_avg = self.smoothness_penalized.mean(dim=-1)

        # Compute composite score
        def reciprocal_or_zero(value):
            return torch.where(value.abs() > 1e-8, value.reciprocal(), 0.0)

        if self.measure_centerline_deviation:
            w1 = reciprocal_or_zero(self.CR_total_avg.mean())
            w2 = reciprocal_or_zero(self.CD_avg.mean())
            w3 = reciprocal_or_zero(self.AS_penalized_avg.mean())
            self.composite_score = (
                -w1 * self.CR_total_avg - w2 * self.CD_avg + w3 * self.AS_penalized_avg
            )
            print(f"composite_score: {self.composite_score}")

        self._log()

    def _format_low_ttc_log(self):
        return self._format_metric_log(
            f"Low-TTC exposure [%] (TTC < {self.ttc_threshold_seconds:g} s)",
            self.low_ttc_exposure,
        )

    @staticmethod
    def _format_metric_log(label, data):
        samples = [row[np.isfinite(row)] for row in data.detach().cpu().numpy()]
        stats = []
        for name, reducer in (
            ("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)
        ):
            formatted = ", ".join(
                f"{reducer(row):.2f}" if row.size else "N/A" for row in samples
            )
            stats.append(f"{name}={formatted}")
        return f"[LOG] {label}: " + ", ".join(stats)

    def _log(self):
        CR_AA_std = self.collision_rate_with_agents.std(dim=-1, unbiased=False)
        CR_AA_min = self.collision_rate_with_agents.min(dim=-1).values
        CR_AA_max = self.collision_rate_with_agents.max(dim=-1).values
        CR_AL_std = self.collision_rate_with_lanelets.std(dim=-1, unbiased=False)
        CR_AL_min = self.collision_rate_with_lanelets.min(dim=-1).values
        CR_AL_max = self.collision_rate_with_lanelets.max(dim=-1).values
        CR_total_std = self.collision_rate_sum.std(dim=-1, unbiased=False)
        CR_total_min = self.collision_rate_sum.min(dim=-1).values
        CR_total_max = self.collision_rate_sum.max(dim=-1).values

        AS_std = self.average_speed.std(dim=-1, unbiased=False)
        AS_min = self.average_speed.min(dim=-1).values
        AS_max = self.average_speed.max(dim=-1).values
        AS_penalized_std = self.average_speed_penalized.std(dim=-1, unbiased=False)

        SM_std = self.smoothness.std(dim=-1, unbiased=False)
        SM_min = self.smoothness.min(dim=-1).values
        SM_max = self.smoothness.max(dim=-1).values
        SM_penalized_std = self.smoothness_penalized.std(dim=-1, unbiased=False)
        SM_lon_std = self.smoothness_lon.std(dim=-1, unbiased=False)
        SM_lon_min = self.smoothness_lon.min(dim=-1).values
        SM_lon_max = self.smoothness_lon.max(dim=-1).values
        SM_lon_penalized_std = self.smoothness_lon_penalized.std(
            dim=-1, unbiased=False
        )
        SM_lat_std = self.smoothness_lat.std(dim=-1, unbiased=False)
        SM_lat_min = self.smoothness_lat.min(dim=-1).values
        SM_lat_max = self.smoothness_lat.max(dim=-1).values
        SM_lat_penalized_std = self.smoothness_lat_penalized.std(
            dim=-1, unbiased=False
        )

        log_CR_AA = (
            "[LOG] Agent-agent collision rate [%]: "
            f"mean={self.format_array(self.CR_AA_avg.numpy())}, "
            f"std={self.format_array(CR_AA_std.numpy())}, "
            f"min={self.format_array(CR_AA_min.numpy())}, "
            f"max={self.format_array(CR_AA_max.numpy())}"
        )
        log_CR_AL = (
            "[LOG] Agent-lanelet collision rate [%]: "
            f"mean={self.format_array(self.CR_AL_avg.numpy())}, "
            f"std={self.format_array(CR_AL_std.numpy())}, "
            f"min={self.format_array(CR_AL_min.numpy())}, "
            f"max={self.format_array(CR_AL_max.numpy())}"
        )
        log_CR_total = (
            "[LOG] Total collision rate [%]: "
            f"mean={self.format_array(self.CR_total_avg.numpy())}, "
            f"std={self.format_array(CR_total_std.numpy())}, "
            f"min={self.format_array(CR_total_min.numpy())}, "
            f"max={self.format_array(CR_total_max.numpy())}"
        )
        log_CD = None
        if self.measure_centerline_deviation:
            log_CD = self._format_metric_log(
                "Relative centerline deviation [%]", self.distance_ref_average
            )
        log_AS = (
            "[LOG] Relative average speed [%]: "
            f"mean={self.format_array(self.AS_avg.numpy())}, "
            f"std={self.format_array(AS_std.numpy())}, "
            f"min={self.format_array(AS_min.numpy())}, "
            f"max={self.format_array(AS_max.numpy())}"
        )
        log_AS_penalized = (
            "[LOG] Relative average speed with collision penalty [%]: "
            f"mean={self.format_array(self.AS_penalized_avg.numpy())}, "
            f"std={self.format_array(AS_penalized_std.numpy())}"
        )
        log_SM = (
            "[LOG] Smoothness [%]: "
            f"mean={self.format_array(self.SM_avg.numpy())}, "
            f"std={self.format_array(SM_std.numpy())}, "
            f"min={self.format_array(SM_min.numpy())}, "
            f"max={self.format_array(SM_max.numpy())}"
        )

        log_SM_penalized = (
            "[LOG] Smoothness with collision penalty [%]: "
            f"mean={self.format_array(self.SM_penalized_avg.numpy())}, "
            f"std={self.format_array(SM_penalized_std.numpy())}"
        )

        log_SM_lon = (
            "[LOG] Smoothness longitudinal [%]: "
            f"mean={self.format_array(self.SM_lon_avg.numpy())}, "
            f"std={self.format_array(SM_lon_std.numpy())}, "
            f"min={self.format_array(SM_lon_min.numpy())}, "
            f"max={self.format_array(SM_lon_max.numpy())}"
        )

        log_SM_lon_penalized = (
            "[LOG] Smoothness longitudinal with collision penalty [%]: "
            f"mean={self.format_array(self.SM_lon_penalized_avg.numpy())}, "
            f"std={self.format_array(SM_lon_penalized_std.numpy())}"
        )

        log_SM_lat = (
            "[LOG] Smoothness lateral [%]: "
            f"mean={self.format_array(self.SM_lat_avg.numpy())}, "
            f"std={self.format_array(SM_lat_std.numpy())}, "
            f"min={self.format_array(SM_lat_min.numpy())}, "
            f"max={self.format_array(SM_lat_max.numpy())}"
        )

        log_SM_lat_penalized = (
            "[LOG] Smoothness lateral with collision penalty [%]: "
            f"mean={self.format_array(self.SM_lat_penalized_avg.numpy())}, "
            f"std={self.format_array(SM_lat_penalized_std.numpy())}"
        )

        log_CS = None
        if self.measure_centerline_deviation:
            log_CS = (
                f"[LOG] Composite scores: {self.format_array(self.composite_score.numpy())}"
            )
        if hasattr(self, "policy_inference_total_s") and torch.isfinite(
            self.policy_inference_total_s
        ).any():
            log_policy_time = (
                "[LOG] Policy inference time only: "
                f"total_s={self.format_array_precision(self.policy_inference_total_s.numpy(), 6)}, "
                f"calls={self.format_array_precision(self.policy_inference_num_calls.numpy(), 0)}, "
                f"ms_per_call_mean={self.format_array_precision(self.policy_inference_ms_per_call.numpy(), 4)}, "
                f"ms_per_call_std={self.format_array_precision(self.policy_inference_ms_per_call_std.numpy(), 4)}, "
                f"ms_per_call_p95={self.format_array_precision(self.policy_inference_ms_per_call_p95.numpy(), 4)}, "
                "us_per_agent_call="
                f"{self.format_array_precision(self.policy_inference_us_per_agent_call.numpy(), 4)}"
            )
        else:
            log_policy_time = (
                "[LOG] Policy inference time only: not measured "
                "(simulation outputs were loaded from cache or timing was disabled)"
            )

        cprint(log_CR_total, "black")
        cprint(log_CR_AA, "black")
        cprint(log_CR_AL, "black")
        log_TTC = None
        if self.ttc_threshold_seconds is not None:
            log_TTC = self._format_low_ttc_log()
            cprint(log_TTC, "black")
        if log_CD is not None:
            cprint(log_CD, "black")
        log_throughput = None
        if self.measure_throughput:
            log_throughput = self._format_metric_log(
                "Vehicle throughput [vehicles/s]", self.vehicle_throughput
            )
            cprint(log_throughput, "black")
        cprint(log_AS, "black")
        cprint(log_AS_penalized, "black")
        log_jerk = None
        if self.measure_trajectory_jerk:
            log_jerk = self._format_metric_log(
                "Trajectory jerk RMS [m/s^3]", self.trajectory_jerk_rms
            )
            cprint(log_jerk, "black")
        cprint(log_SM, "black")
        cprint(log_SM_penalized, "black")
        cprint(log_SM_lon, "black")
        cprint(log_SM_lon_penalized, "black")
        cprint(log_SM_lat, "black")
        cprint(log_SM_lat_penalized, "black")
        cprint(log_policy_time, "black")
        if log_CS is not None:
            cprint(log_CS)

        # Save the evaluation results to a txt file
        with open(self.where_to_save_logging, "a") as file:
            file.write(f"Scenario: {self.parameters.scenario_type}\n")
            file.write(f"{log_CR_AA}\n")
            file.write(f"{log_CR_AL}\n")
            file.write(f"{log_CR_total}\n")
            if log_TTC is not None:
                file.write(f"{log_TTC}\n")
            if log_CD is not None:
                file.write(f"{log_CD}\n")
            if log_throughput is not None:
                file.write(f"{log_throughput}\n")
            file.write(f"{log_AS}\n")
            file.write(f"{log_AS_penalized}\n")
            if log_jerk is not None:
                file.write(f"{log_jerk}\n")
            file.write(f"{log_SM}\n")
            file.write(f"{log_SM_penalized}\n")
            file.write(f"{log_SM_lon}\n")
            file.write(f"{log_SM_lon_penalized}\n")
            file.write(f"{log_SM_lat}\n")
            file.write(f"{log_SM_lat_penalized}\n")
            file.write(f"{log_policy_time}\n")
            if log_CS is not None:
                file.write(f"{log_CS}\n")
            file.write("=========================================")
            file.write("\n")

    @staticmethod
    def remove_max_min(tensor):
        """
        Remove the maximum and minimum values from each row of the tensor.

        Args:
            tensor: A 2D tensor with shape [a, b]

        Returns:
            A 2D tensor with the max and min values removed from each row.
        """
        # Find the indices of the max and min in each row
        max_vals, max_indices = torch.max(tensor, dim=1, keepdim=True)
        min_vals, min_indices = torch.min(tensor, dim=1, keepdim=True)

        # Deal with the case in which one whole row has the same value
        is_row_same_value = max_indices == min_indices
        is_row_different_values = max_indices != min_indices

        row_same_value, _ = torch.where(is_row_same_value)
        row_different_values, _ = torch.where(is_row_different_values)

        # Replace max and min values with inf and -inf
        tensor[row_same_value.unsqueeze(-1), 0] = float("inf")
        tensor[row_same_value.unsqueeze(-1), 1] = float("-inf")

        tensor[
            row_different_values.unsqueeze(-1),
            max_indices[is_row_different_values].unsqueeze(-1),
        ] = float("inf")
        tensor[
            row_different_values.unsqueeze(-1),
            min_indices[is_row_different_values].unsqueeze(-1),
        ] = float("-inf")

        # Remove the inf and -inf values
        mask = (tensor != float("inf")) & (tensor != float("-inf"))
        filtered_tensor = tensor[mask].view(tensor.size(0), -1)

        return filtered_tensor

    # Function to add custom median markers
    @staticmethod
    def custom_violinplot_color(parts, color_face, color_lines, alpha):
        for pc in parts["bodies"]:
            pc.set_facecolor(color_face)
            pc.set_edgecolor(color_face)
            pc.set_alpha(alpha)

        parts["cmedians"].set_colors(color_lines)
        parts["cmedians"].set_alpha(alpha)
        parts["cmaxes"].set_colors(color_lines)
        parts["cmaxes"].set_alpha(alpha)
        parts["cmins"].set_colors(color_lines)
        parts["cmins"].set_alpha(alpha)
        parts["cbars"].set_colors(color_lines)
        parts["cbars"].set_alpha(alpha)

    @staticmethod
    def format_array(arr):
        return ", ".join([f"{x:.2f}" for x in arr])

    @staticmethod
    def format_array_precision(arr, precision):
        return ", ".join([f"{x:.{precision}f}" for x in arr])

    @staticmethod
    def min_max_normalize(tensor: torch.Tensor, **kwargs):
        """
        This function min-max normalize the given tensor.
        """
        min_val = kwargs.pop("min", tensor.min())
        max_val = kwargs.pop("max", tensor.max())
        return (tensor - min_val) / (max_val - min_val)
