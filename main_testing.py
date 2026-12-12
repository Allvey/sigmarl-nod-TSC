# Copyright (c) 2024, Chair of Embedded Software (Informatik 11) - RWTH Aachen University.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from utilities.helper_training import Parameters, SaveData
import argparse
import torch
import os
from pathlib import Path
import subprocess
import sys
from torchrl.envs.utils import ExplorationType, set_exploration_type

from vmas.simulator.utils import save_video
import json

from utilities.mappo_cavs import mappo_cavs

from utilities.constants import SCENARIOS
from utilities.nod_marl.visualization import RecurrentValueOverlay, opinion_alpha_lines
from utilities.testing_rule_policy import TestingRulePolicy, assign_rule_vehicles
from utilities.testing_rule_coordinator import CONTROLLER_VERSION
from utilities.testing_evaluation import rule_run_name, summarize_rule_run
from utilities.sota_evaluation import select_best_checkpoint
from utilities.testing_baseline import configure_sigmarl_visualization, restore_original_actor_distribution
from utilities.testing_action_envelope import TestingActionEnvelopePolicy, ENVELOPE_VERSION, OPINION_ENVELOPE_VERSION
from utilities.envelope_prediction_audit import EnvelopePredictionAudit, AUDIT_VERSION, _safe_json

parser = argparse.ArgumentParser(description="Visualize NOD, task-only PPO or SigmaRL in one or more scenarios.")
parser.add_argument("--method", choices=("nod", "ppo", "sigmarl"), default="nod")
parser.add_argument("--model-path", help="Override the selected method's fixed checkpoint directory.")
parser.add_argument("--checkpoint", choices=("best", "final"), default="best",
                    help="Select highest-reward or final weights; default: best.")
parser.add_argument("--env-seed", type=int, default=101,
                    help="Rollout/environment seed; default matches paper evaluation (101).")
parser.add_argument("--rule-assignment-seed", type=int, default=123,
                    help="Changes rule-profile assignment only, not environment randomness.")
scenario_options = parser.add_mutually_exclusive_group()
scenario_options.add_argument("--scenario", choices=sorted(SCENARIOS), default="intersection_2")
scenario_options.add_argument("--scenarios", choices=sorted(SCENARIOS), nargs="+",
                              help="Visualize each scenario sequentially in separate processes.")
parser.add_argument("--rule-fraction", type=float, default=0., help="Rule-controlled fraction; default 0 means all Actor vehicles.")
parser.add_argument("--stochastic-actions", action="store_true", help="Sample actions instead of the default deterministic policy.")
parser.add_argument("--max-steps", type=int, default=1200)
parser.add_argument("--no-video", action="store_true")
parser.add_argument("--no-speed-print", action="store_true")
parser.add_argument("--no-realtime", action="store_true")
parser.add_argument("--action-envelope", action="store_true",
                    help="Testing only: correct A1 after the original policy; default rho=0.")
parser.add_argument("--audit-envelopes", action="store_true",
                    help="Read-only post-rollout forecast/execution comparison for all visible pairs.")
opinion_options = parser.add_mutually_exclusive_group()
opinion_options.add_argument("--envelope-opinion", action="store_true",
                             help="Use cached local NOD opinions for conditional neighbor hypotheses.")
opinion_options.add_argument("--envelope-rho", type=float,
                             help="Diagnostic fixed neighbor cooperation assumption in [0,1].")
parser.add_argument("--envelope-horizon", type=float, default=1.)
parser.add_argument("--envelope-speed-count", type=int, default=21)
parser.add_argument("--envelope-steering-count", type=int, default=41)
args = parser.parse_args()
if args.audit_envelopes and args.action_envelope:
    parser.error("--audit-envelopes compares the unfiltered policy; omit --action-envelope")
if (args.envelope_opinion or args.envelope_rho is not None) and not args.action_envelope:
    parser.error("Opinion options require --action-envelope")
if args.envelope_rho is not None and not 0 <= args.envelope_rho <= 1:
    parser.error("--envelope-rho must be finite and in [0,1]")
if args.envelope_opinion and args.method != 'nod':
    parser.error("--envelope-opinion requires --method nod")
if args.model_path is None:
    args.model_path = {
        "sigmarl": "checkpoints/sigmarl_original/config_v1_2_0/",
        "nod": "checkpoints/nod_error_scale_repeat/seed5080868027432654403/02_control/",
        "ppo": "checkpoints/ppo_sigmarl160_distance/seed5080868027432654403/",
    }[args.method]
if args.max_steps < 2:
    parser.error("--max-steps must be at least 2")
if args.env_seed is not None and args.env_seed < 0:
    parser.error("--env-seed must be non-negative")
if args.rule_assignment_seed < 0:
    parser.error("--rule-assignment-seed must be non-negative")
if not 0 <= args.rule_fraction <= 1:
    parser.error("--rule-fraction must be between 0 and 1")
if args.action_envelope and args.rule_fraction == 1:
    parser.error("--action-envelope requires A1 to be Actor-controlled (--rule-fraction < 1)")
if not 0 < args.envelope_horizon < float('inf'):
    parser.error("--envelope-horizon must be finite and positive")
if any(count < 3 or count % 2 != 1 for count in
       (args.envelope_speed_count, args.envelope_steering_count)):
    parser.error("Envelope grid counts must be odd and >= 3")
if args.scenarios:
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("--scenarios must not contain duplicates")
    for scenario in args.scenarios:
        command = [sys.executable, str(Path(__file__).resolve()),
                   "--method", args.method, "--model-path", args.model_path, "--scenario", scenario,
                   "--checkpoint", args.checkpoint,
                   "--max-steps", str(args.max_steps), "--rule-fraction", str(args.rule_fraction),
                   "--rule-assignment-seed", str(args.rule_assignment_seed)]
        if args.env_seed is not None:
            command += ["--env-seed", str(args.env_seed)]
        command += ["--envelope-horizon", str(args.envelope_horizon),
                    "--envelope-speed-count", str(args.envelope_speed_count),
                    "--envelope-steering-count", str(args.envelope_steering_count)]
        if args.envelope_rho is not None:
            command += ['--envelope-rho', str(args.envelope_rho)]
        for flag in ("no_video", "no_speed_print", "no_realtime", "stochastic_actions", "action_envelope", "envelope_opinion", "audit_envelopes"):
            if getattr(args, flag):
                command.append("--" + flag.replace("_", "-"))
        print(f"[Visualization] {scenario}", flush=True)
        subprocess.run(command, check=True)
    raise SystemExit(0)

path = os.path.join(args.model_path, "")

# 比例模式：8辆车、比例0.5时分配4辆规则车；车辆1留给Actor观察NOD。
# 设为None则使用下方的手动映射；0表示全部Actor，1需要把保留索引设为None。
rule_fraction = args.rule_fraction
rule_profile_weights = {"yielding": 0.25, "moderate": 0.5, "non_yielding": 0.25}
rule_assignment_seed = args.rule_assignment_seed  # 仅用于控制类型分配，不改变环境随机种子。
reserved_actor_index = 0 if rule_fraction < 1 else None  # 0-based；全规则模式不保留Actor。
manual_rule_vehicles = {1: "moderate"}  # 仅在rule_fraction=None时使用。
rule_cruise_speed = 1.0  # m/s，所有类型共用，转弯时适度减速。
rule_lateral_accel_limit = 1.8  # 弯道限速参数；原值0.6。路径控制和预约预测共用。
rule_non_yielding_emergency_ttc = 0.45  # s；非避让车辆仅在碰撞迫近时紧急制动。

try:
    if args.checkpoint == "final":
        checkpoint_prefix = "final"
        path_to_json_file = Path(path) / "final_data.json"
        for filename in ("final_data.json", "final_policy.pth"):
            if not (Path(path) / filename).is_file():
                raise FileNotFoundError(f"Missing final checkpoint file: {Path(path) / filename}")
    else:
        _, path_to_json_file, checkpoint_prefix = select_best_checkpoint(Path(path))
    # Load parameters from the saved json file
    with open(path_to_json_file, "r") as file:
        data = json.load(file)
        saved_data = SaveData.from_dict(data)
        parameters = saved_data.parameters
        if args.method == "ppo" and (parameters.is_using_nod_opinion
                or parameters.is_using_nod_actor or parameters.is_using_safety_value_shadow
                or parameters.is_using_safety_constraint or parameters.is_using_safety_critic
                or parameters.is_using_deadlock_critic or parameters.is_using_prioritized_marl
                or parameters.safety_control_mode != "legacy_q"):
            parser.error("--method ppo expects a task-only checkpoint")
        if args.method == "sigmarl":
            configure_sigmarl_visualization(parameters, data.get("parameters", data))
        # Moved checkpoint folders must not load models from the old JSON path.
        parameters.where_to_save = os.path.join(path, "")

        # Adjust parameters
        # Safety-only rollout, including when loading older training JSON files.
        parameters.is_using_deadlock_critic = False
        parameters.is_testing_mode = True
        parameters.is_real_time_rendering = not args.no_realtime
        parameters.is_save_eval_results = False
        parameters.is_load_model = True
        parameters.is_continue_train = False
        parameters.is_load_final_model = args.checkpoint == "final"
        parameters.is_load_out_td = False
        parameters.is_add_noise = False
        if args.env_seed is not None:
            parameters.seed = args.env_seed
        parameters.max_steps = args.max_steps  # 1200 -> 1 min
        if parameters.is_load_out_td:
            parameters.num_vmas_envs = 32
        else:
            parameters.num_vmas_envs = 1

        parameters.scenario_type = args.scenario
        parameters.n_agents = SCENARIOS[parameters.scenario_type]["n_agents"]
        rule_vehicles = (assign_rule_vehicles(
            parameters.n_agents, rule_fraction, rule_profile_weights,
            seed=rule_assignment_seed, actor_index=reserved_actor_index)
            if rule_fraction is not None else dict(manual_rule_vehicles))
        if not rule_vehicles:
            test_output = os.path.join(path, "visualization", parameters.scenario_type,
                                       f"envseed{parameters.seed}_{checkpoint_prefix}"
                                       + ("_stochastic" if args.stochastic_actions else ""))
        elif rule_fraction is None:
            test_output = os.path.join(path, "rule_vehicle_visualization", CONTROLLER_VERSION) if rule_vehicles else path
        else:
            run_name = rule_run_name(
                parameters.scenario_type,
                rule_fraction,
                rule_profile_weights,
                assignment_seed=rule_assignment_seed,
                environment_seed=parameters.seed,
                actor_index=reserved_actor_index,
                controller_version=CONTROLLER_VERSION,
            )
            test_output = os.path.join(path, "rule_vehicle_visualization", run_name)
        if args.action_envelope:
            if args.envelope_opinion or args.envelope_rho is not None:
                mode = 'online' if args.envelope_opinion else f'rho{args.envelope_rho:g}'.replace('.', 'p')
                test_output = os.path.join(test_output, OPINION_ENVELOPE_VERSION, mode)
            else:
                test_output = os.path.join(test_output, ENVELOPE_VERSION)
        if args.audit_envelopes:
            test_output = os.path.join(test_output, AUDIT_VERSION)
        displayed_roles = {i + 1: profile for i, profile in rule_vehicles.items()}
        print(f"[Rule vehicles] {len(rule_vehicles)}/{parameters.n_agents} "
              f"({len(rule_vehicles) / parameters.n_agents:.1%}): "
              f"{displayed_roles}")
        print(f"[Test output] {os.path.abspath(test_output)}")

        parameters.is_save_simulation_video = not args.no_video
        parameters.is_visualize_short_term_path = False
        parameters.is_visualize_lane_boundary = False
        parameters.is_visualize_extra_info = True
        parameters.is_visualize_observed_neighbors = False
        # 固定展示邻居的智能体索引（0-based）。可按需修改。
        parameters.visualize_observed_neighbors_agent_index = 0
        # 显示该车对可见邻居的 z 和训练规则 alpha；0 对应画面中的车辆 1。
        # The old training alpha is unrelated to the fixed-rho filter. Use the
        # new panel here to avoid both visual overlap and a misleading legend.
        parameters.is_visualize_nod_alpha = args.method == "nod" and not args.action_envelope
        parameters.is_visualize_agent_id = True
        # 关闭“未来三个位置点”可视化
        parameters.is_visualize_future_three_points = False
        parameters.is_visualize_agent_trajectory = True
        parameters.agent_trajectory_len = 25
        # 放慢测试渲染速度，便于观察（倍数：>1 越慢）。
        parameters.render_pause_scale = 1.0
        parameters.is_print_agent_speed = not args.no_speed_print
        parameters.print_speed_interval = 1
        parameters.is_save_agent_speed = True
        parameters.agent_speed_log_path = os.path.join(test_output, "agent_speeds.csv")
        parameters.agent_speed_log_interval = 1
        parameters.testing_envelope_audit = args.audit_envelopes
        env, policy, priority_module, parameters = mappo_cavs(parameters=parameters)
        if args.method == "sigmarl":
            restore_original_actor_distribution(policy)
        if args.env_seed is not None:
            env.set_seed(args.env_seed)
        rule_policy = None
        if rule_vehicles:
            policy = TestingRulePolicy(policy, env.scenario, rule_vehicles,
                                       cruise_speed=rule_cruise_speed,
                                       lateral_accel_limit=rule_lateral_accel_limit,
                                       non_yielding_emergency_ttc=rule_non_yielding_emergency_ttc)
            rule_policy = policy

        os.makedirs(test_output, exist_ok=True)
        prediction_audit = (EnvelopePredictionAudit.from_scenario(
            env.scenario, test_output, horizon=args.envelope_horizon) if args.audit_envelopes else None)
        envelope_policy = None
        if args.action_envelope:
            envelope_policy = TestingActionEnvelopePolicy(
                policy, env.scenario, test_output, priority_module=priority_module,
                horizon=args.envelope_horizon, speed_count=args.envelope_speed_count,
                steering_count=args.envelope_steering_count,
                opinion=args.envelope_opinion, fixed_rho=args.envelope_rho)
            policy = envelope_policy
            # AP must finish before filtering. The wrapper owns the original AP
            # call so rollout cannot filter intermediate policy calls N times.
            priority_module = None
            env.scenario.testing_action_envelope = envelope_policy
            print(f"[Action envelope] A1 only; {envelope_policy.cooperation_mode}; "
                  "orange=nominal, blue=observed-model pass, cyan=assumes yielding, red=recovery")
        with open(os.path.join(test_output, "test_setup.json"), "w") as setup_file:
            json.dump(dict(method=args.method, scenario=parameters.scenario_type, n_agents=parameters.n_agents,
                           environment_backend="current_shared_visualization",
                           model_path=os.path.abspath(path), checkpoint=checkpoint_prefix,
                           environment_seed=parameters.seed, max_steps=parameters.max_steps,
                           rule_fraction=rule_fraction, rule_vehicles=rule_vehicles,
                           deterministic_actions=not args.stochastic_actions,
                           action_envelope=envelope_policy.settings() if envelope_policy else None,
                           prediction_audit=_safe_json(prediction_audit.settings()) if prediction_audit else None,
                           observation_noise=parameters.is_add_noise,
                           lane_collision_margin=SCENARIOS[parameters.scenario_type].get("lane_collision_margin", 0.),
                           road_safety_geometry=parameters.road_safety_geometry,
                           safety_road_scale=parameters.safety_road_scale,
                           road_collision_mode=('physical_union' if parameters.road_safety_geometry == 'physical'
                               else SCENARIOS[parameters.scenario_type].get("road_collision_mode", "reference_lane"))),
                      setup_file, indent=2)
        if rule_fraction is not None or rule_vehicles:
            with open(os.path.join(test_output, "rule_setup.json"), "w") as setup_file:
                json.dump(dict(scenario=parameters.scenario_type, vehicles=rule_vehicles,
                               mode="fraction" if rule_fraction is not None else "manual",
                               requested_fraction=rule_fraction,
                               actual_fraction=len(rule_vehicles) / parameters.n_agents,
                               profile_weights=rule_profile_weights if rule_fraction is not None else None,
                               profile_counts={name: list(rule_vehicles.values()).count(name)
                                               for name in rule_profile_weights} if rule_fraction is not None else None,
                               assignment_seed=rule_assignment_seed if rule_fraction is not None else None,
                               reserved_actor_index=reserved_actor_index if rule_fraction is not None else None,
                               controller_version=CONTROLLER_VERSION,
                               cruise_speed=rule_cruise_speed, lateral_accel_limit=rule_lateral_accel_limit,
                               non_yielding_emergency_ttc=rule_non_yielding_emergency_ttc,
                               seed=parameters.seed,
                               checkpoint="final" if parameters.is_load_final_model else parameters.model_name),
                          setup_file, indent=2)
        speed_log_f = None
        if getattr(parameters, "is_save_agent_speed", False):
            speed_log_path = getattr(
                parameters, "agent_speed_log_path", None
            ) or os.path.join(path, "agent_speeds.csv")
            speed_log_f = open(speed_log_path, "w", encoding="utf-8", buffering=1)
            speed_log_f.write(
                "step,t_sec,"
                + ",".join([f"agent_{i+1}_speed" for i in range(parameters.n_agents)])
                + "\n"
            )

        recurrent_overlay = RecurrentValueOverlay()

        def render_and_log(env, td):
            step_val = None
            if (
                getattr(env, "scenario", None) is not None
                and hasattr(env.scenario, "timer")
                and hasattr(env.scenario.timer, "step")
            ):
                step_val = env.scenario.timer.step[0]
                step_val = (
                    int(step_val.item())
                    if isinstance(step_val, torch.Tensor)
                    else int(step_val)
                )
            try:
                if getattr(parameters, "is_print_agent_speed", False):
                    interval = int(getattr(parameters, "print_speed_interval", 1))
                    interval = max(1, interval)

                    should_print = (step_val is None) or (step_val % interval == 0)
                    if should_print:
                        vel = td.get(("agents", "info", "vel"), default=None)
                        if vel is None and getattr(env, "scenario", None) is not None:
                            vel = torch.stack(
                                [a.state.vel for a in env.scenario.world.agents], dim=1
                            )
                        if isinstance(vel, torch.Tensor):
                            vel_env = vel[0] if vel.dim() == 3 else vel
                            speed = vel_env.norm(dim=-1)
                            ego_i = int(
                                getattr(
                                    parameters,
                                    "visualize_observed_neighbors_agent_index",
                                    0,
                                )
                            )
                            ego_i = max(0, min(int(speed.shape[0]) - 1, ego_i))
                            t_sec = (
                                float(step_val) * float(parameters.dt)
                                if step_val is not None
                                else None
                            )
                            if t_sec is None:
                                prefix = "[Speed]"
                            else:
                                prefix = f"[Speed] n={step_val}, t={t_sec:.2f}s"
                            print(
                                f"{prefix}, ego={ego_i+1}, v={float(speed[ego_i].item()):.3f} m/s, "
                                f"mean={float(speed.mean().item()):.3f}, max={float(speed.max().item()):.3f}"
                            )
            except Exception as e:
                print(f"[Speed] Skipped speed print due to error: {e}")

            try:
                if speed_log_f is not None:
                    interval = int(getattr(parameters, "agent_speed_log_interval", 1))
                    interval = max(1, interval)

                    should_log = (step_val is None) or (step_val % interval == 0)
                    if should_log:
                        vel = td.get(("agents", "info", "vel"), default=None)
                        if vel is None and getattr(env, "scenario", None) is not None:
                            vel = torch.stack(
                                [a.state.vel for a in env.scenario.world.agents], dim=1
                            )
                        if isinstance(vel, torch.Tensor):
                            vel_env = vel[0] if vel.dim() == 3 else vel
                            speed = vel_env.norm(dim=-1)
                            t_sec = (
                                float(step_val) * float(parameters.dt)
                                if step_val is not None
                                else ""
                            )
                            step_out = step_val if step_val is not None else ""
                            speed_list = [f"{float(v.item()):.6f}" for v in speed]
                            speed_log_f.write(
                                f"{step_out},{t_sec}," + ",".join(speed_list) + "\n"
                            )
            except Exception as e:
                print(f"[SpeedLog] Skipped speed logging due to error: {e}")

            # Statistics-only multi-seed runs still use this callback for CSV
            # logging, but do not need the expensive RGB render path.
            if not parameters.is_save_simulation_video:
                return None

            if parameters.is_visualize_nod_alpha:
                # Nonstop rollout supplies the transition root (pre-action
                # context); the rendered world has already advanced one step.
                env.scenario.nod_alpha_overlay = {
                    0: opinion_alpha_lines(
                        td, getattr(env.scenario, "safety_value_manager", None),
                        agent_index=int(parameters.visualize_observed_neighbors_agent_index),
                        env_index=0,
                        recurrent_value=recurrent_overlay,
                        decision_time=(max(0, step_val - 1) * parameters.dt
                                       if step_val is not None else None))
                }
            if rule_vehicles:
                env.scenario.testing_rule_overlay = {0: rule_policy.overlay_lines(0)}
            return env.render(mode="rgb_array", visualize_when_rgb=True)

        rollout_result = None
        try:
            with torch.no_grad(), set_exploration_type(
                ExplorationType.RANDOM if args.stochastic_actions else ExplorationType.MODE
            ):
                rollout_result = env.rollout(
                    max_steps=parameters.max_steps - 1,
                    policy=policy,
                    priority_module=priority_module,
                    callback=render_and_log,
                    auto_cast_to_device=True,
                    break_when_any_done=False,
                    is_save_simulation_video=parameters.is_save_simulation_video,
                )
        finally:
            if speed_log_f is not None:
                speed_log_f.close()
            if envelope_policy is not None:
                envelope_policy.close(rollout_result[0] if isinstance(rollout_result, tuple)
                                      else rollout_result)

        # 兼容返回值：部分版本仅返回 out_td
        if isinstance(rollout_result, tuple) and len(rollout_result) == 2:
            out_td, frame_list = rollout_result
        else:
            out_td = rollout_result
            frame_list = []
        if rule_vehicles:
            rule_policy.save_diagnostics(out_td, os.path.join(test_output, 'rule_diagnostics.csv'))

            def rollout_collision_count(name, fallback):
                values = out_td.get(
                    ('next', 'agents', 'info', name), default=None
                )
                return int(values.max().item()) if isinstance(values, torch.Tensor) else fallback

            vehicle_collisions = rollout_collision_count(
                'testing_vehicle_collision_events',
                int(env.scenario.collision_counter.vehicle[0].item()),
            )
            road_collisions = rollout_collision_count(
                'testing_road_collision_events',
                int(env.scenario.collision_counter.road[0].item()),
            )
            summary = summarize_rule_run(
                test_output,
                vehicle_collisions=vehicle_collisions,
                road_collisions=road_collisions,
                dt=float(parameters.dt),
            )
            print("[Evaluation summary] " + json.dumps(summary, sort_keys=True))
        if len(frame_list) > 0:
            save_video(os.path.join(test_output, "video"), frame_list, fps=1 / parameters.dt)
        if prediction_audit is not None:
            print("[Prediction audit] Comparing cached forecasts with recorded execution...", flush=True)
            audit_summary = prediction_audit.run(out_td)
            print(f"[Prediction audit] {audit_summary['vehicle_contact_events']} vehicle-pair events; "
                  f"open {os.path.abspath(os.path.join(test_output, 'prediction_audit.html'))}")
        env.close()
except StopIteration:
    raise FileNotFoundError("No json file found.")
