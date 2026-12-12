import argparse
import json
import math
from pathlib import Path
import sys

config_file = "configs/current/config_dgppo_nod_gain1_control_finetune.json"
parser = argparse.ArgumentParser(description="Train with a selected method configuration.")
parser.add_argument("--config", help="Training configuration JSON file")
probes = parser.add_mutually_exclusive_group()
probes.add_argument("--probe-opinion-penalty", action="store_true",
                    help="Compare fixed and opinion-weighted penalties on the first rollout without updates or saves")
probes.add_argument("--probe-opinion-attention", action="store_true",
                    help="Check responsibility labels, opinion replay and action KL without updates or saves")
probes.add_argument("--probe-opinion-alpha", nargs="*", type=float, metavar="SPAN",
                    help="Scan alpha spans on the first frozen rollout (default: 0 1 2 3 4 6)")
probes.add_argument("--probe-opinion-warning", nargs="*", type=float, metavar="MARGIN",
                    help="Scan opinion warning margins on the first frozen rollout (default: 0 0.1 0.25 0.5)")
parser.add_argument("--probe-output", "--probe-alpha-output", type=Path,
                    help="Optional JSON destination for an opinion scan")
parser.add_argument("--probe-seed", "--probe-alpha-seed", type=int,
                    help="Override the rollout seed for an opinion scan")
parser.add_argument("--method", choices=("nod", "ppo", "sigmarl", "xp_marl"), default="nod",
                    help="ppo uses the local task-only trainer; SigmaRL/XP-MARL use isolated official 1.2.0")
args = parser.parse_args()
alpha_scan = args.probe_opinion_alpha is not None
warning_scan = args.probe_opinion_warning is not None
scanning = alpha_scan or warning_scan
if not scanning and (args.probe_output is not None or args.probe_seed is not None):
    parser.error("Probe output and seed options require an alpha or warning scan")
original_profiles = {
    Path("configs/baselines/sigmarl_original.json").resolve(): "sigmarl",
    Path("configs/baselines/xp_marl_original.json").resolve(): "xp_marl",
}
profile_method = original_profiles.get(Path(args.config).resolve()) if args.config else None
if profile_method and args.method not in ("nod", profile_method):
    parser.error("--method disagrees with the selected original baseline profile")
method = profile_method or args.method
if method not in {"nod", "ppo"}:
    if args.probe_opinion_penalty or args.probe_opinion_attention or scanning:
        parser.error("Opinion probes require a local NOD configuration")
    from baselines.original_sigmarl.runtime import PROJECT_ROOT, launch_worker
    config = Path(args.config or ("configs/baselines/" + method + "_original.json"))
    if not config.is_absolute():
        config = PROJECT_ROOT / config
    launch_worker(["train", "--method", method, "--config", str(config.resolve())])
    sys.exit(0)

from utilities.mappo_cavs import mappo_cavs
from utilities.helper_training import Parameters

config_file = args.config or config_file
parameters = Parameters.from_json(config_file)
if args.probe_opinion_penalty and (method != "nod" or parameters.dgppo_opinion_penalty_gain <= 0):
    parser.error("--probe-opinion-penalty requires a positive dgppo_opinion_penalty_gain")
if args.probe_opinion_attention and (method != "nod"
        or parameters.nod_evidence_gate_supervision_weight <= 0 or not parameters.dgppo_opinion_alpha):
    parser.error("--probe-opinion-attention requires responsibility supervision and opinion alpha")
alpha_spans = warning_margins = None
if scanning:
    if (method != "nod" or not parameters.training_init_checkpoint or parameters.is_testing_mode
            or parameters.is_continue_train or not parameters.is_using_nod_actor
            or parameters.safety_control_mode != "dgppo" or parameters.dgppo_task_mode != "gated"
            or not parameters.is_using_safety_constraint or parameters.dgppo_opinion_penalty_gain):
        parser.error("Opinion scans require initialization from a local gated NOD checkpoint without a penalty boost")
    if args.probe_seed is not None:
        parameters.seed = args.probe_seed
if alpha_scan:
    if not parameters.dgppo_opinion_alpha or parameters.dgppo_alpha_source != "opinion":
        parser.error("--probe-opinion-alpha requires opinion alpha")
    alpha_spans = sorted({0., parameters.dgppo_alpha_span, *(args.probe_opinion_alpha or (1., 3., 4., 6.))})
    if any(not math.isfinite(span) or not 0 <= span < parameters.dgppo_alpha
           or (parameters.dgppo_alpha + span) * parameters.dt >= 1 for span in alpha_spans):
        parser.error("Every scanned span must give 0 < alpha(z)*dt < 1 over z in [-1, 1]")
if warning_scan:
    if parameters.dgppo_opinion_alpha:
        parser.error("--probe-opinion-warning requires fixed alpha")
    warning_margins = sorted({0., *(args.probe_opinion_warning or (.1, .25, .5))})
    if any(not math.isfinite(margin) or margin < 0 for margin in warning_margins):
        parser.error("Warning margins must be finite and nonnegative")
if method == "ppo" and (any(getattr(parameters, name) for name in (
        "is_using_nod_opinion", "is_using_nod_actor", "is_using_safety_critic",
        "is_using_safety_value_shadow", "is_using_safety_constraint",
        "is_using_deadlock_critic", "is_using_prioritized_marl"))
        or parameters.safety_control_mode != "legacy_q"):
    parser.error("--method ppo requires a task-only configuration with NOD/Safety/priority disabled")
print(f"[INFO] Config: {config_file}; safety mode: {parameters.safety_control_mode}; "
      + ("first-rollout opinion scan" if scanning else f"output: {parameters.where_to_save}"))
print(f"[INFO] Task reward: {parameters.reward_profile}; "
      f"NOD={parameters.is_using_nod_opinion}; Safety Value={parameters.is_using_safety_value_shadow}")
if parameters.nod_auxiliary_training_iters is not None:
    print(f"[INFO] Auxiliary NOD updates for {parameters.nod_auxiliary_training_iters} rounds; "
          f"Safety Value fits for {parameters.n_iters} rounds")
if parameters.is_using_safety_value_shadow:
    print(f"[INFO] Value inputs={parameters.safety_value_input_mode}; "
          f"neighbor pooling={parameters.safety_value_pooling}; "
          f"Value GRU={parameters.safety_value_recurrent}")
    if parameters.safety_value_route_waypoints:
        print('[INFO] Value neighborhood: public-map waypoint candidates with validity masks')
    print(f"[INFO] Value labels={parameters.safety_value_label_mode}; "
          f"sign gap={parameters.safety_value_label_gap}")
    if parameters.safety_value_lr_min is not None:
        print(f'[INFO] Value learning rate: {parameters.safety_value_lr:g} for '
              f'{parameters.safety_value_lr_hold_rollouts} rollouts, then cosine to '
              f'{parameters.safety_value_lr_min:g} over '
              f'{parameters.safety_value_lr_decay_rollouts} rollouts, then hold the floor')
if parameters.reward_profile == "cbf_vehicle":
    print(f"[INFO] CBF reward: alpha={parameters.cbf_reward_alpha}/s; "
          f"fixed scale={parameters.cbf_reward_normalizer}m^2/s; "
          f"lookahead={parameters.cbf_reward_lookahead}s; "
          f"vehicle weight={parameters.cbf_reward_vehicle_weight}; "
          f"{parameters.vehicle_circle_count} cover circles, "
          f"buffer={parameters.vehicle_clearance_buffer}m; worst pair, observed motion")
print(f"[INFO] PPO profile: {parameters.ppo_training_profile}; epochs={parameters.num_epochs}; "
      f"lr={parameters.lr}; GAE lambda={parameters.lmbda}; clip={parameters.clip_epsilon}")
if parameters.safety_value_actor_finetune:
    value_updates = ("Safety Value refit after PPO on pre-update deterministic rollouts"
                     if parameters.safety_value_actor_refresh else "frozen Safety Value")
    alpha_mode = (f"opinion alpha: base={parameters.dgppo_alpha:g}, "
                  f"span={parameters.dgppo_alpha_span:g}, gain={parameters.dgppo_alpha_gain:g}, "
                  f"deadzone={parameters.dgppo_opinion_deadzone:g}"
                  if parameters.dgppo_opinion_alpha else f"fixed alpha={parameters.dgppo_alpha:g}")
    update_budget = parameters.safety_finetune_fixed_ppo_updates
    kl_mode = (f"fixed PPO updates per rollout={update_budget}; KL alert={parameters.safety_finetune_target_kl}"
               if update_budget else f"KL limit={parameters.safety_finetune_target_kl}")
    print(f"[INFO] Actor fine-tuning: frozen task Critic and NOD predictor; {value_updates}; "
          f"task mode={parameters.dgppo_task_mode}; "
          f"pair penalty weight={parameters.dgppo_weight if parameters.is_using_safety_constraint else 0:g}; "
          f"{alpha_mode}; {kl_mode}")
    if parameters.safety_value_actor_refresh:
        print(f"[INFO] Value refit: lr={parameters.safety_value_lr:g}; "
              f"epochs={parameters.safety_value_num_epochs}; "
              f"rollout={parameters.safety_value_num_envs} envs x {parameters.safety_value_rollout_steps} steps")
elif parameters.safety_value_frozen_checkpoint:
    print(f"[INFO] Joint training with frozen v19 Value: "
          f"{parameters.safety_barrier_warmup_batches} task-only rollouts, "
          f"{parameters.dgppo_ramp_batches} safety ramp rollouts; "
          f"task mode={parameters.dgppo_task_mode}; "
          f"opinion alpha span={parameters.dgppo_alpha_span:g}")
elif parameters.is_using_safety_value_shadow and not parameters.is_using_safety_constraint:
    print(f"[INFO] Safety Value: shadow only; independent fitting; no Actor gate, penalty or Value warmup; "
          f"control training={parameters.safety_training_mode}; KL limit={parameters.safety_finetune_target_kl}")
else:
    print(f"[INFO] Safety training: {parameters.safety_training_mode}; "
          f"task mode={parameters.dgppo_task_mode}; warmup fits={parameters.safety_barrier_warmup_batches}; "
          f"KL limit={parameters.safety_finetune_target_kl}")
if parameters.safety_control_mode == "dgppo":
    if parameters.is_using_safety_constraint and not parameters.safety_value_actor_finetune:
        print(f"[INFO] DGPPO alpha: base={parameters.dgppo_alpha}; "
              f"road safe/recovery={parameters.dgppo_road_alpha_safe}/"
              f"{parameters.dgppo_road_alpha_recovery}; opinion gain={parameters.dgppo_alpha_gain}; "
              f"deadzone={parameters.dgppo_opinion_deadzone}")
    if parameters.dgppo_opinion_penalty_gain:
        print(f"[INFO] Opinion penalty: negative-opinion boost on safe-side pair violations; "
              f"gain={parameters.dgppo_opinion_penalty_gain:g}; "
              f"deadzone={parameters.dgppo_opinion_deadzone:g}")
    if parameters.dgppo_opinion_warning_margin:
        print(f"[INFO] Opinion warning margin: {parameters.dgppo_opinion_warning_margin:g}")
    if parameters.safety_value_observed_floor_seconds or parameters.safety_value_loss_mode == "grouped_mse":
        print(f"[INFO] Safety Value loss: {parameters.safety_value_loss_mode}; "
              f"observed floor={parameters.safety_value_observed_floor_seconds}s; "
              f"positive group fraction={parameters.safety_value_positive_loss_fraction}")
    if parameters.safety_value_challenging_fraction and (
        not parameters.safety_value_actor_finetune or parameters.safety_value_actor_refresh
    ):
        print(f"[INFO] Safety Value starts: critical fraction={parameters.safety_value_challenging_fraction}; "
              f"lookback={parameters.safety_value_start_lookback * parameters.dt:g}s; "
              f"include resolved interactions={parameters.safety_value_successful_interactions}; "
              "ordinary PPO sampling unchanged")
print(f"[INFO] Actor opinion input: {parameters.nod_actor_opinion_mode}")
if parameters.is_using_action_envelope_training:
    print(f"[INFO] Action envelope: sampled-action PPO penalty; horizon={parameters.action_envelope_horizon}s; "
          f"weight={parameters.action_envelope_weight}; cap={parameters.action_envelope_cap}; "
          f"ramp={parameters.action_envelope_ramp_batches} Actor batches; frozen NOD; no action projection")
    if parameters.action_envelope_task_mode == 'gated':
        print('[INFO] Geometric task gate: remove positive task advantage on predicted entry from clear pairs; '
              'same Actor-batch ramp; retain task signal for existing contacts; shadow-only Value')
print(f"[INFO] Vehicle risk: {parameters.vehicle_risk_geometry}; "
      f"clearance buffer={parameters.vehicle_clearance_buffer}m; "
      f"rate limits={parameters.control_rate_limits}; "
      f"continuity weight={parameters.control_continuity_weight}")
if parameters.is_using_nod_opinion:
    print(f"[INFO] NOD training mode: {parameters.nod_training_mode}")
    if parameters.nod_training_mode == 'auxiliary_only':
        print('[INFO] Auxiliary-only: Actor, task Critic and message weights fixed; train NOD and Safety Value')
    if parameters.nod_training_mode == 'value_only':
        print('[INFO] Value-only: Actor, task Critic, messages and NOD fixed; refit Safety Value')
    if parameters.safety_control_mode == 'dgppo' and parameters.is_using_safety_constraint:
        print(f"[INFO] Safety penalty: scale={parameters.dgppo_penalty_scale}; "
              f"cap={parameters.dgppo_penalty_cap}; ramp batches={parameters.dgppo_ramp_batches}; "
              f"opinion variance limit={parameters.dgppo_opinion_max_variance}; "
              f"minimum TTC={parameters.dgppo_opinion_min_ttc}s")
    print(f"[INFO] NOD evidence: {parameters.nod_evidence_mode}, "
          f"target={parameters.nod_evidence_target}; variance={parameters.nod_variance_mode}, "
          f"fixed value={parameters.nod_fixed_variance_value}; "
          f"supervision={parameters.nod_variance_supervision}")
    print(f"[INFO] Control weight: {parameters.nod_evidence_gate_mode}; "
          f"target={parameters.nod_evidence_gate_target}; "
          f"gate lr={parameters.nod_evidence_gate_lr}; "
          f"max logit shift={parameters.nod_evidence_gate_max_logit_shift}")
    if parameters.nod_evidence_gate_mode == "ppo":
        print(f"[INFO] Gate optimization: ordered replay length={parameters.nod_evidence_gate_sequence_length}; "
              f"gate-only batches after warmup={parameters.nod_evidence_gate_only_iters}; "
              f"joint Actor lr={parameters.lr}; message lr={parameters.nod_message_lr}")
        if parameters.nod_evidence_gate_supervision_weight:
            print(f"[INFO] Responsibility calibration: weight={parameters.nod_evidence_gate_supervision_weight:g}; "
                  f"attention frozen={parameters.nod_evidence_gate_freeze}")
    if parameters.training_checkpoint_preupdate:
        print(f"[INFO] Checkpoints use the scored pre-update policy; "
              f"periodic control-batch interval={parameters.training_checkpoint_interval}")
result = mappo_cavs(parameters=parameters, probe_opinion_penalty=args.probe_opinion_penalty,
                    probe_opinion_attention=args.probe_opinion_attention,
                    probe_opinion_alpha_spans=alpha_spans, probe_opinion_warning_margins=warning_margins)
if args.probe_opinion_penalty or args.probe_opinion_attention or scanning:
    report = json.dumps(result, indent=2, sort_keys=True, allow_nan=not scanning)
    if args.probe_output is not None:
        args.probe_output.parent.mkdir(parents=True, exist_ok=True)
        args.probe_output.write_text(report + "\n", encoding="utf-8")
    print(report)
