import argparse
from pathlib import Path
import sys

config_file = "configs/current/config_dgppo_nod_gain1_control_finetune.json"
parser = argparse.ArgumentParser(description="Train with a selected method configuration.")
parser.add_argument("--config", help="Training configuration JSON file")
parser.add_argument("--method", choices=("nod", "ppo", "sigmarl", "xp_marl"), default="nod",
                    help="ppo uses the local task-only trainer; SigmaRL/XP-MARL use isolated official 1.2.0")
args = parser.parse_args()
original_profiles = {
    Path("configs/baselines/sigmarl_original.json").resolve(): "sigmarl",
    Path("configs/baselines/xp_marl_original.json").resolve(): "xp_marl",
}
profile_method = original_profiles.get(Path(args.config).resolve()) if args.config else None
if profile_method and args.method not in ("nod", profile_method):
    parser.error("--method disagrees with the selected original baseline profile")
method = profile_method or args.method
if method not in {"nod", "ppo"}:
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
if method == "ppo" and (any(getattr(parameters, name) for name in (
        "is_using_nod_opinion", "is_using_nod_actor", "is_using_safety_critic",
        "is_using_safety_value_shadow", "is_using_safety_constraint",
        "is_using_deadlock_critic", "is_using_prioritized_marl"))
        or parameters.safety_control_mode != "legacy_q"):
    parser.error("--method ppo requires a task-only configuration with NOD/Safety/priority disabled")
print(f"[INFO] Config: {config_file}; safety mode: {parameters.safety_control_mode}; output: {parameters.where_to_save}")
print(f"[INFO] Task reward: {parameters.reward_profile}; "
      f"NOD={parameters.is_using_nod_opinion}; Safety Value={parameters.is_using_safety_value_shadow}")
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
if parameters.is_using_safety_value_shadow and not parameters.is_using_safety_constraint:
    print(f"[INFO] Safety Value: shadow only; independent fitting; no Actor gate, penalty or Value warmup; "
          f"control training={parameters.safety_training_mode}; KL limit={parameters.safety_finetune_target_kl}")
else:
    print(f"[INFO] Safety training: {parameters.safety_training_mode}; "
          f"task mode={parameters.dgppo_task_mode}; warmup fits={parameters.safety_barrier_warmup_batches}; "
          f"KL limit={parameters.safety_finetune_target_kl}")
if parameters.safety_control_mode == "dgppo":
    if parameters.is_using_safety_constraint:
        print(f"[INFO] DGPPO alpha: base={parameters.dgppo_alpha}; "
              f"road safe/recovery={parameters.dgppo_road_alpha_safe}/"
              f"{parameters.dgppo_road_alpha_recovery}; opinion gain={parameters.dgppo_alpha_gain}; "
              f"deadzone={parameters.dgppo_opinion_deadzone}")
    if parameters.safety_value_observed_floor_seconds or parameters.safety_value_loss_mode == "grouped_mse":
        print(f"[INFO] Safety Value loss: {parameters.safety_value_loss_mode}; "
              f"observed floor={parameters.safety_value_observed_floor_seconds}s; "
              f"positive group fraction={parameters.safety_value_positive_loss_fraction}")
    if parameters.safety_value_challenging_fraction:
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
    if parameters.training_checkpoint_preupdate:
        print(f"[INFO] Checkpoints use the scored pre-update policy; "
              f"periodic control-batch interval={parameters.training_checkpoint_interval}")
mappo_cavs(parameters=parameters)
