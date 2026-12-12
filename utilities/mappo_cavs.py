# Copyright (c) 2024, Chair of Embedded Software (Informatik 11) - RWTH Aachen University.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# Adapted from https://pytorch.org/rl/stable/tutorials/multiagent_ppo.html
import time
from pathlib import Path

from termcolor import colored, cprint

# Torch
import torch

# Enable anomaly detection
# torch.autograd.set_detect_anomaly(True)

# Tensordict modules
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor

# Data collection
from utilities.helper_training import SyncDataCollectorCustom, PriorityModule
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data import TensorDictPrioritizedReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage

# Env
from torchrl.envs import RewardSum
from torchrl.envs.utils import (
    check_env_specs,
)

# Multi-agent network
from torchrl.modules import (
    MultiAgentMLP,
    ProbabilisticActor,
    SafeProbabilisticTensorDictSequential,
    TanhNormal,
)

# Loss
from torchrl.objectives import ClipPPOLoss, ValueEstimators

# Utils
from tqdm import tqdm

import os
import hashlib
import json
import math
import copy
import random
import numpy as np

try:
    import wandb
except Exception:
    wandb = None

import matplotlib.pyplot as plt

# Scientific plotting
import scienceplots  # Do not remove (https://github.com/garrettj403/SciencePlots)

plt.rcParams.update(
    {"figure.dpi": "100"}
)  # Avoid DPI problem (https://github.com/garrettj403/SciencePlots/issues/60)
plt.style.use(
    ["science", "ieee"]
)  # The science + ieee styles for IEEE papers (can also be one of 'ieee' and 'science' )
# print(plt.style.available) # List all available style

from torchrl.envs.libs.vmas import VmasEnv

# Import custom classes
from utilities.helper_training import (
    Parameters,
    SaveData,
    TransformedEnvCustom,
    get_path_to_save_model,
    find_the_highest_reward_among_all_models,
    save,
    save_training_curve,
    compute_td_error,
    get_observation_key,
    delete_files_with_lower_mean_reward,
)

from scenarios.road_traffic import ScenarioRoadTraffic
from utilities.nod_marl import (
    NODActorInputModule,
    NODOpinionManager,
    NOD_ACTOR_OBSERVATION_KEY,
)
from utilities.nod_marl.safety import SafetyCriticManager
from utilities.nod_marl.deadlock import DeadlockCriticManager
from utilities.nod_marl.safety_value import SafetyValueManager, DeterministicSafetySampler
from utilities.nod_marl.barrier import prepare_barrier_advantage
from utilities.nod_marl.envelope_training import ActionEnvelopeTraining
from utilities.nod_marl.finetune import actor_warmup_batches, actor_warmup_frozen, approximate_policy_kl
from utilities.nod_marl.gate_training import ordered_gate_windows, freeze_actor_body_gradients
from utilities.nod_marl.checkpointing import snapshot_state, write_scored_checkpoint

class BoundedNormalParamExtractor(NormalParamExtractor):
    """Keep the original scale mapping and floor, with a fixed upper bound."""

    def forward(self, tensor):
        loc, scale = super().forward(tensor)
        return loc, scale.clamp_max(1.0)


def _load_behavior_variance_bounds(prefix, device):
    """Read the pinned NOD contract, including final checkpoints without JSON."""
    checkpoint = torch.load(prefix + "_nod.pth", map_location=device)
    bounds = checkpoint.get("variance_log_bounds")
    if bounds is None:
        # Older checkpoints did not embed the bounds. Only use metadata for
        # this exact prefix; another reward snapshot may use another contract.
        metadata_path = prefix + "_data.json"
        if not os.path.isfile(metadata_path):
            raise FileNotFoundError(
                "Behavior NOD lacks variance_log_bounds and its matching metadata "
                f"is missing: {metadata_path}"
            )
        with open(metadata_path, encoding="utf-8") as file:
            source = json.load(file)["parameters"]
        bounds = [source.get("nod_min_log_sigma", -2.5),
                  source.get("nod_max_log_sigma", 0.0)]
    if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
            or not all(isinstance(value, (int, float)) and math.isfinite(value)
                       for value in bounds)
            or bounds[0] >= bounds[1]):
        raise ValueError(f"Invalid behavior NOD variance_log_bounds: {bounds}")
    return tuple(bounds)


def _generate_seed() -> int:
    return int.from_bytes(os.urandom(8), byteorder="big", signed=False)


def _seed_everything(seed: int) -> int:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def _load_nod_if_available(
    path_nod: str,
    nod_manager: NODOpinionManager,
    parameters: Parameters,
    *,
    load_optimizer: bool,
    allow_fresh: bool = False,
):
    """Load an optional NOD sidecar without affecting old checkpoints."""

    if not nod_manager.enabled:
        return False
    strict_local = parameters.nod_observation_mode == 'local_kinematics' and parameters.is_using_nod_actor
    if not os.path.exists(path_nod):
        if strict_local and not allow_fresh:
            raise FileNotFoundError(f'Local NOD Actor requires its NOD checkpoint: {path_nod}')
        nod_manager.last_load_info = 'fresh NOD; no source sidecar'
        if strict_local:
            print('[INFO] Initializing local NOD from scratch; supervised training remains enabled')
        return False
    checkpoint = torch.load(path_nod, map_location=parameters.device)
    loaded = nod_manager.load_checkpoint(
        checkpoint, load_optimizer=load_optimizer
    )
    if not loaded:
        if strict_local and not allow_fresh:
            raise ValueError(f'Local NOD Actor requires a compatible NOD checkpoint: {nod_manager.last_load_info}')
        print(
            colored(
                f"[WARN] {nod_manager.last_load_info}; starting NOD fresh.",
                "yellow",
            )
        )
        return False
    print(colored(f"[INFO] Loaded NOD opinion model: {path_nod}", "blue"))
    return True


def _bind_frozen_nod(nod_manager, safety_value_manager, parameters):
    """Freeze trained semantics and bind Value warmup to the exact NOD weights."""
    if not parameters.nod_freeze_training:
        return
    if not nod_manager.enabled or nod_manager.last_load_info != 'loaded':
        raise ValueError('Frozen NOD requires a compatible trained NOD checkpoint')
    digest = hashlib.sha256()
    for name, tensor in sorted(nod_manager.model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    safety_value_manager.barrier_contract['nod_sha256'] = digest.hexdigest()
    nod_manager.model.requires_grad_(False)
    nod_manager.optimizer.zero_grad(set_to_none=True)


def _load_policy_checkpoint(
    path: str,
    policy,
    parameters: Parameters,
    *,
    actor_base_observation_dim: int,
    use_nod_actor: bool,
):
    """Load current Stage-4 or migrate a pre-Stage-4 actor checkpoint.

    Legacy Actor layers are matched by their ``agent_networks`` suffix. The
    original observation columns are retained in the enlarged first layer;
    local-kinematics mode zeroes the new message/previous-action columns to
    preserve a base policy's initial distribution. Legacy migration is unchanged.
    """

    state_dict = torch.load(path, map_location=parameters.device)
    current = policy.state_dict()
    gate_keys = {key for key in current if ".evidence_gate." in key}
    source_gate_keys = {key for key in state_dict if ".evidence_gate." in key}
    if gate_keys or source_gate_keys:
        # Only a fresh, explicitly pinned branch may introduce a new gate.
        # Evaluation/resume must never silently drop or randomize its weights.
        fresh_gate = (
            gate_keys and not source_gate_keys and not parameters.is_load_model
            and parameters.training_init_checkpoint
            and os.path.realpath(path) == os.path.realpath(
                parameters.training_init_checkpoint + "_policy.pth")
            and set(current) - set(state_dict) == gate_keys
            and not set(state_dict) - set(current)
            and all(current[key].shape == value.shape for key, value in state_dict.items())
        )
        if fresh_gate:
            policy.load_state_dict(state_dict, strict=False)
            target = getattr(parameters, "nod_evidence_gate_target", "evidence")
            print(f"[INFO] Preserved source Actor/message weights; initialized PPO {target} weight at source risk prior")
            return "gate_initialized"
        policy.load_state_dict(state_dict)
        return "loaded"
    try:
        policy.load_state_dict(state_dict)
        return "loaded"
    except RuntimeError:
        if not use_nod_actor:
            raise

    current = policy.state_dict()
    migrated = dict(current)
    matched = 0
    expanded = 0
    for target_key, target_value in current.items():
        # If strict loading failed, the checkpoint predates the current
        # 72-dimensional physical-context contract. Reusing only part of an
        # older aggregator would couple random first-layer features to stale
        # downstream weights, so the whole aggregator keeps its initialization.
        if ".aggregator." in target_key:
            continue
        if (
            target_key in state_dict
            and state_dict[target_key].shape == target_value.shape
        ):
            migrated[target_key] = state_dict[target_key]
            matched += 1
            continue
        marker = "agent_networks."
        if marker not in target_key:
            continue
        suffix = target_key[target_key.index(marker) :]
        candidates = [
            value
            for source_key, value in state_dict.items()
            if marker in source_key
            and source_key[source_key.index(marker) :] == suffix
        ]
        if len(candidates) != 1:
            continue
        source_value = candidates[0]
        if source_value.shape == target_value.shape:
            migrated[target_key] = source_value
            matched += 1
        elif (
            source_value.ndim == 2
            and target_value.ndim == 2
            and source_value.shape[0] == target_value.shape[0]
            and source_value.shape[1] >= actor_base_observation_dim
            and target_value.shape[1] > source_value.shape[1]
        ):
            if parameters.nod_observation_mode == 'local_kinematics':
                if source_value.shape[1] != actor_base_observation_dim:
                    raise ValueError('Local NOD migration requires a base-observation-only Actor')
                expanded_value = torch.zeros_like(target_value)
            else:
                expanded_value = target_value.clone()
            expanded_value[:, :actor_base_observation_dim] = source_value[
                :, :actor_base_observation_dim
            ]
            migrated[target_key] = expanded_value
            matched += 1
            expanded += 1
    if parameters.nod_observation_mode == 'local_kinematics':
        expected = sum('agent_networks.' in key for key in current)
        if matched != expected or expanded != 1:
            raise ValueError('Incomplete base Actor migration to local NOD')
    if matched == 0:
        policy.load_state_dict(state_dict)
    policy.load_state_dict(migrated)
    print(
        colored(
            "[INFO] Migrated a pre-Stage-4 policy checkpoint "
            f"({matched} Actor tensors reused, {expanded} input layer expanded).",
            "blue",
        )
    )
    return "migrated"


def mappo_cavs(parameters: Parameters, *, probe_opinion_penalty=False, probe_opinion_attention=False,
               probe_opinion_alpha_spans=None, probe_opinion_warning_margins=None):
    opinion_scan = probe_opinion_alpha_spans is not None or probe_opinion_warning_margins is not None
    probe_only = probe_opinion_penalty or probe_opinion_attention or opinion_scan
    if parameters.training_init_checkpoint_kind == "best" and not parameters.is_load_model:
        from utilities.sota_evaluation import select_best_checkpoint

        source_dir = Path(parameters.training_init_checkpoint)
        _, _, prefix = select_best_checkpoint(source_dir)
        parameters.training_init_checkpoint = str(source_dir / prefix)
        parameters.training_init_checkpoint_kind = "prefix"
        print(f"[INFO] Selected best source checkpoint: {parameters.training_init_checkpoint}")
    control_nod_path = getattr(parameters, "nod_control_checkpoint", "")
    if control_nod_path and not parameters.is_load_model:
        if getattr(parameters, "nod_training_mode", "joint") != "joint":
            raise ValueError("Control NOD override is only for Actor/Safety fine-tuning")
        calibration_path = getattr(parameters, "nod_future_calibration_file", "")
        if not calibration_path:
            raise ValueError("Frozen future NOD control requires a calibration file")
        with open(calibration_path, encoding="utf-8") as file:
            calibration = json.load(file)
        if (os.path.realpath(calibration.get("checkpoint", "")) != os.path.realpath(control_nod_path)
                or calibration.get("eta") != parameters.nod_quantile_level
                or calibration.get("relax_threshold", 0.5) != parameters.nod_future_relax_threshold
                or calibration.get("bound_rule") != "min(mean, clamp(raw_quantile - correction, 0, 1))"):
            raise ValueError("Calibration does not match the frozen future NOD checkpoint")
        correction = calibration.get("correction")
        if (isinstance(correction, bool) or not isinstance(correction, (int, float))
                or not math.isfinite(correction) or not 0.0 <= correction <= 1.0):
            raise ValueError("Calibration correction must be finite and in [0, 1]")
        parameters.nod_future_lower_correction = float(correction)
    seed = getattr(parameters, "seed", None)
    if seed is None:
        seed = _generate_seed()
        parameters.seed = seed
    seed = _seed_everything(seed)
    print(colored("[INFO] Seed:", "black"), colored(f"{seed}", "blue"))

    scenario = ScenarioRoadTraffic()

    scenario.parameters = parameters

    # Using multi-threads to handle file writing
    # pool = ThreadPoolExecutor(128)

    env = VmasEnv(
        scenario=scenario,
        num_envs=parameters.num_vmas_envs,
        continuous_actions=True,  # VMAS supports both continuous and discrete actions
        max_steps=parameters.max_steps,
        device=parameters.device,
        # Scenario kwargs
        n_agents=parameters.n_agents,  # These are custom kwargs that change for each VMAS scenario, see the VMAS repo to know more.
    )

    save_data = SaveData(
        parameters=parameters,
        episode_reward_mean_list=[],
        collision_agents_rate_list=[],
        collision_lanelets_rate_list=[],
        collision_total_rate_list=[],
        nod_metrics_list=[],
        safety_metrics_list=[],
        deadlock_metrics_list=[],
    )

    env = TransformedEnvCustom(
        env,
        RewardSum(in_keys=[env.reward_key], out_keys=[("agents", "episode_reward")]),
    )

    check_env_specs(env)
    try:
        env.set_seed(seed)
    except Exception:
        pass

    observation_key = get_observation_key(parameters)
    critic_observation_key = observation_key

    future_candidate_mode = (
        getattr(parameters, "nod_training_mode", "joint") == "candidate_only"
        and getattr(parameters, "nod_label_mode", "instantaneous") == "future_mitigation"
    )
    if future_candidate_mode and parameters.is_load_model and parameters.is_continue_train:
        raise ValueError(
            "Continuing a future candidate requires a separately pinned behavior NOD; "
            "start a new candidate run instead"
        )
    future_candidate = future_candidate_mode and not parameters.is_load_model
    error_variance_mode = (
        getattr(parameters, "nod_training_mode", "joint") == "candidate_only"
        and getattr(parameters, "nod_variance_supervision", "posterior") == "evidence_error"
    )
    if error_variance_mode and parameters.is_load_model and parameters.is_continue_train:
        raise ValueError("Start a new evidence-error candidate run to keep its original behavior NOD pinned")
    error_variance_candidate = error_variance_mode and not parameters.is_load_model
    future_evidence_candidate_mode = (
        getattr(parameters, "nod_training_mode", "joint") == "candidate_only"
        and getattr(parameters, "nod_evidence_target", "geometric") == "future"
    )
    if future_evidence_candidate_mode and parameters.is_load_model and parameters.is_continue_train:
        raise ValueError("Start a new future-evidence candidate run to keep its original behavior NOD pinned")
    ablation_candidate = (
        getattr(parameters, "nod_training_mode", "joint") == "candidate_only"
        and getattr(parameters, "nod_variance_mode", "learned") == "fixed"
        and not parameters.is_load_model
    )
    behavior_parameters = copy.copy(parameters) if (
        future_candidate or ablation_candidate or error_variance_candidate
    ) else parameters
    if future_candidate:
        # Existing policy checkpoints were collected with the responsibility
        # filter. Keep their behavior NOD untouched while the separate learner
        # adds a future-prediction head from completed trajectories.
        behavior_parameters.nod_label_mode = "responsibility"
        behavior_parameters.nod_predict_future_quantile = False
    if ablation_candidate:
        behavior_parameters.nod_variance_mode = "learned"
        behavior_parameters.nod_evidence_mode = "geometric"
        behavior_parameters.nod_evidence_target = "geometric"
        behavior_parameters.nod_candidate_init_mode = "behavior"
    if error_variance_candidate:
        # The candidate uses a wider error-scale range, while the original
        # behavior filter must retain its saved range during collection.
        bounds = _load_behavior_variance_bounds(
            parameters.training_init_checkpoint, parameters.device)
        behavior_parameters.nod_variance_supervision = "posterior"
        behavior_parameters.nod_min_log_sigma, behavior_parameters.nod_max_log_sigma = bounds
    nod_manager = NODOpinionManager(parameters=behavior_parameters)
    scenario.nod_manager = nod_manager
    use_nod_actor = bool(
        getattr(parameters, "is_using_nod_actor", True) and nod_manager.enabled
    )
    raw_actor_observation_dim = int(
        env.observation_spec[observation_key].shape[-1]
    )
    actor_base_observation_dim = raw_actor_observation_dim
    if actor_base_observation_dim <= 0:
        raise ValueError("Actor base observation dimension must be positive")
    if use_nod_actor:
        actor_input_module = NODActorInputModule(
            observation_key=observation_key,
            base_observation_dim=actor_base_observation_dim,
            nod_manager=nod_manager,
            action_dim=int(env.action_spec.shape[-1]),
            message_dim=int(getattr(parameters, "nod_message_dim", 32)),
            message_hidden_dim=int(
                getattr(parameters, "nod_message_hidden_dim", 64)
            ),
            message_scale=float(getattr(parameters, "nod_message_scale", 0.1)),
            opinion_mode=str(getattr(parameters, "nod_actor_opinion_mode", "online")),
            evidence_gate_mode=parameters.nod_evidence_gate_mode,
            evidence_gate_hidden_dim=parameters.nod_evidence_gate_hidden_dim,
            evidence_gate_max_logit_shift=parameters.nod_evidence_gate_max_logit_shift,
            evidence_gate_sequence_length=parameters.nod_evidence_gate_sequence_length,
            evidence_gate_only_iters=parameters.nod_evidence_gate_only_iters,
            evidence_gate_target=parameters.nod_evidence_gate_target,
        ).to(parameters.device)
        actor_observation_key = NOD_ACTOR_OBSERVATION_KEY
        actor_observation_dim = actor_input_module.actor_input_dim
    else:
        actor_input_module = None
        actor_observation_key = observation_key
        actor_observation_dim = raw_actor_observation_dim

    policy_net = torch.nn.Sequential(
        MultiAgentMLP(
            n_agent_inputs=actor_observation_dim,
            n_agent_outputs=(2 * env.action_spec.shape[-1]),  # 2 * n_actions_per_agents
            n_agents=env.n_agents,
            centralised=False,  # the policies are decentralised (ie each agent will act from its observation)
            share_params=True,  # sharing parameters means that agents will all share the same policy, which will allow them to benefit from each other’s experiences, resulting in faster training. On the other hand, it will make them behaviorally homogenous, as they will share the same model
            device=parameters.device,
            depth=2,
            num_cells=256,
            activation_class=torch.nn.Tanh,
        ),
        BoundedNormalParamExtractor(),
    )

    # print("policy_net:", policy_net, "\n")

    policy_module = TensorDictModule(
        policy_net,
        in_keys=[actor_observation_key],
        out_keys=[
            ("agents", "loc"),
            ("agents", "scale"),
        ],  # represents the parameters of the policy distribution for each agent
    )

    # Use a probabilistic actor allows for exploration
    probabilistic_actor = ProbabilisticActor(
        module=policy_module,
        spec=env.unbatched_action_spec,
        in_keys=[("agents", "loc"), ("agents", "scale")],
        out_keys=[env.action_key],
        distribution_class=TanhNormal,
        distribution_kwargs={
            "min": env.unbatched_action_spec[env.action_key].space.low,
            "max": env.unbatched_action_spec[env.action_key].space.high,
        },
        return_log_prob=True,
        log_prob_key=(
            "agents",
            "sample_log_prob",
        ),  # log probability favors numerical stability and gradient calculation
    )  # we'll need the log-prob for the PPO loss
    policy = (
        SafeProbabilisticTensorDictSequential(
            actor_input_module, *probabilistic_actor.module
        )
        if use_nod_actor
        else probabilistic_actor
    )

    mappo = True  # IPPO (Independent PPO) if False

    critic_net = MultiAgentMLP(
        n_agent_inputs=env.observation_spec[observation_key].shape[
            -1
        ],  # Number of observations
        n_agent_outputs=1,  # 1 value per agent
        n_agents=env.n_agents,
        centralised=mappo,  # If `centralised` is True (which may help overcome the non-stationary problem in MARL), each agent will use the inputs of all agents to compute its output (n_agent_inputs * n_agents will be the number of inputs for one agent). Otherwise, each agent will only use its data as input.
        share_params=True,  # If `share_params` is True, the same MLP will be used to make the forward pass for all agents (homogeneous policies). Otherwise, each agent will use a different MLP to process its input (heterogeneous policies).
        device=parameters.device,
        depth=2,
        num_cells=256,
        activation_class=torch.nn.Tanh,
    )

    critic = TensorDictModule(
        module=critic_net,
        in_keys=[critic_observation_key],
        out_keys=[("agents", "state_value")],
    )

    if (
        parameters.is_using_prioritized_marl
        and parameters.prioritization_method.lower() == "marl"
    ):
        priority_module = PriorityModule(env=env, mappo=mappo)
    else:
        priority_module = None

    policy_parameter_ids = {id(parameter) for parameter in policy.parameters()}
    safety_manager = SafetyCriticManager(
        parameters, raw_actor_observation_dim, env.n_agents,
        int(env.action_spec.shape[-1]), observation_key,
    )
    scenario.safety_manager = safety_manager
    safety_value_manager = SafetyValueManager(parameters, raw_actor_observation_dim, observation_key)
    scenario.safety_value_manager = safety_value_manager
    if safety_value_manager.enabled:
        assert policy_parameter_ids.isdisjoint({id(p) for p in safety_value_manager.model.parameters()})
    deadlock_manager = DeadlockCriticManager(
        parameters, raw_actor_observation_dim, env.n_agents,
        int(env.action_spec.shape[-1]), observation_key,
    )
    scenario.deadlock_manager = deadlock_manager
    assert policy_parameter_ids.isdisjoint({id(p) for p in deadlock_manager.model.parameters()})
    assert policy_parameter_ids.isdisjoint({id(p) for p in safety_manager.model.parameters()})
    nod_parameter_ids = {id(parameter) for parameter in nod_manager.model.parameters()}
    assert policy_parameter_ids.isdisjoint(nod_parameter_ids), (
        "The recurrent NOD model must remain detached from PPO"
    )

    frozen_value_path = parameters.safety_value_frozen_checkpoint
    if frozen_value_path and not parameters.is_load_model:
        if os.path.realpath(os.path.dirname(frozen_value_path)) == os.path.realpath(parameters.where_to_save):
            raise ValueError('Frozen Safety Value must be outside the training output directory')
        if not safety_value_manager.load_if_available(frozen_value_path):
            raise ValueError(f'Could not load the required frozen Safety Value: {frozen_value_path}')
        print(f'[INFO] Standalone frozen Safety Value: {frozen_value_path}')

    # Check if the directory defined to store the model exists and create it if not
    if not probe_only and not os.path.exists(parameters.where_to_save):
        os.makedirs(parameters.where_to_save)
        print(
            colored(
                "[INFO] Created a new directory to save the trained model:", "black"
            ),
            colored(f"{parameters.where_to_save}", "blue"),
        )

    # Initialize a new experiment from a pinned prefix, with independent output
    # and best-reward tracking. Ordinary resume/testing use their existing path.
    if parameters.training_init_checkpoint and not parameters.is_load_model:
        prefix = parameters.training_init_checkpoint
        if os.path.realpath(os.path.dirname(prefix)) == os.path.realpath(parameters.where_to_save):
            raise ValueError('Training initialization must use a separate output directory')
        local_nod = nod_manager.enabled and parameters.nod_observation_mode == 'local_kinematics'
        auxiliary_only = parameters.nod_training_mode == 'auxiliary_only'
        value_only = parameters.nod_training_mode == 'value_only'
        required_suffixes = ('policy', 'critic') + (() if auxiliary_only or parameters.safety_value_fresh_init
                                                 else ('safety_value',)) + (
            ('nod',) if nod_manager.enabled and not control_nod_path
            and (not local_nod or parameters.nod_freeze_training or parameters.safety_value_actor_finetune) else ())
        for suffix in required_suffixes:
            if not os.path.isfile(prefix + '_' + suffix + '.pth'):
                raise FileNotFoundError(f'Missing training initialization: {prefix}_{suffix}.pth')
        policy_load = _load_policy_checkpoint(prefix + '_policy.pth', policy, parameters,
                                             actor_base_observation_dim=actor_base_observation_dim,
                                             use_nod_actor=use_nod_actor)
        if auxiliary_only and policy_load != 'migrated':
            raise ValueError('Auxiliary-only initialization requires a base-observation-only Actor; '
                             'zero new input columns preserve its behavior while NOD learns')
        initialized_attention = (policy_load == 'gate_initialized' and parameters.safety_value_actor_finetune
                                 and parameters.nod_evidence_target == 'geometric'
                                 and parameters.nod_evidence_gate_target == 'attention')
        if ((value_only or parameters.safety_value_actor_finetune)
                and policy_load != 'loaded' and not initialized_attention):
            raise ValueError('This initialization requires the original, unmodified Actor architecture')
        critic.load_state_dict(torch.load(prefix + '_critic.pth', map_location=parameters.device))
        _load_nod_if_available(
            control_nod_path or prefix + '_nod.pth', nod_manager, parameters,
            load_optimizer=parameters.safety_training_mode != 'finetune',
            allow_fresh=local_nod and policy_load == 'migrated' and not parameters.nod_freeze_training)
        _bind_frozen_nod(nod_manager, safety_value_manager, parameters)
        safety_manager.load_if_available(prefix + '_safety_critic.pth', load_optimizer=True)
        finetune = parameters.safety_training_mode == 'finetune'
        resume_value = parameters.training_init_resume_value_optimizer
        value_path = prefix + '_safety_value.pth'
        if parameters.safety_value_fresh_init:
            with open(prefix + '_data.json', encoding='utf-8') as handle:
                source_parameters = json.load(handle)['parameters']
            compact_fresh = safety_value_manager.compact
            if source_parameters.get('is_using_safety_value_shadow', True) and (auxiliary_only or not compact_fresh):
                raise ValueError('Fresh Value initialization requires a policy/NOD-only source stage')
            # The CBF reward already uses the same cover circles in the source.
            # This changes the risk labels recorded by the new shadow sampler.
            cbf_geometry_transfer = (
                auxiliary_only and parameters.reward_profile == 'cbf_vehicle'
                and source_parameters.get('vehicle_risk_geometry') == 'center'
                and parameters.vehicle_risk_geometry == 'multi_circle'
            )
            for key in ('n_agents', 'reward_profile', 'road_safety_geometry', 'safety_boundary_margin',
                        'safety_road_scale', 'vehicle_risk_geometry', 'vehicle_circle_count',
                        'vehicle_clearance_buffer'):
                if key == 'vehicle_risk_geometry' and cbf_geometry_transfer:
                    continue
                if source_parameters.get(key) != getattr(parameters, key):
                    raise ValueError(f'Policy-only source differs from control configuration: {key}')
            if compact_fresh:
                if parameters.training_init_continue_value_sampling:
                    sampler_checkpoint = torch.load(value_path, map_location=parameters.device)
                    safety_value_manager.sampler_state = sampler_checkpoint['sampler_state']
                    safety_value_manager.start_buffer_state = sampler_checkpoint.get('start_buffer_state')
                value_contract = safety_value_manager.contract
                frozen = 'Actor/Critic/messages' if auxiliary_only else 'Actor/Critic/NOD'
                print(f'[INFO] Fresh Safety Value {safety_value_manager.input_mode} '
                      f'({value_contract["observation_dim"]} node / {value_contract["pair_dim"]} pair, '
                      f'pooling={parameters.safety_value_pooling}); {frozen} fixed')
            else:
                print('[INFO] Fresh Safety Value; Actor/critic/messages frozen for '
                      f'{parameters.safety_barrier_warmup_batches} Value fitting batches')
        elif auxiliary_only and not os.path.isfile(value_path):
            print('[INFO] Auxiliary-only: fresh Safety Value; base Actor/Critic/messages fixed')
        elif not safety_value_manager.load_if_available(
                value_path, load_optimizer=resume_value or not (finetune or value_only),
                continue_sampler=value_only or parameters.training_init_continue_value_sampling,
                expand_waypoints=value_only and parameters.safety_value_route_waypoints):
            raise ValueError('Training initialization requires a compatible Safety Value checkpoint')
        if resume_value:
            if not safety_value_manager.optimizer.state:
                raise ValueError('Value optimizer continuation requires compatible saved Adam state')
            print(f'[INFO] Resumed Safety Value Adam state after {safety_value_manager.rollouts} '
                  f'rollouts; continuing sampling RNG and start buffers')
        elif (finetune or value_only) and not safety_value_manager.frozen_for_actor:
            safety_value_manager.updates = safety_value_manager.rollouts = safety_value_manager.frames = 0
            safety_value_manager.barrier_fit_batches = 0
        if parameters.training_init_continue_value_sampling and not resume_value:
            print('[INFO] Continuing Value sampling RNG and compatible critical-start buffers; '
                  'control ramp starts from the new phase')
        print(f'[INFO] Initialized experiment from {prefix}; output: {parameters.where_to_save}')

    # Load an existing model or train a new model?
    if parameters.is_load_model:
        if not parameters.is_load_final_model:
            highest_reward = find_the_highest_reward_among_all_models(parameters.where_to_save)
            parameters.episode_reward_mean_current = highest_reward
        if parameters.is_load_final_model or highest_reward != float("-inf"):
            if parameters.is_load_final_model:
                _load_policy_checkpoint(
                    parameters.where_to_save + "final_policy.pth",
                    policy,
                    parameters,
                    actor_base_observation_dim=actor_base_observation_dim,
                    use_nod_actor=use_nod_actor,
                )
                print(
                    colored(
                        "[INFO] Loaded the final model (instead of the intermediate model with the highest episode reward)",
                        "red",
                    )
                )

                if priority_module:
                    priority_module.policy.load_state_dict(
                        torch.load(
                            parameters.where_to_save + "final_priority_policy.pth"
                        )
                    )

                    print(
                        colored(
                            "[INFO] Loaded the final priority model (instead of the intermediate model with the highest episode reward)",
                            "red",
                        )
                    )

                _load_nod_if_available(
                    parameters.where_to_save + "final_nod.pth",
                    nod_manager,
                    parameters,
                    load_optimizer=parameters.is_continue_train,
                )

            else:
                # Get paths based on the parameter configuration
                paths = get_path_to_save_model(parameters=parameters)

                # Destructure paths based on whether prioritized MARL is enabled
                if priority_module:
                    (
                        PATH_POLICY,
                        PATH_CRITIC,
                        PATH_PRIORITY_POLICY,
                        PATH_PRIORITY_CRITIC,
                        PATH_FIG,
                        PATH_JSON,
                    ) = paths
                else:
                    PATH_POLICY, PATH_CRITIC, PATH_FIG, PATH_JSON = paths

                # Load the saved model state dictionaries for policy and critic
                _load_policy_checkpoint(
                    PATH_POLICY,
                    policy,
                    parameters,
                    actor_base_observation_dim=actor_base_observation_dim,
                    use_nod_actor=use_nod_actor,
                )
                print(
                    colored(
                        f"[INFO] Loaded the intermediate model {PATH_POLICY}  with the highest episode reward",
                        "blue",
                    )
                )
                _load_nod_if_available(
                    parameters.where_to_save + parameters.model_name + "_nod.pth",
                    nod_manager,
                    parameters,
                    load_optimizer=parameters.is_continue_train,
                )

                # Load priority policy and critic if prioritized (dual) MARL is enabled
                if priority_module:
                    priority_module.policy.load_state_dict(
                        torch.load(PATH_PRIORITY_POLICY)
                    )
                    print(
                        colored(
                            f"[INFO] Loaded the intermediate priority model {PATH_PRIORITY_POLICY} with the highest episode reward",
                            "blue",
                        )
                    )

        else:
            raise ValueError(
                "There is no model stored in '{parameters.where_to_save}', or the model names stored here are not following the right pattern."
            )

        safety_prefix = "final" if parameters.is_load_final_model else parameters.model_name
        _bind_frozen_nod(nod_manager, safety_value_manager, parameters)
        safety_manager.load_if_available(
            os.path.join(parameters.where_to_save, safety_prefix + "_safety_critic.pth"),
            load_optimizer=parameters.is_continue_train,
        )
        value_path = os.path.join(parameters.where_to_save, safety_prefix + "_safety_value.pth")
        value_loaded = safety_value_manager.load_if_available(
            value_path, load_optimizer=parameters.is_continue_train)
        if parameters.safety_value_road_control is not None and not value_loaded:
            raise ValueError(f'Road Value control requires a compatible trained Value bundle: {value_path}')
        deadlock_manager.load_if_available(
            os.path.join(parameters.where_to_save, safety_prefix + "_deadlock_critic.pth"),
            load_optimizer=parameters.is_continue_train,
        )

        if not parameters.is_continue_train:
            print(colored("[INFO] Training will not continue.", "blue"))

            nod_manager.reset_online_state()
            return env, policy, priority_module, parameters
        else:
            print(
                colored("[INFO] Training will continue with the loaded model.", "red")
            )
            critic_path = (os.path.join(parameters.where_to_save, "final_critic.pth")
                           if parameters.is_load_final_model else PATH_CRITIC)
            critic.load_state_dict(torch.load(critic_path))

            if priority_module:
                priority_module.critic.load_state_dict(torch.load(PATH_PRIORITY_CRITIC))

    candidate_only = getattr(parameters, "nod_training_mode", "joint") == "candidate_only"
    envelope_training = ActionEnvelopeTraining(parameters, scenario)
    auxiliary_only = parameters.nod_training_mode == 'auxiliary_only'
    value_only = parameters.nod_training_mode == 'value_only'
    nod_budget = parameters.nod_auxiliary_training_iters
    if parameters.nod_freeze_training:
        _bind_frozen_nod(nod_manager, safety_value_manager, parameters)
        print('[INFO] NOD weights frozen; online opinions continue evolving')
    elif parameters.safety_value_actor_finetune:
        print(f'[INFO] NOD core fitted after PPO on the same rollout: '
              f'lr={parameters.nod_lr:g}, epochs={parameters.nod_num_epochs}, '
              f'interval={parameters.nod_update_interval}')

    learner_nod_manager = None
    if candidate_only:
        # The environment and Actor keep using the frozen behavior NOD above.
        # A disjoint learner consumes completed rollouts and never feeds back
        # into action selection during this experiment.
        learner_nod_manager = NODOpinionManager(parameters=parameters)
        quantile_init = getattr(parameters, "nod_candidate_init_checkpoint", "")
        if getattr(parameters, "nod_predict_future_quantile", False):
            if not future_candidate or not quantile_init:
                raise ValueError("Quantile candidate requires a pinned stage-1 NOD checkpoint")
            learner_nod_manager.initialize_quantile_from_future(
                torch.load(quantile_init, map_location=parameters.device)
            )
        elif future_candidate:
            learner_nod_manager.initialize_future_from_behavior(
                nod_manager.checkpoint_state()
            )
        elif error_variance_candidate:
            learner_nod_manager.initialize_error_variance_from_behavior(
                nod_manager.checkpoint_state()
            )
        elif ablation_candidate and getattr(parameters, "nod_candidate_init_mode", "behavior") == "scratch":
            # Keep the loaded Actor and behavior NOD frozen for collection,
            # but leave the independent learner at its fresh initialization.
            if learner_nod_manager._variance_needs_calibration:
                raise ValueError("Scratch candidate needs an explicit fixed variance")
            learner_nod_manager.last_load_info = "fresh scratch ablation learner"
        elif ablation_candidate:
            learner_nod_manager.initialize_ablation_from_behavior(
                nod_manager.checkpoint_state()
            )
        elif not learner_nod_manager.load_checkpoint(
            nod_manager.checkpoint_state(), load_optimizer=False
        ):
            raise ValueError(
                "Unable to initialize candidate NOD from the behavior NOD"
            )
        if not getattr(parameters, "nod_predict_future_quantile", False):
            learner_nod_manager.model.requires_grad_(True)
        behavior_ids = {id(p) for p in nod_manager.model.parameters()}
        learner_ids = {id(p) for p in learner_nod_manager.model.parameters()}
        if not behavior_ids.isdisjoint(learner_ids):
            raise RuntimeError("Behavior and learner NOD parameters must be disjoint")
        print('[INFO] Candidate-only NOD training: Policy, Safety and behavior NOD fixed; '
              f'learner initialization={getattr(parameters, "nod_candidate_init_mode", "behavior")}')
    checkpoint_nod_manager = learner_nod_manager or nod_manager

    # Loading probes and NOD parameter updates invalidate recurrent online
    # state. The next real rollout always starts from a coherent fresh state.
    nod_manager.reset_online_state()
    if parameters.safety_value_actor_finetune:
        # Match the task baseline in the frozen-Value and refreshed-Value runs.
        critic.requires_grad_(False)

    collector = SyncDataCollectorCustom(
        env,
        policy,
        priority_module=priority_module,
        device=parameters.device,
        storing_device=parameters.device,
        frames_per_batch=parameters.frames_per_batch,
        total_frames=parameters.total_frames,
    )

    if parameters.is_prb:
        replay_buffer = TensorDictPrioritizedReplayBuffer(
            alpha=0.7,
            beta=0.6,
            storage=LazyTensorStorage(
                parameters.frames_per_batch, device=parameters.device
            ),
            batch_size=parameters.minibatch_size,
            priority_key="td_error",
        )
    else:
        replay_buffer = ReplayBuffer(
            storage=LazyTensorStorage(
                parameters.frames_per_batch, device=parameters.device
            ),  # We store the frames_per_batch collected at each iteration
            sampler=SamplerWithoutReplacement(),
            batch_size=parameters.minibatch_size,  # We will sample minibatches of this size
        )

    train_task_critic = parameters.safety_value_road_control is None
    if not train_task_critic:
        critic.requires_grad_(False)
    loss_module = ClipPPOLoss(
        actor=policy,
        critic=critic,
        clip_epsilon=parameters.clip_epsilon,
        entropy_coef=parameters.entropy_eps,
        normalize_advantage=False,  # Important to avoid normalizing across the agent dimension
    )

    loss_module.set_keys(  # We have to tell the loss where to find the keys
        reward=env.reward_key,
        action=env.action_key,
        sample_log_prob=("agents", "sample_log_prob"),
        value=("agents", "state_value"),
        # These last 2 keys will be expanded to match the reward shape
        done=("agents", "done"),
        terminated=("agents", "terminated"),
    )

    loss_module.make_value_estimator(
        ValueEstimators.GAE, gamma=parameters.gamma, lmbda=parameters.lmbda
    )  # We build GAE
    GAE = loss_module.value_estimator  # Generalized Advantage Estimation

    trainable_parameters = [
        parameter for parameter in loss_module.parameters() if parameter.requires_grad
    ]
    message_parameter_ids = (
        {
            id(parameter)
            for parameter in actor_input_module.aggregator.parameters()
            if parameter.requires_grad
        }
        if use_nod_actor
        else set()
    )
    message_parameters = [
        parameter
        for parameter in trainable_parameters
        if id(parameter) in message_parameter_ids
    ]
    if use_nod_actor and len(message_parameters) != len(message_parameter_ids):
        raise RuntimeError(
            "The NOD message aggregator is not fully registered in the PPO optimizer"
        )
    task_parameters = [
        parameter
        for parameter in trainable_parameters
        if id(parameter) not in message_parameter_ids
    ]
    gate_parameter_ids = (
        {id(p) for p in actor_input_module.evidence_gate.parameters() if p.requires_grad}
        if use_nod_actor and parameters.nod_evidence_gate_mode == "ppo" else set()
    )
    gate_parameters = [p for p in task_parameters if id(p) in gate_parameter_ids]
    if len(gate_parameters) != len(gate_parameter_ids):
        raise RuntimeError("The evidence gate is not fully registered in the PPO optimizer")
    task_parameters = [p for p in task_parameters if id(p) not in gate_parameter_ids]
    actor_body_parameters = [
        p for p in trainable_parameters
        if id(p) in policy_parameter_ids and id(p) not in gate_parameter_ids
    ]
    if gate_parameters and len(actor_body_parameters) != len(policy_parameter_ids - gate_parameter_ids):
        raise RuntimeError("All Actor/message parameters must be identified for staged gate training")
    sequence_gate = (use_nod_actor and parameters.nod_evidence_gate_mode == 'ppo'
                     and parameters.nod_evidence_gate_sequence_length > 1)
    gate_sequence_generator = torch.Generator(device="cpu").manual_seed(int(parameters.seed or 0) ^ 0x47415445)
    if message_parameters:
        message_lr = float(getattr(parameters, "nod_message_lr", 5e-5))
        lr_floor_ratio = float(parameters.lr_min) / max(float(parameters.lr), 1e-12)
        optim = torch.optim.Adam(
            [
                {
                    "params": task_parameters,
                    "lr": float(parameters.lr),
                    "initial_lr": float(parameters.lr),
                    "minimum_lr": float(parameters.lr_min),
                },
                {
                    "params": message_parameters,
                    "lr": message_lr,
                    "initial_lr": message_lr,
                    "minimum_lr": message_lr * lr_floor_ratio,
                },
            ]
        )
    else:
        optim = torch.optim.Adam(
            [
                {
                    "params": task_parameters,
                    "lr": float(parameters.lr),
                    "initial_lr": float(parameters.lr),
                    "minimum_lr": float(parameters.lr_min),
                }
            ]
        )

    if gate_parameters:
        gate_lr = float(parameters.nod_evidence_gate_lr)
        optim.add_param_group(dict(
            params=gate_parameters, lr=gate_lr, initial_lr=gate_lr,
            minimum_lr=gate_lr * float(parameters.lr_min) / max(float(parameters.lr), 1e-12),
        ))

    pbar = tqdm(total=parameters.n_iters, desc="epi_rew_mean = 0")
    wandb_init_attempted = False
    local_metrics_path = os.path.join(parameters.where_to_save, "training_metrics.jsonl")
    if not probe_only:
        with open(local_metrics_path, "w", encoding="utf-8"):
            pass
        print(f"[INFO] Live training metrics: {local_metrics_path}")

    episode_reward_mean_list = []
    collision_agents_rate_list = []
    collision_lanelets_rate_list = []
    collision_total_rate_list = []
    last_nod_metrics = {}
    nod_metrics_list = []
    safety_metrics_list = []
    deadlock_metrics_list = []
    safety_value_metrics_list = []
    shadow_sampler = (DeterministicSafetySampler(parameters, policy, nod_manager, safety_value_manager)
                      if not probe_only and safety_value_manager.enabled and not candidate_only
                      and not safety_value_manager.frozen_for_actor else None)

    t_start = time.time()
    gate_progress = (getattr(actor_input_module.evidence_gate, "training_batches", None)
                     if gate_parameters else None)
    finetune_actor_batches = int(gate_progress.item()) if gate_progress is not None else 0
    aligned_best_score = -math.inf
    compact_intent = safety_value_manager.input_mode == 'compact_v1'
    try:
        for tensordict_data in collector:
            if safety_value_manager.enabled and (parameters.safety_value_opinion_context
                                                 or compact_intent):
                from utilities.nod_marl.value_context import prepare_value_successors
                prepare_value_successors(tensordict_data, policy)
                if compact_intent:
                    from utilities.nod_marl.compact_value import prepare_compact_intents
                    prepare_compact_intents(tensordict_data, policy)
            # Snapshot the same pre-PPO policy on an isolated deterministic rollout.
            shadow_data, shadow_seconds = shadow_sampler.collect() if shadow_sampler else (None, 0.)
            tensordict_data.set(
                ("next", "agents", "done"),
                tensordict_data.get(("next", "done"))
                .unsqueeze(-1)
                .expand(tensordict_data.get_item_shape(("next", env.reward_key))),
            )
            tensordict_data.set(
                ("next", "agents", "terminated"),
                tensordict_data.get(("next", "terminated"))
                .unsqueeze(-1)
                .expand(tensordict_data.get_item_shape(("next", env.reward_key))),
            )

            with torch.no_grad():
                GAE(
                    tensordict_data,
                    params=loss_module.critic_params,
                    target_params=loss_module.target_critic_params,
                )  # Compute GAE and add it to the data

                if priority_module:
                    priority_module.GAE(
                        tensordict_data,
                        params=priority_module.loss_module.critic_params,
                        target_params=priority_module.loss_module.target_critic_params,
                    )

            if opinion_scan:
                from utilities.nod_marl.dgppo import prepare_dgppo_advantage
                result = prepare_dgppo_advantage(
                    safety_value_manager, tensordict_data, loss_module.tensor_keys.advantage,
                    opinion_alpha_spans=probe_opinion_alpha_spans,
                    opinion_warning_margins=probe_opinion_warning_margins,
                )
                return dict(checkpoint=parameters.training_init_checkpoint, seed=seed,
                            scenario=parameters.scenario_type, dt=parameters.dt,
                            rollout_shape=list(tensordict_data.batch_size), **result)

            # Keep task GAE/value_target intact except for the Actor advantage.
            # Freeze the new safety signal for all PPO epochs on this rollout.
            barrier_metrics = prepare_barrier_advantage(
                safety_value_manager, tensordict_data, loss_module.tensor_keys.advantage,
                actor_rollouts=pbar.n if frozen_value_path else None)
            attention_active = bool(gate_parameters) and (
                not frozen_value_path or bool(barrier_metrics['barrier_ready']))
            responsibility_weight = (
                parameters.nod_evidence_gate_supervision_weight
                if not frozen_value_path or attention_active or probe_opinion_attention else 0.)
            if probe_opinion_penalty:
                return {key: value for key, value in barrier_metrics.items()
                        if key.startswith('opinion_penalty_') or key in {
                            'barrier_ready', 'barrier_eligible_count', 'barrier_unsafe_count'}}
            barrier_actor_updates = 0
            freeze_actor = (
                candidate_only
                or actor_warmup_frozen(parameters, safety_value_manager)
            )
            envelope_metrics = envelope_training.prepare(
                tensordict_data, loss_module.tensor_keys.advantage, actor_active=not freeze_actor)
            finetune = parameters.safety_training_mode == 'finetune'
            fixed_ppo_updates = parameters.safety_finetune_fixed_ppo_updates
            kl_stopped = False
            kl_limit_exceeded = False
            ppo_updates = 0
            kl_last = kl_max = 0.
            if finetune:
                barrier_metrics['finetune_actor_frozen'] = float(freeze_actor)
            if auxiliary_only:
                barrier_metrics['auxiliary_only_actor_frozen'] = float(freeze_actor)
            if value_only:
                barrier_metrics['value_only_actor_frozen'] = float(freeze_actor)
            gate_only = bool(gate_parameters and not freeze_actor
                             and finetune_actor_batches < parameters.nod_evidence_gate_only_iters)
            scored_snapshot = None
            scored_selection = None
            scored_best = scored_periodic = False
            scored_phase = (not frozen_value_path or
                            pbar.n >= parameters.safety_barrier_warmup_batches + parameters.dgppo_ramp_batches)
            if parameters.training_checkpoint_preupdate and not freeze_actor and scored_phase:
                # Collection is complete but PPO, NOD and Value have not updated
                # any weights. Save this exact bundle for the score of this rollout.
                score_done = tensordict_data.get(("next", "agents", "done"))
                scored_reward = float(tensordict_data.get(
                    ("next", "agents", "episode_reward"))[score_done].mean())
                scored_best = math.isfinite(scored_reward) and scored_reward > aligned_best_score
                control_batch = pbar.n + 1 - actor_warmup_batches(parameters)
                interval = parameters.training_checkpoint_interval
                scored_periodic = bool(math.isfinite(scored_reward) and interval
                                       and control_batch > 0 and control_batch % interval == 0)
                if scored_best or scored_periodic:
                    scored_states = dict(
                        policy=policy.state_dict(), critic=critic.state_dict(),
                        nod=checkpoint_nod_manager.checkpoint_state(),
                    )
                    if safety_value_manager.enabled:
                        scored_states['safety_value'] = safety_value_manager.checkpoint_state()
                    if safety_manager.enabled:
                        scored_states['safety_critic'] = safety_manager.checkpoint_state()
                    if deadlock_manager.enabled:
                        scored_states['deadlock_critic'] = deadlock_manager.checkpoint_state()
                    scored_snapshot = snapshot_state(scored_states)
                    scored_selection = dict(
                        weights_timing="before_current_rollout_optimization",
                        reward_source="collected_rollout_episode_mean",
                        scored_iteration=int(pbar.n + 1),
                        policy_update_batches=int(pbar.n if frozen_value_path else finetune_actor_batches),
                        phase="A_only" if gate_only else "joint",
                        raw_reward=scored_reward,
                    )
            if barrier_metrics['barrier_active'] or envelope_metrics['envelope_active']:
                # NOD's preceding supervised step may leave gradients attached.
                # Clear those before checking isolation of this PPO backward.
                nod_manager.optimizer.zero_grad(set_to_none=True)

            # Update sample priorities
            if parameters.is_prb:
                td_error = compute_td_error(tensordict_data, gamma=0.9)
                tensordict_data.set(
                    ("td_error"), td_error
                )  # Adding TD error to the tensordict_data

                assert (
                    tensordict_data["td_error"].min() >= 0
                ), "TD error must be greater than 0"

            if responsibility_weight:
                responsibility, valid = nod_manager.actor_responsibility_targets(tensordict_data)
                tensordict_data.set(('agents', 'opinion_target'), responsibility)
                tensordict_data.set(('agents', 'opinion_target_valid'), valid)
            data_view = tensordict_data.reshape(
                -1
            )  # Flatten the batch size to shuffle data
            sequence_data = (ordered_gate_windows(tensordict_data, parameters.nod_evidence_gate_sequence_length)
                             if sequence_gate else None)
            if probe_opinion_attention:
                probe = sequence_data[:parameters.minibatch_size // parameters.nod_evidence_gate_sequence_length].clone()
                with torch.no_grad():
                    cached_z = sequence_data.get(('agents', 'info', 'nod_actor_edge_context'))[..., -1]
                    replay_z, _ = actor_input_module.replay_opinion_windows(sequence_data)
                    dist = loss_module.actor.get_dist(probe, params=loss_module.actor_params)
                    kl = approximate_policy_kl(dist.log_prob(probe.get(('agents', 'action'))),
                                               probe.get(('agents', 'sample_log_prob')))
                gradient_norm = 0.
                calibration_gradient_norm = 0.
                if gate_parameters:
                    ppo = loss_module(probe)['loss_objective']
                    gradients = torch.autograd.grad(ppo, gate_parameters)
                    gradient_norm = sum(float(g.square().sum()) for g in gradients) ** .5
                    calibration = actor_input_module.responsibility_supervision_loss(probe)
                    if calibration is not None:
                        gradients = torch.autograd.grad(calibration, gate_parameters)
                        calibration_gradient_norm = sum(float(g.square().sum()) for g in gradients) ** .5
                return dict(
                    responsibility_sample_count=int(sequence_data.get(('agents', 'opinion_target_valid')).sum()),
                    attention_frozen=parameters.nod_evidence_gate_freeze,
                    max_replay_opinion_error=float((replay_z - cached_z).abs().amax()),
                    replay_action_kl=float(kl),
                    attention_ppo_gradient_norm=gradient_norm,
                    attention_calibration_gradient_norm=calibration_gradient_norm,
                    attention_weighted_calibration_gradient_norm=(
                        responsibility_weight * calibration_gradient_norm
                    ),
                    opinion_alpha_applied_count=barrier_metrics['opinion_applied_count'],
                    opinion_alpha_agent_flip_rate=barrier_metrics['opinion_agent_flip_rate'],
                )
            if sequence_data is None:
                replay_buffer.extend(data_view)
            action_probe = None
            if parameters.safety_control_mode in {'barrier_opinion', 'dgppo'} or (
                    parameters.nod_freeze_training and parameters.safety_control_mode == 'barrier_fixed'):
                with torch.no_grad():
                    if sequence_data is not None:
                        probe_windows = max(1, 128 // parameters.nod_evidence_gate_sequence_length)
                        action_probe = sequence_data[:min(probe_windows, sequence_data.shape[0])].detach().clone()
                    else:
                        action_probe = data_view[:min(128, data_view.numel())].detach().clone()
                    before_mode = loss_module.actor.get_dist(action_probe, params=loss_module.actor_params).mode.clone()
                    before_scale = action_probe.get(('agents', 'scale')).clone()
                    if parameters.safety_control_mode == 'dgppo':
                        before_log_prob = loss_module.actor.get_dist(action_probe, params=loss_module.actor_params).log_prob(
                            action_probe.get(('agents', 'action'))).clone()
            # replay_buffer.update_tensordict_priority() # Not necessary, as priorities were updated automatically when calling `replay_buffer.extend()`

            last_loss_value = None
            continuity_losses = []
            gate_before = [p.detach().clone() for p in gate_parameters]
            message_before = [p.detach().clone() for p in message_parameters] if gate_parameters else []
            body_before = [p.detach().clone() for p in actor_body_parameters] if gate_parameters else []
            gate_grad_norms = []
            message_grad_norms = []
            gate_preupdate_kl = 0.0
            if sequence_gate and action_probe is not None:
                gate_preupdate_kl = float(approximate_policy_kl(
                    before_log_prob, action_probe.get(('agents', 'sample_log_prob'))))
            for _ in range(0 if freeze_actor else parameters.num_epochs):
                if sequence_data is not None:
                    sequence_order = torch.randperm(sequence_data.shape[0], generator=gate_sequence_generator)
                # print("[DEBUG] for _ in range(parameters.num_epochs):")
                for minibatch_index in range(parameters.frames_per_batch // parameters.minibatch_size):
                    # sample a batch of data
                    if sequence_data is not None:
                        windows_per_batch = parameters.minibatch_size // parameters.nod_evidence_gate_sequence_length
                        indices = sequence_order[
                            minibatch_index * windows_per_batch:(minibatch_index + 1) * windows_per_batch
                        ].to(sequence_data.device)
                        mini_batch_data = sequence_data[indices].detach().clone()
                    else:
                        mini_batch_data, info = replay_buffer.sample(return_info=True)

                    loss_vals = loss_module(mini_batch_data)

                    loss_value = loss_vals["loss_objective"]
                    if train_task_critic:
                        loss_value = loss_value + loss_vals["loss_critic"]
                    loss_value = loss_value + loss_vals["loss_entropy"]

                    combined_loss = loss_value
                    if responsibility_weight and gate_parameters:
                        calibration = actor_input_module.responsibility_supervision_loss(mini_batch_data)
                        if calibration is not None:
                            combined_loss = combined_loss + responsibility_weight * calibration
                    if parameters.control_continuity_weight > 0:
                        from utilities.control_continuity import control_continuity_loss
                        continuity_td = mini_batch_data.detach().clone()
                        requested_control = loss_module.actor.get_dist(
                            continuity_td, params=loss_module.actor_params).mode
                        continuity_loss = control_continuity_loss(
                            requested_control, continuity_td, parameters)
                        combined_loss = combined_loss + continuity_loss
                        continuity_losses.append(float(continuity_loss.detach()))
                    if safety_manager.constraint_ready:
                        # Preserve rollout actions/log-probs and reuse cached NOD context.
                        # Use the same functional Actor parameters as ClipPPOLoss.
                        actor_td = mini_batch_data.detach().clone()
                        action = loss_module.actor.get_dist(
                            actor_td, params=loss_module.actor_params
                        ).mode
                        combined_loss = combined_loss + safety_manager.actor_loss(actor_td, action)

                    assert not combined_loss.isnan().any()
                    assert not combined_loss.isinf().any()

                    # PPO updates Actor, message aggregator, optional evidence
                    # gate and task Critic; the NOD predictor remains separate.
                    optim.zero_grad()
                    combined_loss.backward()
                    freeze_actor_body_gradients(actor_body_parameters, gate_only)
                    if not attention_active:
                        for parameter in gate_parameters:
                            parameter.grad = None
                    if gate_parameters:
                        squared_grad = sum(
                            float(p.grad.detach().square().sum())
                            for p in gate_parameters if p.grad is not None
                        )
                        gate_grad_norms.append(squared_grad ** 0.5)
                        message_grad_norms.append(sum(
                            float(p.grad.detach().square().sum())
                            for p in message_parameters if p.grad is not None
                        ) ** 0.5)
                    if barrier_metrics['barrier_active']:
                        task_advantage = mini_batch_data.get(('agents', 'barrier_task_advantage'))
                        barrier_actor_updates += int(bool((mini_batch_data.get(
                            loss_module.tensor_keys.advantage) != task_advantage).any()))
                        assert all(p.grad is None for p in safety_value_manager.model.parameters())
                        assert all(p.grad is None for p in nod_manager.model.parameters())
                    if envelope_metrics['envelope_active']:
                        assert all(p.grad is None for p in nod_manager.model.parameters())
                        assert all(p.grad is None for p in safety_value_manager.model.parameters())
                    if safety_manager.constraint_ready:
                        assert all(p.grad is None for p in safety_manager.model.parameters()), (
                            "Actor penalty must not backpropagate into Safety Critic parameters"
                        )

                    # Track the PPO task loss for logging.
                    last_loss_value = combined_loss.detach().mean().item()

                    torch.nn.utils.clip_grad_norm_(
                        loss_module.parameters(), parameters.max_grad_norm
                    )  # Optional

                    optim.step()
                    optim.zero_grad()
                    ppo_updates += 1
                    if finetune:
                        with torch.no_grad():
                            probe_td = mini_batch_data.detach().clone()
                            new_log_prob = loss_module.actor.get_dist(
                                probe_td, params=loss_module.actor_params).log_prob(
                                    mini_batch_data.get(('agents', 'action')))
                            kl_last = float(approximate_policy_kl(
                                new_log_prob, mini_batch_data.get(('agents', 'sample_log_prob'))))
                        kl_max = max(kl_max, kl_last)
                        if kl_last > parameters.safety_finetune_target_kl:
                            kl_limit_exceeded = True
                            if not fixed_ppo_updates:
                                kl_stopped = True
                                break
                        if fixed_ppo_updates and ppo_updates >= fixed_ppo_updates:
                            break

                    if priority_module:
                        priority_module.compute_losses_and_optimize(mini_batch_data)

                    if parameters.is_prb:
                        # Recalculate loss
                        frozen_advantage = mini_batch_data.get(loss_module.tensor_keys.advantage).clone()
                        with torch.no_grad():
                            GAE(
                                mini_batch_data,
                                params=loss_module.critic_params,
                                target_params=loss_module.target_critic_params,
                            )
                            if parameters.is_using_prioritized_marl:
                                priority_module.GAE(
                                    tensordict_data,
                                    params=priority_module.loss_module.critic_params,
                                    target_params=priority_module.loss_module.target_critic_params,
                                )
                        # Recalculate the TD errors of the sampled minibatch with updated model weights and update priorities in the buffer
                        new_td_errors = compute_td_error(mini_batch_data, gamma=0.9)
                        mini_batch_data.set("td_error", new_td_errors)
                        replay_buffer.update_tensordict_priority(mini_batch_data)
                        if barrier_metrics['barrier_active'] or envelope_metrics['envelope_active']:
                            mini_batch_data.set(loss_module.tensor_keys.advantage, frozen_advantage)
                if kl_stopped or (fixed_ppo_updates and ppo_updates >= fixed_ppo_updates):
                    break
            if finetune:
                finetune_actor_batches += int(ppo_updates > 0)
                if gate_progress is not None:
                    gate_progress.fill_(finetune_actor_batches)
                barrier_metrics.update(finetune_ppo_updates=float(ppo_updates),
                                       finetune_kl_last=kl_last, finetune_kl_max=kl_max,
                                       finetune_kl_stopped=float(kl_stopped))
                if fixed_ppo_updates:
                    barrier_metrics.update(finetune_ppo_update_budget=float(fixed_ppo_updates),
                                           finetune_kl_limit_exceeded=float(kl_limit_exceeded))
            if frozen_value_path:
                barrier_metrics['joint_ppo_updates'] = float(ppo_updates)
                if attention_active and ppo_updates and gate_progress is not None:
                    gate_progress.add_(1)
            if action_probe is not None:
                with torch.no_grad():
                    after_mode = loss_module.actor.get_dist(action_probe, params=loss_module.actor_params).mode
                    barrier_metrics['actor_probe_mode_delta_abs'] = float((after_mode - before_mode).abs().mean())
                    barrier_metrics['actor_probe_scale_delta_abs'] = float((action_probe.get(('agents', 'scale')) - before_scale).abs().mean())
                    barrier_metrics['actor_probe_count'] = float(action_probe.numel())
                    if parameters.safety_control_mode == 'dgppo':
                        after_log_prob = loss_module.actor.get_dist(action_probe, params=loss_module.actor_params).log_prob(
                            action_probe.get(('agents', 'action')))
                        unsafe = action_probe.get(('agents', 'barrier_violation_mask')).squeeze(-1)
                        change = (after_log_prob - before_log_prob).reshape_as(unsafe)[unsafe]
                        barrier_metrics['actor_unsafe_probe_count'] = float(unsafe.sum())
                        barrier_metrics['actor_unsafe_log_prob_delta_mean'] = float(change.mean()) if change.numel() else 0.
                        if envelope_training.enabled:
                            penalized = action_probe.get(('agents', 'envelope_penalty')).squeeze(-1) > 0
                            delta = (after_log_prob-before_log_prob).reshape_as(penalized)[penalized]
                            envelope_metrics['envelope_penalized_probe_count'] = float(penalized.sum())
                            envelope_metrics['envelope_penalized_log_prob_delta_mean'] = (
                                float(delta.mean()) if delta.numel() else 0.)
                            gated = action_probe.get(('agents', 'envelope_gate_mask')).squeeze(-1)
                            gated_delta = (after_log_prob-before_log_prob).reshape_as(gated)[gated]
                            envelope_metrics['envelope_gated_probe_count'] = float(gated.sum())
                            envelope_metrics['envelope_gated_log_prob_delta_mean'] = (
                                float(gated_delta.mean()) if gated_delta.numel() else 0.)
            constraint_metrics = (
                {"candidate_only_frozen": 1.0}
                if candidate_only
                else safety_manager.finish_actor_update()
            )
            # Supervised NOD uses ordered physical pair features. The optional
            # PPO gate instead learns through scalar-opinion replay inside the
            # Actor (one step or an ordered truncated recurrent window).
            nod_update_interval = max(
                1, int(getattr(parameters, "nod_update_interval", 10))
            )
            training_nod_manager = (
                learner_nod_manager if candidate_only else nod_manager
            )
            auxiliary_nod_frozen = nod_budget is not None and pbar.n >= nod_budget
            nod_frozen = parameters.nod_freeze_training or auxiliary_nod_frozen
            should_update_nod = (pbar.n % nod_update_interval) == 0 and (
                candidate_only or not nod_frozen
            )
            if should_update_nod:
                last_nod_metrics = training_nod_manager.train_on_rollout(
                    tensordict_data
                )
                last_nod_metrics["update_skipped"] = 0.0
            else:
                last_nod_metrics = dict(last_nod_metrics)
                last_nod_metrics["optimizer_updates"] = 0.0
                last_nod_metrics["update_skipped"] = 1.0
            last_nod_metrics['training_frozen'] = float(
                nod_frozen and not candidate_only
            )
            last_nod_metrics['behavior_nod_frozen'] = float(nod_frozen)
            if nod_budget is not None and pbar.n + 1 == nod_budget:
                nod_manager.model.requires_grad_(False)
                nod_manager.optimizer.zero_grad(set_to_none=True)
                print(f'[INFO] NOD frozen after round {nod_budget}; Safety Value fitting continues')
            last_nod_metrics['candidate_only'] = float(candidate_only)
            if responsibility_weight:
                with torch.no_grad():
                    cached_z = sequence_data.get(('agents', 'info', 'nod_actor_edge_context'))[..., -1]
                    active = sequence_data.get(('agents', 'info', 'nod_evidence_gate_context'))[..., -1].bool()
                    target = sequence_data.get(('agents', 'opinion_target'))
                    valid = sequence_data.get(('agents', 'opinion_target_valid'))
                    replay_z, _ = actor_input_module.replay_opinion_windows(sequence_data)
                    last_nod_metrics.update(
                        responsibility_sample_count=float(valid.sum()),
                        attention_frozen=float(parameters.nod_evidence_gate_freeze),
                        opinion_replay_delta_abs=float((replay_z - cached_z)[active].abs().mean()) if active.any() else 0.,
                        responsibility_brier_before=float((0.5 * (1 + cached_z[valid]) - target[valid]).square().mean())
                        if valid.any() else 0.,
                        responsibility_brier_after=float((0.5 * (1 + replay_z[valid]) - target[valid]).square().mean())
                        if valid.any() else 0.,
                    )
            if gate_parameters:
                last_nod_metrics.update(
                    evidence_gate_ppo_updates=float(ppo_updates if attention_active else 0),
                    actor_message_grad_norm_mean=(sum(message_grad_norms) / len(message_grad_norms)
                                                  if message_grad_norms else 0.0),
                    actor_message_parameter_delta_l2=sum(
                        float((p.detach() - before).square().sum())
                        for p, before in zip(message_parameters, message_before)
                    ) ** 0.5,
                    evidence_gate_grad_norm_mean=(sum(gate_grad_norms) / len(gate_grad_norms)
                                                 if gate_grad_norms else 0.0),
                    evidence_gate_parameter_delta_l2=sum(
                        float((p.detach() - before).square().sum())
                        for p, before in zip(gate_parameters, gate_before)
                    ) ** 0.5,
                    evidence_gate_only_phase=float(gate_only),
                    control_weight_target_attention=float(parameters.nod_evidence_gate_target == "attention"),
                    evidence_gate_training_batches=float(
                        gate_progress.item() if gate_progress is not None else finetune_actor_batches),
                    evidence_gate_replay_sequence_length=float(parameters.nod_evidence_gate_sequence_length),
                    evidence_gate_preupdate_kl=gate_preupdate_kl,
                    evidence_gate_body_parameter_delta_l2=sum(
                        float((p.detach() - before).square().sum())
                        for p, before in zip(actor_body_parameters, body_before)
                    ) ** 0.5,
                )
                if gate_only:
                    assert all(torch.equal(p.detach(), before)
                               for p, before in zip(actor_body_parameters, body_before)), (
                        "Gate-only optimization must preserve Actor and message weights"
                    )
                gate_context = tensordict_data.get(('agents', 'info', 'nod_evidence_gate_context'))
                weight = tensordict_data.get(('agents', 'info', 'nod_evidence_weight'))
                valid = gate_context[..., -1].bool()
                if bool(valid.any()):
                    last_nod_metrics.update(
                        evidence_weight_mean=float(weight[valid].mean()),
                        evidence_weight_min=float(weight[valid].min()),
                        evidence_weight_max=float(weight[valid].max()),
                        evidence_weight_risk_delta_abs=float(
                            (weight[valid] - gate_context[..., -5][valid]).abs().mean()),
                    )
                    if parameters.nod_evidence_gate_target == "attention":
                        last_nod_metrics.update(
                            attention_rl_mean=float(weight[valid].mean()),
                            attention_prior_mean=float(gate_context[..., -5][valid].mean()),
                            attention_prior_delta_abs=float(
                                (weight[valid] - gate_context[..., -5][valid]).abs().mean()),
                        )
            nod_manager.reset_online_state()
            if learner_nod_manager is not None:
                learner_nod_manager.reset_online_state()
            if use_nod_actor:
                actor_message = tensordict_data.get(
                    ("agents", "info", "nod_actor_message"), default=None
                )
                actor_edge_mask = tensordict_data.get(
                    ("agents", "info", "nod_actor_edge_mask"), default=None
                )
                actor_attention = tensordict_data.get(
                    ("agents", "info", "nod_actor_message_attention"), default=None
                )
                context_ready = tensordict_data.get(
                    ("agents", "info", "nod_actor_context_ready"), default=None
                )
                if actor_message is not None:
                    last_nod_metrics["actor_message_l2_mean"] = float(
                        torch.linalg.vector_norm(actor_message.detach(), dim=-1).mean()
                    )
                if actor_edge_mask is not None:
                    last_nod_metrics["actor_active_edge_ratio"] = float(
                        actor_edge_mask.detach().float().mean()
                    )
                if actor_attention is not None and actor_edge_mask is not None:
                    valid_receivers = actor_edge_mask.detach().bool().any(
                        dim=-1
                    )
                    entropy = -(
                        actor_attention.detach().clamp_min(1e-8)
                        * actor_attention.detach().clamp_min(1e-8).log()
                    ).sum(dim=-1)
                    last_nod_metrics["actor_attention_entropy_mean"] = (
                        float(entropy[valid_receivers].mean())
                        if bool(valid_receivers.any())
                        else 0.0
                    )
                if context_ready is not None:
                    last_nod_metrics["actor_context_ready_ratio"] = float(
                        context_ready.detach().float().mean()
                    )
            nod_metrics_list.append(dict(last_nod_metrics))

            # Fit Safety only after the Actor update; its weights were frozen for
            # the optional action penalty. Deadlock remains an independent learner.
            safety_metrics = (
                {"enabled": float(safety_manager.enabled), "training_frozen": 1.0}
                if candidate_only
                else safety_manager.train_on_rollout(tensordict_data)
            )
            safety_metrics.update(constraint_metrics)
            safety_metrics_list.append(safety_metrics)
            deadlock_metrics = (
                {"enabled": float(deadlock_manager.enabled), "training_frozen": 1.0}
                if candidate_only
                else deadlock_manager.train_on_rollout(tensordict_data)
            )
            deadlock_metrics_list.append(deadlock_metrics)
            safety_value_metrics = (
                {"enabled": float(safety_value_manager.enabled), "training_frozen": 1.0}
                if candidate_only or safety_value_manager.frozen_for_actor
                else safety_value_manager.train_on_rollout(shadow_data)
                if shadow_sampler
                else {}
            )
            if shadow_sampler:
                safety_value_metrics.update(shadow_sampler.last_metrics)
                safety_value_metrics["sampling_seconds"] = shadow_seconds
            safety_value_metrics.update(barrier_metrics)
            envelope_training.actor_batches += int(ppo_updates > 0)
            envelope_metrics['envelope_actor_batches'] = float(envelope_training.actor_batches)
            safety_value_metrics.update(envelope_metrics)
            safety_value_metrics['actor_updates'] = float(barrier_actor_updates)
            if parameters.control_rate_limits:
                safety_value_metrics['control_continuity_loss'] = (
                    float(np.mean(continuity_losses)) if continuity_losses else 0.)
                safety_value_metrics['control_continuity_valid_ratio'] = float(
                    tensordict_data.get(('agents', 'info', 'control_continuity_valid')).float().mean())
            safety_value_metrics['shadow_only'] = float(not barrier_metrics['barrier_enabled'])
            safety_value_metrics_list.append(safety_value_metrics)

            collector.update_policy_weights_()  # Updates the policy weights if the policy of the data collector and the trained policy live on different devices

            # Logging
            done = tensordict_data.get(("next", "agents", "done"))
            episode_reward_mean_raw = (
                tensordict_data.get(("next", "agents", "episode_reward"))[done]
                .mean()
                .item()
            )
            episode_reward_mean = round(episode_reward_mean_raw, 2)
            episode_reward_mean_list.append(episode_reward_mean_raw)

            def _safe_get(td, key_path):
                try:
                    return td.get(key_path)
                except Exception:
                    return None

            coll_agents = _safe_get(
                tensordict_data,
                ("next", "agents", "info", "is_collision_with_agents"),
            )
            if coll_agents is None:
                coll_agents = _safe_get(
                    tensordict_data, ("agents", "info", "is_collision_with_agents")
                )

            coll_lane = _safe_get(
                tensordict_data,
                ("next", "agents", "info", "is_collision_with_lanelets"),
            )
            if coll_lane is None:
                coll_lane = _safe_get(
                    tensordict_data, ("agents", "info", "is_collision_with_lanelets")
                )

            def _rate(tensor_bool):
                try:
                    if tensor_bool is None:
                        return 0.0
                    return tensor_bool.to(torch.float32).reshape(-1).mean().item()
                except Exception:
                    return 0.0

            collision_agents_rate = _rate(coll_agents)
            collision_lanelets_rate = _rate(coll_lane)
            collision_total_rate = min(1.0, collision_agents_rate + collision_lanelets_rate)

            collision_agents_rate_list.append(collision_agents_rate)
            collision_lanelets_rate_list.append(collision_lanelets_rate)
            collision_total_rate_list.append(collision_total_rate)

            pbar.set_description(
                f"Episode mean reward = {episode_reward_mean:.2f} | collision = {collision_total_rate:.4f}",
                refresh=False,
            )

            # env.scenario.iter = pbar.n # A way to pass the information from the training algorithm to the environment

            # Do not select an unchanged warmup Actor as the best fine-tuned model.
            if (parameters.is_save_intermediate_model and not (auxiliary_only or value_only)
                    and not (finetune and freeze_actor)):
                # Update the current mean episode reward
                parameters.episode_reward_mean_current = episode_reward_mean
                save_data.episode_reward_mean_list = episode_reward_mean_list
                save_data.collision_agents_rate_list = collision_agents_rate_list
                save_data.collision_lanelets_rate_list = collision_lanelets_rate_list
                save_data.collision_total_rate_list = collision_total_rate_list
                save_data.nod_metrics_list = nod_metrics_list
                save_data.safety_metrics_list = safety_metrics_list
                save_data.deadlock_metrics_list = deadlock_metrics_list
                save_data.safety_value_metrics_list = safety_value_metrics_list

                if parameters.training_checkpoint_preupdate:
                    if scored_best:
                        aligned_best_score = scored_selection['raw_reward']
                        parameters.episode_reward_intermediate = round(aligned_best_score, 2)
                        parameters.episode_reward_mean_current = parameters.episode_reward_intermediate
                        parameters.model_name = f"reward{parameters.episode_reward_intermediate:.2f}"
                        save_data.checkpoint_selection = dict(scored_selection)
                        write_scored_checkpoint(
                            parameters.where_to_save, parameters.model_name,
                            scored_snapshot, save_data.to_dict(),
                        )
                        delete_files_with_lower_mean_reward(parameters)
                        pbar.write(f"[INFO] Iteration {scored_selection['scored_iteration']}: "
                                   f"saved best checkpoint {parameters.model_name} "
                                   f"(reward {aligned_best_score:.4f})")
                    if scored_periodic:
                        periodic_directory = os.path.join(parameters.where_to_save, 'iterations',
                            f"iteration{scored_selection['scored_iteration']:04d}") + os.sep
                        prefix = f"reward{scored_selection['raw_reward']:.2f}"
                        periodic_data = save_data.to_dict()
                        periodic_data['checkpoint_selection'] = dict(scored_selection)
                        periodic_data['parameters'] = dict(periodic_data['parameters'],
                            where_to_save=periodic_directory, model_name=prefix,
                            episode_reward_mean_current=round(scored_selection['raw_reward'], 2))
                        write_scored_checkpoint(periodic_directory, prefix,
                                                scored_snapshot, periodic_data)
                    # Preserve the chosen snapshot's provenance while extending
                    # its diagnostic history, just as the legacy JSON does.
                    if save_data.checkpoint_selection is not None:
                        parameters.episode_reward_mean_current = parameters.episode_reward_intermediate
                        parameters.model_name = f"reward{parameters.episode_reward_intermediate:.2f}"
                        path = os.path.join(parameters.where_to_save, parameters.model_name + '_data.json')
                        with open(path, 'w') as handle:
                            json.dump(save_data.to_dict(), handle, indent=4)
                elif episode_reward_mean > parameters.episode_reward_intermediate:
                    # Save the model if it improves the mean episode reward sufficiently enough
                    parameters.episode_reward_intermediate = episode_reward_mean

                    if (
                        parameters.is_using_prioritized_marl
                        and parameters.prioritization_method.lower() == "marl"
                    ):
                        save(
                            parameters=parameters,
                            save_data=save_data,
                            policy=policy,
                            critic=critic,
                            priority_policy=priority_module.policy,
                            priority_critic=priority_module.critic,
                            nod_checkpoint=checkpoint_nod_manager.checkpoint_state()
                            if nod_manager.enabled
                            else None,
                            safety_value_checkpoint=safety_value_manager.checkpoint_state(),
                            safety_checkpoint=safety_manager.checkpoint_state()
                            if safety_manager.enabled else None,
                            deadlock_checkpoint=deadlock_manager.checkpoint_state()
                            if deadlock_manager.enabled else None,
                        )
                    else:
                        save(
                            parameters=parameters,
                            save_data=save_data,
                            policy=policy,
                            critic=critic,
                            nod_checkpoint=checkpoint_nod_manager.checkpoint_state()
                            if nod_manager.enabled
                            else None,
                            safety_value_checkpoint=safety_value_manager.checkpoint_state(),
                            safety_checkpoint=safety_manager.checkpoint_state()
                            if safety_manager.enabled else None,
                            deadlock_checkpoint=deadlock_manager.checkpoint_state()
                            if deadlock_manager.enabled else None,
                        )
                else:
                    # Save only the mean episode reward list and parameters
                    parameters.episode_reward_mean_current = (
                        parameters.episode_reward_intermediate
                    )
                    save(
                        parameters=parameters,
                        save_data=save_data,
                        policy=None,
                        critic=None,
                        priority_policy=None,
                        priority_critic=None,
                        nod_checkpoint=None,
                    )

            # Learning rate schedule
            for param_group in optim.param_groups:
                # Keep the message encoder on its own smaller learning-rate scale.
                progress_remaining = max(
                    0.0, 1.0 - (float(pbar.n) / max(1, parameters.n_iters))
                )
                if finetune:
                    progress_remaining = max(0., 1. - finetune_actor_batches / max(
                        1, parameters.n_iters - actor_warmup_batches(parameters)))
                initial_lr = float(param_group["initial_lr"])
                minimum_lr = float(param_group["minimum_lr"])
                param_group["lr"] = minimum_lr + (
                    initial_lr - minimum_lr
                ) * progress_remaining
                if pbar.n % 10 == 0:
                    print(f"Learning rate updated to {param_group['lr']}.")

            # Always persist locally before attempting optional network logging.
            log_payload = {
                "reward/episode_mean": episode_reward_mean,
                "collision/agents_rate": collision_agents_rate,
                "collision/lanelets_rate": collision_lanelets_rate,
                "collision/total_rate": collision_total_rate,
            }

            # Log current learning rate
            try:
                current_lr = float(optim.param_groups[0]["lr"])  # main optimizer LR
                log_payload["optim/lr"] = current_lr
            except Exception:
                pass

            if last_loss_value is not None:
                log_payload["loss/total"] = last_loss_value
            for metric_name, metric_value in last_nod_metrics.items():
                log_payload[f"nod/{metric_name}"] = metric_value
            for metric_name, metric_value in safety_metrics.items():
                log_payload[f"safety/{metric_name}"] = metric_value
            for metric_name, metric_value in safety_value_metrics.items():
                log_payload[f"safety_value/{metric_name}"] = metric_value
            for metric_name, metric_value in deadlock_metrics.items():
                log_payload[f"deadlock/{metric_name}"] = metric_value
            with open(local_metrics_path, "a", encoding="utf-8") as metrics_file:
                metrics_file.write(json.dumps({"iteration": int(pbar.n) + 1,
                                               **log_payload}) + "\n")

            if (wandb is not None and getattr(wandb, "run", None) is None
                    and not wandb_init_attempted):
                wandb_init_attempted = True
                try:
                    wandb.init(
                        project=os.getenv("WANDB_PROJECT", "sigmarl-traffic"),
                        name=os.getenv("WANDB_RUN_NAME", "mappo-cavs"),
                    )
                except Exception as exc:
                    print(f"[WARN] W&B initialization failed ({type(exc).__name__}); "
                          "no retries this run. Local metrics remain available.")

            if wandb is not None and getattr(wandb, "run", None) is not None:
                wandb.log(log_payload, step=pbar.n)

            pbar.update()

    finally:
        if shadow_sampler:
            shadow_sampler.close()
        if probe_only:
            collector.shutdown()
            pbar.close()

    if candidate_only or auxiliary_only or value_only or parameters.safety_value_opinion_context or safety_value_manager.compact:
        # Candidate quality is independent of the frozen behavior reward, so
        # keep the complete diagnostics without selecting NOD by that reward.
        save_data.episode_reward_mean_list = episode_reward_mean_list
        save_data.collision_agents_rate_list = collision_agents_rate_list
        save_data.collision_lanelets_rate_list = collision_lanelets_rate_list
        save_data.collision_total_rate_list = collision_total_rate_list
        save_data.nod_metrics_list = nod_metrics_list
        save_data.safety_metrics_list = safety_metrics_list
        save_data.deadlock_metrics_list = deadlock_metrics_list
        save_data.safety_value_metrics_list = safety_value_metrics_list
        if episode_reward_mean_list:
            parameters.episode_reward_mean_current = episode_reward_mean_list[-1]
        if not (parameters.safety_value_opinion_context or safety_value_manager.compact):
            save(parameters=parameters, save_data=save_data)
        if auxiliary_only or value_only or parameters.safety_value_opinion_context or safety_value_manager.compact:
            if parameters.safety_value_opinion_context or safety_value_manager.compact:
                save_data.checkpoint_selection = dict(
                    weights_timing='after_final_optimization',
                    reward_source='last_rollout_before_final_optimization_not_final_model_score',
                    completed_iterations=len(episode_reward_mean_list),
                    initialization=parameters.training_init_checkpoint,
                    frozen_safety_value_initialization=parameters.safety_value_frozen_checkpoint,
                    bundle=('final_policy_critic_nod_safety_value' if safety_value_manager.enabled
                            else 'final_policy_critic_nod'),
                    road_geometry=parameters.road_safety_geometry,
                    value_context=(safety_value_manager.input_mode if safety_value_manager.compact else
                                   'causal_opinion_history' if safety_value_manager.enabled else 'disabled'),
                )
            with open(parameters.where_to_save + 'final_data.json', 'w') as handle:
                json.dump(save_data.to_dict(), handle, indent=4)

    # Save the final model
    torch.save(policy.state_dict(), parameters.where_to_save + "final_policy.pth")
    torch.save(critic.state_dict(), parameters.where_to_save + "final_critic.pth")
    if safety_value_manager.enabled:
        torch.save(safety_value_manager.checkpoint_state(),
                   parameters.where_to_save + "final_safety_value.pth")
    if safety_manager.enabled:
        torch.save(safety_manager.checkpoint_state(),
                   parameters.where_to_save + "final_safety_critic.pth")
    if deadlock_manager.enabled:
        torch.save(deadlock_manager.checkpoint_state(),
                   parameters.where_to_save + "final_deadlock_critic.pth")
    if nod_manager.enabled:
        torch.save(
            checkpoint_nod_manager.checkpoint_state(),
            parameters.where_to_save + "final_nod.pth",
        )
    if (
        parameters.is_using_prioritized_marl
        and parameters.prioritization_method.lower() == "marl"
    ):
        torch.save(
            priority_module.policy.state_dict(),
            parameters.where_to_save + "final_priority_policy.pth",
        )
        torch.save(
            priority_module.critic.state_dict(),
            parameters.where_to_save + "final_priority_critic.pth",
        )

    if parameters.training_checkpoint_preupdate and math.isfinite(aligned_best_score):
        curve_path = os.path.join(parameters.where_to_save,
                                  f"reward{aligned_best_score:.2f}_training_process.pdf")
        save_training_curve(curve_path, episode_reward_mean_list, collision_total_rate_list)

    print(
        colored("[INFO] All files have been saved under:", "black"),
        colored(f"{parameters.where_to_save}", "red"),
    )
    # plt.show()

    training_duration = (time.time() - t_start) / 3600  # seconds to hours
    print(colored(f"[INFO] Training duration: {training_duration:.2f} hours.", "blue"))

    # Finish wandb run if active
    if wandb is not None and getattr(wandb, "run", None):
        wandb.finish()

    return env, policy, priority_module, parameters


if __name__ == "__main__":
    config_file = "configs/current/config_dgppo_nod_gain1_control_finetune.json"
    parameters = Parameters.from_json(config_file)
    env, policy, priority_module, parameters = mappo_cavs(parameters=parameters)
