# Copyright (c) 2024, Chair of Embedded Software (Informatik 11) - RWTH Aachen University.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn

import math

# Tensordict modules
from tensordict.tensordict import TensorDictBase, TensorDict
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor

from torchrl.collectors import SyncDataCollector

# Env
from torchrl.envs import TransformedEnv, StepCounter
from torchrl.envs.utils import (
    set_exploration_type,
    _terminated_or_truncated,
    step_mdp,
    _aggregate_end_of_traj,
    ExplorationType,
)
try:
    from torchrl.envs.utils import _convert_exploration_type
except ImportError:
    # TorchRL >= 0.10 removed this private compatibility helper.
    def _convert_exploration_type(exploration_mode=None, exploration_type=None):
        if exploration_mode is not None:
            return ExplorationType(exploration_mode)
        return exploration_type


from torchrl.envs.common import EnvBase
from torchrl.envs.libs.vmas import VmasEnv


# TorchRL Utils
from torchrl._utils import (
    _check_for_faulty_process,
    _ProcessNoWarn,
    accept_remote_rref_udf_invocation,
    prod,
    RL_WARNINGS,
    VERBOSE,
)

# Losses
from torchrl.objectives import ClipPPOLoss, ValueEstimators

from torchrl.data.utils import DEVICE_TYPING

from vmas.simulator.utils import (
    X,
    Y,
)

# Multi-agent network
from torchrl.modules import MultiAgentMLP, ProbabilisticActor, TanhNormal

# Specs
from torchrl.data import UnboundedContinuousTensorSpec

# Utils
from matplotlib import pyplot as plt
from typing import Callable, Optional, Callable, Optional
from ctypes import byref

from matplotlib import pyplot as plt
import json
import os
import re

from typing import Any, Callable, Dict, Iterator, Optional, Sequence, Tuple, Union

DEFAULT_EXPLORATION_TYPE: ExplorationType = ExplorationType.RANDOM

import warnings

from utilities.constants import AGENTS
def get_model_name(parameters):
    # model_name = f"nags{parameters.n_agents}_it{parameters.n_iters}_fpb{parameters.frames_per_batch}_tfrms{parameters.total_frames}_neps{parameters.num_epochs}_mnbsz{parameters.minibatch_size}_lr{parameters.lr}_mgn{parameters.max_grad_norm}_clp{parameters.clip_epsilon}_gm{parameters.gamma}_lmbda{parameters.lmbda}_etp{parameters.entropy_eps}_mstp{parameters.max_steps}_nenvs{parameters.num_vmas_envs}"
    model_name = f"reward{parameters.episode_reward_mean_current:.2f}"

    return model_name


##################################################
## Custom Classes
##################################################
class TransformedEnvCustom(TransformedEnv):
    """
    Slightly modify the function `rollout`, `_rollout_stop_early`, and `_rollout_nonstop` to enable returning a frame list to save evaluation video
    """

    def rollout(
        self,
        max_steps: int,
        policy: Optional[Callable[[TensorDictBase], TensorDictBase]] = None,
        callback: Optional[Callable[[TensorDictBase], TensorDictBase]] = None,
        auto_reset: bool = True,
        auto_cast_to_device: bool = False,
        break_when_any_done: bool = True,
        return_contiguous: bool = True,
        tensordict: Optional[TensorDictBase] = None,
        out=None,
        is_save_simulation_video: bool = False,
        priority_module=None,
    ):
        """Executes a rollout in the environment.

        The function will stop as soon as one of the contained environments
        returns done=True.

        Args:
            max_steps (int): maximum number of steps to be executed. The actual number of steps can be smaller if
                the environment reaches a done state before max_steps have been executed.
            policy (callable, optional): callable to be called to compute the desired action. If no policy is provided,
                actions will be called using :obj:`env.rand_step()`
                default = None
            callback (callable, optional): function to be called at each iteration with the given TensorDict.
            auto_reset (bool, optional): if ``True``, resets automatically the environment
                if it is in a done state when the rollout is initiated.
                Default is ``True``.
            auto_cast_to_device (bool, optional): if ``True``, the device of the tensordict is automatically cast to the
                policy device before the policy is used. Default is ``False``.
            break_when_any_done (bool): breaks if any of the done state is True. If False, a reset() is
                called on the sub-envs that are done. Default is True.
            return_contiguous (bool): if False, a LazyStackedTensorDict will be returned. Default is True.
            tensordict (TensorDict, optional): if auto_reset is False, an initial
                tensordict must be provided.

        Returns:
            TensorDict object containing the resulting trajectory.

        The data returned will be marked with a "time" dimension name for the last
        dimension of the tensordict (at the ``env.ndim`` index).
        """
        try:
            policy_device = next(policy.parameters()).device
        except (StopIteration, AttributeError):
            policy_device = self.device

        env_device = self.device

        if auto_reset:
            if tensordict is not None:
                raise RuntimeError(
                    "tensordict cannot be provided when auto_reset is True"
                )
            tensordict = self.reset()
        elif tensordict is None:
            raise RuntimeError("tensordict must be provided when auto_reset is False")
        if policy is None:
            policy = self.rand_action

        kwargs = {
            "tensordict": tensordict,
            "auto_cast_to_device": auto_cast_to_device,
            "max_steps": max_steps,
            "policy": policy,
            "policy_device": policy_device,
            "env_device": env_device,
            "callback": callback,
            "is_save_simulation_video": is_save_simulation_video,
            "priority_module": priority_module,
        }
        if break_when_any_done:
            if is_save_simulation_video:
                tensordicts, frame_list = self._rollout_stop_early(
                    **kwargs
                )  # Modification
            else:
                tensordicts = self._rollout_stop_early(**kwargs)
        else:
            if is_save_simulation_video:
                tensordicts, frame_list = self._rollout_nonstop(
                    **kwargs
                )  # Modification
            else:
                tensordicts = self._rollout_nonstop(**kwargs)

        batch_size = self.batch_size if tensordict is None else tensordict.batch_size
        out_td = torch.stack(tensordicts, len(batch_size), out=out)
        if return_contiguous:
            out_td = out_td.contiguous()
        out_td.refine_names(..., "time")

        if is_save_simulation_video:
            return out_td, frame_list  # Modification
        else:
            return out_td

    def _rollout_stop_early(
        self,
        *,
        tensordict,
        auto_cast_to_device,
        max_steps,
        policy,
        policy_device,
        env_device,
        callback,
        is_save_simulation_video,
        priority_module,
    ):
        tensordicts = []

        if is_save_simulation_video:
            frame_list = []

        for i in range(max_steps):
            if auto_cast_to_device:
                tensordict = tensordict.to(policy_device, non_blocking=True)

            if (
                self.base_env.scenario.parameters.is_using_prioritized_marl
                and priority_module
            ):
                tensordict = prioritized_ap_policy(
                    tensordict,
                    policy,
                    priority_module,
                    self.base_env.scenario.observations.nearing_agents_indices,
                    self.base_env.scenario.parameters.prioritization_method,
                )
            else:
                tensordict = policy(tensordict)

            if auto_cast_to_device:
                tensordict = tensordict.to(env_device, non_blocking=True)
            tensordict = self.step(tensordict)
            tensordicts.append(tensordict.clone(False))

            if i == max_steps - 1:
                # we don't truncated as one could potentially continue the run
                break
            tensordict = step_mdp(
                tensordict,
                keep_other=True,
                exclude_action=False,
                exclude_reward=True,
                reward_keys=self.reward_keys,
                action_keys=self.action_keys,
                done_keys=self.done_keys,
            )
            # done and truncated are in done_keys
            # We read if any key is done.
            any_done = _terminated_or_truncated(
                tensordict,
                full_done_spec=self.output_spec["full_done_spec"],
                key=None,
            )
            if any_done:
                break

            if callback is not None:
                if is_save_simulation_video:
                    frame = callback(self, tensordict)  # Modification
                    frame_list.append(frame)
                else:
                    callback(self, tensordict)

        if is_save_simulation_video:
            return tensordicts, frame_list  # Modification
        else:
            return tensordicts

    def _rollout_nonstop(
        self,
        *,
        tensordict,
        auto_cast_to_device,
        max_steps,
        policy,
        policy_device,
        env_device,
        callback,
        is_save_simulation_video,
        priority_module,
    ):
        tensordicts = []
        tensordict_ = tensordict

        if is_save_simulation_video:
            frame_list = []

        for i in range(max_steps):
            if auto_cast_to_device:
                tensordict_ = tensordict_.to(policy_device, non_blocking=True)

            if (
                self.base_env.scenario.parameters.is_using_prioritized_marl
                and priority_module
            ):
                tensordict_ = prioritized_ap_policy(
                    tensordict_,
                    policy,
                    priority_module,
                    self.base_env.scenario.observations.nearing_agents_indices,
                    self.base_env.scenario.parameters.prioritization_method,
                )
            else:
                tensordict_ = policy(tensordict_)
            if auto_cast_to_device:
                tensordict_ = tensordict_.to(env_device, non_blocking=True)
            tensordict, tensordict_ = self.step_and_maybe_reset(tensordict_)
            tensordicts.append(tensordict)
            if i == max_steps - 1:
                # we don't truncated as one could potentially continue the run
                break

            if callback is not None:
                if is_save_simulation_video:
                    frame = callback(self, tensordict)  # Modification
                    frame_list.append(frame)
                else:
                    callback(self, tensordict)

        if is_save_simulation_video:
            return tensordicts, frame_list  # Modification
        else:
            return tensordicts


class SyncDataCollectorCustom(SyncDataCollector):
    """
    Slightly modify the function `rollout` to enable opponent modeling and prioritized action propagation.
    """

    def helper_init(
        self,
        create_env_fn: Union[
            EnvBase, Sequence[Callable[[], EnvBase]]  # noqa: F821
        ],  # noqa: F821
        policy: Optional[
            Union[
                TensorDictModule,
                Callable[[TensorDictBase], TensorDictBase],
            ]
        ],
        *,
        frames_per_batch: int,
        total_frames: int,
        device: DEVICE_TYPING = None,
        storing_device: DEVICE_TYPING = None,
        create_env_kwargs: Union[Dict, None] = None,  # Changed from dict | None
        max_frames_per_traj: Union[int, None] = None,  # Changed from int | None
        init_random_frames: Union[int, None] = None,  # Changed from int | None
        reset_at_each_iter: bool = False,
        postproc: Optional[
            Callable[[TensorDictBase], TensorDictBase]
        ] = None,  # Changed from Callable[...] | None
        split_trajs: Union[bool, None] = None,  # Changed from bool | None
        exploration_type: ExplorationType = DEFAULT_EXPLORATION_TYPE,
        exploration_mode=None,
        return_same_td: bool = False,
        reset_when_done: bool = True,
        interruptor=None,
    ):
        from torchrl.envs.batched_envs import _BatchedEnv

        self.closed = True

        exploration_type = _convert_exploration_type(
            exploration_mode=exploration_mode, exploration_type=exploration_type
        )
        if create_env_kwargs is None:
            create_env_kwargs = {}
        if not isinstance(create_env_fn, EnvBase):
            env = create_env_fn(**create_env_kwargs)
        else:
            env = create_env_fn
            if create_env_kwargs:
                if not isinstance(env, _BatchedEnv):
                    raise RuntimeError(
                        "kwargs were passed to SyncDataCollector but they can't be set "
                        f"on environment of type {type(create_env_fn)}."
                    )
                env.update_kwargs(create_env_kwargs)

        if storing_device is None:
            if device is not None:
                storing_device = device
            elif policy is not None:
                try:
                    policy_device = next(policy.parameters()).device
                except (AttributeError, StopIteration):
                    policy_device = torch.device("cpu")
                storing_device = policy_device
            else:
                storing_device = torch.device("cpu")

        self.storing_device = torch.device(storing_device)
        self.env: EnvBase = env
        self.closed = False
        if not reset_when_done:
            raise ValueError("reset_when_done is deprectated.")
        self.reset_when_done = reset_when_done
        self.n_env = self.env.batch_size.numel()

        (self.policy, self.device, self.get_weights_fn,) = self._get_policy_and_device(
            policy=policy,
            device=device,
            observation_spec=self.env.observation_spec,
        )

        if isinstance(self.policy, nn.Module):
            self.policy_weights = TensorDict(dict(self.policy.named_parameters()), [])
            self.policy_weights.update(
                TensorDict(dict(self.policy.named_buffers()), [])
            )
        else:
            self.policy_weights = TensorDict({}, [])

        self.env: EnvBase = self.env.to(self.device)
        self.max_frames_per_traj = (
            int(max_frames_per_traj) if max_frames_per_traj is not None else 0
        )
        if self.max_frames_per_traj is not None and self.max_frames_per_traj > 0:
            # let's check that there is no StepCounter yet
            for key in self.env.output_spec.keys(True, True):
                if isinstance(key, str):
                    key = (key,)
                if "step_count" in key:
                    raise ValueError(
                        "A 'step_count' key is already present in the environment "
                        "and the 'max_frames_per_traj' argument may conflict with "
                        "a 'StepCounter' that has already been set. "
                        "Possible solutions: Set max_frames_per_traj to 0 or "
                        "remove the StepCounter limit from the environment transforms."
                    )
            env = self.env = TransformedEnv(
                self.env, StepCounter(max_steps=self.max_frames_per_traj)
            )

        if total_frames is None or total_frames < 0:
            total_frames = float("inf")
        else:
            remainder = total_frames % frames_per_batch
            if remainder != 0 and RL_WARNINGS:
                warnings.warn(
                    f"total_frames ({total_frames}) is not exactly divisible by frames_per_batch ({frames_per_batch})."
                    f"This means {frames_per_batch - remainder} additional frames will be collected."
                    "To silence this message, set the environment variable RL_WARNINGS to False."
                )
        self.total_frames = (
            int(total_frames) if total_frames != float("inf") else total_frames
        )
        self.reset_at_each_iter = reset_at_each_iter
        self.init_random_frames = (
            int(init_random_frames) if init_random_frames is not None else 0
        )
        if (
            init_random_frames is not None
            and init_random_frames % frames_per_batch != 0
            and RL_WARNINGS
        ):
            warnings.warn(
                f"init_random_frames ({init_random_frames}) is not exactly a multiple of frames_per_batch ({frames_per_batch}), "
                f" this results in more init_random_frames than requested"
                f" ({-(-init_random_frames // frames_per_batch) * frames_per_batch})."
                "To silence this message, set the environment variable RL_WARNINGS to False."
            )

        self.postproc = postproc
        if self.postproc is not None and hasattr(self.postproc, "to"):
            self.postproc.to(self.storing_device)
        if frames_per_batch % self.n_env != 0 and RL_WARNINGS:
            warnings.warn(
                f"frames_per_batch ({frames_per_batch}) is not exactly divisible by the number of batched environments ({self.n_env}), "
                f" this results in more frames_per_batch per iteration that requested"
                f" ({-(-frames_per_batch // self.n_env) * self.n_env})."
                "To silence this message, set the environment variable RL_WARNINGS to False."
            )
        self.requested_frames_per_batch = int(frames_per_batch)
        self.frames_per_batch = -(-frames_per_batch // self.n_env)
        self.exploration_type = (
            exploration_type if exploration_type else DEFAULT_EXPLORATION_TYPE
        )
        self.return_same_td = return_same_td

        self._tensordict = env.reset()
        traj_ids = torch.arange(self.n_env, device=env.device).view(self.env.batch_size)
        self._tensordict.set(
            ("collector", "traj_ids"),
            traj_ids,
        )

        with torch.no_grad():
            self._tensordict_out = self.env.fake_tensordict()
        # If the policy has a valid spec, we use it
        if (
            hasattr(self.policy, "spec")
            and self.policy.spec is not None
            and all(v is not None for v in self.policy.spec.values(True, True))
        ):
            if any(
                key not in self._tensordict_out.keys(isinstance(key, tuple))
                for key in self.policy.spec.keys(True, True)
            ):
                # if policy spec is non-empty, all the values are not None and the keys
                # match the out_keys we assume the user has given all relevant information
                # the policy could have more keys than the env:
                policy_spec = self.policy.spec
                if policy_spec.ndim < self._tensordict_out.ndim:
                    policy_spec = policy_spec.expand(self._tensordict_out.shape)
                for key, spec in policy_spec.items(True, True):
                    if key in self._tensordict_out.keys(isinstance(key, tuple)):
                        continue
                    self._tensordict_out.set(key, spec.zero())

        else:
            # otherwise, we perform a small number of steps with the policy to
            # determine the relevant keys with which to pre-populate _tensordict_out.
            # This is the safest thing to do if the spec has None fields or if there is
            # no spec at all.
            # See #505 for additional context.
            self._tensordict_out.update(self._tensordict)
            with torch.no_grad():
                self._tensordict_out = self.policy(self._tensordict_out.to(self.device))

        if (
            self.env.base_env.scenario.parameters.is_using_prioritized_marl
            and self.env.base_env.scenario.parameters.prioritization_method.lower()
            == "marl"
        ):
            # Create the TensorDict
            priority = TensorDict(
                {
                    "loc": torch.zeros(
                        self.env.base_env.scenario.parameters.num_vmas_envs,
                        self.env.base_env.scenario.parameters.n_agents,
                        1,
                        dtype=torch.float32,
                        device=self.env.base_env.scenario.parameters.device,
                    ),
                    "sample_log_prob": torch.zeros(
                        self.env.base_env.scenario.parameters.num_vmas_envs,
                        self.env.base_env.scenario.parameters.n_agents,
                        dtype=torch.float32,
                        device=self.env.base_env.scenario.parameters.device,
                    ),
                    "scale": torch.zeros(
                        self.env.base_env.scenario.parameters.num_vmas_envs,
                        self.env.base_env.scenario.parameters.n_agents,
                        1,
                        dtype=torch.float32,
                        device=self.env.base_env.scenario.parameters.device,
                    ),
                    "scores": torch.zeros(
                        self.env.base_env.scenario.parameters.num_vmas_envs,
                        self.env.base_env.scenario.parameters.n_agents,
                        1,
                        dtype=torch.float32,
                        device=self.env.base_env.scenario.parameters.device,
                    ),
                    "ordering": torch.zeros(
                        self.env.base_env.scenario.parameters.num_vmas_envs,
                        self.env.base_env.scenario.parameters.n_agents,
                        dtype=torch.int64,
                        device=self.env.base_env.scenario.parameters.device,
                    ),
                    "state_value": torch.zeros(
                        self.env.base_env.scenario.parameters.num_vmas_envs,
                        self.env.base_env.scenario.parameters.n_agents,
                        dtype=torch.float32,
                        device=self.env.base_env.scenario.parameters.device,
                    ),
                },
                batch_size=[self.env.base_env.scenario.parameters.num_vmas_envs],
            )

            self._tensordict_out["agents", "info"].set("priority", priority)

        self._tensordict_out = (
            self._tensordict_out.unsqueeze(-1)
            .expand(*env.batch_size, self.frames_per_batch)
            .clone()
            .zero_()
        )
        # in addition to outputs of the policy, we add traj_ids to
        # _tensordict_out which will be collected during rollout
        self._tensordict_out = self._tensordict_out.to(self.storing_device)
        self._tensordict_out.set(
            ("collector", "traj_ids"),
            torch.zeros(
                *self._tensordict_out.batch_size,
                dtype=torch.int64,
                device=self.storing_device,
            ),
        )

        self._tensordict_out.refine_names(..., "time")

        if split_trajs is None:
            split_trajs = False
        self.split_trajs = split_trajs
        self._exclude_private_keys = True
        self.interruptor = interruptor
        self._frames = 0
        self._iter = -1

    def __init__(
        self,
        env,
        policy,
        priority_module=None,
        **kwargs,
    ):
        self.priority_module = priority_module

        self.helper_init(env, policy, **kwargs)

    @torch.no_grad()
    def rollout(self) -> TensorDictBase:
        """Computes a rollout in the environment using the provided policy.

        Returns:
            TensorDictBase containing the computed rollout.

        """
        if self.reset_at_each_iter:
            self._tensordict.update(self.env.reset())

        # self._tensordict.fill_(("collector", "step_count"), 0)
        self._tensordict_out.fill_(("collector", "traj_ids"), -1)
        tensordicts = []
        with set_exploration_type(self.exploration_type):
            for t in range(self.frames_per_batch):
                if (
                    self.init_random_frames is not None
                    and self._frames < self.init_random_frames
                ):
                    self.env.rand_action(self._tensordict)

                elif (
                    self.env.base_env.scenario.parameters.is_using_prioritized_marl
                    and self.priority_module
                ):
                    prioritized_ap_policy(
                        tensordict=self._tensordict,
                        policy=self.policy,
                        priority_module=self.priority_module,
                        nearing_agents_indices=self.env.base_env.scenario.observations.nearing_agents_indices,
                        prioritization_method=self.env.base_env.scenario.parameters.prioritization_method,
                    )
                else:
                    self.policy(self._tensordict)

                tensordict, tensordict_ = self.env.step_and_maybe_reset(
                    self._tensordict
                )
                self._tensordict = tensordict_.set(
                    "collector", tensordict.get("collector").clone(False)
                )
                tensordicts.append(
                    tensordict.to(self.storing_device, non_blocking=True)
                )

                self._update_traj_ids(tensordict)
                if (
                    self.interruptor is not None
                    and self.interruptor.collection_stopped()
                ):
                    try:
                        torch.stack(
                            tensordicts,
                            self._tensordict_out.ndim - 1,
                            out=self._tensordict_out[: t + 1],
                        )
                    except RuntimeError:
                        with self._tensordict_out.unlock_():
                            torch.stack(
                                tensordicts,
                                self._tensordict_out.ndim - 1,
                                out=self._tensordict_out[: t + 1],
                            )
                    break
            else:
                try:
                    self._tensordict_out = torch.stack(
                        tensordicts,
                        self._tensordict_out.ndim - 1,
                        out=self._tensordict_out,
                    )
                except RuntimeError:
                    with self._tensordict_out.unlock_():
                        self._tensordict_out = torch.stack(
                            tensordicts,
                            self._tensordict_out.ndim - 1,
                            out=self._tensordict_out,
                        )
        return self._tensordict_out


class Parameters:
    """
    This class stores parameters for training and testing.
    """

    def __init__(
        self,
        # General parameters
        n_agents: int = 4,  # Number of agents
        dt: float = 0.05,  # [s] sample time
        device: str = "cpu",  # Tensor device
        scenario_name: str = "road_traffic",  # Scenario name
        seed: int = None,
        # Training parameters
        n_iters: int = 250,  # Number of training iterations
        frames_per_batch: int = 4096,  # Number of team frames collected per training iteration
        # num_envs = frames_per_batch / max_steps
        # total_frames = frames_per_batch * n_iters
        # sub_batch_size = frames_per_batch // minibatch_size
        num_epochs: int = 15,  # Optimization steps per batch of data collected
        minibatch_size: int = 512,  # Size of the mini-batches in each optimization step (2**9 - 2**12?)
        lr: float = 2e-4,  # Learning rate
        lr_min: float = 1e-5,  # Minimum learning rate (used for scheduling of learning rate)
        max_grad_norm: float = 1.0,  # Maximum norm for the gradients
        clip_epsilon: float = 0.2,  # Clip value for PPO loss
        gamma: float = 0.99,  # Discount factor from 0 to 1. A greater value corresponds to a better farsight
        lmbda: float = 0.9,  # lambda for generalised advantage estimation
        entropy_eps: float = 1e-4,  # Coefficient of the entropy term in the PPO loss
        max_steps: int = 128,  # Episode steps before done
        total_frames: int = None,  # Total frame for one training, equals `frames_per_batch * n_iters`
        num_vmas_envs: int = None,  # Number of vectorized environments
        scenario_type: str = "intersection_1",  # One of {"CPM_entire", "CPM_mixed", "intersection_1", ...}. See SCENARIOS in utilities/constants.py for more scenarios.
        # "CPM_entire": Entire map of the CPM Lab
        # "CPM_mixed": Intersection, merge-in, and merge-out of the CPM Lab. Probability defined in `cpm_scenario_probabilities`
        # "intersection_1": Intersection with ID 1
        episode_reward_mean_current: float = 0.00,  # Achieved mean episode reward (total/n_agents)
        episode_reward_intermediate: float = -1e3,  # A arbitrary, small initial value
        is_prb: bool = False,  # Whether to enable prioritized replay buffer
        is_challenging_initial_state_buffer=False,  # Whether to enable challenging initial state buffer
        cpm_scenario_probabilities=[
            1.0,
            0.0,
            0.0,
        ],  # Probabilities of training agents in intersection, merge-in, or merge-out scenario
        n_steps_stored: int = 10,  # Store previous `n_steps_stored` steps of states
        # Observation
        n_points_short_term: int = 3,  # Number of points that build a short-term reference path
        is_partial_observation: bool = True,  # Whether to enable partial observation
        n_nearing_agents_observed: int = 2,  # Number of nearing agents to be observed (consider limited sensor range)
        # Parameters for ablation studies
        is_ego_view: bool = True,  # Ego view or bird view
        is_apply_mask: bool = True,  # Whether to mask distant agents
        is_observe_distance_to_agents: bool = True,  # Whether to observe the distance to other agents
        is_observe_distance_to_boundaries: bool = True,  # Whether to observe points on lanelet boundaries or observe the distance to labelet boundaries
        is_observe_distance_to_center_line: bool = True,  # Whether to observe the distance to reference path
        is_observe_vertices: bool = True,  # Whether to observe the vertices of other agents (or center point)
        is_add_noise: bool = True,  # Whether to add noise to observations
        is_observe_ref_path_other_agents: bool = False,  # Whether to observe the reference paths of other agents
        is_use_mtv_distance: bool = True,  # Whether to use MTV-based (Minimum Translation Vector) distance or c2c-based (center-to-center) distance.
        reward_profile: str = "legacy",  # distance alignment or local-motion CBF variant
        cbf_reward_alpha: float = 5.0,  # 1/s; h_dot + alpha*h
        cbf_reward_normalizer: float = 0.2,  # fixed scale in m^2/s
        cbf_reward_lookahead: float = 1.0,  # seconds; relevance/closest-approach mask
        cbf_reward_vehicle_weight: float = 0.2,
        vehicle_risk_geometry: str = "center",  # opt-in shared footprint semantics
        vehicle_circle_count: int = 3,
        vehicle_clearance_buffer: float = 0.02,
        vehicle_risk_scale: float = 0.1,
        control_rate_limits: bool = False,
        control_max_acceleration: float = 5.0,
        control_max_deceleration: float = 5.0,
        control_max_steering_rate: float = math.pi / 2,
        control_continuity_weight: float = 0.0,
        control_emergency_ttc: float = 0.5,
        # NOD opinion model and Stage-4 opinion-conditioned actor
        is_using_nod_opinion: bool = True,
        is_using_nod_actor: bool = True,
        nod_observation_mode: str = "legacy_paths",  # local_kinematics enables communication-free DGPPO + NOD
        nod_message_dim: int = 32,
        nod_message_hidden_dim: int = 64,
        nod_message_scale: float = 0.1,
        nod_message_lr: float = 5e-5,
        nod_hidden_dim: int = 64,
        nod_lr: float = 1e-3,
        nod_update_interval: int = 10,
        nod_max_risk_weight: float = 1.0,
        nod_tau: float = 0.25,
        nod_bifurcation_gain: float = 2.0,
        nod_observation_weight: float = 1.0,
        nod_z_epsilon: float = 1e-4,
        nod_root_iterations: int = 48,
        nod_root_tolerance: float = 1e-7,
        nod_edge_retention_steps: int = 2,
        nod_risk_temperature: float = 2.0,
        nod_risk_threshold: float = 1.25,
        nod_min_log_sigma: float = -2.5,
        nod_max_log_sigma: float = 0.0,
        nod_fixed_evidence_mapping: bool = False,
        nod_variance_mode: str = "learned",
        nod_variance_supervision: str = "posterior",
        nod_fixed_variance_value: Optional[float] = None,
        nod_evidence_mode: str = "geometric",
        nod_evidence_target: str = "geometric",
        nod_evidence_loss_weight: float = 1.0,
        nod_evidence_gate_mode: str = "fixed",
        nod_evidence_gate_hidden_dim: int = 32,
        nod_evidence_gate_max_logit_shift: float = 2.0,
        nod_evidence_gate_lr: float = 5e-5,
        nod_evidence_gate_sequence_length: int = 1,
        nod_evidence_gate_only_iters: int = 0,
        nod_evidence_gate_target: str = "evidence",
        nod_evidence_gate_freeze: bool = False,
        nod_evidence_gate_supervision_weight: float = 0.0,
        training_checkpoint_preupdate: bool = False,
        training_checkpoint_interval: int = 0,
        nod_sensing_range: float = 0.8,
        nod_interaction_distance: float = 0.48,
        nod_conflict_radius: float = 0.08,
        nod_ttc_limit: float = 2.0,
        nod_counterfactual_horizon: int = 8,
        nod_safe_distance: float = 0.25,
        nod_label_slope: float = 12.0,
        nod_label_margin: float = 0.02,
        nod_label_mode: str = "instantaneous",
        nod_reference_seconds: float = 2.0,
        nod_nll_weight: float = 1.0,
        nod_calibration_weight: float = 1.0,
        nod_predict_future_quantile: bool = False,
        nod_quantile_level: float = 0.1,
        nod_quantile_weight: float = 1.0,
        nod_candidate_init_checkpoint: str = "",
        nod_control_checkpoint: str = "",
        nod_future_calibration_file: str = "",
        nod_future_lower_correction: float = 0.0,
        nod_future_relax_threshold: float = 0.5,
        nod_max_grad_norm: float = 1.0,
        nod_num_epochs: int = 4,
        nod_sequence_length: int = 32,
        nod_sequence_minibatch_size: int = 8,
        nod_history_mode: str = "gru",
        nod_high_risk_score: float = 1.25,
        nod_low_risk_score: float = 0.5,
        # Stage 5: independent safety prediction.
        is_using_safety_critic: bool = True,
        safety_horizons=None,
        safety_hidden_dim: int = 128,
        safety_lr: float = 3e-4,
        safety_num_epochs: int = 4,
        safety_minibatch_size: int = 512,
        safety_safe_distance: float = 0.25,
        safety_boundary_margin: float = 0.01,
        road_safety_geometry: str = "legacy",
        safety_road_scale: Optional[float] = None,
        # Stage 7: opt in explicitly; old saved configurations remain compatible.
        is_using_safety_constraint: bool = False,
        safety_constraint_warmup_batches: int = 10,
        safety_constraint_initial_weight: float = 0.01,
        safety_constraint_max_weight: float = 0.1,
        safety_constraint_dual_lr: float = 0.01,
        safety_constraint_margin: float = 0.05,
        safety_constraint_risk_budget: float = 0.0,
        safety_gate_window: int = 5,
        safety_gate_min_unsafe: int = 64,
        safety_gate_min_recall: float = 0.9,
        safety_gate_max_underestimate: float = 0.15,
        # Stage 8A: opt-in shadow State Value; no change to the Actor objective.
        is_using_safety_value_shadow: bool = False,
        safety_value_hidden_dim: int = 64,
        safety_value_opinion_context: bool = False,
        safety_value_input_mode: str = "legacy",
        safety_value_map_route_features: bool = False,
        safety_value_route_waypoints: bool = False,
        safety_value_pooling: str = "mean",
        safety_value_recurrent: bool = False,
        safety_value_actor_finetune: bool = False,
        safety_value_frozen_checkpoint: str = None,
        safety_value_actor_refresh: bool = False,
        safety_value_label_mode: str = "legacy",
        safety_value_train_road_head: bool = False,
        # None uses the original checkpoint contract. False/True load a fitted road head for A/B.
        safety_value_road_control: Optional[bool] = None,
        safety_value_pair_event_sampling: bool = False,
        safety_value_pair_opposing_hard_negatives: bool = False,
        safety_value_label_gap: float = 0.0,
        safety_value_fresh_init: bool = False,
        safety_value_lr: float = 3e-4,
        safety_value_lr_min: Optional[float] = None,
        safety_value_lr_hold_rollouts: int = 0,
        safety_value_lr_decay_rollouts: int = 0,
        safety_value_gamma: float = 0.99,
        safety_value_target_tau: float = 0.05,
        safety_value_num_epochs: int = 4,
        safety_value_minibatch_size: int = 64,
        safety_value_num_envs: int = 4,
        safety_value_rollout_steps: int = 64,
        safety_value_loss_mode: str = "balanced",
        safety_value_observed_floor_seconds: float = 0.0,
        safety_value_positive_loss_fraction: float = 0.25,
        safety_value_positive_weight_cap: float = 4.0,
        safety_value_underestimate_weight: float = 2.0,
        safety_value_challenging_fraction: float = 0.0,
        safety_value_start_buffer_size: int = 128,
        safety_value_start_lookback: int = 10,
        safety_value_successful_interactions: bool = False,
        # Stage 8B: fixed barrier on PPO advantages; legacy JSON keeps Stage 7.
        safety_control_mode: str = "legacy_q",
        dgppo_lambda: float = 0.95,
        dgppo_alpha: float = 10.0,
        dgppo_opinion_alpha: bool = False,
        dgppo_alpha_source: str = "opinion",
        dgppo_alpha_span: float = 5.0,
        dgppo_alpha_gain: float = 1.0,
        dgppo_opinion_deadzone: float = 0.0,
        dgppo_opinion_max_variance: Optional[float] = None,
        dgppo_opinion_min_ttc: float = 0.0,
        nod_actor_opinion_mode: str = "online",
        dgppo_road_alpha_safe: float = None,
        dgppo_road_alpha_recovery: float = None,
        dgppo_eps: float = 0.01,
        dgppo_weight: float = 1.0,
        dgppo_schedule: bool = True,
        dgppo_penalty_scale: float = 1.0,
        dgppo_penalty_cap: Optional[float] = None,
        dgppo_opinion_penalty_gain: float = 0.0,
        dgppo_opinion_warning_margin: float = 0.0,
        dgppo_ramp_batches: int = 0,
        dgppo_opinion_ramp: bool = False,
        # Optional sampled-action penalty; separate from Value/barrier targets.
        is_using_action_envelope_training: bool = False,
        action_envelope_weight: float = 0.1,
        action_envelope_horizon: float = 1.0,
        action_envelope_substep: float = 0.02,
        action_envelope_scale: float = 0.1,
        action_envelope_cap: float = 1.0,
        action_envelope_chunk_size: int = 128,
        action_envelope_ramp_batches: int = 5,
        action_envelope_task_mode: str = "additive",
        safety_barrier_kappa: float = 0.05,
        safety_barrier_road_kappa: float = 0.05,
        safety_barrier_nu: float = 1.0,
        safety_barrier_strength: float = 0.1,
        safety_barrier_warmup_batches: int = 10,
        safety_barrier_kappa_min: float = 0.04,
        safety_barrier_kappa_max: float = 0.06,
        nod_freeze_training: bool = False,
        nod_training_mode: str = "joint",
        nod_auxiliary_training_iters: Optional[int] = None,
        nod_candidate_init_mode: str = "behavior",
        training_init_checkpoint: str = None,
        training_init_checkpoint_kind: str = "prefix",
        training_init_continue_value_sampling: bool = False,
        training_init_resume_value_optimizer: bool = False,
        # Stage 6: independent temporal deadlock prediction.
        is_using_deadlock_critic: bool = True,
        deadlock_horizons=None,
        deadlock_hidden_dim: int = 128,
        deadlock_lr: float = 3e-4,
        deadlock_num_epochs: int = 4,
        deadlock_minibatch_size: int = 512,
        deadlock_window_seconds: float = 1.0,
        deadlock_duration_seconds: float = 2.0,
        deadlock_speed_threshold: float = 0.03,
        deadlock_progress_threshold: float = 0.01,
        deadlock_conflict_distance: float = 0.6,
        deadlock_probe_distance: float = 0.02,
        deadlock_probe_speed: float = 0.1,
        # Visu
        is_visualize_short_term_path: bool = True,  # Whether to visualize short-term reference paths
        is_visualize_lane_boundary: bool = False,  # Whether to visualize lane boundary
        is_real_time_rendering: bool = False,  # Simulation will be paused at each time step for a certain duration to enable real-time rendering
        is_visualize_extra_info: bool = True,  # Whether to render extra information such time and time step
        is_visualize_agent_id: bool = True,  # Whether to render agent index labels
        render_title: str = "",  # The title to be rendered
        render_pause_scale: float = 1.0,  # Real-time rendering pause multiplier (visual-only, does not affect physics)
        is_visualize_future_three_points: bool = False,  # Visualize only first 3 short-term future points per agent
        is_visualize_agent_trajectory: bool = False,
        agent_trajectory_len: int = 25,
        agent_trajectory_thickness_m: float = 0.06,
        agent_trajectory_thickness_m_beautify: float = 4.0,
        agent_trajectory_interp_points_per_segment: int = 4,
        agent_trajectory_interp_use_catmull_rom: bool = True,
        # Optional visualization of observed neighbors (for debugging)
        is_visualize_observed_neighbors: bool = False,
        visualize_observed_neighbors_agent_index: int = 0,
        is_visualize_nod_alpha: bool = False,
        # Save/Load
        is_save_intermediate_model: bool = True,  # Whether to save intermediate model (also called checkpoint) with the hightest episode reward
        is_load_model: bool = False,  # Whether to load saved model
        is_load_final_model: bool = False,  # Whether to load the final model (last iteration)
        model_name: str = None,
        where_to_save: str = "outputs/",  # Define where to save files such as intermediate models
        is_continue_train: bool = False,  # Whether to continue training after loading an offline model
        is_save_eval_results: bool = True,  # Whether to save evaluation results such as figures and evaluation outputs
        is_load_out_td: bool = False,  # Whether to load evaluation outputs
        is_testing_mode: bool = False,  # In testing mode, collisions do not terminate the current simulation
        is_save_simulation_video: bool = False,  # Whether to save simulation videos
        is_save_agent_speed: bool = False,
        agent_speed_log_path: str = None,
        agent_speed_log_interval: int = 1,
        is_using_prioritized_marl: bool = False,  # Whether to use prioritized MARL and action propagation.
        prioritization_method: str = "marl",  # Which method to use for generating priority ranks (options: {"marl", "random"}). Applicable only for prioritized MARL scenarios.
        ppo_training_profile: str = "current",  # original overrides task PPO settings; safety stays independent
        safety_training_mode: str = "scratch",  # opt-in fixed-policy warmup followed by bounded fine-tuning
        safety_finetune_lr: float = 5e-5,
        safety_finetune_target_kl: float = 0.01,
        safety_finetune_fixed_ppo_updates: int = 0,
        dgppo_task_mode: str = "gated",  # additive retains task advantages on unsafe samples
    ):
        if reward_profile not in {"legacy", "sigmarl160_distance", "cbf_vehicle"}:
            raise ValueError("Unknown task reward profile")
        if reward_profile == "sigmarl160_distance" and is_use_mtv_distance:
            raise ValueError("sigmarl160_distance profile requires c2c distances")
        self.reward_profile = reward_profile
        if (not all(math.isfinite(v) and v > 0 for v in (
                cbf_reward_alpha, cbf_reward_normalizer, cbf_reward_lookahead))
                or not math.isfinite(cbf_reward_vehicle_weight)
                or cbf_reward_vehicle_weight < 0):
            raise ValueError("Invalid CBF reward parameters")
        self.cbf_reward_alpha = cbf_reward_alpha
        self.cbf_reward_normalizer = cbf_reward_normalizer
        self.cbf_reward_lookahead = cbf_reward_lookahead
        self.cbf_reward_vehicle_weight = cbf_reward_vehicle_weight
        if vehicle_risk_geometry not in {"center", "multi_circle"}:
            raise ValueError("Invalid vehicle risk geometry")
        if type(vehicle_circle_count) is not int or vehicle_circle_count < 1:
            raise ValueError("vehicle_circle_count must be a positive integer")
        if (not all(math.isfinite(v) and v > 0 for v in (
                vehicle_risk_scale, control_max_acceleration, control_max_deceleration,
                control_max_steering_rate, control_emergency_ttc))
                or not all(math.isfinite(v) and v >= 0 for v in (
                    vehicle_clearance_buffer, control_continuity_weight))):
            raise ValueError("Invalid footprint or control-continuity parameters")
        if vehicle_risk_geometry == "multi_circle" and (
                nod_observation_mode != "local_kinematics"
                or nod_label_mode not in {"responsibility", "future_mitigation"}):
            raise ValueError("Footprint NOD requires local responsibility/future-mitigation mode")
        if control_continuity_weight and not control_rate_limits:
            raise ValueError("Control continuity requires the observed actuator state")
        self.vehicle_risk_geometry = vehicle_risk_geometry
        self.vehicle_circle_count = vehicle_circle_count
        self.vehicle_clearance_buffer = vehicle_clearance_buffer
        self.vehicle_risk_scale = vehicle_risk_scale
        self.control_rate_limits = control_rate_limits
        self.control_max_acceleration = control_max_acceleration
        self.control_max_deceleration = control_max_deceleration
        self.control_max_steering_rate = control_max_steering_rate
        self.control_continuity_weight = control_continuity_weight
        self.control_emergency_ttc = control_emergency_ttc
        if nod_observation_mode not in {"legacy_paths", "local_kinematics"}:
            raise ValueError("Invalid NOD observation mode")
        if nod_observation_mode == "local_kinematics" and is_observe_ref_path_other_agents:
            raise ValueError("Local NOD cannot observe neighbors' reference paths")
        self.nod_observation_mode = nod_observation_mode
        dgppo_nod = (is_using_nod_opinion and is_using_nod_actor
                     and nod_observation_mode == "local_kinematics")
        if safety_control_mode == "dgppo" and (
                ((is_using_nod_opinion or is_using_nod_actor) and not dgppo_nod)
                or (nod_freeze_training and not dgppo_nod)):
            raise ValueError("DGPPO NOD requires both opinion and Actor inputs in local_kinematics mode")
        if dgppo_task_mode not in {"gated", "additive"}:
            raise ValueError("dgppo_task_mode must be 'gated' or 'additive'")
        self.dgppo_task_mode = dgppo_task_mode
        if ppo_training_profile not in {"current", "original"}:
            raise ValueError("ppo_training_profile must be 'current' or 'original'")
        self.ppo_training_profile = ppo_training_profile
        if ppo_training_profile == "original":
            # Task PPO settings in initial commit 6426af6. Resolve here so
            # optimizers, GAE, save files and resumed runs see identical values.
            num_epochs, lr, lmbda, clip_epsilon = 60, 2e-4, 0.9, 0.2

        if safety_training_mode not in {'scratch', 'finetune'}:
            raise ValueError("safety_training_mode must be 'scratch' or 'finetune'")
        if any(not math.isfinite(v) or v <= 0 for v in (safety_finetune_lr, safety_finetune_target_kl)):
            raise ValueError('Fine-tuning learning rate and KL threshold must be positive and finite')
        self.safety_training_mode = safety_training_mode
        self.safety_finetune_lr = safety_finetune_lr
        self.safety_finetune_target_kl = safety_finetune_target_kl
        if (type(safety_finetune_fixed_ppo_updates) is not int or safety_finetune_fixed_ppo_updates < 0
                or (safety_finetune_fixed_ppo_updates > 0 and (
                    safety_training_mode != 'finetune'
                    or safety_finetune_fixed_ppo_updates > num_epochs * (frames_per_batch // minibatch_size)))):
            raise ValueError('Fixed PPO update budget must fit the fine-tuning minibatch schedule')
        self.safety_finetune_fixed_ppo_updates = safety_finetune_fixed_ppo_updates
        if safety_training_mode == 'finetune':
            envelope_shadow_only = is_using_action_envelope_training and not is_using_safety_constraint
            fitted_barrier = (
                is_using_safety_constraint and dgppo_weight > 0
                and (safety_barrier_warmup_batches > 0 or (
                    safety_value_opinion_context and safety_barrier_warmup_batches == 0))
            )
            if (safety_control_mode != 'dgppo'
                    or not (envelope_shadow_only or fitted_barrier or safety_value_actor_finetune)
                    or is_using_prioritized_marl or is_prb or not is_using_safety_value_shadow
                    or (not is_load_model and not training_init_checkpoint)):
                raise ValueError('Fine-tuning requires a pinned initialization, shadow Value, no priority replay, '
                                 'and a supported safety fine-tuning mode')
            # A fine-tuning LR deliberately takes precedence over the PPO profile.
            lr = safety_finetune_lr
            lr_min = min(lr_min, lr)

        self.n_agents = n_agents
        self.dt = dt

        self.device = device
        self.scenario_name = scenario_name
        self.seed = seed

        # Sampling
        self.n_iters = n_iters
        self.frames_per_batch = frames_per_batch

        if (frames_per_batch is not None) and (n_iters is not None):
            self.total_frames = frames_per_batch * n_iters

        # Training
        self.num_epochs = num_epochs
        self.minibatch_size = minibatch_size
        self.lr = lr
        self.lr_min = lr_min
        self.max_grad_norm = max_grad_norm
        self.clip_epsilon = clip_epsilon
        self.gamma = gamma
        self.lmbda = lmbda
        self.entropy_eps = entropy_eps
        self.max_steps = max_steps

        self.scenario_type = scenario_type

        if (frames_per_batch is not None) and (max_steps is not None):
            self.num_vmas_envs = (
                frames_per_batch // max_steps
            )  # Number of vectorized envs. frames_per_batch should be divisible by this number,

        self.is_save_intermediate_model = is_save_intermediate_model
        self.is_load_model = is_load_model
        self.is_load_final_model = is_load_final_model

        self.episode_reward_mean_current = episode_reward_mean_current
        self.episode_reward_intermediate = episode_reward_intermediate
        self.where_to_save = where_to_save
        self.is_continue_train = is_continue_train

        self.n_points_short_term = n_points_short_term
        # Observation
        self.is_partial_observation = is_partial_observation
        self.n_steps_stored = n_steps_stored
        self.n_nearing_agents_observed = n_nearing_agents_observed
        self.is_observe_distance_to_agents = is_observe_distance_to_agents

        self.is_testing_mode = is_testing_mode
        self.is_save_simulation_video = is_save_simulation_video
        self.is_save_agent_speed = is_save_agent_speed
        self.agent_speed_log_path = agent_speed_log_path
        self.agent_speed_log_interval = agent_speed_log_interval
        self.is_visualize_short_term_path = is_visualize_short_term_path
        self.is_visualize_lane_boundary = is_visualize_lane_boundary

        self.is_ego_view = is_ego_view
        self.is_apply_mask = is_apply_mask
        self.is_use_mtv_distance = is_use_mtv_distance
        self.is_using_safety_critic = is_using_safety_critic
        self.is_using_deadlock_critic = is_using_deadlock_critic
        self.deadlock_horizons = list(deadlock_horizons if deadlock_horizons is not None else [1, 4, 8, 16])
        self.deadlock_hidden_dim = deadlock_hidden_dim
        self.deadlock_lr = deadlock_lr
        self.deadlock_num_epochs = deadlock_num_epochs
        self.deadlock_minibatch_size = deadlock_minibatch_size
        self.deadlock_window_seconds = deadlock_window_seconds
        self.deadlock_duration_seconds = deadlock_duration_seconds
        self.deadlock_speed_threshold = deadlock_speed_threshold
        self.deadlock_progress_threshold = deadlock_progress_threshold
        self.deadlock_conflict_distance = deadlock_conflict_distance
        self.deadlock_probe_distance = deadlock_probe_distance
        self.deadlock_probe_speed = deadlock_probe_speed
        if (not self.deadlock_horizons
                or any(not isinstance(h, int) or h < 1 for h in self.deadlock_horizons)
                or self.deadlock_horizons != sorted(set(self.deadlock_horizons))
                or min(deadlock_hidden_dim, deadlock_lr, deadlock_num_epochs,
                       deadlock_minibatch_size, deadlock_window_seconds,
                       deadlock_duration_seconds, deadlock_speed_threshold,
                       deadlock_progress_threshold, deadlock_conflict_distance,
                       deadlock_probe_distance, deadlock_probe_speed) <= 0
                or deadlock_probe_distance < deadlock_progress_threshold):
            raise ValueError("Invalid Deadlock Critic parameters")
        self.safety_horizons = list(safety_horizons if safety_horizons is not None else [1, 4, 8, 16])
        self.safety_hidden_dim = safety_hidden_dim
        self.safety_lr = safety_lr
        self.safety_num_epochs = safety_num_epochs
        self.safety_minibatch_size = safety_minibatch_size
        self.safety_safe_distance = safety_safe_distance
        self.safety_boundary_margin = safety_boundary_margin
        if road_safety_geometry not in {"legacy", "physical"}:
            raise ValueError("road_safety_geometry must be legacy or physical")
        if safety_road_scale is not None and (not math.isfinite(safety_road_scale) or safety_road_scale <= 0):
            raise ValueError("safety_road_scale must be finite and positive")
        if safety_value_opinion_context and not (is_using_nod_actor and is_using_nod_opinion):
            raise ValueError("Opinion-conditioned Value requires the causal NOD Actor cache")
        self.road_safety_geometry = road_safety_geometry
        self.safety_road_scale = safety_road_scale
        self.safety_value_opinion_context = safety_value_opinion_context
        if safety_value_input_mode not in {'legacy', 'compact_v1', 'sigmarl_v120'}:
            raise ValueError('Unknown safety_value_input_mode')
        compact_value = safety_value_input_mode != 'legacy'
        if safety_value_frozen_checkpoint is not None and (
                not isinstance(safety_value_frozen_checkpoint, str) or not safety_value_frozen_checkpoint.strip()):
            raise ValueError('safety_value_frozen_checkpoint must be a nonempty checkpoint path')
        joint_frozen_value = safety_value_frozen_checkpoint is not None
        joint_nod_finetune = safety_value_actor_finetune and not nod_freeze_training
        fits_auxiliary_pair_value = (
            nod_training_mode == 'auxiliary_only' and safety_value_input_mode == 'sigmarl_v120'
            and safety_value_label_mode == 'pair_peak_10step' and safety_value_fresh_init
            and not training_init_continue_value_sampling
        )
        if compact_value and not (
                is_using_nod_actor and is_using_nod_opinion
                and (nod_freeze_training or joint_frozen_value or joint_nod_finetune
                     or fits_auxiliary_pair_value)
                and vehicle_risk_geometry == 'multi_circle' and n_points_short_term >= 3
                and not safety_value_opinion_context):
            raise ValueError('Compact Value requires a compatible causal NOD profile, multi-circle geometry, '
                             'three route points, and safety_value_opinion_context=False')
        self.safety_value_input_mode = safety_value_input_mode
        pair_window_mode = safety_value_label_mode in {'pair_window_1s', 'pair_window_1s_lower_bound'}
        pair_future_mode = safety_value_label_mode == 'pair_future_5step'
        pair_entry_mode = safety_value_label_mode == 'pair_first_entry_10step'
        pair_peak_mode = safety_value_label_mode == 'pair_peak_10step'
        pair_dgppo_mode = safety_value_label_mode == 'pair_dgppo_lambda'
        pair_only_mode = (pair_window_mode or pair_future_mode or pair_entry_mode
                          or pair_peak_mode or pair_dgppo_mode)
        if safety_value_input_mode == 'sigmarl_v120' and not (
                pair_only_mode
                and safety_value_recurrent and is_using_safety_value_shadow
                and is_ego_view and n_points_short_term == 3
                and is_observe_distance_to_center_line and is_observe_distance_to_boundaries
                and not is_use_mtv_distance):
            raise ValueError('SigmaRL Value requires recurrent pair-only training, ego view, '
                             'three route points, reference/boundary distances and center distance')
        if safety_value_map_route_features and not (
                safety_value_input_mode == 'compact_v1' and nod_training_mode == 'value_only'
                and safety_value_label_mode in {'pair_window_1s', 'pair_window_1s_lower_bound'}):
            raise ValueError('Map route features require compact Value-only pair-window training')
        self.safety_value_map_route_features = safety_value_map_route_features
        if safety_value_route_waypoints and not (
                safety_value_input_mode == 'sigmarl_v120' and nod_training_mode == 'value_only'):
            raise ValueError('Route waypoints require SigmaRL-style pair Value-only training')
        self.safety_value_route_waypoints = safety_value_route_waypoints
        if safety_value_pooling not in {'mean', 'attention'}:
            raise ValueError('safety_value_pooling must be mean or attention')
        if safety_value_pooling == 'attention' and not compact_value:
            raise ValueError('Attention Value pooling requires compact inputs')
        self.safety_value_pooling = safety_value_pooling
        pair_peak_opinion_control = (
            (safety_value_actor_finetune or joint_frozen_value) and pair_peak_mode and not safety_value_actor_refresh
            and dgppo_task_mode == 'gated' and dgppo_alpha_source == 'opinion'
            and nod_actor_opinion_mode == 'online'
        )
        geometric_attention_gate = (
            nod_evidence_gate_mode == 'ppo' and nod_evidence_gate_target == 'attention'
            and nod_evidence_target == 'geometric' and nod_evidence_mode == 'geometric'
            and nod_fixed_evidence_mapping and nod_label_mode == 'responsibility'
            and nod_evidence_gate_sequence_length > 1
        )
        if joint_frozen_value and not (
                safety_training_mode == 'scratch' and nod_training_mode == 'joint'
                and not (training_init_checkpoint or safety_value_fresh_init or safety_value_actor_finetune
                         or safety_value_actor_refresh or is_continue_train)
                and (not is_load_model or is_testing_mode)
                and safety_control_mode == 'dgppo' and is_using_safety_value_shadow
                and is_using_safety_constraint and dgppo_opinion_alpha and pair_peak_opinion_control
                and safety_value_recurrent and safety_value_input_mode == 'sigmarl_v120'
                and geometric_attention_gate and not (nod_freeze_training or nod_evidence_gate_freeze
                    or nod_evidence_gate_only_iters or is_prb or is_using_prioritized_marl
                    or is_using_safety_critic or is_using_deadlock_critic or dgppo_schedule or dgppo_opinion_ramp)
                and dgppo_weight > 0 and dgppo_penalty_cap is not None
                and type(safety_barrier_warmup_batches) is int and safety_barrier_warmup_batches >= 0
                and type(dgppo_ramp_batches) is int and dgppo_ramp_batches > 0
                and n_iters > safety_barrier_warmup_batches + dgppo_ramp_batches):
            raise ValueError('Standalone frozen pair Value requires scratch gated DGPPO, trainable local NOD, '
                             'geometric attention replay and a rollout ramp shorter than the run')
        self.safety_value_frozen_checkpoint = safety_value_frozen_checkpoint
        if type(safety_value_actor_finetune) is not bool or (safety_value_actor_finetune and not (
                safety_training_mode == 'finetune' and nod_training_mode == 'joint'
                and training_init_checkpoint and not (is_load_model and is_continue_train)
                and safety_value_input_mode == 'sigmarl_v120' and pair_peak_mode
                and safety_value_recurrent and not safety_value_fresh_init
                and ((nod_freeze_training and nod_evidence_gate_mode == 'fixed') or (
                    geometric_attention_gate and pair_peak_opinion_control and dgppo_opinion_alpha
                    and (nod_freeze_training or (
                        nod_variance_supervision == 'evidence_error'
                        and not (nod_evidence_gate_freeze or nod_evidence_gate_only_iters)))))
                and not is_using_safety_critic and not is_using_deadlock_critic
                and (not dgppo_opinion_alpha or pair_peak_opinion_control)
                and (not is_using_safety_constraint or dgppo_weight > 0)
                and safety_barrier_warmup_batches == 0
                and dgppo_ramp_batches == 0 and not dgppo_schedule
                and dgppo_penalty_cap is not None)):
            raise ValueError('Safety Value Actor fine-tuning requires a pinned recurrent pair-peak Value, '
                             'frozen NOD or supervised NOD with trainable shared attention, '
                             'a bounded penalty and no barrier warmup or ramp. '
                             'Opinion alpha requires online opinions, a frozen Value and a hard task gate')
        self.safety_value_actor_finetune = safety_value_actor_finetune
        if type(safety_value_actor_refresh) is not bool or (safety_value_actor_refresh and not (
                safety_value_actor_finetune and is_using_safety_constraint and dgppo_task_mode == 'gated')):
            raise ValueError('Safety Value refresh requires hard-gated Safety Value Actor fine-tuning')
        self.safety_value_actor_refresh = safety_value_actor_refresh
        fits_value_only = nod_training_mode == 'value_only' and not is_using_safety_constraint
        fits_shadow_pair_value = fits_value_only or fits_auxiliary_pair_value
        if safety_value_recurrent and not (
                compact_value and (fits_shadow_pair_value or safety_value_actor_finetune or joint_frozen_value)
                and (not dgppo_opinion_alpha or pair_peak_opinion_control)
                and safety_control_mode == 'dgppo'):
            raise ValueError('Recurrent Value requires compact DGPPO shadow training '
                             'or compatible Safety Value Actor fine-tuning')
        self.safety_value_recurrent = safety_value_recurrent
        if not pair_only_mode and safety_value_label_mode not in {'legacy', 'independent_geometry'}:
            raise ValueError('Unknown safety_value_label_mode')
        if not math.isfinite(safety_value_label_gap) or not 0 <= safety_value_label_gap < 1:
            raise ValueError('safety_value_label_gap must be finite in [0, 1)')
        if safety_value_label_mode != 'legacy' and not (
                compact_value and safety_value_recurrent
                and safety_control_mode == 'dgppo'
                and (nod_freeze_training or joint_frozen_value or joint_nod_finetune
                     or fits_auxiliary_pair_value)
                and (fits_shadow_pair_value or safety_value_actor_finetune or joint_frozen_value)):
            raise ValueError('Isolated geometry labels require recurrent compact DGPPO shadow '
                             'training or Safety Value Actor fine-tuning')
        if pair_future_mode and safety_value_loss_mode not in {'mse', 'stratified_mse'}:
            raise ValueError('Five-step clearance requires MSE or stratified MSE')
        if pair_entry_mode and safety_value_loss_mode != 'mse':
            raise ValueError('First-entry pair labels require plain MSE')
        if type(safety_value_train_road_head) is not bool or (safety_value_train_road_head and not (
                pair_peak_mode and safety_value_input_mode == 'sigmarl_v120' and fits_value_only
                and nod_freeze_training and training_init_checkpoint and not safety_value_fresh_init
                and not training_init_resume_value_optimizer and not training_init_continue_value_sampling
                and not safety_value_frozen_checkpoint and safety_value_loss_mode == 'grouped_mse'
                and not safety_value_route_waypoints)):
            raise ValueError('Road-head fitting requires an initialized v19 Value-only run with frozen NOD, '
                             'fresh Adam and grouped MSE')
        self.safety_value_train_road_head = safety_value_train_road_head
        if safety_value_road_control is not None and not (
                type(safety_value_road_control) is bool and safety_value_actor_finetune
                and not safety_value_actor_refresh and not safety_value_train_road_head
                and is_using_safety_constraint and dgppo_task_mode == 'gated' and dgppo_weight > 0
                and not safety_value_opinion_context
                and not (dgppo_opinion_penalty_gain or dgppo_opinion_warning_margin)):
            raise ValueError('Road Value control requires frozen Value and a hard DGPPO gate, '
                             'with opinions restricted to pair alpha')
        self.safety_value_road_control = safety_value_road_control
        if pair_peak_mode and not safety_value_train_road_head and safety_value_loss_mode != 'mse':
            raise ValueError('Ten-step pair peaks require plain MSE')
        if pair_dgppo_mode and safety_value_loss_mode != 'mse':
            raise ValueError('Pair DGPPO targets require plain MSE')
        if safety_value_label_mode in {'independent_geometry', 'pair_window_1s', 'pair_window_1s_lower_bound'} and (
                safety_value_loss_mode != 'stratified_mse' or not 0 < safety_value_challenging_fraction < 1):
            raise ValueError('Independent geometry and pair-window labels require stratified loss and mixed starts')
        if safety_value_label_mode != 'independent_geometry' and safety_value_label_gap != 0:
            raise ValueError('Label gap requires independent_geometry mode')
        if safety_value_label_mode != 'legacy' and (
                safety_value_rollout_steps < 1 or safety_value_num_envs < 1
                or safety_value_minibatch_size < 1):
            raise ValueError('Independent geometry requires positive sampling dimensions')
        if safety_value_label_mode != 'legacy' and safety_value_loss_mode == 'stratified_mse':
            sequence_batch = max(1, safety_value_minibatch_size // safety_value_rollout_steps)
            envs = safety_value_num_envs
            critical = max(1, round(envs * safety_value_challenging_fraction))
            if (sequence_batch < 2 or envs % sequence_batch
                    or critical >= envs or critical % (envs // sequence_batch)
                    or (envs - critical) % (envs // sequence_batch)):
                raise ValueError('Independent geometry needs exact mixed-source sequence batches')
        if pair_only_mode and (
                vehicle_risk_geometry != 'multi_circle' or safety_value_observed_floor_seconds != 0
                or is_using_action_envelope_training
                or (dgppo_opinion_alpha and not pair_peak_opinion_control)
                or not math.isfinite(dt) or dt <= 0):
            raise ValueError('Observed pair labels require multi-circle geometry and a positive dt, '
                             'with no observed floor or action envelope. Opinion alpha is supported '
                             'for frozen pair-peak Value Actor fine-tuning with a hard task gate')
        if pair_window_mode and safety_value_rollout_steps < math.ceil(1.0 / dt):
            raise ValueError('Pair window requires at least one second per rollout')
        if pair_future_mode and safety_value_rollout_steps < 5:
            raise ValueError('Five-step clearance requires at least five transitions per rollout')
        if pair_entry_mode and safety_value_rollout_steps < 10:
            raise ValueError('Ten-step first entry requires at least ten transitions per rollout')
        if (pair_peak_mode or pair_dgppo_mode) and safety_value_rollout_steps < 10:
            raise ValueError('Peak event sampling requires at least ten transitions per rollout')
        if safety_value_pair_event_sampling and not (pair_future_mode and safety_value_loss_mode == 'mse'):
            raise ValueError('Pair-event sampling requires five-step clearance and plain MSE')
        if type(safety_value_pair_opposing_hard_negatives) is not bool or (
                safety_value_pair_opposing_hard_negatives and not (
                    pair_dgppo_mode and safety_value_rollout_steps >= math.ceil(1.0 / dt))):
            raise ValueError('Opposing hard negatives require pair DGPPO targets and at least one second per rollout')
        self.safety_value_label_mode = safety_value_label_mode
        self.safety_value_pair_event_sampling = safety_value_pair_event_sampling
        self.safety_value_pair_opposing_hard_negatives = safety_value_pair_opposing_hard_negatives
        self.safety_value_label_gap = safety_value_label_gap
        if safety_value_fresh_init and not (
                safety_value_opinion_context and is_using_safety_value_shadow
                and safety_training_mode == 'finetune' and training_init_checkpoint
                and nod_freeze_training and safety_barrier_warmup_batches >= 1) and not (
                compact_value and is_using_safety_value_shadow
                and training_init_checkpoint and not is_using_safety_constraint
                and (fits_auxiliary_pair_value or (fits_value_only and nod_freeze_training))):
            raise ValueError('Fresh Safety Value initialization requires a compatible source '
                             'checkpoint and a Value-fitting phase before Actor updates')
        self.safety_value_fresh_init = safety_value_fresh_init
        self.dgppo_opinion_ramp = dgppo_opinion_ramp
        self.is_using_safety_value_shadow = is_using_safety_value_shadow
        self.safety_value_hidden_dim = safety_value_hidden_dim
        self.safety_value_lr = safety_value_lr
        self.safety_value_lr_min = safety_value_lr_min
        self.safety_value_lr_hold_rollouts = safety_value_lr_hold_rollouts
        self.safety_value_lr_decay_rollouts = safety_value_lr_decay_rollouts
        self.safety_value_gamma = safety_value_gamma
        self.safety_value_target_tau = safety_value_target_tau
        self.safety_value_num_epochs = safety_value_num_epochs
        self.safety_value_minibatch_size = safety_value_minibatch_size
        self.safety_value_num_envs = safety_value_num_envs
        self.safety_value_rollout_steps = safety_value_rollout_steps
        self.safety_value_loss_mode = safety_value_loss_mode
        self.safety_value_observed_floor_seconds = safety_value_observed_floor_seconds
        self.safety_value_positive_loss_fraction = safety_value_positive_loss_fraction
        self.safety_value_positive_weight_cap = safety_value_positive_weight_cap
        self.safety_value_underestimate_weight = safety_value_underestimate_weight
        self.safety_value_challenging_fraction = safety_value_challenging_fraction
        self.safety_value_start_buffer_size = safety_value_start_buffer_size
        self.safety_value_start_lookback = safety_value_start_lookback
        self.safety_value_successful_interactions = safety_value_successful_interactions
        self.safety_control_mode = safety_control_mode
        self.dgppo_lambda = dgppo_lambda
        self.dgppo_alpha = dgppo_alpha
        self.dgppo_opinion_alpha = dgppo_opinion_alpha
        if dgppo_alpha_source not in {"opinion", "future_lower"}:
            raise ValueError("dgppo_alpha_source must be opinion or future_lower")
        self.dgppo_alpha_source = dgppo_alpha_source
        self.dgppo_alpha_span = dgppo_alpha_span
        self.dgppo_alpha_gain = dgppo_alpha_gain
        self.dgppo_opinion_deadzone = dgppo_opinion_deadzone
        if (dgppo_opinion_max_variance is not None and (
                not math.isfinite(dgppo_opinion_max_variance) or dgppo_opinion_max_variance <= 0)):
            raise ValueError("Opinion variance limit must be positive and finite")
        if not math.isfinite(dgppo_opinion_min_ttc) or dgppo_opinion_min_ttc < 0:
            raise ValueError("Opinion minimum TTC must be nonnegative and finite")
        self.dgppo_opinion_max_variance = dgppo_opinion_max_variance
        self.dgppo_opinion_min_ttc = dgppo_opinion_min_ttc
        if nod_actor_opinion_mode not in {"online", "neutral"}:
            raise ValueError("nod_actor_opinion_mode must be online or neutral")
        if nod_actor_opinion_mode == "neutral" and not dgppo_nod:
            raise ValueError("Neutral Actor opinion requires local DGPPO NOD inputs")
        self.nod_actor_opinion_mode = nod_actor_opinion_mode
        self.dgppo_road_alpha_safe = (
            dgppo_alpha if dgppo_road_alpha_safe is None else dgppo_road_alpha_safe
        )
        self.dgppo_road_alpha_recovery = (
            dgppo_alpha
            if dgppo_road_alpha_recovery is None
            else dgppo_road_alpha_recovery
        )
        self.dgppo_eps = dgppo_eps
        self.dgppo_weight = dgppo_weight
        self.dgppo_schedule = dgppo_schedule
        if (not math.isfinite(dgppo_penalty_scale) or dgppo_penalty_scale <= 0
                or (dgppo_penalty_cap is not None and (
                    not math.isfinite(dgppo_penalty_cap) or dgppo_penalty_cap <= 0))
                or type(dgppo_ramp_batches) is not int or dgppo_ramp_batches < 0):
            raise ValueError("Invalid bounded DGPPO penalty or ramp parameters")
        self.dgppo_penalty_scale = dgppo_penalty_scale
        self.dgppo_penalty_cap = dgppo_penalty_cap
        if (isinstance(dgppo_opinion_penalty_gain, bool)
                or not math.isfinite(dgppo_opinion_penalty_gain) or not 0 <= dgppo_opinion_penalty_gain <= 1
                or (dgppo_opinion_penalty_gain > 0 and (
                    safety_control_mode != 'dgppo' or not dgppo_nod or dgppo_opinion_alpha
                    or dgppo_task_mode != 'gated' or dgppo_weight <= 0 or not is_using_safety_constraint
                    or not is_using_safety_value_shadow))):
            raise ValueError('Opinion penalty gain must be in [0, 1] and uses fixed-alpha gated DGPPO with local NOD')
        self.dgppo_opinion_penalty_gain = dgppo_opinion_penalty_gain
        if (isinstance(dgppo_opinion_warning_margin, bool)
                or not math.isfinite(dgppo_opinion_warning_margin) or dgppo_opinion_warning_margin < 0
                or (dgppo_opinion_warning_margin > 0 and (
                    safety_control_mode != 'dgppo' or not dgppo_nod or dgppo_opinion_alpha
                    or dgppo_opinion_penalty_gain or dgppo_task_mode != 'gated' or dgppo_weight <= 0
                    or not is_using_safety_constraint or not is_using_safety_value_shadow))):
            raise ValueError('Opinion warning margin requires fixed-alpha gated DGPPO with local NOD and no penalty boost')
        self.dgppo_opinion_warning_margin = dgppo_opinion_warning_margin
        self.dgppo_ramp_batches = dgppo_ramp_batches
        if (not 0 <= dgppo_lambda <= 1 or not math.isfinite(dgppo_alpha) or dgppo_alpha <= 0
                or not math.isfinite(dgppo_eps) or dgppo_eps < 0
                or not math.isfinite(dgppo_weight) or dgppo_weight < 0
                or not isinstance(dgppo_schedule, bool)):
            raise ValueError("Invalid DGPPO safety parameters")
        if safety_control_mode == "dgppo" and (
                is_using_safety_critic
                or safety_value_loss_mode not in {"mse", "grouped_mse", "stratified_mse"} or not math.isfinite(dt) or dt <= 0
                or dgppo_alpha * dt >= 1
                or is_observe_ref_path_other_agents):
            raise ValueError("DGPPO requires no old Q, MSE, and 0 < alpha*dt < 1")
        if (not isinstance(dgppo_opinion_alpha, bool)
                or not math.isfinite(dgppo_alpha_span) or dgppo_alpha_span < 0
                or isinstance(dgppo_alpha_gain, bool)
                or not math.isfinite(dgppo_alpha_gain) or dgppo_alpha_gain <= 0
                or not math.isfinite(dgppo_opinion_deadzone)
                or not 0 <= dgppo_opinion_deadzone < 1):
            raise ValueError("Invalid DGPPO opinion alpha parameters")
        if (isinstance(self.dgppo_road_alpha_safe, bool)
                or isinstance(self.dgppo_road_alpha_recovery, bool)
                or not math.isfinite(self.dgppo_road_alpha_safe)
                or not math.isfinite(self.dgppo_road_alpha_recovery)
                or not 0 < self.dgppo_road_alpha_safe <= dgppo_alpha
                or not dgppo_alpha <= self.dgppo_road_alpha_recovery
                or self.dgppo_road_alpha_recovery * dt >= 1):
            raise ValueError(
                "DGPPO road alpha requires 0 < safe <= base <= recovery and recovery*dt < 1"
            )
        if dgppo_opinion_alpha and (
                safety_control_mode != 'dgppo' or not dgppo_nod
                or not is_using_safety_constraint or not is_using_safety_value_shadow
                or dgppo_alpha_span >= dgppo_alpha
                or (dgppo_alpha + dgppo_alpha_span) * dt >= 1):
            raise ValueError("DGPPO opinion alpha requires local NOD, Safety Value, and 0 < alpha(z)*dt < 1")
        if dgppo_alpha_source == "future_lower" and (
            not nod_predict_future_quantile or not nod_freeze_training
            or nod_label_mode != "future_mitigation"
        ):
            raise ValueError("Future-lower control requires a frozen future-mitigation quantile NOD")
        if (safety_value_loss_mode in {"mse", "grouped_mse"} or safety_value_observed_floor_seconds
                ) and safety_control_mode != "dgppo":
            raise ValueError("MSE Safety Value loss belongs to the DGPPO minimal mode")
        self.safety_barrier_kappa = safety_barrier_kappa
        self.safety_barrier_road_kappa = safety_barrier_road_kappa
        self.safety_barrier_nu = safety_barrier_nu
        self.safety_barrier_strength = safety_barrier_strength
        self.safety_barrier_warmup_batches = safety_barrier_warmup_batches
        self.safety_barrier_kappa_min = safety_barrier_kappa_min
        self.safety_barrier_kappa_max = safety_barrier_kappa_max
        self.nod_freeze_training = nod_freeze_training
        self.is_using_action_envelope_training = is_using_action_envelope_training
        self.action_envelope_weight = action_envelope_weight
        self.action_envelope_horizon = action_envelope_horizon
        self.action_envelope_substep = action_envelope_substep
        self.action_envelope_scale = action_envelope_scale
        self.action_envelope_cap = action_envelope_cap
        self.action_envelope_chunk_size = action_envelope_chunk_size
        self.action_envelope_ramp_batches = action_envelope_ramp_batches
        self.action_envelope_task_mode = action_envelope_task_mode
        if (type(is_using_action_envelope_training) is not bool
                or not math.isfinite(action_envelope_weight) or action_envelope_weight < 0
                or not all(math.isfinite(v) and v > 0 for v in
                           (action_envelope_horizon, action_envelope_substep,
                            action_envelope_scale, action_envelope_cap))
                or (is_using_action_envelope_training and action_envelope_horizon < dt)
                or type(action_envelope_chunk_size) is not int or action_envelope_chunk_size < 1
                or type(action_envelope_ramp_batches) is not int or action_envelope_ramp_batches < 0
                or action_envelope_task_mode not in {"additive", "gated"}):
            raise ValueError('Invalid action envelope training parameters')
        if is_using_action_envelope_training and (
                safety_control_mode != 'dgppo' or not is_using_safety_value_shadow
                or (is_using_safety_constraint and dgppo_weight <= 0)
                or (not is_using_safety_constraint and (dgppo_weight != 0 or action_envelope_weight <= 0))
                or (action_envelope_task_mode == 'gated' and is_using_safety_constraint)
                or dgppo_opinion_alpha or not dgppo_nod or not nod_freeze_training
                or nod_training_mode != 'joint' or nod_evidence_gate_mode != 'fixed'
                or is_prb or is_using_prioritized_marl):
            raise ValueError('Action envelope training requires frozen local NOD, shadow Value, '
                             'fixed evidence gate and ordinary on-policy PPO; physical DGPPO must '
                             'be fixed-alpha with positive weight, or disabled with zero weight; '
                             'geometric task gating requires shadow-only Value')
        if nod_training_mode not in {"joint", "candidate_only", "auxiliary_only", "value_only"}:
            raise ValueError("nod_training_mode must be joint, candidate_only, auxiliary_only or value_only")
        if nod_training_mode == "auxiliary_only" and (
                nod_freeze_training or not is_using_nod_opinion or not is_using_nod_actor
                or nod_observation_mode != "local_kinematics" or not training_init_checkpoint
                or not is_using_safety_value_shadow or safety_control_mode != "dgppo"
                or is_using_safety_constraint or is_using_prioritized_marl
                or nod_evidence_gate_mode != "fixed"
                or (is_load_model and is_continue_train)):
            raise ValueError("auxiliary_only requires a pinned base Actor, local trainable NOD, "
                             "shadow DGPPO Value and disabled Actor safety updates; start a new run")
        if nod_training_mode == "value_only" and (
                not nod_freeze_training or not is_using_nod_opinion or not is_using_nod_actor
                or nod_observation_mode != "local_kinematics" or not training_init_checkpoint
                or not is_using_safety_value_shadow or safety_control_mode != "dgppo"
                or is_using_safety_constraint or is_using_deadlock_critic or is_using_prioritized_marl
                or nod_evidence_gate_mode != "fixed"
                or (is_load_model and is_continue_train)):
            raise ValueError("value_only requires pinned Actor/NOD/Value checkpoints, frozen local NOD "
                             "and shadow DGPPO Value with Actor safety updates disabled; start a new run")
        if nod_auxiliary_training_iters is not None and (
                nod_training_mode != "auxiliary_only" or type(nod_auxiliary_training_iters) is not int
                or not 1 <= nod_auxiliary_training_iters <= n_iters):
            raise ValueError("NOD auxiliary iterations require auxiliary_only and a budget within the run")
        self.nod_auxiliary_training_iters = nod_auxiliary_training_iters
        if nod_candidate_init_mode not in {"behavior", "scratch"}:
            raise ValueError("nod_candidate_init_mode must be behavior or scratch")
        if nod_candidate_init_mode == "scratch" and nod_training_mode != "candidate_only":
            raise ValueError("Scratch NOD initialization requires candidate_only training")
        if nod_training_mode == "candidate_only" and (
            not nod_freeze_training
            or not is_using_nod_opinion
            or nod_observation_mode != "local_kinematics"
            or not training_init_checkpoint
        ):
            raise ValueError(
                "candidate_only requires a frozen local behavior NOD and a training checkpoint"
            )
        self.nod_training_mode = nod_training_mode
        self.nod_candidate_init_mode = nod_candidate_init_mode
        self.training_init_checkpoint = training_init_checkpoint
        if training_init_checkpoint_kind not in {"prefix", "best"} or (
                training_init_checkpoint_kind == "best" and (not training_init_checkpoint or is_load_model)):
            raise ValueError("Best training initialization requires a source directory for a new run")
        self.training_init_checkpoint_kind = training_init_checkpoint_kind
        if (not isinstance(training_init_continue_value_sampling, bool)
                or (training_init_continue_value_sampling and
                    (not training_init_checkpoint or not is_using_safety_value_shadow))):
            raise ValueError("Continuing Value sampling requires a training initialization and Safety Value")
        self.training_init_continue_value_sampling = training_init_continue_value_sampling
        if (not isinstance(training_init_resume_value_optimizer, bool)
                or (training_init_resume_value_optimizer and
                    (nod_training_mode != 'value_only' or not training_init_checkpoint
                     or safety_value_fresh_init or is_load_model))):
            raise ValueError('Resuming the Value optimizer requires a pinned value_only checkpoint')
        self.training_init_resume_value_optimizer = training_init_resume_value_optimizer
        if safety_control_mode == 'barrier_opinion' and (
                not 0 < safety_barrier_kappa_min <= safety_barrier_kappa_max < 1
                or not math.isclose((safety_barrier_kappa_min + safety_barrier_kappa_max) / 2,
                                    safety_barrier_kappa, abs_tol=1e-8)
                or not is_using_nod_actor or not is_using_nod_opinion):
            raise ValueError("Invalid Stage-9 opinion barrier configuration")
        if (safety_control_mode not in {"off", "legacy_q", "barrier_fixed", "barrier_opinion", "dgppo"}
                or not 0 < safety_barrier_kappa < 1
                or not 0 < safety_barrier_road_kappa < 1
                or not math.isfinite(safety_barrier_nu) or safety_barrier_nu <= 0
                or not 0 <= safety_barrier_strength <= 1
                or not isinstance(safety_barrier_warmup_batches, int) or safety_barrier_warmup_batches < 0
                or (safety_control_mode in {"barrier_fixed", "barrier_opinion", "dgppo"} and
                    (not is_using_safety_value_shadow or is_using_prioritized_marl))):
            raise ValueError("Invalid Stage-8B fixed barrier configuration")
        if (not math.isfinite(safety_value_challenging_fraction)
                or not isinstance(safety_value_successful_interactions, bool)
                or not 0 <= safety_value_challenging_fraction < 1
                or (safety_value_challenging_fraction > 0 and safety_value_num_envs < 2)
                or any(not isinstance(v, int) or v < 1 for v in (
                    safety_value_start_buffer_size, safety_value_start_lookback))):
            raise ValueError("Invalid Stage-8A challenging start configuration")
        if (safety_value_loss_mode == "stratified_mse" and
                (safety_control_mode != "dgppo" or not 0 < safety_value_challenging_fraction < 1)):
            raise ValueError("Stratified Value loss requires DGPPO and mixed ordinary/critical starts")
        if (safety_value_loss_mode not in {"legacy", "balanced", "mse", "grouped_mse", "stratified_mse"}
                or not math.isfinite(safety_value_observed_floor_seconds)
                or safety_value_observed_floor_seconds < 0
                or not 0 < safety_value_positive_loss_fraction < 1
                or any(not math.isfinite(v) or v < 1 for v in (
                    safety_value_positive_weight_cap, safety_value_underestimate_weight))):
            raise ValueError("Invalid Stage-8A Safety Value loss configuration")
        if (any(not isinstance(v, int) or v < 1 for v in (
                safety_value_hidden_dim, safety_value_num_epochs,
                safety_value_minibatch_size, safety_value_num_envs, safety_value_rollout_steps))
                or not 0 < safety_value_gamma < 1
                or not 0 < safety_value_target_tau <= 1
                or not math.isfinite(safety_value_lr) or safety_value_lr <= 0):
            raise ValueError("Invalid Stage-8A Safety Value configuration")
        if (any(type(count) is not int or count < 0 for count in
                (safety_value_lr_hold_rollouts, safety_value_lr_decay_rollouts))
                or (safety_value_lr_min is None and
                    (safety_value_lr_hold_rollouts or safety_value_lr_decay_rollouts))
                or (safety_value_lr_min is not None and
                    (not is_using_safety_value_shadow or safety_value_lr_decay_rollouts == 0
                     or not 0 < safety_value_lr_min <= safety_value_lr))):
            raise ValueError('Safety Value cosine schedule requires a positive decay length and valid LR floor')
        self.is_using_safety_constraint = is_using_safety_constraint
        self.safety_constraint_warmup_batches = safety_constraint_warmup_batches
        self.safety_constraint_initial_weight = safety_constraint_initial_weight
        self.safety_constraint_max_weight = safety_constraint_max_weight
        self.safety_constraint_dual_lr = safety_constraint_dual_lr
        self.safety_constraint_margin = safety_constraint_margin
        self.safety_constraint_risk_budget = safety_constraint_risk_budget
        self.safety_gate_window = safety_gate_window
        self.safety_gate_min_unsafe = safety_gate_min_unsafe
        self.safety_gate_min_recall = safety_gate_min_recall
        self.safety_gate_max_underestimate = safety_gate_max_underestimate
        if (any(not isinstance(h, int) or h < 1 for h in self.safety_horizons)
                or not self.safety_horizons
                or self.safety_horizons != sorted(set(self.safety_horizons))
                or min(safety_hidden_dim, safety_num_epochs, safety_minibatch_size,
                       safety_lr, safety_safe_distance, safety_boundary_margin) <= 0):
            raise ValueError("Invalid Safety Critic parameters")
        if (not isinstance(safety_constraint_warmup_batches, int)
                or safety_constraint_warmup_batches < 0
                or not 0 <= safety_constraint_initial_weight <= safety_constraint_max_weight
                or not safety_constraint_max_weight > 0
                or not safety_constraint_dual_lr > 0
                or not safety_constraint_margin >= 0
                or not safety_constraint_risk_budget >= 0
                or not isinstance(safety_gate_window, int) or safety_gate_window < 1
                or not isinstance(safety_gate_min_unsafe, int) or safety_gate_min_unsafe < 1
                or not 0 <= safety_gate_min_recall <= 1
                or not 0 <= safety_gate_max_underestimate <= 1
                or not all(math.isfinite(v) for v in (
                    safety_constraint_initial_weight, safety_constraint_max_weight,
                    safety_constraint_dual_lr, safety_constraint_margin,
                    safety_constraint_risk_budget, safety_gate_min_recall,
                    safety_gate_max_underestimate))
                or (is_using_safety_constraint and safety_control_mode == "legacy_q" and
                    (not is_using_safety_critic or not any(h > 1 for h in self.safety_horizons)))):
            raise ValueError("Invalid Safety Actor constraint parameters")
        self.is_using_nod_opinion = is_using_nod_opinion
        self.is_using_nod_actor = is_using_nod_actor
        self.nod_message_dim = nod_message_dim
        self.nod_message_hidden_dim = nod_message_hidden_dim
        self.nod_message_scale = nod_message_scale
        self.nod_message_lr = nod_message_lr
        self.nod_hidden_dim = nod_hidden_dim
        self.nod_lr = nod_lr
        self.nod_update_interval = max(1, int(nod_update_interval))
        self.nod_max_risk_weight = nod_max_risk_weight
        self.nod_tau = nod_tau
        self.nod_bifurcation_gain = nod_bifurcation_gain
        self.nod_observation_weight = nod_observation_weight
        self.nod_z_epsilon = nod_z_epsilon
        self.nod_root_iterations = nod_root_iterations
        self.nod_root_tolerance = nod_root_tolerance
        self.nod_edge_retention_steps = nod_edge_retention_steps
        self.nod_risk_temperature = nod_risk_temperature
        self.nod_risk_threshold = nod_risk_threshold
        self.nod_min_log_sigma = nod_min_log_sigma
        self.nod_max_log_sigma = nod_max_log_sigma
        self.nod_fixed_evidence_mapping = nod_fixed_evidence_mapping
        if nod_variance_mode not in {"learned", "fixed"}:
            raise ValueError("nod_variance_mode must be learned or fixed")
        if nod_variance_supervision not in {"posterior", "evidence_error"}:
            raise ValueError("nod_variance_supervision must be posterior or evidence_error")
        if nod_evidence_mode not in {"geometric", "learned"}:
            raise ValueError("nod_evidence_mode must be geometric or learned")
        if nod_evidence_target not in {"geometric", "future"}:
            raise ValueError("nod_evidence_target must be geometric or future")
        if nod_evidence_target == "future" and (
            nod_evidence_mode != "learned" or nod_variance_mode != "fixed"
            or nod_fixed_variance_value is None or not nod_fixed_evidence_mapping
            or nod_label_mode != "responsibility" or nod_variance_supervision != "posterior"
            or nod_nll_weight != 0.0 or nod_evidence_loss_weight <= 0.0
        ):
            raise ValueError("Future evidence requires responsibility learned evidence, explicit fixed variance, fixed mapping, positive evidence loss and zero NLL weight")
        if nod_fixed_variance_value is not None and (
            not math.isfinite(nod_fixed_variance_value)
            or nod_fixed_variance_value <= 0.0
        ):
            raise ValueError("nod_fixed_variance_value must be positive and finite")
        if not math.isfinite(nod_evidence_loss_weight) or nod_evidence_loss_weight < 0.0:
            raise ValueError("nod_evidence_loss_weight must be nonnegative and finite")
        if nod_evidence_mode == "learned" and nod_variance_mode != "fixed":
            raise ValueError("Learned NOD evidence requires fixed variance")
        self.nod_variance_mode = nod_variance_mode
        self.nod_variance_supervision = nod_variance_supervision
        self.nod_fixed_variance_value = nod_fixed_variance_value
        self.nod_evidence_mode = nod_evidence_mode
        self.nod_evidence_target = nod_evidence_target
        self.nod_evidence_loss_weight = nod_evidence_loss_weight
        if nod_evidence_gate_mode not in {"fixed", "ppo"}:
            raise ValueError("nod_evidence_gate_mode must be fixed or ppo")
        if nod_evidence_gate_target not in {"evidence", "attention"}:
            raise ValueError("nod_evidence_gate_target must be evidence or attention")
        if nod_evidence_gate_target == "attention" and nod_evidence_gate_mode != "ppo":
            raise ValueError("Learned unified attention requires PPO mode")
        if (nod_evidence_gate_hidden_dim < 1
                or not math.isfinite(nod_evidence_gate_max_logit_shift)
                or not 0.0 < nod_evidence_gate_max_logit_shift <= 4.0
                or not math.isfinite(nod_evidence_gate_lr) or nod_evidence_gate_lr <= 0.0):
            raise ValueError("Invalid NOD evidence gate size, bounded logit shift or learning rate")
        if nod_evidence_gate_mode == "ppo" and not (
            is_using_nod_opinion and is_using_nod_actor
            and nod_observation_mode == "local_kinematics"
            and (nod_evidence_target == "future" or geometric_attention_gate)
            and (nod_freeze_training or joint_frozen_value or joint_nod_finetune)
            and nod_training_mode == "joint" and nod_actor_opinion_mode == "online"
            and not is_using_prioritized_marl and safety_control_mode == "dgppo"
        ):
            raise ValueError("PPO evidence gate requires a supported evidence profile, online local Actor and joint non-prioritized DGPPO control")
        if (type(nod_evidence_gate_freeze) is not bool
                or (nod_evidence_gate_freeze and (
                    nod_evidence_gate_mode != "ppo" or nod_evidence_gate_only_iters))):
            raise ValueError("A frozen PPO evidence gate cannot have a gate-only training phase")
        if (not math.isfinite(nod_evidence_gate_supervision_weight)
                or nod_evidence_gate_supervision_weight < 0
                or (nod_evidence_gate_supervision_weight > 0 and not geometric_attention_gate)):
            raise ValueError("Responsibility supervision requires geometric attention sequence replay")
        self.nod_evidence_gate_freeze = nod_evidence_gate_freeze
        self.nod_evidence_gate_supervision_weight = nod_evidence_gate_supervision_weight
        self.nod_evidence_gate_mode = nod_evidence_gate_mode
        self.nod_evidence_gate_target = nod_evidence_gate_target
        self.nod_evidence_gate_hidden_dim = int(nod_evidence_gate_hidden_dim)
        self.nod_evidence_gate_max_logit_shift = nod_evidence_gate_max_logit_shift
        self.nod_evidence_gate_lr = nod_evidence_gate_lr
        if (not isinstance(nod_evidence_gate_sequence_length, int)
                or nod_evidence_gate_sequence_length < 1
                or not isinstance(nod_evidence_gate_only_iters, int)
                or nod_evidence_gate_only_iters < 0):
            raise ValueError("Gate replay length and gate-only iterations must be nonnegative integers; length >= 1")
        if nod_evidence_gate_sequence_length > 1 or nod_evidence_gate_only_iters > 0:
            if nod_evidence_gate_mode != "ppo" or not (safety_training_mode == "finetune" or joint_frozen_value):
                raise ValueError("Staged/sequence evidence gate requires PPO safety fine-tuning")
            if nod_evidence_gate_only_iters >= n_iters - safety_barrier_warmup_batches:
                raise ValueError("Gate-only phase must leave iterations for joint fine-tuning")
        if nod_evidence_gate_sequence_length > 1 and (
            max_steps % nod_evidence_gate_sequence_length
            or minibatch_size % nod_evidence_gate_sequence_length
            or frames_per_batch % minibatch_size
            or frames_per_batch % max_steps
        ):
            raise ValueError("Gate replay length must divide max_steps and minibatch_size; max_steps and minibatch_size must divide frames_per_batch")
        self.nod_evidence_gate_sequence_length = nod_evidence_gate_sequence_length
        self.nod_evidence_gate_only_iters = nod_evidence_gate_only_iters
        if not isinstance(training_checkpoint_preupdate, bool):
            raise ValueError("training_checkpoint_preupdate must be boolean")
        if (not isinstance(training_checkpoint_interval, int)
                or isinstance(training_checkpoint_interval, bool)
                or training_checkpoint_interval < 0):
            raise ValueError("training_checkpoint_interval must be a nonnegative integer")
        if training_checkpoint_preupdate and not (
            ((nod_evidence_gate_mode == "ppo" and nod_evidence_gate_target == "attention")
             or (nod_evidence_gate_mode == "fixed" and dgppo_nod and nod_training_mode == "joint"))
            and (joint_frozen_value or ((nod_freeze_training or joint_nod_finetune)
                                       and safety_training_mode == "finetune")
                 or (safety_value_opinion_context and nod_training_mode == "joint"
                     and safety_training_mode == "scratch"))
            and is_save_intermediate_model and not is_continue_train
        ):
            raise ValueError("Scored pre-update checkpoints require a compatible fine-tuning profile with intermediate saving")
        if training_checkpoint_interval and not training_checkpoint_preupdate:
            raise ValueError("Periodic scored checkpoints require pre-update checkpoint alignment")
        self.training_checkpoint_preupdate = training_checkpoint_preupdate
        self.training_checkpoint_interval = training_checkpoint_interval
        self.nod_sensing_range = nod_sensing_range
        self.nod_interaction_distance = nod_interaction_distance
        self.nod_conflict_radius = nod_conflict_radius
        self.nod_ttc_limit = nod_ttc_limit
        self.nod_counterfactual_horizon = nod_counterfactual_horizon
        self.nod_safe_distance = nod_safe_distance
        self.nod_label_slope = nod_label_slope
        self.nod_label_margin = nod_label_margin
        if nod_label_mode not in {"instantaneous", "interaction", "responsibility", "future_mitigation"}:
            raise ValueError(
                "nod_label_mode must be instantaneous, interaction, responsibility or future_mitigation"
            )
        if not 0 < nod_reference_seconds < float("inf"):
            raise ValueError("nod_reference_seconds must be positive and finite")
        self.nod_label_mode = nod_label_mode
        if nod_variance_supervision == "evidence_error" and (
            nod_label_mode != "responsibility" or nod_variance_mode != "learned"
            or nod_evidence_mode != "geometric" or not nod_fixed_evidence_mapping
        ):
            raise ValueError("Evidence-error supervision requires the responsibility geometric filter with learned variance")
        if nod_variance_supervision == "evidence_error" and not (
            math.isfinite(nod_min_log_sigma) and math.isfinite(nod_max_log_sigma)
            and nod_min_log_sigma < 0.0
            and nod_max_log_sigma >= math.log(2.0) - 1e-8
        ):
            raise ValueError("Evidence-error variance bounds must include initial variance 1 and squared errors up to 4")
        if nod_variance_mode == "fixed" and (
            nod_label_mode != "responsibility" or not nod_fixed_evidence_mapping
        ):
            raise ValueError("Fixed-variance NOD requires responsibility mode and fixed evidence mapping")
        if nod_candidate_init_mode == "scratch" and (
            nod_variance_mode != "fixed" or nod_fixed_variance_value is None
        ):
            raise ValueError("Scratch candidate requires an explicit fixed NOD variance")
        self.nod_reference_seconds = nod_reference_seconds
        self.nod_nll_weight = nod_nll_weight
        self.nod_calibration_weight = nod_calibration_weight
        if nod_predict_future_quantile and nod_label_mode != "future_mitigation":
            raise ValueError("Future quantile requires future_mitigation label mode")
        if not 0.0 < nod_quantile_level < 0.5:
            raise ValueError("nod_quantile_level must be in (0, 0.5)")
        if nod_quantile_weight < 0.0 or not math.isfinite(nod_quantile_weight):
            raise ValueError("nod_quantile_weight must be nonnegative and finite")
        self.nod_predict_future_quantile = nod_predict_future_quantile
        self.nod_quantile_level = nod_quantile_level
        self.nod_quantile_weight = nod_quantile_weight
        self.nod_candidate_init_checkpoint = nod_candidate_init_checkpoint
        if (not math.isfinite(nod_future_lower_correction)
                or not 0.0 <= nod_future_lower_correction <= 1.0
                or not math.isfinite(nod_future_relax_threshold)
                or not 0.5 <= nod_future_relax_threshold < 1.0):
            raise ValueError("Invalid calibrated future-lower parameters")
        self.nod_control_checkpoint = nod_control_checkpoint
        self.nod_future_calibration_file = nod_future_calibration_file
        self.nod_future_lower_correction = nod_future_lower_correction
        self.nod_future_relax_threshold = nod_future_relax_threshold
        self.nod_max_grad_norm = nod_max_grad_norm
        self.nod_num_epochs = nod_num_epochs
        self.nod_sequence_length = nod_sequence_length
        self.nod_sequence_minibatch_size = nod_sequence_minibatch_size
        self.nod_history_mode = nod_history_mode
        self.nod_high_risk_score = nod_high_risk_score
        self.nod_low_risk_score = nod_low_risk_score
        self.is_observe_distance_to_boundaries = is_observe_distance_to_boundaries
        self.is_observe_distance_to_center_line = is_observe_distance_to_center_line
        self.is_observe_vertices = is_observe_vertices
        self.is_add_noise = is_add_noise
        self.is_observe_ref_path_other_agents = is_observe_ref_path_other_agents

        self.is_save_eval_results = is_save_eval_results
        self.is_load_out_td = is_load_out_td

        self.is_real_time_rendering = is_real_time_rendering
        self.is_visualize_extra_info = is_visualize_extra_info
        self.is_visualize_agent_id = is_visualize_agent_id
        self.render_title = render_title
        self.render_pause_scale = render_pause_scale
        self.is_visualize_future_three_points = is_visualize_future_three_points
        self.is_visualize_agent_trajectory = is_visualize_agent_trajectory
        self.agent_trajectory_len = agent_trajectory_len
        self.agent_trajectory_thickness_m = agent_trajectory_thickness_m
        self.agent_trajectory_thickness_m_beautify = (
            agent_trajectory_thickness_m_beautify
        )
        self.agent_trajectory_interp_points_per_segment = (
            agent_trajectory_interp_points_per_segment
        )
        self.agent_trajectory_interp_use_catmull_rom = (
            agent_trajectory_interp_use_catmull_rom
        )
        self.is_visualize_observed_neighbors = is_visualize_observed_neighbors
        self.is_visualize_nod_alpha = is_visualize_nod_alpha
        self.visualize_observed_neighbors_agent_index = (
            visualize_observed_neighbors_agent_index
        )

        self.is_prb = is_prb
        self.is_challenging_initial_state_buffer = is_challenging_initial_state_buffer

        self.cpm_scenario_probabilities = cpm_scenario_probabilities

        self.is_using_prioritized_marl = is_using_prioritized_marl

        self.prioritization_method = prioritization_method

        if (model_name is None) and (scenario_name is not None):
            self.model_name = get_model_name(self)
        else:
            self.model_name = model_name

    def to_dict(self):
        # Create a dictionary representation of the instance
        return self.__dict__

    @classmethod
    def from_dict(cls, dict_data):
        # Create an instance of the class from a dictionary
        # Filter out unknown keys to ensure forward compatibility with saved configs
        import inspect

        sig = inspect.signature(cls.__init__)
        valid_keys = set(sig.parameters.keys()) - {"self"}
        filtered = {k: v for k, v in dict_data.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def from_json(cls, config_file):
        with open(config_file, "r") as file:
            config = json.load(file)
            # Use from_dict to filter unknown keys for forward compatibility
            return cls.from_dict(config)


class SaveData:
    def __init__(
        self,
        parameters: Parameters,
        episode_reward_mean_list: [] = None,
        collision_agents_rate_list: [] = None,
        collision_lanelets_rate_list: [] = None,
        collision_total_rate_list: [] = None,
        nod_metrics_list: [] = None,
        safety_metrics_list: [] = None,
        deadlock_metrics_list: [] = None,
        safety_value_metrics_list: [] = None,
        checkpoint_selection: Optional[dict] = None,
    ):
        self.parameters = parameters
        self.episode_reward_mean_list = episode_reward_mean_list
        self.collision_agents_rate_list = collision_agents_rate_list
        self.collision_lanelets_rate_list = collision_lanelets_rate_list
        self.collision_total_rate_list = collision_total_rate_list
        self.nod_metrics_list = nod_metrics_list
        self.safety_metrics_list = safety_metrics_list
        self.deadlock_metrics_list = deadlock_metrics_list
        self.safety_value_metrics_list = safety_value_metrics_list
        self.checkpoint_selection = checkpoint_selection

    def to_dict(self):
        data = {
            "parameters": self.parameters.to_dict(),  # Convert Parameters instance to dict
            "episode_reward_mean_list": self.episode_reward_mean_list,
            "collision_agents_rate_list": self.collision_agents_rate_list,
            "collision_lanelets_rate_list": self.collision_lanelets_rate_list,
            "collision_total_rate_list": self.collision_total_rate_list,
            "nod_metrics_list": self.nod_metrics_list,
            "safety_metrics_list": self.safety_metrics_list,
            "deadlock_metrics_list": self.deadlock_metrics_list,
            "safety_value_metrics_list": self.safety_value_metrics_list,
        }
        if self.checkpoint_selection is not None:
            data["checkpoint_selection"] = self.checkpoint_selection
        return data

    @classmethod
    def from_dict(cls, dict_data):
        parameters = Parameters.from_dict(
            dict_data["parameters"]
        )  # Convert dict back to Parameters instance
        return cls(
            parameters=parameters,
            episode_reward_mean_list=dict_data.get("episode_reward_mean_list", None),
            collision_agents_rate_list=dict_data.get("collision_agents_rate_list", None),
            collision_lanelets_rate_list=dict_data.get(
                "collision_lanelets_rate_list", None
            ),
            collision_total_rate_list=dict_data.get("collision_total_rate_list", None),
            nod_metrics_list=dict_data.get("nod_metrics_list", None),
            safety_metrics_list=dict_data.get("safety_metrics_list", None),
            deadlock_metrics_list=dict_data.get("deadlock_metrics_list", None),
            safety_value_metrics_list=dict_data.get("safety_value_metrics_list", None),
            checkpoint_selection=dict_data.get("checkpoint_selection", None),
        )


class PriorityModule:
    def __init__(self, env: TransformedEnvCustom = None, mappo: bool = True):
        """
        Initializes the PriorityModule, which is responsible for computing the priority ordering of agents
        and their scores using a neural network policy. It also sets up a PPO loss module with an actor-critic
        architecture and GAE (Generalized Advantage Estimation) for reinforcement learning optimization.

        Parameters:
        -----------
        env : TransformedEnvCustom
            The environment containing the observation specifications and other scenario parameters.
        mappo : bool, optional
            Flag to indicate whether to use centralised learning in the critic (MAPPO). Default is True.
        """

        self.env = env
        self.parameters = self.env.scenario.parameters

        # Tuple containing the prefix keys relevant to the priority variables
        self.prefix_key = ("agents", "info", "priority")

        observation_key = get_priority_observation_key()

        policy_net = torch.nn.Sequential(
            MultiAgentMLP(
                n_agent_inputs=env.observation_spec[observation_key].shape[-1],
                n_agent_outputs=2 * 1,  # 2 * n_actions_per_agents
                n_agents=self.parameters.n_agents,
                centralised=False,  # the policies are decentralised (ie each agent will act from its observation)
                share_params=True,
                device=self.parameters.device,
                depth=2,
                num_cells=256,
                activation_class=torch.nn.Tanh,
            ),
            NormalParamExtractor(),  # this will just separate the last dimension into two outputs: a loc and a non-negative scale
        )

        policy_module = TensorDictModule(
            policy_net,
            in_keys=[observation_key],
            out_keys=[self.prefix_key + ("loc",), self.prefix_key + ("scale",)],
        )

        policy = ProbabilisticActor(
            module=policy_module,
            spec=UnboundedContinuousTensorSpec(),
            in_keys=[self.prefix_key + ("loc",), self.prefix_key + ("scale",)],
            out_keys=[self.prefix_key + ("scores",)],
            distribution_class=TanhNormal,
            distribution_kwargs={},
            return_log_prob=True,
            log_prob_key=self.prefix_key + ("sample_log_prob",),
        )  # we'll need the log-prob for the PPO loss

        critic_net = MultiAgentMLP(
            n_agent_inputs=env.observation_spec[observation_key].shape[
                -1
            ],  # Number of observations
            n_agent_outputs=1,  # 1 value per agent
            n_agents=self.parameters.n_agents,
            centralised=mappo,  # If `centralised` is True (which may help overcome the non-stationary problem in MARL), each agent will use the inputs of all agents to compute its output (n_agent_inputs * n_agents will be the number of inputs for one agent). Otherwise, each agent will only use its data as input.
            share_params=True,  # If `share_params` is True, the same MLP will be used to make the forward pass for all agents (homogeneous policies). Otherwise, each agent will use a different MLP to process its input (heterogeneous policies).
            device=self.parameters.device,
            depth=2,
            num_cells=256,
            activation_class=torch.nn.Tanh,
        )

        critic = TensorDictModule(
            module=critic_net,
            in_keys=[
                observation_key
            ],  # Note that the critic in PPO only takes the same inputs (observations) as the actor
            out_keys=[self.prefix_key + ("state_value",)],
        )

        self.policy = policy
        self.critic = critic

        if self.parameters.prioritization_method.lower() == "marl":
            loss_module = ClipPPOLoss(
                actor=policy,
                critic=critic,
                clip_epsilon=self.parameters.clip_epsilon,
                entropy_coef=self.parameters.entropy_eps,
                normalize_advantage=False,  # Important to avoid normalizing across the agent dimension
            )

            # Comment out advantage and value_target keys to use the same advantage for both base and priority loss modules
            loss_module.set_keys(  # We have to tell the loss where to find the keys
                reward=env.reward_key,
                action=self.prefix_key + ("scores",),
                sample_log_prob=self.prefix_key + ("sample_log_prob",),
                value=self.prefix_key + ("state_value",),
                # These last 2 keys will be expanded to match the reward shape
                done=("agents", "done"),
                terminated=("agents", "terminated"),
                # advantage=self.prefix_key + ("advantage",),
                # value_target=self.prefix_key + ("value_target",),
            )

            loss_module.make_value_estimator(
                ValueEstimators.GAE,
                gamma=self.parameters.gamma,
                lmbda=self.parameters.lmbda,
            )  # We build GAE
            GAE = loss_module.value_estimator  # Generalized Advantage Estimation

            optim = torch.optim.Adam(loss_module.parameters(), self.parameters.lr)

            self.GAE = GAE
            self.loss_module = loss_module
            self.optim = optim

    def rank_agents(self, scores):
        """
        Ranks agents based on their priority scores.

        The method returns the indices of agents in descending order based on their scores.

        Parameters:
        -----------
        scores : Tensor
            A tensor containing the priority scores for each agent.

        Returns:
        --------
        ordered_indices : Tensor
            A tensor containing the indices of agents ordered by their priority scores in descending order.
        """
        # Remove the last dimension of size 1
        scores = scores.squeeze(-1)

        # Get the indices that would sort the tensor along the last dimension in descending order
        ordered_indices = torch.argsort(scores, dim=-1, descending=True)

        return ordered_indices

    def __call__(self, tensordict):
        """
        Computes the priority ordering of agents based on their scores and updates the tensordict.

        The method calls the priority actor to generate scores for each agent, ranks the agents
        based on those scores, and then updates the tensordict with the priority ordering.

        Parameters:
        -----------
        tensordict : TensorDict
            A dictionary-like object containing the data for the agents.

        Returns:
        --------
        tensordict : TensorDict
            The updated tensordict with the priority ordering of agents added.
        """

        # Call the priority actor and extract the scores key from the resulting tensordict
        scores = self.policy(tensordict)[self.prefix_key + ("scores",)]

        # Generate the priority ordering of agents
        priority_ordering = self.rank_agents(scores)

        tensordict[self.prefix_key + ("ordering",)] = priority_ordering

        # Return the tensordict with the priority ordering included
        return tensordict

    def compute_losses_and_optimize(self, data):
        """
        Computes the PPO loss (actor and critic losses) and performs backpropagation with gradient clipping.

        This method computes the combined loss (objective, critic, and entropy losses) from the loss module,
        checks for invalid gradients (NaN or infinite values), performs backpropagation, applies gradient clipping,
        and then steps the optimizer to update the model parameters.

        Parameters:
        -----------
        data : TensorDict
            A dictionary-like object containing the data for computing the losses.

        Returns:
        --------
        None
        """

        loss_vals = self.loss_module(data)

        loss_value = (
            loss_vals["loss_objective"]
            + loss_vals["loss_critic"]
            + loss_vals["loss_entropy"]
        )

        assert not loss_value.isnan().any()
        assert not loss_value.isinf().any()

        loss_value.backward()

        torch.nn.utils.clip_grad_norm_(
            self.loss_module.parameters(), self.parameters.max_grad_norm
        )  # Optional

        self.optim.step()
        self.optim.zero_grad()


##################################################
## Helper Functions
##################################################
def get_path_to_save_model(parameters: Parameters):
    parameters.model_name = get_model_name(parameters=parameters)

    PATH_POLICY = parameters.where_to_save + parameters.model_name + "_policy.pth"
    PATH_CRITIC = parameters.where_to_save + parameters.model_name + "_critic.pth"
    PATH_FIG = (
        parameters.where_to_save + parameters.model_name + "_training_process.pdf"
    )
    PATH_JSON = parameters.where_to_save + parameters.model_name + "_data.json"

    if (
        parameters.is_using_prioritized_marl
        and parameters.prioritization_method.lower() == "marl"
    ):
        PATH_PRIORITY_POLICY = (
            parameters.where_to_save + parameters.model_name + "_priority_policy.pth"
        )
        PATH_PRIORITY_CRITIC = (
            parameters.where_to_save + parameters.model_name + "_priority_critic.pth"
        )

        return (
            PATH_POLICY,
            PATH_CRITIC,
            PATH_PRIORITY_POLICY,
            PATH_PRIORITY_CRITIC,
            PATH_FIG,
            PATH_JSON,
        )

    return (
        PATH_POLICY,
        PATH_CRITIC,
        PATH_FIG,
        PATH_JSON,
    )


def delete_files_with_lower_mean_reward(parameters: Parameters):
    # Regular expression pattern to match and capture the float number
    pattern = r"reward(-?[0-9]*\.?[0-9]+)_"

    # Iterate over files in the directory
    for file_name in os.listdir(parameters.where_to_save):
        match = re.search(pattern, file_name)
        if match:
            # Get the achieved mean episode reward of the saved model
            episode_reward_mean = float(match.group(1))
            if episode_reward_mean < parameters.episode_reward_intermediate:
                # Delete the saved model if its performance is worse
                os.remove(os.path.join(parameters.where_to_save, file_name))


def find_the_highest_reward_among_all_models(path):
    """This function returns the highest reward of the models stored in folder `parameters.where_to_save`"""
    # Initialize variables to track the highest reward and corresponding model
    highest_reward = float("-inf")

    pattern = r"reward(-?[0-9]*\.?[0-9]+)_"
    # Iterate through the files in the directory
    for filename in os.listdir(path):
        match = re.search(pattern, filename)
        if match:
            # Extract the reward and convert it to float
            episode_reward_mean = float(match.group(1))

            # Check if this reward is higher than the current highest
            if episode_reward_mean > highest_reward:
                highest_reward = episode_reward_mean  # Update

    return highest_reward


def save_training_curve(path, rewards, collision_rates):
    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(7.0, 6.0))

    axes[0].plot(rewards)
    axes[0].set_xlabel("Iterations")
    axes[0].set_ylabel("Episode mean reward")

    if collision_rates is not None:
        axes[1].plot(collision_rates)
        axes[1].set_xlabel("Iterations")
        axes[1].set_ylabel("Total collision rate")
    else:
        axes[1].set_visible(False)

    fig.tight_layout()
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def save(
    parameters: Parameters,
    save_data: SaveData,
    policy=None,
    critic=None,
    priority_policy=None,
    priority_critic=None,
    nod_checkpoint=None,
    safety_checkpoint=None,
    deadlock_checkpoint=None,
    safety_value_checkpoint=None,
):
    # Get paths
    paths = get_path_to_save_model(parameters=parameters)

    if (
        parameters.is_using_prioritized_marl
        and parameters.prioritization_method.lower() == "marl"
    ):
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

    # Save parameters and mean episode reward list
    json_object = json.dumps(save_data.to_dict(), indent=4)  # Serializing json
    with open(PATH_JSON, "w") as outfile:  # Writing to sample.json
        outfile.write(json_object)
    # Example to how to open the saved json file
    # with open('save_data.json', 'r') as file:
    #     data = json.load(file)
    #     loaded_parameters = Parameters.from_dict(data)

    save_training_curve(PATH_FIG, save_data.episode_reward_mean_list,
                        save_data.collision_total_rate_list)

    # Save models
    if (policy != None) & (critic != None):
        # Save current models
        torch.save(policy.state_dict(), PATH_POLICY)
        torch.save(critic.state_dict(), PATH_CRITIC)

        if (
            parameters.is_using_prioritized_marl
            and parameters.prioritization_method.lower() == "marl"
        ):
            if (priority_policy != None) & (priority_critic != None):
                # Save current models
                torch.save(priority_policy.state_dict(), PATH_PRIORITY_POLICY)
                torch.save(priority_critic.state_dict(), PATH_PRIORITY_CRITIC)

        # NOD is stored as a sidecar so existing policy/critic checkpoint files
        # and all external load commands remain backward compatible.
        if nod_checkpoint is not None:
            PATH_NOD = parameters.where_to_save + parameters.model_name + "_nod.pth"
            torch.save(nod_checkpoint, PATH_NOD)

        if safety_checkpoint is not None:
            torch.save(safety_checkpoint, parameters.where_to_save + parameters.model_name + "_safety_critic.pth")

        if safety_value_checkpoint is not None:
            torch.save(safety_value_checkpoint, parameters.where_to_save + parameters.model_name + "_safety_value.pth")

        if deadlock_checkpoint is not None:
            torch.save(deadlock_checkpoint, parameters.where_to_save + parameters.model_name + "_deadlock_critic.pth")

        # Delete files with lower mean episode reward
        delete_files_with_lower_mean_reward(parameters=parameters)

    print(f"Saved model: {parameters.episode_reward_mean_current:.2f}.")


def compute_td_error(tensordict_data: TensorDict, gamma=0.9):
    """
    Computes TD error.

    Args:
        gamma: discount factor
    """
    current_state_values = tensordict_data["agents"]["state_value"]
    next_rewards = tensordict_data.get(("next", "agents", "reward"))
    next_state_values = tensordict_data.get(("next", "agents", "state_value"))
    done = tensordict_data.get(("next", "agents", "done"))

    # To mask out terminal states since TD error for terminal states should only consider the immediate reward without any future value
    not_done = ~done

    # See Eq. (2) of Section B EXPERIMENTAL DETAILS of paper https://doi.org/10.48550/arXiv.1511.05952
    td_error = (
        next_rewards + gamma * next_state_values * not_done - current_state_values
    )

    td_error = td_error.abs()  # Magnitude is more interesting than the actual TD error

    td_error_average_over_agents = td_error.mean(dim=-2)  # Cooperative agents

    # Normalize TD error to [0, 1] (priorities must be positive)
    td_min = td_error_average_over_agents.min()
    td_max = td_error_average_over_agents.max()
    td_error_range = td_max - td_min
    td_error_range = max(td_error_range, 1e-3)  # For numerical stability

    target_range = 10

    td_error_average_over_agents = (
        (td_error_average_over_agents - td_min) / td_error_range * target_range
    )
    td_error_average_over_agents = torch.clamp(
        td_error_average_over_agents, 1e-3, target_range
    )  # For numerical stability

    return td_error_average_over_agents


def get_observation_key(parameters):
    return (
        ("agents", "observation")
        if not parameters.is_using_prioritized_marl
        else ("agents", "info", "base_observation")
    )


def get_priority_observation_key():
    return ("agents", "info", "priority_observation")


def prioritized_ap_policy(
    tensordict,
    policy,
    priority_module,
    nearing_agents_indices,
    prioritization_method,
    is_add_noise_to_actions: bool = False,
):
    """
    Implements prioritized action propagation (AP) for multiple agents.
    The function first generates a priority ordering using the provided priority module.
    Then, agents are processed in this priority order, where each agent computes its action
    and propagates it to lower-priority agents as part of their observation.

    Since the policy call generates actions for all agents in all environments at once,
    the function uses a mask to isolate the actions of the agent whose turn it is to act.
    These actions are progressively combined to form the full action tensor.

    Parameters:
    -----------
    tensordict : TensorDict
        A dictionary-like object that stores the data for all agents and environments.
    policy : Callable
        The policy function used to compute the actions for the agents.
    priority_module : Callable
        A module that computes the priority ordering for agents by wrapping the process
        of generating priority scores and ranking agents according to these scores.
    nearing_agents_indices : Tensor
        A tensor indicating the neighboring agents for each agent in each environment.

    Returns:
    --------
    tensordict : TensorDict
        The updated tensordict with combined actions and observations after prioritized action propagation.
    """
    base_observation_key = ("agents", "info", "base_observation")

    device = tensordict.device

    # Clone original observation
    original_obs = tensordict[base_observation_key].clone()

    # Infer parameters
    n_envs, n_agents, obs_dim, action_dim = (
        original_obs.shape[0],
        original_obs.shape[1],
        original_obs.shape[2],
        AGENTS["n_actions"],
    )

    if prioritization_method.lower() == "marl":
        # Generate priority ordering using the priority module
        priority_module(tensordict)
        # Extract priority ordering (shape: (n_envs, n_agents)) from tensordict
        priority_ordering = tensordict[priority_module.prefix_key + ("ordering",)]
    elif prioritization_method.lower() == "random":
        # Generate a random priority ordering
        priority_ordering = torch.stack(
            [torch.randperm(n_agents) for _ in range(n_envs)]
        )
    elif prioritization_method.lower() == "soft_label":
        # The legacy topology-label ranker has been removed. Preserve this
        # historical option as deterministic API compatibility via random AP.
        priority_ordering = torch.stack(
            [torch.randperm(n_agents) for _ in range(n_envs)]
        )

    # Temporary tensors to store intermediate observations and combined results
    temp_obs = torch.zeros(n_envs, n_agents, obs_dim)
    combined_action = torch.zeros(n_envs, n_agents, action_dim)
    combined_loc = torch.zeros(n_envs, n_agents, action_dim)
    combined_sample_log_prob = torch.zeros(n_envs, n_agents)
    combined_scale = torch.zeros(n_envs, n_agents, action_dim)
    combined_obs = torch.zeros(n_envs, n_agents, obs_dim)

    # Loop through each step in the priority ordering
    for turn in range(n_agents):
        # Reset the observation
        tensordict[("agents", "info")].set("base_observation", original_obs)

        # Get the list of agents for the current turn based on priority
        current_turn_agents = priority_ordering[:, turn]

        # Create environment indices (from 0 to n_envs - 1)
        envs = torch.arange(n_envs)

        # Create a mask indicating which agents are acting in each environment
        mask = torch.zeros(n_envs, n_agents, dtype=torch.bool)
        mask[envs, current_turn_agents] = True

        # Prepare input for the policy by modifying the observations
        for env in range(n_envs):
            agent_idx = current_turn_agents[env]
            obs = tensordict[base_observation_key][env, agent_idx].clone()

            # Get the indices of neighboring agents
            current_turn_agent_neighbors = nearing_agents_indices[env, agent_idx].to(
                torch.int64
            )

            # Collect actions of the current agent's neighbors
            actions_so_far = combined_action[env, current_turn_agent_neighbors].view(-1)

            # Propagate the collected actions into the current agent's observation
            if is_add_noise_to_actions:
                noise_percentage = 0.05
                std_noise_speed = AGENTS["max_speed"] * noise_percentage
                std_noise_steering = (
                    math.radians(AGENTS["max_steering"]) * noise_percentage
                )
                noise = torch.cat(
                    [
                        std_noise_speed * torch.randn(action_dim, device=device),
                        std_noise_steering * torch.randn(action_dim, device=device),
                    ],
                    dim=-1,
                )
                obs[-len(actions_so_far) :] = actions_so_far + noise
            else:
                obs[-len(actions_so_far) :] = actions_so_far

            # Store the updated observation for the current agent in temp_obs
            temp_obs[env, agent_idx] = obs

        # Update the base observation with temp_obs for policy execution
        tensordict[("agents", "info")].set("base_observation", temp_obs)

        # Call the policy to generate actions for the agents
        policy(tensordict)

        # Use the mask to place the data into the correct positions in the combined tensors
        combined_action[mask] = tensordict[("agents", "action")][mask]
        combined_loc[mask] = tensordict[("agents", "loc")][mask]
        combined_sample_log_prob[mask] = tensordict[("agents", "sample_log_prob")][mask]
        combined_scale[mask] = tensordict[("agents", "scale")][mask]
        combined_obs[mask] = tensordict[base_observation_key][mask]

    # Write the combined actions back to the tensordict
    tensordict[("agents", "action")] = combined_action
    tensordict[("agents", "loc")] = combined_loc
    tensordict[("agents", "sample_log_prob")] = combined_sample_log_prob
    tensordict[("agents", "scale")] = combined_scale
    tensordict[base_observation_key] = combined_obs

    return tensordict
