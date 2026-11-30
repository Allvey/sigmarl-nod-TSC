"""History encoder and KL-geometry-preserving directed opinion dynamics."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .interaction import (
    APPROACH_CONFIDENCE,
    CLOSING_SPEED,
    CONFLICT_VALID,
    DISTANCE,
    ETA_GAP,
    OVERLAP_RISK,
    TTC,
)


def _atanh_safe(value: Tensor, eps: float) -> Tensor:
    return torch.atanh(value.clamp(-1.0 + eps, 1.0 - eps))


def control_attentions(base_attention, control_weight, valid, target="evidence"):
    """Resolve the original shared A or the opt-in split evidence weight.

    Unified attention uses exactly the same tensor in both NOD terms. Outside
    retained interactions keep the physical risk prior for Actor context.
    """
    if target == "attention":
        attention = torch.where(valid.bool(), control_weight, base_attention)
        return attention, attention
    if target == "evidence":
        return base_attention, control_weight
    raise ValueError("Control weight target must be evidence or attention")


def _stationarity(
    z: Tensor,
    z_previous: Tensor,
    attention: Tensor,
    evidence: Tensor,
    mean_intercept: Tensor,
    slope: Tensor,
    variance: Tensor,
    *,
    bifurcation_gain: float,
    observation_weight: float,
    kl_weight: float,
    eps: float,
    evidence_attention: Optional[Tensor] = None,
) -> Tensor:
    mean = mean_intercept + slope * z
    likelihood_gradient = (
        float(observation_weight)
        * (attention if evidence_attention is None else evidence_attention)
        * (mean - evidence)
        * slope
        / variance
    )
    return (
        float(kl_weight)
        * (_atanh_safe(z, eps) - _atanh_safe(z_previous, eps))
        + z
        - attention * torch.tanh(float(bifurcation_gain) * z)
        + likelihood_gradient
    )


class _ImplicitKLProximalSolve(torch.autograd.Function):
    """Safeguarded scalar solve with implicit, rather than unrolled, gradients."""

    @staticmethod
    def forward(
        ctx,
        z_previous: Tensor,
        attention: Tensor,
        evidence: Tensor,
        mean_intercept: Tensor,
        slope: Tensor,
        variance: Tensor,
        evidence_attention: Tensor,
        bifurcation_gain: float,
        observation_weight: float,
        kl_weight: float,
        eps: float,
        max_iterations: int,
        tolerance: float,
    ) -> Tensor:
        variance = variance.clamp_min(1e-8)
        lower = torch.full_like(z_previous, -1.0 + float(eps))
        upper = torch.full_like(z_previous, 1.0 - float(eps))

        def stationarity(value: Tensor) -> Tensor:
            return _stationarity(
                value,
                z_previous,
                attention,
                evidence,
                mean_intercept,
                slope,
                variance,
                bifurcation_gain=bifurcation_gain,
                observation_weight=observation_weight,
                kl_weight=kl_weight,
                eps=eps,
                evidence_attention=evidence_attention,
            )

        with torch.no_grad():
            gradient_lower = stationarity(lower)
            gradient_upper = stationarity(upper)
            boundary_lower = gradient_lower >= 0.0
            boundary_upper = gradient_upper <= 0.0
            boundary = boundary_lower | boundary_upper
            lo = lower.clone()
            hi = upper.clone()
            for _ in range(int(max_iterations)):
                middle = 0.5 * (lo + hi)
                gradient_middle = stationarity(middle)
                go_left = gradient_middle > 0.0
                hi = torch.where(go_left, middle, hi)
                lo = torch.where(go_left, lo, middle)
                if bool((gradient_middle.abs() <= float(tolerance)).all()):
                    break
            root = 0.5 * (lo + hi)
            root = torch.where(boundary_lower, lower, root)
            root = torch.where(boundary_upper, upper, root)

        ctx.save_for_backward(
            root,
            z_previous,
            attention,
            evidence,
            mean_intercept,
            slope,
            variance,
            evidence_attention,
            boundary,
        )
        ctx.bifurcation_gain = float(bifurcation_gain)
        ctx.observation_weight = float(observation_weight)
        ctx.kl_weight = float(kl_weight)
        ctx.eps = float(eps)
        return root

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (
            z,
            z_previous,
            attention,
            evidence,
            mean_intercept,
            slope,
            variance,
            evidence_attention,
            boundary,
        ) = ctx.saved_tensors
        a = ctx.bifurcation_gain
        obs_weight = ctx.observation_weight
        kl_weight = ctx.kl_weight
        eps = ctx.eps

        mean = mean_intercept + slope * z
        sech_squared = 1.0 - torch.tanh(a * z).square()
        curvature = (
            kl_weight / (1.0 - z.square()).clamp_min(eps)
            + 1.0
            - attention * a * sech_squared
            + obs_weight * evidence_attention * slope.square() / variance
        ).clamp_min(1e-8)
        scale = -grad_output / curvature
        scale = torch.where(boundary, torch.zeros_like(scale), scale)

        derivative_z_previous = -kl_weight / (
            1.0 - z_previous.square()
        ).clamp_min(eps)
        derivative_attention = -torch.tanh(a * z)
        derivative_evidence_attention = obs_weight * (mean - evidence) * slope / variance
        derivative_evidence = -obs_weight * evidence_attention * slope / variance
        derivative_mean_intercept = obs_weight * evidence_attention * slope / variance
        derivative_slope = (
            obs_weight
            * evidence_attention
            * ((mean - evidence) + slope * z)
            / variance
        )
        derivative_variance = (
            -obs_weight
            * evidence_attention
            * (mean - evidence)
            * slope
            / variance.square()
        )

        return (
            scale * derivative_z_previous,
            scale * derivative_attention,
            scale * derivative_evidence,
            scale * derivative_mean_intercept,
            scale * derivative_slope,
            scale * derivative_variance,
            scale * derivative_evidence_attention,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def kl_proximal_update(
    z_previous: Tensor,
    attention: Tensor,
    evidence: Tensor,
    mean_intercept: Tensor,
    slope: Tensor,
    variance: Tensor,
    *,
    bifurcation_gain: float,
    observation_weight: float,
    kl_weight: float,
    eps: float = 1e-4,
    max_iterations: int = 48,
    tolerance: float = 1e-7,
    evidence_attention: Optional[Tensor] = None,
) -> Tensor:
    """Solve one bounded Bernoulli-KL proximal opinion update."""

    return _ImplicitKLProximalSolve.apply(
        z_previous,
        attention,
        evidence,
        mean_intercept,
        slope,
        variance,
        attention if evidence_attention is None else evidence_attention,
        float(bifurcation_gain),
        float(observation_weight),
        float(kl_weight),
        float(eps),
        int(max_iterations),
        float(tolerance),
    )


def kl_objective(
    z: Tensor,
    z_previous: Tensor,
    attention: Tensor,
    evidence: Tensor,
    mean_intercept: Tensor,
    slope: Tensor,
    variance: Tensor,
    *,
    bifurcation_gain: float,
    observation_weight: float,
    kl_weight: float,
    eps: float = 1e-6,
    evidence_attention: Optional[Tensor] = None,
) -> Tensor:
    """The scalar objective minimized by :func:`kl_proximal_update`."""

    a = float(bifurcation_gain)
    prior = 0.5 * z.square() - attention / a * torch.log(torch.cosh(a * z))
    mean = mean_intercept + slope * z
    likelihood = 0.5 * float(observation_weight) * (
        attention if evidence_attention is None else evidence_attention
    ) * (
        (evidence - mean).square() / variance + torch.log(variance)
    )
    probability = ((1.0 + z) * 0.5).clamp(eps, 1.0 - eps)
    probability_previous = ((1.0 + z_previous) * 0.5).clamp(eps, 1.0 - eps)
    kl = probability * torch.log(probability / probability_previous) + (
        1.0 - probability
    ) * torch.log((1.0 - probability) / (1.0 - probability_previous))
    return prior + likelihood + float(kl_weight) * kl


class NODOpinionModel(nn.Module):
    """Physical pair-history encoder with bounded directed opinions."""

    evidence_dim = 5
    risk_dim = 6

    def __init__(
        self,
        pair_feature_dim: int,
        hidden_dim: int = 64,
        *,
        history_mode: str = "gru",
        bifurcation_gain: float = 2.0,
        observation_weight: float = 1.0,
        kl_weight: float = 5.0,
        z_epsilon: float = 1e-4,
        root_iterations: int = 48,
        root_tolerance: float = 1e-7,
        retention_steps: int = 2,
        risk_temperature: float = 2.0,
        risk_threshold: float = 1.25,
        min_log_sigma: float = -2.5,
        max_log_sigma: float = 0.0,
        max_risk_weight: float = 1.0,
        fixed_evidence_mapping: bool = False,
        predict_future_mitigation: bool = False,
        predict_future_quantile: bool = False,
        variance_mode: str = "learned",
        fixed_variance_value: Optional[float] = None,
        evidence_mode: str = "geometric",
        evidence_target: str = "geometric",
        variance_supervision: str = "posterior",
        footprint_geometry: bool = False,
    ):
        super().__init__()
        self.footprint_geometry = footprint_geometry
        self.pair_feature_dim = int(pair_feature_dim)
        self.history_mode = str(history_mode).lower()
        if self.history_mode not in {"gru", "none"}:
            raise ValueError("history_mode must be one of {'gru', 'none'}")
        self.hidden_dim = int(hidden_dim)
        self.bifurcation_gain = float(bifurcation_gain)
        self.observation_weight = float(observation_weight)
        self.kl_weight = float(kl_weight)
        self.z_epsilon = float(z_epsilon)
        self.root_iterations = int(root_iterations)
        self.root_tolerance = float(root_tolerance)
        self.retention_steps = int(retention_steps)
        self.risk_temperature = float(risk_temperature)
        self.risk_threshold = float(risk_threshold)
        self.min_log_sigma = float(min_log_sigma)
        self.max_log_sigma = float(max_log_sigma)
        self.max_risk_weight = float(max_risk_weight)
        self.fixed_evidence_mapping = bool(fixed_evidence_mapping)
        self.predict_future_mitigation = bool(predict_future_mitigation)
        self.predict_future_quantile = bool(predict_future_quantile)
        self.variance_mode = str(variance_mode)
        self.evidence_mode = str(evidence_mode)
        self.evidence_target = str(evidence_target)
        if self.evidence_target not in {"geometric", "future"}:
            raise ValueError("evidence_target must be geometric or future")
        if self.evidence_target == "future" and (
            self.evidence_mode != "learned" or self.variance_mode != "fixed"
            or fixed_variance_value is None or not self.fixed_evidence_mapping
            or self.predict_future_mitigation
        ):
            raise ValueError("Future evidence requires a fixed-variance learned-evidence filter")
        self.variance_supervision = str(variance_supervision)
        if self.variance_supervision not in {"posterior", "evidence_error"}:
            raise ValueError("variance_supervision must be posterior or evidence_error")
        if self.variance_supervision == "evidence_error" and (
            self.variance_mode != "learned" or self.evidence_mode != "geometric"
            or not self.fixed_evidence_mapping or self.predict_future_mitigation
        ):
            raise ValueError("Evidence-error variance requires a learned-variance geometric filter")
        if self.variance_supervision == "evidence_error" and not (
            math.isfinite(self.min_log_sigma) and math.isfinite(self.max_log_sigma)
            and self.min_log_sigma < 0
            and self.max_log_sigma >= math.log(2.0) - 1e-8
        ):
            raise ValueError("Evidence-error variance bounds must include variance 1 and 4")
        if self.variance_mode not in {"learned", "fixed"}:
            raise ValueError("variance_mode must be learned or fixed")
        if self.evidence_mode not in {"geometric", "learned"}:
            raise ValueError("evidence_mode must be geometric or learned")
        if self.evidence_mode == "learned" and self.variance_mode != "fixed":
            raise ValueError("Learned evidence requires fixed variance")
        if self.variance_mode == "fixed" and not self.fixed_evidence_mapping:
            raise ValueError("Fixed variance requires the fixed evidence mapping")
        if self.variance_mode == "fixed":
            value = 1.0 if fixed_variance_value is None else float(fixed_variance_value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("fixed_variance_value must be positive and finite")
            self.register_buffer("fixed_variance", torch.tensor(value))
        if self.predict_future_quantile and not self.predict_future_mitigation:
            raise ValueError("A future quantile requires a future mitigation head")
        if self.max_risk_weight <= 0.75:
            raise ValueError("max_risk_weight must be greater than 0.75")

        # The history encoder consumes only the observation-derived physical
        # pair vector. There is no topology latent or predicted-action branch.
        self.history = nn.GRUCell(self.pair_feature_dim, self.hidden_dim)
        self.likelihood_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 3),
        )
        if self.evidence_mode == "learned":
            if self.evidence_target == "future":
                self.evidence_head = nn.Sequential(
                    nn.Linear(self.hidden_dim + 1, self.hidden_dim),
                    nn.Tanh(),
                    nn.Linear(self.hidden_dim, 1),
                )
                # Start neutral, independently of the old collapsed variance.
                nn.init.zeros_(self.evidence_head[-1].weight)
                nn.init.zeros_(self.evidence_head[-1].bias)
            else:
                self.evidence_head = nn.Linear(self.hidden_dim, 1)
        if self.predict_future_mitigation:
            # The KL state filters observed evidence. This separate head
            # predicts future mitigation from causal history and that state.
            self.future_head = nn.Sequential(
                nn.Linear(self.hidden_dim + 1, self.hidden_dim),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, 1),
            )
            if self.predict_future_quantile:
                self.future_quantile_head = nn.Sequential(
                    nn.Linear(self.hidden_dim + 1, self.hidden_dim),
                    nn.Tanh(),
                    nn.Linear(self.hidden_dim, 1),
                )

        initial_risk_weights = torch.tensor(
            [0.75, 0.75, 0.50, 0.50, 0.50, 0.75], dtype=torch.float32
        )
        self.raw_risk_weights = nn.Parameter(
            torch.logit(initial_risk_weights / self.max_risk_weight)
        )

    @property
    def risk_weights(self) -> Tensor:
        """Nonnegative weights make attention monotone in every risk input."""

        return self.max_risk_weight * torch.sigmoid(self.raw_risk_weights)

    def risk_components(self, pair_features: Tensor) -> Tensor:
        conflict = pair_features[..., CONFLICT_VALID].clamp(0.0, 1.0)
        inverse_ttc = 1.0 - pair_features[..., TTC].clamp(0.0, 1.0)
        proximity = 1.0 - pair_features[..., DISTANCE].clamp(0.0, 1.0)
        overlap = pair_features[..., OVERLAP_RISK].clamp(0.0, 1.0)
        approaching = pair_features[..., APPROACH_CONFIDENCE].clamp(0.0, 1.0)
        eta_urgency = conflict * (
            1.0 - pair_features[..., ETA_GAP].abs().clamp(0.0, 1.0)
        )
        components = torch.stack(
            [
                proximity,
                approaching,
                inverse_ttc,
                conflict,
                eta_urgency,
                overlap,
            ],
            dim=-1,
        )
        # A safe adjacent pass must not receive urgency from radial closing or
        # center proximity. Physical observations still remain available.
        return components * conflict.unsqueeze(-1) if self.footprint_geometry else components

    def risk_score(self, pair_features: Tensor) -> Tensor:
        return (self.risk_components(pair_features) * self.risk_weights).sum(dim=-1)

    def risk_attention(
        self, pair_features: Tensor, evidence_components: Optional[Tensor] = None
    ) -> Tensor:
        """Monotone learnable attention from current physical risk only.

        ``evidence_components`` is accepted for source compatibility but is
        intentionally ignored, preventing the current likelihood target from
        leaking into the attention or recurrent encoder.
        """

        risk_score = self.risk_score(pair_features)
        return torch.sigmoid(
            self.risk_temperature * (risk_score - self.risk_threshold)
        )

    @staticmethod
    def evidence_components(current: Tensor, previous: Tensor) -> Tensor:
        """Positive components consistently mean observed risk mitigation."""

        ttc_relief = current[..., TTC] - previous[..., TTC]
        eta_separation = current[..., ETA_GAP].abs() - previous[..., ETA_GAP].abs()
        overlap_relief = previous[..., OVERLAP_RISK] - current[..., OVERLAP_RISK]
        closing_relief = previous[..., CLOSING_SPEED].clamp_min(0.0) - current[
            ..., CLOSING_SPEED
        ].clamp_min(0.0)
        separation = current[..., DISTANCE] - previous[..., DISTANCE]
        return torch.stack(
            [ttc_relief, eta_separation, overlap_relief, closing_relief, separation],
            dim=-1,
        ).clamp(-1.0, 1.0)

    def likelihood_parameters(
        self, hidden: Tensor, *, reference_variance: bool = False
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if self.variance_mode == "fixed" and not reference_variance:
            zero = torch.zeros_like(hidden[..., 0])
            return zero, torch.ones_like(zero), torch.ones_like(zero) * self.fixed_variance
        raw = self.likelihood_head(hidden)
        if self.fixed_evidence_mapping:
            # Keep the checkpoint tensor shapes, but remove the learned
            # evidence zero-point and sign/scale ambiguity.
            mean_intercept = torch.zeros_like(raw[..., 0])
            slope = torch.ones_like(raw[..., 1])
        else:
            mean_intercept = torch.tanh(raw[..., 0])
            slope = 0.05 + 0.95 * torch.sigmoid(raw[..., 1])
        log_sigma = self.min_log_sigma + (
            self.max_log_sigma - self.min_log_sigma
        ) * torch.sigmoid(raw[..., 2])
        variance = torch.exp(2.0 * log_sigma)
        return mean_intercept, slope, variance

    def _empty_state(
        self, pair_features: Tensor
    ) -> Dict[str, Tensor]:
        batch, _, n_agents, k_neighbors, _ = pair_features.shape
        shape = (batch, n_agents, k_neighbors)
        return {
            "hidden": pair_features.new_zeros(*shape, self.hidden_dim),
            "z": pair_features.new_zeros(*shape),
            "pair": pair_features.new_zeros(*shape, self.pair_feature_dim),
            "ego_generation": torch.zeros(
                shape, device=pair_features.device, dtype=torch.long
            ),
            "neighbor_generation": torch.zeros(
                shape, device=pair_features.device, dtype=torch.long
            ),
            "age": torch.full(
                shape,
                self.retention_steps + 1,
                device=pair_features.device,
                dtype=torch.long,
            ),
            "has_state": torch.zeros(
                shape, device=pair_features.device, dtype=torch.bool
            ),
        }

    def forward_sequence(
        self,
        pair_features: Tensor,
        edge_mask: Tensor,
        ego_generations: Tensor,
        neighbor_generations: Tensor,
        initial_state: Optional[Dict[str, Tensor]] = None,
        opinion_mask: Optional[Tensor] = None,
        evidence_override: Optional[Tensor] = None,
        reference_variance: bool = False,
        evidence_gate=None,
    ) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """Unroll edge state with identity-aware reset and short-gap retention."""

        if pair_features.ndim != 5:
            raise ValueError("pair_features must have shape [B,T,N,K,D]")
        if pair_features.shape[-1] != self.pair_feature_dim:
            raise ValueError(
                f"Expected pair feature dim {self.pair_feature_dim}, "
                f"got {pair_features.shape[-1]}"
            )
        edge_mask = edge_mask.bool()
        if opinion_mask is not None:
            if opinion_mask.shape != edge_mask.shape:
                raise ValueError("opinion_mask must match edge_mask")
            opinion_mask = opinion_mask.bool() & edge_mask
        if evidence_override is not None and evidence_override.shape != edge_mask.shape:
            raise ValueError("evidence_override must match edge_mask")
        state = (
            self._empty_state(pair_features)
            if initial_state is None
            else initial_state
        )
        hidden = state["hidden"]
        z_state = state["z"]
        previous_pair = state["pair"]
        previous_ego_generation = state["ego_generation"]
        previous_neighbor_generation = state["neighbor_generation"]
        age = state["age"]
        has_state = state["has_state"]

        output_lists = {
            key: []
            for key in (
                "z",
                "rho",
                "future_quantile_raw",
                "filter_z",
                "attention",
                "risk_score",
                "evidence",
                "evidence_used",
                "mean",
                "variance",
                "learning_valid",
                "root_residual",
                "curvature",
                "boundary",
                "opinion_active",
            )
        }
        event_counts = {
            "new_edges": pair_features.new_zeros(()),
            "resumed_edges": pair_features.new_zeros(()),
            "expired_edges": pair_features.new_zeros(()),
        }
        if evidence_gate is not None:
            output_lists.update(gate_context=[], evidence_attention=[])

        for time_index in range(pair_features.shape[1]):
            current = pair_features[:, time_index]
            active = edge_mask[:, time_index]
            opinion_active = (
                active if opinion_mask is None else opinion_mask[:, time_index]
            )
            ego_generation = (
                ego_generations[:, time_index].unsqueeze(-1).expand_as(active)
            )
            neighbor_generation = neighbor_generations[:, time_index]
            identity_same = (
                has_state
                & (previous_ego_generation == ego_generation)
                & (previous_neighbor_generation == neighbor_generation)
            )
            retained = identity_same & (age <= self.retention_steps)
            temporal = active & retained & (age == 0)
            resumed = active & retained & (age > 0)
            new_edge = active & ~retained
            expired = has_state & ~active & ~retained

            if evidence_override is None:
                evidence_vector = self.evidence_components(current, previous_pair)
                evidence_vector = torch.where(
                    temporal.unsqueeze(-1),
                    evidence_vector,
                    torch.zeros_like(evidence_vector),
                )
                evidence = evidence_vector.mean(dim=-1)
            else:
                evidence = torch.where(
                    opinion_active,
                    evidence_override[:, time_index].clamp(-1.0, 1.0),
                    torch.zeros_like(evidence_override[:, time_index]),
                )
            history_input = current
            history_previous = (
                torch.where(
                    retained.unsqueeze(-1), hidden, torch.zeros_like(hidden)
                )
                if self.history_mode == "gru"
                else torch.zeros_like(hidden)
            )
            hidden_candidate = self.history(
                history_input.reshape(-1, history_input.shape[-1]),
                history_previous.reshape(-1, self.hidden_dim),
            ).reshape_as(hidden)

            keep_inactive = ~active & retained
            hidden = torch.where(
                active.unsqueeze(-1),
                hidden_candidate,
                torch.where(
                    keep_inactive.unsqueeze(-1), hidden, torch.zeros_like(hidden)
                ),
            )
            if self.evidence_mode == "learned":
                if self.evidence_target == "future":
                    # Only causal history and observed geometric evidence enter
                    # this head; future trajectories are loss targets only.
                    forecast_input = torch.cat([hidden, evidence.unsqueeze(-1)], dim=-1)
                    predicted_evidence = 2.0 * torch.sigmoid(
                        self.evidence_head(forecast_input).squeeze(-1)
                    ) - 1.0
                else:
                    predicted_evidence = torch.tanh(self.evidence_head(hidden).squeeze(-1))
                evidence_used = torch.where(
                    opinion_active,
                    predicted_evidence,
                    torch.zeros_like(evidence),
                )
            else:
                evidence_used = evidence
            mean_intercept, slope, variance = self.likelihood_parameters(
                hidden, reference_variance=reference_variance
            )
            risk_score = self.risk_score(current)
            attention = torch.sigmoid(
                self.risk_temperature * (risk_score - self.risk_threshold)
            )
            z_before_update = z_state
            evidence_attention = attention
            if evidence_gate is not None:
                # Sufficient causal inputs for one-step PPO replay. The last
                # five coordinates are A, e, previous z, variance, valid.
                gate_context = torch.cat([
                    hidden, self.risk_components(current),
                    attention.unsqueeze(-1), evidence_used.unsqueeze(-1),
                    z_before_update.unsqueeze(-1), variance.unsqueeze(-1),
                    (opinion_active & retained).to(current.dtype).unsqueeze(-1),
                ], dim=-1)
                evidence_attention = evidence_gate(gate_context)
                attention, evidence_attention = control_attentions(
                    attention, evidence_attention, gate_context[..., -1],
                    getattr(evidence_gate, "target", "evidence"),
                )
            # The independent error loss trains the scale. Opinion calibration
            # trains attention, but must not tune that scale to fit its own z.
            update_variance = (
                variance.detach()
                if self.variance_supervision == "evidence_error" else variance
            )
            solved_z = kl_proximal_update(
                z_before_update,
                attention,
                evidence_used,
                mean_intercept,
                slope,
                update_variance,
                bifurcation_gain=self.bifurcation_gain,
                observation_weight=self.observation_weight,
                kl_weight=self.kl_weight,
                eps=self.z_epsilon,
                max_iterations=self.root_iterations,
                tolerance=self.root_tolerance,
                evidence_attention=evidence_attention,
            )
            z_state = torch.where(
                opinion_active & retained,
                solved_z,
                torch.where(new_edge, torch.zeros_like(z_state), z_state),
            )
            z_state = torch.where(
                keep_inactive,
                z_state,
                torch.where(active, z_state, torch.zeros_like(z_state)),
            )
            if opinion_mask is not None:
                z_state = torch.where(
                    opinion_active, z_state, torch.zeros_like(z_state)
                )
            output_z = torch.where(
                opinion_active, z_state, torch.zeros_like(z_state)
            )

            residual = _stationarity(
                output_z,
                torch.where(retained, z_before_update, torch.zeros_like(output_z)),
                attention,
                evidence_used,
                mean_intercept,
                slope,
                variance,
                bifurcation_gain=self.bifurcation_gain,
                observation_weight=self.observation_weight,
                kl_weight=self.kl_weight,
                eps=self.z_epsilon,
                evidence_attention=evidence_attention,
            ).abs()
            sech_squared = 1.0 - torch.tanh(self.bifurcation_gain * output_z).square()
            curvature = (
                self.kl_weight / (1.0 - output_z.square()).clamp_min(self.z_epsilon)
                + 1.0
                - attention * self.bifurcation_gain * sech_squared
                + self.observation_weight * evidence_attention * slope.square() / variance
            )
            boundary = output_z.abs() >= (1.0 - 2.0 * self.z_epsilon)
            residual = torch.where(
                opinion_active & retained, residual, torch.zeros_like(residual)
            )

            if self.predict_future_mitigation:
                forecast_input = torch.cat(
                    [hidden, output_z.unsqueeze(-1)], dim=-1
                )
                future_mean = torch.sigmoid(
                    self.future_head(forecast_input).squeeze(-1)
                )
                future_z = torch.where(
                    opinion_active & retained,
                    2.0 * future_mean - 1.0,
                    torch.zeros_like(output_z),
                )
                future_mean = 0.5 * (1.0 + future_z)
                if self.predict_future_quantile:
                    future_quantile_raw = torch.sigmoid(
                        self.future_quantile_head(forecast_input).squeeze(-1)
                    )
                    future_quantile_raw = torch.where(
                        opinion_active & retained,
                        future_quantile_raw,
                        torch.zeros_like(future_quantile_raw),
                    )
                else:
                    future_quantile_raw = torch.zeros_like(future_mean)
            else:
                future_z = output_z
                future_mean = 0.5 * (1.0 + output_z)
                future_quantile_raw = torch.zeros_like(future_mean)
            output_lists["z"].append(future_z)
            output_lists["rho"].append(future_mean)
            output_lists["future_quantile_raw"].append(future_quantile_raw)
            output_lists["filter_z"].append(output_z)
            output_lists["attention"].append(attention)
            output_lists["risk_score"].append(risk_score)
            output_lists["evidence"].append(evidence)
            output_lists["evidence_used"].append(evidence_used)
            output_lists["mean"].append(mean_intercept + slope * output_z)
            output_lists["variance"].append(variance)
            output_lists["learning_valid"].append(opinion_active & retained)
            output_lists["root_residual"].append(residual)
            output_lists["curvature"].append(curvature)
            output_lists["boundary"].append(boundary & opinion_active & retained)
            output_lists["opinion_active"].append(opinion_active)
            if evidence_gate is not None:
                output_lists["gate_context"].append(gate_context)
                output_lists["evidence_attention"].append(evidence_attention)

            event_counts["new_edges"] += new_edge.sum().to(pair_features.dtype)
            event_counts["resumed_edges"] += resumed.sum().to(pair_features.dtype)
            event_counts["expired_edges"] += expired.sum().to(pair_features.dtype)

            has_state = active | keep_inactive
            age = torch.where(
                active,
                torch.zeros_like(age),
                torch.where(
                    has_state,
                    age + 1,
                    torch.full_like(age, self.retention_steps + 1),
                ),
            )
            previous_pair = torch.where(
                active.unsqueeze(-1),
                current,
                torch.where(
                    keep_inactive.unsqueeze(-1),
                    previous_pair,
                    torch.zeros_like(previous_pair),
                ),
            )
            previous_ego_generation = torch.where(
                active, ego_generation, previous_ego_generation
            )
            previous_neighbor_generation = torch.where(
                active, neighbor_generation, previous_neighbor_generation
            )

        outputs = {
            key: torch.stack(value, dim=1) for key, value in output_lists.items()
        }
        final_state = {
            "hidden": hidden,
            "z": z_state,
            "pair": previous_pair,
            "ego_generation": previous_ego_generation,
            "neighbor_generation": previous_neighbor_generation,
            "age": age,
            "has_state": has_state,
        }
        outputs.update(event_counts)
        return outputs, final_state
