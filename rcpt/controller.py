"""Reference float64 implementation of VCG fitting and RCPT calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import torch

Tensor = torch.Tensor


def _weights(weights: Tensor, *, device: torch.device) -> Tensor:
    w = weights.reshape(-1).to(device=device, dtype=torch.float64)
    if not torch.isfinite(w).all() or torch.any(w < 0) or float(w.sum()) <= 0:
        raise ValueError("weights must be finite, nonnegative, and have positive mass")
    return w / w.sum()


def weighted_residual_variance(response: Tensor, features: Tensor, coefficients: Tensor, weights: Tensor) -> Tensor:
    y = response.reshape(-1, 1).to(torch.float64)
    a = features.to(torch.float64)
    c = coefficients.reshape(-1, 1).to(torch.float64)
    w = _weights(weights, device=a.device)[:, None]
    residual = y + a @ c
    centered = residual - torch.sum(w * residual, dim=0, keepdim=True)
    return torch.sum(w * centered.square())


@dataclass(frozen=True)
class ProposalFit:
    coefficients: Tensor
    covariance: Tensor
    centered_features: Tensor
    centered_response: Tensor
    normalized_weights: Tensor
    anchor_residual: Tensor
    selected_training_residual: Tensor
    effective_rank: Tensor
    max_rank: int | None
    projection: Tensor
    solve_status: str


@dataclass(frozen=True)
class ControlDecision:
    coefficients: Tensor
    alpha: Tensor
    H_hat: Tensor
    P_hat: Tensor
    empirical_gain: Tensor
    loo_residual: Tensor
    effective_rank: Tensor
    regression_effective_count: Tensor
    max_leverage: Tensor
    anchor_residual: Tensor
    selected_training_residual: Tensor
    coefficient_norm: Tensor
    clip_event: bool
    fallback_event: bool
    solve_status: str
    loo_method: str


def fit_weighted_vcg(
    features: Tensor,
    response: Tensor,
    weights: Tensor,
    *,
    ridge: float = 1e-4,
    max_rank: int | None = None,
) -> ProposalFit:
    """Fit weighted-centered VCG in float64 exactly as defined in the paper."""
    if features.ndim != 2 or response.reshape(-1).shape[0] != features.shape[0]:
        raise ValueError("features must be [particles,basis] and response must have one value per particle")
    if features.shape[1] == 0 or ridge < 0 or not math.isfinite(float(ridge)):
        raise ValueError("the basis must be nonempty and ridge finite/nonnegative")
    if max_rank is not None and (max_rank <= 0 or max_rank > features.shape[1]):
        raise ValueError("max_rank must be in [1, number of basis features] or None")
    a = features.to(torch.float64)
    g = response.reshape(-1, 1).to(device=a.device, dtype=torch.float64)
    w = _weights(weights, device=a.device)[:, None]
    if not torch.isfinite(a).all() or not torch.isfinite(g).all():
        raise FloatingPointError("VCG fit received nonfinite features or response")
    ac = a - torch.sum(w * a, dim=0, keepdim=True)
    gc = g - torch.sum(w * g, dim=0, keepdim=True)
    covariance = ac.T @ (w * ac)
    cross = (ac.T @ (w * gc)).squeeze(1)
    if max_rank is not None and max_rank < a.shape[1]:
        _, eigenvectors = torch.linalg.eigh(covariance)
        projection = eigenvectors[:, -max_rank:]
    else:
        projection = torch.eye(
            a.shape[1], dtype=torch.float64, device=a.device
        )
    reduced_covariance = projection.T @ covariance @ projection
    reduced_cross = projection.T @ cross
    regularized = reduced_covariance + float(ridge) * torch.eye(
        projection.shape[1], dtype=torch.float64, device=a.device
    )
    status = "solve"
    try:
        reduced_coefficients = -torch.linalg.solve(regularized, reduced_cross)
    except RuntimeError:
        status = "pinv"
        try:
            reduced_coefficients = -(torch.linalg.pinv(regularized) @ reduced_cross)
        except RuntimeError:
            status = "numerical_anchor_fallback"
            reduced_coefficients = torch.zeros_like(reduced_cross)
    coefficients = projection @ reduced_coefficients
    anchor = torch.sum(w * gc.square())
    selected = weighted_residual_variance(g, a, coefficients, w)
    try:
        effective_rank = torch.trace(
            reduced_covariance @ torch.linalg.pinv(regularized)
        )
    except RuntimeError:
        effective_rank = anchor.new_zeros(())
        status += "_rank_fallback"
    return ProposalFit(
        coefficients=coefficients,
        covariance=covariance,
        centered_features=ac,
        centered_response=gc,
        normalized_weights=w.squeeze(1),
        anchor_residual=anchor,
        selected_training_residual=selected,
        effective_rank=effective_rank,
        max_rank=max_rank,
        projection=projection,
        solve_status=status,
    )


class FiniteParticleController(Protocol):
    def apply(self, fit: ProposalFit, *, coefficient_clip: float | None = None) -> ControlDecision: ...


def _leverage_loo_diagnostics(fit: ProposalFit, ridge: float, leverage_floor: float) -> tuple[Tensor, Tensor]:
    reduced_features = fit.centered_features @ fit.projection
    x = torch.sqrt(fit.normalized_weights)[:, None] * reduced_features
    regularized = x.T @ x + float(ridge) * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    inverse = torch.linalg.pinv(regularized)
    leverage = torch.sum((x @ inverse) * x, dim=1).clamp(min=0.0, max=1.0)
    e = fit.centered_response.squeeze(1) + fit.centered_features @ fit.coefficients
    loo = e / torch.clamp(1.0 - leverage, min=float(leverage_floor))
    sigma2 = torch.sum(fit.normalized_weights * loo.square())
    return sigma2, leverage


def weighted_deletion_loo_residuals(
    features: Tensor,
    response: Tensor,
    weights: Tensor,
    *,
    ridge: float = 1e-4,
    max_rank: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Return exact weighted ridge deletion-LOO residuals and full-fit leverage.

    Each observation is removed, the remaining weights are renormalized, and
    the intercept-plus-feature ridge problem is refitted.  The intercept is
    unpenalized and the feature ridge retains the same strength after weight
    renormalization.  All N deletion systems are solved as one batched float64
    operation, so this uses no additional model/feature evaluations.
    """
    if features.ndim != 2 or response.reshape(-1).shape[0] != features.shape[0]:
        raise ValueError("features must be [particles,basis] and response must have one value per particle")
    if features.shape[0] < 2:
        raise ValueError("deletion LOO requires at least two particles")
    if ridge < 0 or not math.isfinite(float(ridge)):
        raise ValueError("ridge must be finite and nonnegative")
    if max_rank is not None and (max_rank <= 0 or max_rank > features.shape[1]):
        raise ValueError("max_rank must be in [1, number of basis features] or None")

    a = features.to(torch.float64)
    response_vector = response.reshape(-1).to(device=a.device, dtype=torch.float64)
    target = -response_vector
    w = _weights(weights, device=a.device)
    if max_rank is not None and max_rank < a.shape[1]:
        residuals = []
        for held_out in range(a.shape[0]):
            keep = torch.arange(a.shape[0], device=a.device) != held_out
            deletion_fit = fit_weighted_vcg(
                a[keep],
                response_vector[keep],
                w[keep],
                ridge=ridge,
                max_rank=max_rank,
            )
            training_residual = (
                response_vector[keep]
                + a[keep] @ deletion_fit.coefficients
            )
            deletion_weights = _weights(w[keep], device=a.device)
            intercept = torch.sum(deletion_weights * training_residual)
            residuals.append(
                response_vector[held_out]
                + a[held_out] @ deletion_fit.coefficients
                - intercept
            )
        residual = torch.stack(residuals)
        centered = a - torch.sum(w[:, None] * a, dim=0, keepdim=True)
        covariance = centered.T @ (w[:, None] * centered)
        _, eigenvectors = torch.linalg.eigh(covariance)
        projection = eigenvectors[:, -max_rank:]
        reduced = a @ projection
        design = torch.cat(
            [torch.ones(a.shape[0], 1, device=a.device, dtype=a.dtype), reduced],
            dim=1,
        )
        penalty = torch.eye(
            design.shape[1], device=a.device, dtype=a.dtype
        ) * float(ridge)
        penalty[0, 0] = 0.0
        gram = design.T @ (w[:, None] * design)
        full_inverse = torch.linalg.pinv(gram + penalty)
        leverage = (
            w * torch.sum((design @ full_inverse) * design, dim=1)
        ).clamp(min=0.0, max=1.0)
        return residual, leverage

    design = torch.cat(
        [torch.ones(a.shape[0], 1, device=a.device, dtype=a.dtype), a],
        dim=1,
    )
    penalty = torch.eye(design.shape[1], device=a.device, dtype=a.dtype) * float(ridge)
    penalty[0, 0] = 0.0
    gram = design.T @ (w[:, None] * design)
    rhs = design.T @ (w * target)

    # Multiplying the normalized deletion normal equations by (1-w_i)
    # produces these systems while preserving the requested ridge strength.
    outer = design[:, :, None] * design[:, None, :]
    deletion_grams = (
        gram[None]
        + (1.0 - w)[:, None, None] * penalty[None]
        - w[:, None, None] * outer
    )
    deletion_rhs = rhs[None] - w[:, None] * design * target[:, None]
    try:
        deletion_coefficients = torch.linalg.solve(
            deletion_grams, deletion_rhs[:, :, None]
        ).squeeze(-1)
    except RuntimeError:
        deletion_coefficients = (
            torch.linalg.pinv(deletion_grams) @ deletion_rhs[:, :, None]
        ).squeeze(-1)
    prediction = torch.sum(design * deletion_coefficients, dim=1)
    residual = target - prediction
    full_inverse = torch.linalg.pinv(gram + penalty)
    leverage = (
        w * torch.sum((design @ full_inverse) * design, dim=1)
    ).clamp(min=0.0, max=1.0)
    return residual, leverage


def weighted_deletion_loo_diagnostics(
    features: Tensor,
    response: Tensor,
    weights: Tensor,
    *,
    ridge: float = 1e-4,
    max_rank: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Return exact weighted ridge deletion-LOO noise and full-fit leverage."""
    residual, leverage = weighted_deletion_loo_residuals(
        features,
        response,
        weights,
        ridge=ridge,
        max_rank=max_rank,
    )
    w = _weights(weights, device=residual.device)
    return torch.sum(w * residual.square()), leverage


def weighted_loo_sandwich_penalty(
    fit: ProposalFit,
    loo_residuals: Tensor,
    *,
    ridge: float = 1e-4,
) -> Tensor:
    """Estimate the ridge-adjusted coefficient penalty with LOO residuals.

    In the fitted reduced feature space, this computes

        N_eff^-1 tr[C A Omega_LOO A],  A=(C + ridge I)^dagger,

    where ``Omega_LOO = sum_i w_i e_i^2 z_i z_i^T``.  It uses no new
    feature or model evaluations.  For zero ridge and full-rank ``C`` this
    reduces to ``N_eff^-1 tr(Omega_LOO C^dagger)``.
    """
    if ridge < 0 or not math.isfinite(float(ridge)):
        raise ValueError("ridge must be finite and nonnegative")
    residual = loo_residuals.reshape(-1).to(
        device=fit.centered_features.device, dtype=torch.float64
    )
    if residual.shape[0] != fit.centered_features.shape[0]:
        raise ValueError("one LOO residual is required per fitted particle")
    z = fit.centered_features @ fit.projection
    w = fit.normalized_weights.to(torch.float64)
    reduced_covariance = fit.projection.T @ fit.covariance @ fit.projection
    omega = z.T @ ((w * residual.square())[:, None] * z)
    regularized = reduced_covariance + float(ridge) * torch.eye(
        reduced_covariance.shape[0],
        dtype=reduced_covariance.dtype,
        device=reduced_covariance.device,
    )
    inverse = torch.linalg.pinv(regularized)
    n_eff = torch.reciprocal(torch.sum(w.square()))
    penalty = torch.trace(reduced_covariance @ inverse @ omega @ inverse) / n_eff
    return torch.clamp(penalty, min=0.0)


def weighted_deletion_loo_scalar_predictions(
    features: Tensor,
    response: Tensor,
    weights: Tensor,
    *,
    ridge: float = 1e-4,
    max_rank: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Return deletion-LOO intercept residuals and proposal predictions.

    For held-out particle ``i``, the returned values are
    ``r_i = g_i - c^(-i)`` and ``z_i = a_i^T lambda^(-i)``.  They define the
    exact one-dimensional out-of-fit objective
    ``sum_i w_i (r_i + alpha z_i)^2`` used by direct-CV RCPT.

    The implementation deliberately refits the rank-restricted eigenspace
    after each deletion, matching :func:`weighted_deletion_loo_diagnostics`.
    At the scaffold pilot size (N=8, rank=2), the eight tiny float64 systems
    are negligible relative to the shared model and feature evaluations.
    """
    if features.ndim != 2 or response.reshape(-1).shape[0] != features.shape[0]:
        raise ValueError("features must be [particles,basis] and response must have one value per particle")
    if features.shape[0] < 2:
        raise ValueError("deletion LOO requires at least two particles")
    if ridge < 0 or not math.isfinite(float(ridge)):
        raise ValueError("ridge must be finite and nonnegative")
    if max_rank is not None and (max_rank <= 0 or max_rank > features.shape[1]):
        raise ValueError("max_rank must be in [1, number of basis features] or None")

    a = features.to(torch.float64)
    g = response.reshape(-1).to(device=a.device, dtype=torch.float64)
    w = _weights(weights, device=a.device)
    residual_without_proposal = []
    proposal_prediction = []
    for held_out in range(a.shape[0]):
        keep = torch.arange(a.shape[0], device=a.device) != held_out
        deletion_fit = fit_weighted_vcg(
            a[keep],
            g[keep],
            w[keep],
            ridge=ridge,
            max_rank=max_rank,
        )
        deletion_weights = _weights(w[keep], device=a.device)
        response_mean = torch.sum(deletion_weights * g[keep])
        feature_mean = torch.sum(deletion_weights[:, None] * a[keep], dim=0)
        residual_without_proposal.append(g[held_out] - response_mean)
        proposal_prediction.append(
            (a[held_out] - feature_mean) @ deletion_fit.coefficients
        )
    return (
        torch.stack(residual_without_proposal),
        torch.stack(proposal_prediction),
    )


def _decision(
    fit: ProposalFit,
    raw_coefficients: Tensor,
    *,
    alpha: Tensor,
    H_hat: Tensor,
    P_hat: Tensor,
    empirical_gain: Tensor,
    loo_residual: Tensor,
    max_leverage: Tensor,
    coefficient_clip: float | None,
    tolerance: float,
    loo_method: str,
    force_fallback: bool = False,
) -> ControlDecision:
    coefficients = raw_coefficients
    clipped = False
    if coefficient_clip is not None:
        if coefficient_clip <= 0 or not math.isfinite(float(coefficient_clip)):
            raise ValueError("coefficient_clip must be positive and finite or None")
        clipped_coefficients = coefficients.clamp(-float(coefficient_clip), float(coefficient_clip))
        clipped = bool(torch.any(clipped_coefficients != coefficients).item())
        coefficients = clipped_coefficients
    selected = weighted_residual_variance(
        fit.centered_response, fit.centered_features, coefficients, fit.normalized_weights
    )
    diagnostic_values = torch.stack(
        [
            alpha.reshape(()),
            H_hat.reshape(()),
            P_hat.reshape(()),
            empirical_gain.reshape(()),
            loo_residual.reshape(()),
            max_leverage.reshape(()),
            fit.effective_rank.reshape(()),
            fit.anchor_residual.reshape(()),
            selected.reshape(()),
        ]
    )
    diagnostics_finite = bool(torch.isfinite(diagnostic_values).all().item())
    threshold = fit.anchor_residual + float(tolerance) * torch.clamp(
        fit.anchor_residual, min=1.0
    )
    fallback = bool(
        force_fallback
        or "fallback" in fit.solve_status
        or not diagnostics_finite
        or (not torch.isfinite(coefficients).all())
        or (not torch.isfinite(selected))
        or selected > threshold
    )
    status = fit.solve_status
    zero = fit.coefficients.new_zeros(())
    anchor_residual = (
        fit.anchor_residual if torch.isfinite(fit.anchor_residual) else zero
    )
    if fallback:
        coefficients = torch.zeros_like(fit.coefficients)
        selected = anchor_residual
        status += "_anchor_fallback"

    def finite_or_zero(value: Tensor) -> Tensor:
        return value if torch.isfinite(value).all() else zero

    n_eff = 1.0 / torch.sum(fit.normalized_weights.square())
    return ControlDecision(
        coefficients=coefficients.to(dtype=fit.coefficients.dtype),
        alpha=finite_or_zero(alpha),
        H_hat=finite_or_zero(H_hat),
        P_hat=finite_or_zero(P_hat),
        empirical_gain=finite_or_zero(empirical_gain),
        loo_residual=finite_or_zero(loo_residual),
        effective_rank=finite_or_zero(fit.effective_rank),
        regression_effective_count=finite_or_zero(n_eff),
        max_leverage=finite_or_zero(max_leverage),
        anchor_residual=anchor_residual,
        selected_training_residual=finite_or_zero(selected),
        coefficient_norm=finite_or_zero(torch.linalg.vector_norm(coefficients)),
        clip_event=clipped,
        fallback_event=fallback,
        solve_status=status,
        loo_method=loo_method,
    )


class NoCalibration:
    def __init__(self, *, residual_tolerance: float = 1e-8):
        self.residual_tolerance = residual_tolerance

    def apply(self, fit: ProposalFit, *, coefficient_clip: float | None = None) -> ControlDecision:
        zero = fit.anchor_residual.new_zeros(())
        return _decision(
            fit,
            fit.coefficients,
            alpha=fit.anchor_residual.new_ones(()),
            H_hat=torch.clamp(fit.anchor_residual - fit.selected_training_residual, min=0),
            P_hat=zero,
            empirical_gain=torch.clamp(
                fit.coefficients @ fit.covariance @ fit.coefficients, min=0
            ),
            loo_residual=fit.selected_training_residual,
            max_leverage=zero,
            coefficient_clip=coefficient_clip,
            tolerance=self.residual_tolerance,
            loo_method="none",
        )


class RCPTRiskCalibration:
    def __init__(
        self,
        *,
        ridge: float = 1e-4,
        leverage_floor: float = 1e-3,
        alpha_epsilon: float = 1e-12,
        residual_tolerance: float = 1e-8,
        loo_method: str = "deletion",
        penalty_method: str = "effective_rank",
        penalty_scale: float = 1.0,
    ):
        if loo_method not in {"deletion", "leverage"}:
            raise ValueError("loo_method must be 'deletion' or 'leverage'")
        if penalty_scale < 0 or not math.isfinite(float(penalty_scale)):
            raise ValueError("penalty_scale must be finite and nonnegative")
        if penalty_method not in {"effective_rank", "sandwich"}:
            raise ValueError("penalty_method must be 'effective_rank' or 'sandwich'")
        if penalty_method == "sandwich" and loo_method != "deletion":
            raise ValueError("sandwich penalty requires deletion LOO residuals")
        self.ridge = ridge
        self.leverage_floor = leverage_floor
        self.alpha_epsilon = alpha_epsilon
        self.residual_tolerance = residual_tolerance
        self.loo_method = loo_method
        self.penalty_method = penalty_method
        self.penalty_scale = float(penalty_scale)

    def apply(self, fit: ProposalFit, *, coefficient_clip: float | None = None) -> ControlDecision:
        try:
            if self.loo_method == "deletion":
                loo_residuals, leverage = weighted_deletion_loo_residuals(
                    fit.centered_features,
                    fit.centered_response,
                    fit.normalized_weights,
                    ridge=self.ridge,
                    max_rank=fit.max_rank,
                )
                sigma2 = torch.sum(
                    fit.normalized_weights * loo_residuals.square()
                )
            else:
                sigma2, leverage = _leverage_loo_diagnostics(
                    fit, self.ridge, self.leverage_floor
                )
        except RuntimeError:
            zero = fit.anchor_residual.new_zeros(())
            return _decision(
                fit,
                torch.zeros_like(fit.coefficients),
                alpha=zero,
                H_hat=zero,
                P_hat=zero,
                empirical_gain=zero,
                loo_residual=zero,
                max_leverage=zero,
                coefficient_clip=coefficient_clip,
                tolerance=self.residual_tolerance,
                loo_method=f"{self.loo_method}_numerical_fallback",
                force_fallback=True,
            )
        n_eff = 1.0 / torch.sum(fit.normalized_weights.square())
        empirical_gain = torch.clamp(
            fit.coefficients @ fit.covariance @ fit.coefficients, min=0.0
        )
        if self.penalty_method == "sandwich":
            penalty = self.penalty_scale * weighted_loo_sandwich_penalty(
                fit, loo_residuals, ridge=self.ridge
            )
        else:
            penalty = self.penalty_scale * sigma2 * fit.effective_rank / n_eff
        headroom = torch.clamp(
            empirical_gain - penalty, min=0.0
        )
        alpha = torch.clamp(headroom / (headroom + penalty + self.alpha_epsilon), 0.0, 1.0)
        calibration_values = torch.stack(
            [
                sigma2.reshape(()),
                leverage.max().reshape(()),
                n_eff.reshape(()),
                penalty.reshape(()),
                headroom.reshape(()),
                empirical_gain.reshape(()),
                alpha.reshape(()),
            ]
        )
        if not torch.isfinite(calibration_values).all():
            zero = fit.anchor_residual.new_zeros(())
            return _decision(
                fit,
                torch.zeros_like(fit.coefficients),
                alpha=zero,
                H_hat=zero,
                P_hat=zero,
                empirical_gain=zero,
                loo_residual=zero,
                max_leverage=zero,
                coefficient_clip=coefficient_clip,
                tolerance=self.residual_tolerance,
                loo_method=f"{self.loo_method}_nonfinite_fallback",
                force_fallback=True,
            )
        return _decision(
            fit,
            alpha * fit.coefficients,
            alpha=alpha,
            H_hat=headroom,
            P_hat=penalty,
            empirical_gain=empirical_gain,
            loo_residual=sigma2,
            max_leverage=leverage.max(),
            coefficient_clip=coefficient_clip,
            tolerance=self.residual_tolerance,
            loo_method=(
                self.loo_method
                if self.penalty_method == "effective_rank"
                else f"{self.loo_method}_sandwich"
            ),
        )


class FixedShrinkage:
    def __init__(self, alpha: float):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must lie in [0,1]")
        self.alpha = alpha

    def apply(self, fit: ProposalFit, *, coefficient_clip: float | None = None) -> ControlDecision:
        zero = fit.anchor_residual.new_zeros(())
        alpha = fit.anchor_residual.new_tensor(self.alpha)
        return _decision(
            fit,
            alpha * fit.coefficients,
            alpha=alpha,
            H_hat=zero,
            P_hat=zero,
            empirical_gain=torch.clamp(
                fit.coefficients @ fit.covariance @ fit.coefficients, min=0
            ),
            loo_residual=fit.selected_training_residual,
            max_leverage=zero,
            coefficient_clip=coefficient_clip,
            tolerance=1e-8,
            loo_method="none",
        )


class DirectCVCalibration:
    """Continuous deletion-LOO scalar calibration on the fitted VCG direction."""

    def __init__(
        self,
        *,
        ridge: float = 1e-4,
        alpha_epsilon: float = 1e-12,
        residual_tolerance: float = 1e-8,
    ):
        if ridge < 0 or not math.isfinite(float(ridge)):
            raise ValueError("ridge must be finite and nonnegative")
        if alpha_epsilon <= 0 or not math.isfinite(float(alpha_epsilon)):
            raise ValueError("alpha_epsilon must be positive and finite")
        self.ridge = float(ridge)
        self.alpha_epsilon = float(alpha_epsilon)
        self.residual_tolerance = float(residual_tolerance)
        self.last_quadratic: dict[str, Tensor] | None = None

    def apply(
        self,
        fit: ProposalFit,
        *,
        coefficient_clip: float | None = None,
    ) -> ControlDecision:
        try:
            residual, prediction = weighted_deletion_loo_scalar_predictions(
                fit.centered_features,
                fit.centered_response,
                fit.normalized_weights,
                ridge=self.ridge,
                max_rank=fit.max_rank,
            )
        except RuntimeError:
            zero = fit.anchor_residual.new_zeros(())
            return _decision(
                fit,
                torch.zeros_like(fit.coefficients),
                alpha=zero,
                H_hat=zero,
                P_hat=zero,
                empirical_gain=zero,
                loo_residual=zero,
                max_leverage=zero,
                coefficient_clip=coefficient_clip,
                tolerance=self.residual_tolerance,
                loo_method="direct_deletion_cv_numerical_fallback",
                force_fallback=True,
            )
        w = fit.normalized_weights
        anchor_loo = torch.sum(w * residual.square())
        linear = 2.0 * torch.sum(w * residual * prediction)
        curvature = torch.sum(w * prediction.square())
        loss_one = anchor_loo + linear + curvature
        if float(curvature) > self.alpha_epsilon:
            alpha = torch.clamp(-linear / (2.0 * curvature), 0.0, 1.0)
        else:
            # The objective is numerically affine/constant. Select the better
            # feasible endpoint and deterministically prefer Anchor on a tie.
            alpha = torch.where(
                loss_one < anchor_loo,
                anchor_loo.new_ones(()),
                anchor_loo.new_zeros(()),
            )
        selected_loo = torch.sum(w * (residual + alpha * prediction).square())
        self.last_quadratic = {
            "constant": anchor_loo.detach(),
            "linear": linear.detach(),
            "curvature": curvature.detach(),
            "loss_alpha_0": anchor_loo.detach(),
            "loss_alpha_1": loss_one.detach(),
            "loss_selected": selected_loo.detach(),
        }
        improvement = torch.clamp(anchor_loo - selected_loo, min=0.0)
        zero = fit.anchor_residual.new_zeros(())
        return _decision(
            fit,
            alpha * fit.coefficients,
            alpha=alpha,
            H_hat=improvement,
            P_hat=selected_loo,
            empirical_gain=torch.clamp(
                fit.coefficients @ fit.covariance @ fit.coefficients,
                min=0.0,
            ),
            loo_residual=selected_loo,
            max_leverage=zero,
            coefficient_clip=coefficient_clip,
            tolerance=self.residual_tolerance,
            loo_method="direct_deletion_cv",
        )


class RegularizedDirectCalibration:
    """Deletion-LOO calibration regularized toward structured RCPT.

    Let the deletion-LOO objective be ``A + 2 b alpha + c alpha^2`` and
    let ``alpha_S`` be the structured RCPT amplitude. This controller uses
    ``rho = regularization_strength * c`` and minimizes the LOO quadratic
    plus ``rho * (alpha - alpha_S)^2``.

    Scaling ``rho`` by the observed LOO curvature makes the strength
    dimensionless and comparable across applications. The unconstrained
    optimum is combined first and clipped to ``[0, 1]`` only once.

    Componentwise coefficient clipping is rejected because it moves the
    deployed controller off the fitted VCG ray and invalidates the scalar
    calibration objective.
    """

    def __init__(
        self,
        *,
        regularization_strength: float = 1.0,
        ridge: float = 1e-4,
        leverage_floor: float = 1e-3,
        alpha_epsilon: float = 1e-12,
        residual_tolerance: float = 1e-8,
        loo_method: str = "deletion",
        penalty_method: str = "effective_rank",
        penalty_scale: float = 1.0,
    ):
        if regularization_strength < 0 or not math.isfinite(
            float(regularization_strength)
        ):
            raise ValueError(
                "regularization_strength must be finite and nonnegative"
            )
        if alpha_epsilon <= 0 or not math.isfinite(float(alpha_epsilon)):
            raise ValueError("alpha_epsilon must be positive and finite")
        self.regularization_strength = float(regularization_strength)
        self.alpha_epsilon = float(alpha_epsilon)
        self.residual_tolerance = float(residual_tolerance)
        self.structured = RCPTRiskCalibration(
            ridge=ridge,
            leverage_floor=leverage_floor,
            alpha_epsilon=alpha_epsilon,
            residual_tolerance=residual_tolerance,
            loo_method=loo_method,
            penalty_method=penalty_method,
            penalty_scale=penalty_scale,
        )
        self.ridge = float(ridge)
        self.last_quadratic: dict[str, Tensor] | None = None

    def apply(
        self,
        fit: ProposalFit,
        *,
        coefficient_clip: float | None = None,
    ) -> ControlDecision:
        if coefficient_clip is not None:
            raise ValueError(
                "RegularizedDirectCalibration requires coefficient_clip=None; "
                "componentwise clipping changes the calibrated VCG ray"
            )
        structured = self.structured.apply(fit, coefficient_clip=None)
        try:
            residual, prediction = weighted_deletion_loo_scalar_predictions(
                fit.centered_features,
                fit.centered_response,
                fit.normalized_weights,
                ridge=self.ridge,
                max_rank=fit.max_rank,
            )
        except RuntimeError:
            zero = fit.anchor_residual.new_zeros(())
            return _decision(
                fit,
                torch.zeros_like(fit.coefficients),
                alpha=zero,
                H_hat=zero,
                P_hat=zero,
                empirical_gain=zero,
                loo_residual=zero,
                max_leverage=zero,
                coefficient_clip=None,
                tolerance=self.residual_tolerance,
                loo_method="regularized_direct_deletion_cv_numerical_fallback",
                force_fallback=True,
            )

        w = fit.normalized_weights
        constant = torch.sum(w * residual.square())
        linear = 2.0 * torch.sum(w * residual * prediction)
        curvature = torch.sum(w * prediction.square())
        rho = self.regularization_strength * curvature
        denominator = curvature + rho
        if float(denominator) > self.alpha_epsilon:
            alpha_direct_unclipped = -linear / (2.0 * curvature)
            alpha_unclipped = (
                -0.5 * linear + rho * structured.alpha
            ) / denominator
            alpha = torch.clamp(alpha_unclipped, 0.0, 1.0)
        else:
            # With rho proportional to curvature, both the data curvature
            # and regularizer vanish together. Prefer Anchor on a tie.
            alpha_direct_unclipped = constant.new_zeros(())
            alpha_unclipped = constant.new_zeros(())
            alpha = constant.new_zeros(())

        selected_loo = torch.sum(
            w * (residual + alpha * prediction).square()
        )
        regularized_objective = selected_loo + rho * (
            alpha - structured.alpha
        ).square()
        self.last_quadratic = {
            "constant": constant.detach(),
            "linear": linear.detach(),
            "curvature": curvature.detach(),
            "rho": rho.detach(),
            "alpha_direct_unclipped": alpha_direct_unclipped.detach(),
            "alpha_structured": structured.alpha.detach(),
            "alpha_unclipped": alpha_unclipped.detach(),
            "alpha_selected": alpha.detach(),
            "loss_selected": selected_loo.detach(),
            "regularized_objective_selected": regularized_objective.detach(),
        }
        return _decision(
            fit,
            alpha * fit.coefficients,
            alpha=alpha,
            H_hat=structured.H_hat,
            P_hat=structured.P_hat,
            empirical_gain=structured.empirical_gain,
            loo_residual=selected_loo,
            max_leverage=structured.max_leverage,
            coefficient_clip=None,
            tolerance=self.residual_tolerance,
            loo_method=(
                "regularized_direct_"
                f"gamma_{self.regularization_strength:g}_toward_"
                f"{structured.loo_method}"
            ),
        )



class HardSelector(RCPTRiskCalibration):
    def apply(self, fit: ProposalFit, *, coefficient_clip: float | None = None) -> ControlDecision:
        continuous = super().apply(fit, coefficient_clip=None)
        choose = fit.anchor_residual.new_tensor(float(continuous.H_hat > continuous.P_hat))
        return _decision(
            fit,
            choose * fit.coefficients,
            alpha=choose,
            H_hat=continuous.H_hat,
            P_hat=continuous.P_hat,
            empirical_gain=continuous.empirical_gain,
            loo_residual=continuous.loo_residual,
            max_leverage=continuous.max_leverage,
            coefficient_clip=coefficient_clip,
            tolerance=self.residual_tolerance,
            loo_method=continuous.loo_method,
        )


class AnchorProposal:
    name = "anchor"

    def select(self, fit: ProposalFit | None = None) -> Tensor:
        if fit is None:
            raise ValueError("a fit is required to infer coefficient shape")
        return torch.zeros_like(fit.coefficients)


class VCGProposal:
    name = "vcg"

    def fit(self, features: Tensor, response: Tensor, weights: Tensor, *, ridge: float) -> ProposalFit:
        return fit_weighted_vcg(features, response, weights, ridge=ridge)


def apply_common_ancestry(indices: Tensor, **tracked: Tensor) -> dict[str, Tensor]:
    """Apply one ancestry vector to states and every aligned tracked tensor."""
    indices = indices.reshape(-1).long()
    output = {}
    for name, value in tracked.items():
        if value.shape[0] != indices.numel():
            raise ValueError(f"tracked tensor {name!r} has incompatible particle dimension")
        output[name] = value.index_select(0, indices.to(value.device))
    return output
