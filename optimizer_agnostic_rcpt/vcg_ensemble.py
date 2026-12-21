"""Cross-fitted VCG proposal libraries and calibration-only aggregation.

The functions in this module separate two operations:

1. fit a library of VCG directions using only a pilot population; and
2. combine the frozen directions using an independent calibration population.

No endpoint metric enters either operation.  Because the Stein residual is
affine in the VCG coefficients, convex averaging of proposal fields is exactly
equivalent to convex averaging of their coefficient vectors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize

from rcpt.controller import ProposalFit

from .candidates import VCGCandidate, fit_vcg_candidate, polynomial_stein_features

Tensor = torch.Tensor


@dataclass(frozen=True)
class VCGLibrary:
    """Full-data and exact deletion-refit VCG coefficient vectors."""

    full: VCGCandidate
    fit: ProposalFit
    deletion: tuple[VCGCandidate, ...]

    @property
    def candidate_coefficients(self) -> Tensor:
        """Anchor, full VCG, then each deletion refit, as rows."""
        zero = torch.zeros_like(self.full.coefficients)
        return torch.stack(
            [zero, self.full.coefficients, *(item.coefficients for item in self.deletion)]
        )


@dataclass(frozen=True)
class AggregationDecision:
    method: str
    coefficients: Tensor
    weights: Tensor
    calibration_risk: float
    solver_success: bool = True
    solver_message: str = ""


def fit_vcg_library(
    x: Tensor,
    target_score: Tensor,
    anchor_rate: Tensor,
    weights: Tensor,
    *,
    ridge: float,
) -> VCGLibrary:
    """Fit full VCG and all literal deletion refits on the pilot sample."""
    count = x.shape[0]
    if count < 3:
        raise ValueError("a deletion library requires at least three observations")
    full, fit = fit_vcg_candidate(x, target_score, anchor_rate, weights, ridge=ridge)
    normalized = weights.reshape(-1).to(dtype=torch.float64, device=x.device)
    normalized = normalized / normalized.sum()
    indices = torch.arange(count, device=x.device)
    deletion: list[VCGCandidate] = []
    for held_out in range(count):
        keep = indices != held_out
        deleted_weights = normalized[keep]
        deleted_weights = deleted_weights / deleted_weights.sum()
        candidate, _ = fit_vcg_candidate(
            x[keep],
            target_score[keep],
            anchor_rate[keep],
            deleted_weights,
            ridge=ridge,
        )
        deletion.append(candidate)
    return VCGLibrary(full=full, fit=fit, deletion=tuple(deletion))


def centered_residual_matrix(
    anchor_rate: Tensor,
    target_score: Tensor,
    x: Tensor,
    coefficients: Tensor,
) -> Tensor:
    """Return centered residuals for every coefficient row as columns."""
    features = polynomial_stein_features(x, target_score)
    residuals = anchor_rate.reshape(-1, 1).to(torch.float64) + features @ coefficients.T
    return residuals - residuals.mean(dim=0, keepdim=True)


def risk_from_weights(residual_matrix: Tensor, weights: Tensor) -> float:
    combined = residual_matrix @ weights
    return float(combined.square().mean())


def split_scalar_decision(
    library: VCGLibrary,
    x: Tensor,
    target_score: Tensor,
    anchor_rate: Tensor,
    *,
    epsilon: float = 1e-14,
) -> AggregationDecision:
    """Exact independent-calibration scalar optimum on the full VCG ray."""
    coefficients = torch.stack(
        [torch.zeros_like(library.full.coefficients), library.full.coefficients]
    )
    residual = centered_residual_matrix(anchor_rate, target_score, x, coefficients)
    base = residual[:, 0]
    change = residual[:, 1] - base
    curvature = change.square().mean()
    if float(curvature) > epsilon:
        alpha = torch.clamp(-torch.mean(base * change) / curvature, 0.0, 1.0)
    else:
        alpha = base.new_tensor(
            1.0 if float(residual[:, 1].square().mean()) < float(base.square().mean()) else 0.0
        )
    mixture = torch.stack([1.0 - alpha, alpha])
    return AggregationDecision(
        method="split_scalar",
        coefficients=alpha * library.full.coefficients,
        weights=mixture,
        calibration_risk=risk_from_weights(residual, mixture),
    )


def uniform_jackknife_decision(
    library: VCGLibrary,
    x: Tensor,
    target_score: Tensor,
    anchor_rate: Tensor,
) -> AggregationDecision:
    coefficients = torch.stack([item.coefficients for item in library.deletion])
    weights = torch.full(
        (coefficients.shape[0],),
        1.0 / coefficients.shape[0],
        dtype=torch.float64,
        device=coefficients.device,
    )
    selected = weights @ coefficients
    residual = centered_residual_matrix(
        anchor_rate, target_score, x, selected.reshape(1, -1)
    )
    return AggregationDecision(
        method="jackknife_uniform",
        coefficients=selected,
        weights=weights,
        calibration_risk=float(residual.square().mean()),
    )


def inverse_risk_jackknife_decision(
    library: VCGLibrary,
    x: Tensor,
    target_score: Tensor,
    anchor_rate: Tensor,
    *,
    epsilon: float = 1e-12,
) -> AggregationDecision:
    coefficients = torch.stack([item.coefficients for item in library.deletion])
    residual = centered_residual_matrix(anchor_rate, target_score, x, coefficients)
    risks = residual.square().mean(dim=0)
    scale = torch.clamp(risks.mean(), min=epsilon)
    inverse = 1.0 / torch.clamp(risks, min=epsilon * scale)
    weights = inverse / inverse.sum()
    selected = weights @ coefficients
    return AggregationDecision(
        method="jackknife_inverse_risk",
        coefficients=selected,
        weights=weights,
        calibration_risk=risk_from_weights(residual, weights),
    )


def _simplex_qp(
    gram: Tensor,
    *,
    anchor_penalty: float,
    tolerance: float = 1e-10,
) -> tuple[Tensor, bool, str]:
    """Solve a small convex quadratic over the probability simplex."""
    matrix = gram.detach().cpu().numpy().astype(np.float64, copy=True)
    count = matrix.shape[0]
    penalty = np.zeros((count, count), dtype=np.float64)
    if anchor_penalty > 0:
        # Penalize non-Anchor mass in coefficient-library coordinates.  The
        # scale is supplied in residual-risk units by the caller.
        penalty[1:, 1:] = np.eye(count - 1) * float(anchor_penalty)
    objective_matrix = 0.5 * (matrix + matrix.T) + penalty

    def objective(value: np.ndarray) -> float:
        return float(value @ objective_matrix @ value)

    def gradient(value: np.ndarray) -> np.ndarray:
        return 2.0 * objective_matrix @ value

    initial = np.full(count, 1.0 / count, dtype=np.float64)
    result = minimize(
        objective,
        initial,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * count,
        constraints={"type": "eq", "fun": lambda value: value.sum() - 1.0,
                     "jac": lambda value: np.ones_like(value)},
        options={"ftol": tolerance, "maxiter": 2000, "disp": False},
    )
    value = np.clip(result.x, 0.0, 1.0)
    total = value.sum()
    if not np.isfinite(value).all() or total <= 0:
        value = np.zeros(count, dtype=np.float64)
        value[0] = 1.0
        return torch.from_numpy(value).to(gram), False, "nonfinite solver fallback to Anchor"
    value /= total
    return torch.from_numpy(value).to(gram), bool(result.success), str(result.message)


def convex_stack_decision(
    library: VCGLibrary,
    x: Tensor,
    target_score: Tensor,
    anchor_rate: Tensor,
    *,
    regularization: float = 0.0,
) -> AggregationDecision:
    """Calibration-risk stacking over Anchor, full VCG, and deletion VCGs.

    ``regularization`` is dimensionless.  A value of 0.1 adds an L2 penalty
    equal to 10% of Anchor calibration risk for unit non-Anchor weight.
    """
    coefficients = library.candidate_coefficients
    residual = centered_residual_matrix(anchor_rate, target_score, x, coefficients)
    gram = residual.T @ residual / residual.shape[0]
    anchor_risk = float(gram[0, 0])
    weights, success, message = _simplex_qp(
        gram,
        anchor_penalty=float(regularization) * anchor_risk,
    )
    selected = weights @ coefficients
    return AggregationDecision(
        method="convex_stack" if regularization == 0 else "convex_stack_regularized",
        coefficients=selected,
        weights=weights,
        calibration_risk=risk_from_weights(residual, weights),
        solver_success=success,
        solver_message=message,
    )

