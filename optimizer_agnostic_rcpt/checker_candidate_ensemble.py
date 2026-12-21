"""Generic live candidate libraries for the low-information Checker study."""

from __future__ import annotations

import json
from dataclasses import dataclass

import torch

from rcpt.controller import RCPTRiskCalibration, RegularizedDirectCalibration

from .authorization import direct_deletion_loo_alpha
from .candidates import (
    ECGCandidate,
    SVGDCandidate,
    VCGCandidate,
    fit_ecg_candidate,
    fit_svgd_candidate,
    fit_vcg_candidate,
)
from .vcg_ensemble import _simplex_qp

Tensor = torch.Tensor


@dataclass(frozen=True)
class ZeroCandidate:
    def field(self, x: Tensor) -> Tensor:
        return torch.zeros_like(x)

    def contribution(self, x: Tensor, target_score: Tensor) -> Tensor:
        del target_score
        return torch.zeros(x.shape[0], dtype=torch.float64, device=x.device)


@dataclass(frozen=True)
class ScaledCandidate:
    candidate: object
    scale: float

    def field(self, x: Tensor) -> Tensor:
        return self.scale * self.candidate.field(x)

    def contribution(self, x: Tensor, target_score: Tensor) -> Tensor:
        return self.scale * self.candidate.contribution(x, target_score)


@dataclass(frozen=True)
class MixtureCandidate:
    candidates: tuple[object, ...]
    weights: Tensor

    def field(self, x: Tensor) -> Tensor:
        values = [candidate.field(x) for candidate in self.candidates]
        weights = self.weights.to(device=x.device, dtype=values[0].dtype)
        return torch.sum(weights[:, None, None] * torch.stack(values), dim=0)

    def contribution(self, x: Tensor, target_score: Tensor) -> Tensor:
        values = [candidate.contribution(x, target_score) for candidate in self.candidates]
        weights = self.weights.to(device=x.device, dtype=values[0].dtype)
        return torch.sum(weights[:, None] * torch.stack(values), dim=0)


@dataclass(frozen=True)
class CheckerCandidateDecision:
    candidate: object
    diagnostics: dict[str, object]


def fit_candidate(
    optimizer: str,
    x: Tensor,
    score: Tensor,
    response: Tensor,
    weights: Tensor,
    *,
    ridge: float,
):
    if optimizer == "vcg":
        return fit_vcg_candidate(x, score, response, weights, ridge=ridge)
    if optimizer == "ecg":
        return fit_ecg_candidate(x, score, response, weights, ridge=ridge), None
    if optimizer == "svgd":
        # Standard frozen SVGD uses a uniformly weighted empirical pilot.
        uniform = torch.ones(x.shape[0], dtype=torch.float64, device=x.device)
        return fit_svgd_candidate(x, score, response, uniform), None
    raise ValueError(f"unknown optimizer: {optimizer}")


def deletion_library(
    optimizer: str,
    x: Tensor,
    score: Tensor,
    response: Tensor,
    weights: Tensor,
    *,
    ridge: float,
) -> tuple[object, ...]:
    normalized = weights.reshape(-1).to(torch.float64)
    normalized = normalized / normalized.sum()
    indices = torch.arange(x.shape[0], device=x.device)
    output = []
    for held_out in range(x.shape[0]):
        keep = indices != held_out
        deleted_weights = normalized[keep]
        deleted_weights = deleted_weights / deleted_weights.sum()
        candidate, _ = fit_candidate(
            optimizer,
            x[keep], score[keep], response[keep], deleted_weights,
            ridge=ridge,
        )
        output.append(candidate)
    return tuple(output)


def contribution_matrix(candidates: tuple[object, ...], x: Tensor, score: Tensor) -> Tensor:
    return torch.stack(
        [candidate.contribution(x, score).to(torch.float64) for candidate in candidates],
        dim=1,
    )


def weighted_centered_residuals(
    response: Tensor,
    contributions: Tensor,
    weights: Tensor,
) -> tuple[Tensor, Tensor]:
    w = weights.reshape(-1).to(dtype=torch.float64, device=response.device)
    w = w / w.sum()
    residual = response.reshape(-1, 1).to(torch.float64) + contributions
    centered = residual - torch.sum(w[:, None] * residual, dim=0, keepdim=True)
    return centered, w


def weighted_risk(centered: Tensor, weights: Tensor, mixture: Tensor) -> float:
    selected = centered @ mixture
    return float(torch.sum(weights * selected.square()))


def select_checker_candidate(
    *,
    optimizer: str,
    method: str,
    fit_x: Tensor,
    fit_score: Tensor,
    fit_response: Tensor,
    fit_weights: Tensor,
    calibration_x: Tensor | None,
    calibration_score: Tensor | None,
    calibration_response: Tensor | None,
    calibration_weights: Tensor | None,
    ridge: float,
    stack_regularization: float = 0.1,
    regularized_direct_strength: float = 1.0,
) -> CheckerCandidateDecision:
    full, vcg_fit = fit_candidate(
        optimizer, fit_x, fit_score, fit_response, fit_weights, ridge=ridge
    )
    base = {"optimizer": optimizer, "method": method}
    if method == "raw":
        return CheckerCandidateDecision(full, {**base, "alpha": 1.0})
    if method == "structured_rcpt":
        if optimizer != "vcg" or vcg_fit is None:
            raise ValueError("structured RCPT is defined only for VCG")
        control = RCPTRiskCalibration(ridge=ridge, loo_method="deletion").apply(vcg_fit)
        return CheckerCandidateDecision(
            VCGCandidate(control.coefficients.detach()),
            {
                **base, "alpha": float(control.alpha),
                "P_hat": float(control.P_hat), "H_hat": float(control.H_hat),
                "effective_rank": float(control.effective_rank),
            },
        )

    if method == "regularized_direct_scalar":
        if optimizer != "vcg" or vcg_fit is None:
            raise ValueError("regularized Direct is defined only for VCG")
        controller = RegularizedDirectCalibration(
            regularization_strength=regularized_direct_strength,
            ridge=ridge,
        )
        control = controller.apply(vcg_fit)
        return CheckerCandidateDecision(
            VCGCandidate(control.coefficients.detach()),
            {
                **base,
                "alpha": float(control.alpha),
                **{key: float(value) for key, value in (controller.last_quadratic or {}).items()},
            },
        )


    deletions = deletion_library(
        optimizer, fit_x, fit_score, fit_response, fit_weights, ridge=ridge
    )
    if method == "direct_loo_scalar":
        matrix = contribution_matrix(deletions, fit_x, fit_score).T
        decision = direct_deletion_loo_alpha(
            fit_response.reshape(-1), fit_weights.reshape(-1), matrix
        )
        return CheckerCandidateDecision(
            ScaledCandidate(full, decision.alpha),
            {
                **base, "alpha": decision.alpha,
                "loss_alpha_0": decision.loss_alpha_0,
                "loss_alpha_1": decision.loss_alpha_1,
                "loss_selected": decision.loss_selected,
            },
        )

    if calibration_x is None or calibration_score is None or calibration_response is None or calibration_weights is None:
        raise ValueError(f"{method} requires a disjoint calibration population")

    if method == "split_scalar":
        full_contribution = full.contribution(calibration_x, calibration_score).to(torch.float64)
        centered, w = weighted_centered_residuals(
            calibration_response,
            full_contribution.reshape(-1, 1),
            calibration_weights,
        )
        base_residual = calibration_response.reshape(-1).to(torch.float64)
        base_residual = base_residual - torch.sum(w * base_residual)
        direction = centered[:, 0] - base_residual
        denominator = torch.sum(w * direction.square())
        alpha = (
            torch.clamp(-torch.sum(w * base_residual * direction) / denominator, 0.0, 1.0)
            if float(denominator) > 1e-18 else denominator.new_zeros(())
        )
        return CheckerCandidateDecision(
            ScaledCandidate(full, float(alpha)),
            {**base, "alpha": float(alpha)},
        )

    deletion_contributions = contribution_matrix(deletions, calibration_x, calibration_score)
    deletion_centered, w = weighted_centered_residuals(
        calibration_response, deletion_contributions, calibration_weights
    )
    if method == "jackknife_uniform":
        mixture = torch.full(
            (len(deletions),), 1.0 / len(deletions),
            dtype=torch.float64, device=fit_x.device,
        )
        selected = MixtureCandidate(deletions, mixture)
        return CheckerCandidateDecision(
            selected,
            {**base, "calibration_risk": weighted_risk(deletion_centered, w, mixture),
             "weights_json": json.dumps(mixture.cpu().tolist())},
        )
    if method == "jackknife_inverse_risk":
        risks = torch.sum(w[:, None] * deletion_centered.square(), dim=0)
        inverse = 1.0 / risks.clamp_min(1e-12 * risks.mean().clamp_min(1e-12))
        mixture = inverse / inverse.sum()
        return CheckerCandidateDecision(
            MixtureCandidate(deletions, mixture),
            {**base, "calibration_risk": weighted_risk(deletion_centered, w, mixture),
             "weights_json": json.dumps(mixture.cpu().tolist())},
        )
    if method in {"convex_stack", "convex_stack_regularized"}:
        candidates = (ZeroCandidate(), full, *deletions)
        contributions = contribution_matrix(candidates, calibration_x, calibration_score)
        centered, w = weighted_centered_residuals(
            calibration_response, contributions, calibration_weights
        )
        gram = centered.T @ (w[:, None] * centered)
        anchor_risk = float(gram[0, 0])
        penalty = stack_regularization * anchor_risk if method.endswith("regularized") else 0.0
        mixture, success, message = _simplex_qp(gram, anchor_penalty=penalty)
        return CheckerCandidateDecision(
            MixtureCandidate(candidates, mixture),
            {
                **base, "calibration_risk": weighted_risk(centered, w, mixture),
                "solver_success": int(success), "solver_message": message,
                "anchor_weight": float(mixture[0]), "full_weight": float(mixture[1]),
                "max_weight": float(mixture.max()),
                "weights_json": json.dumps(mixture.cpu().tolist()),
            },
        )
    raise ValueError(f"unknown candidate-selection method: {method}")

