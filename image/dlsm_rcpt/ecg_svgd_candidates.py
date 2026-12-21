"""ECG and frozen RBF-SVGD proposal candidates for CIFAR-10 DLSM."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

Tensor = torch.Tensor


def normalized_weights(weights: Tensor, count: int, device: torch.device) -> Tensor:
    w = weights.reshape(-1).to(device=device, dtype=torch.float64)
    if w.numel() != count or not torch.isfinite(w).all() or bool((w < 0).any()):
        raise ValueError("invalid weights")
    total = w.sum()
    if not bool(total > 0):
        raise ValueError("weights must have positive mass")
    return w / total


def fit_image_ecg(
    *,
    anchor_response: Tensor,
    log_probabilities: Tensor,
    class_gradients: Tensor,
    probability_flow_scale: float,
    weights: Tensor,
    ridge: float,
) -> Tensor:
    """Fit DriftLite's finite-basis Ritz objective on classifier potentials.

    The scalar basis is scale(t) * log p_phi(class=j | x,t). Its gradient is
    exactly the physical drift basis already used by the DLSM VCG benchmark.
    The returned coefficients can therefore be deployed by the existing
    classifier-log-probability controller.
    """
    n, classes = log_probabilities.shape
    if class_gradients.shape[:2] != (n, classes):
        raise ValueError("class-gradient shape mismatch")
    device = log_probabilities.device
    w = normalized_weights(weights, n, device)
    scale = float(probability_flow_scale)
    values = scale * log_probabilities.to(torch.float64)
    gradients = scale * class_gradients.reshape(n, classes, -1).to(torch.float64)
    response = anchor_response.reshape(-1).to(device=device, dtype=torch.float64)
    centered_response = response - torch.sum(w * response)
    centered_values = values - torch.sum(w[:, None] * values, dim=0, keepdim=True)
    gram = torch.einsum("n,nid,njd->ij", w, gradients, gradients)
    rhs = torch.sum(w[:, None] * centered_response[:, None] * centered_values, dim=0)
    regularized = gram + float(ridge) * torch.eye(
        classes, device=device, dtype=torch.float64
    )
    try:
        coefficients = torch.linalg.solve(regularized, rhs)
    except RuntimeError:
        coefficients = torch.linalg.pinv(regularized) @ rhs
    if not torch.isfinite(coefficients).all():
        raise FloatingPointError("ECG fit produced nonfinite coefficients")
    return coefficients.detach()


def direct_loo_ecg_alpha(
    *,
    anchor_response: Tensor,
    stein_features: Tensor,
    log_probabilities: Tensor,
    class_gradients: Tensor,
    probability_flow_scale: float,
    weights: Tensor,
    ridge: float,
) -> tuple[float, dict[str, float]]:
    """Exact deletion-LOO scalar amplitude for the ECG candidate."""
    n = anchor_response.numel()
    device = anchor_response.device
    w = normalized_weights(weights, n, device)
    intercept_terms = []
    direction_terms = []
    indices = torch.arange(n, device=device)
    for held_out in range(n):
        keep = indices != held_out
        deleted_w = w[keep] / w[keep].sum()
        coefficient = fit_image_ecg(
            anchor_response=anchor_response[keep],
            log_probabilities=log_probabilities[keep],
            class_gradients=class_gradients[keep],
            probability_flow_scale=probability_flow_scale,
            weights=deleted_w,
            ridge=ridge,
        )
        response_train = anchor_response[keep].to(torch.float64)
        contribution_train = stein_features[keep].to(torch.float64) @ coefficient
        intercept_terms.append(
            anchor_response[held_out].to(torch.float64)
            - torch.sum(deleted_w * response_train)
        )
        direction_terms.append(
            stein_features[held_out].to(torch.float64) @ coefficient
            - torch.sum(deleted_w * contribution_train)
        )
    intercept = torch.stack(intercept_terms)
    direction = torch.stack(direction_terms)
    curvature = torch.sum(w * direction.square())
    linear = torch.sum(w * intercept * direction)
    if float(curvature) <= 1e-18:
        loss0 = torch.sum(w * intercept.square())
        loss1 = torch.sum(w * (intercept + direction).square())
        alpha = 0.0 if float(loss0) <= float(loss1) else 1.0
    else:
        alpha = float(torch.clamp(-linear / curvature, 0.0, 1.0))
    loss = lambda value: float(torch.sum(w * (intercept + value * direction).square()))
    return alpha, {
        "loo_quadratic_curvature": float(curvature),
        "loo_quadratic_linear": float(linear),
        "loo_loss_alpha0": loss(0.0),
        "loo_loss_alpha1": loss(1.0),
        "loo_loss_selected": loss(alpha),
    }


def split_scalar_alpha(
    anchor_response: Tensor,
    candidate_contribution: Tensor,
    weights: Tensor,
) -> float:
    """Population-risk amplitude selected on a disjoint calibration set."""
    n = anchor_response.numel()
    w = normalized_weights(weights, n, anchor_response.device)
    response = anchor_response.reshape(-1).to(torch.float64)
    contribution = candidate_contribution.reshape(-1).to(torch.float64)
    response = response - torch.sum(w * response)
    contribution = contribution - torch.sum(w * contribution)
    curvature = torch.sum(w * contribution.square())
    if float(curvature) <= 1e-18:
        return 0.0
    return float(torch.clamp(-torch.sum(w * response * contribution) / curvature, 0.0, 1.0))


@dataclass(frozen=True)
class ImageSVGDCandidate:
    """Standard pilot-only RBF-SVGD direction on flattened image states."""

    centers: Tensor
    center_scores: Tensor
    bandwidth: float

    @classmethod
    def fit(cls, centers: Tensor, target_scores: Tensor) -> "ImageSVGDCandidate":
        if centers.shape != target_scores.shape or centers.ndim < 2:
            raise ValueError("centers and target scores must share [N,...] shape")
        flat = centers.reshape(centers.shape[0], -1).detach().to(torch.float64)
        scores = target_scores.reshape(target_scores.shape[0], -1).detach().to(torch.float64)
        distance2 = torch.cdist(flat, flat).square()
        mask = ~torch.eye(flat.shape[0], dtype=torch.bool, device=flat.device)
        positive = distance2[mask & (distance2 > torch.finfo(torch.float64).eps)]
        median = torch.median(positive) if positive.numel() else flat.new_tensor(1.0)
        bandwidth2 = 0.5 * median / math.log(flat.shape[0] + 1.0)
        bandwidth = float(torch.sqrt(torch.clamp(bandwidth2, min=1e-12)))
        return cls(flat.cpu(), scores.cpu(), bandwidth)

    def _terms(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        points = x.reshape(x.shape[0], -1).to(torch.float64)
        centers = self.centers.to(device=x.device)
        difference = points[:, None, :] - centers[None, :, :]
        distance2 = difference.square().sum(dim=2)
        h2 = self.bandwidth**2
        kernel = torch.exp(-distance2 / (2.0 * h2))
        return kernel, difference, distance2

    def flat_field(self, x: Tensor) -> Tensor:
        kernel, difference, _ = self._terms(x)
        scores = self.center_scores.to(device=x.device)
        attraction = torch.einsum("nm,md->nd", kernel, scores)
        repulsion = torch.sum(kernel[:, :, None] * difference, dim=1) / self.bandwidth**2
        return (attraction + repulsion) / self.centers.shape[0]

    def score_field(self, x: Tensor) -> Tensor:
        return self.flat_field(x).to(x.dtype).reshape_as(x)

    def divergence(self, x: Tensor) -> Tensor:
        kernel, difference, distance2 = self._terms(x)
        scores = self.center_scores.to(device=x.device)
        h2 = self.bandwidth**2
        attraction = torch.sum(
            kernel * torch.einsum("nmd,md->nm", -difference, scores) / h2,
            dim=1,
        )
        dimension = difference.shape[-1]
        repulsion = torch.sum(
            kernel * (dimension / h2 - distance2 / h2**2), dim=1
        )
        return (attraction + repulsion) / self.centers.shape[0]

    def physical_contribution(
        self, x: Tensor, target_score: Tensor, probability_flow_scale: float
    ) -> Tensor:
        field = self.flat_field(x)
        score = target_score.reshape(target_score.shape[0], -1).to(torch.float64)
        stein = self.divergence(x) + torch.sum(field * score, dim=1)
        return float(probability_flow_scale) * stein


def weighted_variance(values: Tensor, weights: Tensor) -> Tensor:
    w = normalized_weights(weights, values.numel(), values.device)
    values = values.reshape(-1).to(torch.float64)
    centered = values - torch.sum(w * values)
    return torch.sum(w * centered.square())
