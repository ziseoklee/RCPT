"""Frozen VCG, ECG, and SVGD-derived additive proposal candidates in 2D."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import torch

from rcpt.controller import ProposalFit, fit_weighted_vcg

Tensor = torch.Tensor


class FrozenCandidate(Protocol):
    name: str

    def field(self, x: Tensor) -> Tensor: ...

    def divergence(self, x: Tensor) -> Tensor: ...

    def contribution(self, x: Tensor, target_score: Tensor) -> Tensor: ...


def _weights(weights: Tensor, count: int, device: torch.device) -> Tensor:
    w = weights.reshape(-1).to(device=device, dtype=torch.float64)
    if w.numel() != count or torch.any(w < 0) or not torch.isfinite(w).all():
        raise ValueError("weights must be finite, nonnegative, and aligned")
    if float(w.sum()) <= 0:
        raise ValueError("weights must have positive mass")
    return w / w.sum()


def polynomial_powers_2d(degree: int = 2) -> tuple[tuple[int, int], ...]:
    if degree < 0:
        raise ValueError("degree must be nonnegative")
    return tuple(
        (p0, total - p0)
        for total in range(degree + 1)
        for p0 in range(total + 1)
    )


def polynomial_design_2d(x: Tensor, powers: tuple[tuple[int, int], ...]) -> tuple[Tensor, Tensor, Tensor]:
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("the controlled study uses two-dimensional states")
    x = x.to(torch.float64)
    x0, x1 = x[:, 0], x[:, 1]
    values, dx0, dx1 = [], [], []
    for p0, p1 in powers:
        values.append(x0.pow(p0) * x1.pow(p1))
        dx0.append(
            torch.zeros_like(x0)
            if p0 == 0
            else p0 * x0.pow(p0 - 1) * x1.pow(p1)
        )
        dx1.append(
            torch.zeros_like(x1)
            if p1 == 0
            else p1 * x0.pow(p0) * x1.pow(p1 - 1)
        )
    return torch.stack(values, 1), torch.stack(dx0, 1), torch.stack(dx1, 1)


def polynomial_stein_features(x: Tensor, target_score: Tensor, degree: int = 2) -> Tensor:
    powers = polynomial_powers_2d(degree)
    values, dx0, dx1 = polynomial_design_2d(x, powers)
    score = target_score.to(torch.float64)
    return torch.cat(
        [dx0 + values * score[:, 0:1], dx1 + values * score[:, 1:2]], dim=1
    )


@dataclass(frozen=True)
class VCGCandidate:
    coefficients: Tensor
    degree: int = 2
    name: str = "vcg"

    def field(self, x: Tensor) -> Tensor:
        powers = polynomial_powers_2d(self.degree)
        values, _, _ = polynomial_design_2d(x, powers)
        split = len(powers)
        coefficients = self.coefficients.to(device=x.device, dtype=torch.float64)
        return torch.stack(
            [values @ coefficients[:split], values @ coefficients[split:]], dim=1
        )

    def divergence(self, x: Tensor) -> Tensor:
        powers = polynomial_powers_2d(self.degree)
        _, dx0, dx1 = polynomial_design_2d(x, powers)
        split = len(powers)
        coefficients = self.coefficients.to(device=x.device, dtype=torch.float64)
        return dx0 @ coefficients[:split] + dx1 @ coefficients[split:]

    def contribution(self, x: Tensor, target_score: Tensor) -> Tensor:
        return self.divergence(x) + torch.sum(
            self.field(x) * target_score.to(torch.float64), dim=1
        )


def fit_vcg_candidate(
    x: Tensor,
    target_score: Tensor,
    anchor_rate: Tensor,
    weights: Tensor,
    *,
    degree: int = 2,
    ridge: float = 1e-4,
) -> tuple[VCGCandidate, ProposalFit]:
    features = polynomial_stein_features(x, target_score, degree)
    fit = fit_weighted_vcg(features, anchor_rate, weights, ridge=ridge)
    return VCGCandidate(fit.coefficients.detach(), degree), fit


def ecg_scalar_basis(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Frozen three-function Ritz basis: x1, x2, and ||x||^2/2."""
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("ECG scalar basis expects [N,2]")
    x = x.to(torch.float64)
    count = x.shape[0]
    values = torch.stack([x[:, 0], x[:, 1], 0.5 * x.square().sum(1)], dim=1)
    gradients = torch.zeros(count, 3, 2, dtype=torch.float64, device=x.device)
    gradients[:, 0, 0] = 1.0
    gradients[:, 1, 1] = 1.0
    gradients[:, 2, :] = x
    laplacians = torch.tensor([0.0, 0.0, 2.0], dtype=torch.float64, device=x.device)
    return values, gradients, laplacians


@dataclass(frozen=True)
class ECGCandidate:
    coefficients: Tensor
    name: str = "ecg"

    def field(self, x: Tensor) -> Tensor:
        _, gradients, _ = ecg_scalar_basis(x)
        return torch.einsum("nkd,k->nd", gradients, self.coefficients.to(x.device))

    def divergence(self, x: Tensor) -> Tensor:
        _, _, laplacians = ecg_scalar_basis(x)
        value = torch.dot(laplacians, self.coefficients.to(x.device))
        return value.expand(x.shape[0])

    def contribution(self, x: Tensor, target_score: Tensor) -> Tensor:
        return self.divergence(x) + torch.sum(
            self.field(x) * target_score.to(torch.float64), dim=1
        )


def fit_ecg_candidate(
    x: Tensor,
    target_score: Tensor,
    anchor_rate: Tensor,
    weights: Tensor,
    *,
    ridge: float = 1e-4,
) -> ECGCandidate:
    """Fit DriftLite's finite-basis Ritz/ECG objective faithfully."""
    del target_score  # ECG fitting needs g and scalar-potential gradients, not score samples.
    values, gradients, _ = ecg_scalar_basis(x)
    w = _weights(weights, x.shape[0], x.device)
    g = anchor_rate.reshape(-1).to(device=x.device, dtype=torch.float64)
    centered_g = g - torch.sum(w * g)
    centered_values = values - torch.sum(w[:, None] * values, dim=0, keepdim=True)
    gram = torch.einsum("n,nid,njd->ij", w, gradients, gradients)
    rhs = torch.sum(w[:, None] * centered_g[:, None] * centered_values, dim=0)
    regularized = gram + float(ridge) * torch.eye(gram.shape[0], device=x.device, dtype=torch.float64)
    try:
        coefficients = torch.linalg.solve(regularized, rhs)
    except RuntimeError:
        coefficients = torch.linalg.pinv(regularized) @ rhs
    if not torch.isfinite(coefficients).all():
        raise FloatingPointError("ECG fit produced nonfinite coefficients")
    return ECGCandidate(coefficients.detach())


@dataclass(frozen=True)
class SVGDCandidate:
    centers: Tensor
    center_scores: Tensor
    bandwidth: float
    name: str = "svgd"

    def _kernel_terms(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        points = x.to(torch.float64)
        centers = self.centers.to(device=x.device, dtype=torch.float64)
        difference = points[:, None, :] - centers[None, :, :]
        distance2 = difference.square().sum(dim=2)
        h2 = self.bandwidth**2
        kernel = torch.exp(-distance2 / (2.0 * h2))
        return kernel, difference, distance2

    def field(self, x: Tensor) -> Tensor:
        kernel, difference, _ = self._kernel_terms(x)
        scores = self.center_scores.to(device=x.device, dtype=torch.float64)
        attraction = torch.einsum("nm,md->nd", kernel, scores)
        # grad with respect to the pilot center x_i: (x-x_i) k / h^2.
        repulsion = torch.sum(kernel[:, :, None] * difference, dim=1) / self.bandwidth**2
        return (attraction + repulsion) / self.centers.shape[0]

    def divergence(self, x: Tensor) -> Tensor:
        kernel, difference, distance2 = self._kernel_terms(x)
        scores = self.center_scores.to(device=x.device, dtype=torch.float64)
        h2 = self.bandwidth**2
        # div_x[k(x_i,x) score_i]
        attraction_divergence = torch.sum(
            kernel * torch.einsum("nmd,md->nm", -difference, scores) / h2,
            dim=1,
        )
        # div_x[(x-x_i) k(x_i,x) / h^2]
        repulsion_divergence = torch.sum(
            kernel * (x.shape[1] / h2 - distance2 / h2**2), dim=1
        )
        return (attraction_divergence + repulsion_divergence) / self.centers.shape[0]

    def contribution(self, x: Tensor, target_score: Tensor) -> Tensor:
        return self.divergence(x) + torch.sum(
            self.field(x) * target_score.to(torch.float64), dim=1
        )


def fit_svgd_candidate(
    x: Tensor,
    target_score: Tensor,
    anchor_rate: Tensor,
    weights: Tensor,
) -> SVGDCandidate:
    """Fit the standard frozen RBF-SVGD direction using pilot-only bandwidth."""
    del anchor_rate
    count = x.shape[0]
    w = _weights(weights, count, x.device)
    uniform = torch.full_like(w, 1.0 / count)
    if not torch.allclose(w, uniform, atol=1e-10, rtol=1e-8):
        raise ValueError("the standard SVGD candidate requires an unweighted pilot population")
    centers = x.detach().to(torch.float64)
    scores = target_score.detach().to(torch.float64)
    distance2 = torch.cdist(centers, centers).square()
    off_diagonal = distance2[~torch.eye(count, dtype=torch.bool, device=x.device)]
    positive = off_diagonal[off_diagonal > torch.finfo(torch.float64).eps]
    median = torch.median(positive) if positive.numel() else centers.new_tensor(1.0)
    bandwidth2 = 0.5 * median / math.log(count + 1.0)
    bandwidth = float(torch.sqrt(torch.clamp(bandwidth2, min=1e-12)))
    return SVGDCandidate(centers, scores, bandwidth)
