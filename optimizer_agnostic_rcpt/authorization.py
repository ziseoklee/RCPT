"""Authorization rules that consume only a frozen candidate's residual rate.

These routines deliberately know nothing about the optimizer that produced the
candidate field.  Their common input is the affine residual family

    g_alpha(x) = g_anchor(x) + alpha * candidate_contribution(x).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from scipy.stats import t as student_t

Tensor = torch.Tensor
ALPHA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class AuthorizationDecision:
    method: str
    alpha: float
    alpha_grid: tuple[float, ...]
    mean_excess: tuple[float, ...]
    upper_bound: tuple[float, ...] | None = None
    constant: float | None = None
    linear: float | None = None
    curvature: float | None = None
    loss_alpha_0: float | None = None
    loss_alpha_1: float | None = None
    loss_selected: float | None = None


def _vector(x: Tensor) -> Tensor:
    out = x.reshape(-1).to(torch.float64)
    if not torch.isfinite(out).all():
        raise FloatingPointError("authorization received a nonfinite residual")
    return out


def paired_excess_risk(
    anchor_rate: Tensor,
    candidate_contribution: Tensor,
    alpha_grid: Sequence[float] = ALPHA_GRID,
) -> Tensor:
    """Return pairwise unbiased excess-variance observations.

    Consecutive observations form disjoint pairs.  An odd final observation is
    rejected rather than silently dropped.
    """
    g0 = _vector(anchor_rate)
    a = _vector(candidate_contribution)
    if g0.shape != a.shape:
        raise ValueError("anchor rate and candidate contribution must align")
    if g0.numel() < 4 or g0.numel() % 2:
        raise ValueError("split authorization requires an even population of at least four")
    alphas = torch.as_tensor(tuple(alpha_grid), dtype=torch.float64, device=g0.device)
    if alphas.ndim != 1 or alphas.numel() < 2:
        raise ValueError("alpha_grid must contain at least two values")
    if torch.any(alphas < 0) or torch.any(alphas > 1):
        raise ValueError("all amplitudes must lie in [0,1]")
    base_difference = g0[0::2] - g0[1::2]
    update_difference = a[0::2] - a[1::2]
    candidate_difference = (
        base_difference[:, None] + update_difference[:, None] * alphas[None, :]
    )
    return 0.5 * (candidate_difference.square() - base_difference[:, None].square())


def split_point_authorization(
    anchor_rate: Tensor,
    candidate_contribution: Tensor,
    alpha_grid: Sequence[float] = ALPHA_GRID,
) -> AuthorizationDecision:
    excess = paired_excess_risk(anchor_rate, candidate_contribution, alpha_grid)
    means = excess.mean(dim=0)
    # torch.argmin deterministically selects the first (smallest) alpha on ties.
    index = int(torch.argmin(means).item())
    grid = tuple(float(x) for x in alpha_grid)
    return AuthorizationDecision(
        method="split_point",
        alpha=grid[index],
        alpha_grid=grid,
        mean_excess=tuple(float(x) for x in means.cpu()),
    )


def split_studentized_authorization(
    anchor_rate: Tensor,
    candidate_contribution: Tensor,
    alpha_grid: Sequence[float] = ALPHA_GRID,
    *,
    delta: float = 0.05,
) -> AuthorizationDecision:
    """Empirical one-sided Studentized gate (not a distribution-free bound)."""
    if not 0 < delta < 1:
        raise ValueError("delta must lie in (0,1)")
    excess = paired_excess_risk(anchor_rate, candidate_contribution, alpha_grid)
    count = excess.shape[0]
    means = excess.mean(dim=0)
    standard_error = excess.std(dim=0, unbiased=True) / count**0.5
    quantile = float(student_t.ppf(1.0 - delta, df=count - 1))
    upper = means + quantile * standard_error
    grid = tuple(float(x) for x in alpha_grid)
    accepted = [
        index
        for index, alpha in enumerate(grid)
        if alpha > 0 and float(upper[index]) < 0
    ]
    index = max(accepted, key=lambda item: grid[item]) if accepted else 0
    return AuthorizationDecision(
        method="split_studentized",
        alpha=grid[index],
        alpha_grid=grid,
        mean_excess=tuple(float(x) for x in means.cpu()),
        upper_bound=tuple(float(x) for x in upper.cpu()),
    )


def direct_deletion_loo_alpha(
    anchor_rate: Tensor,
    normalized_weights: Tensor,
    deletion_contributions: Tensor,
    *,
    curvature_epsilon: float = 1e-12,
) -> AuthorizationDecision:
    """Exact scalar deletion-LOO authorization for any refittable optimizer.

    ``deletion_contributions[n, i]`` is the residual-rate contribution at pilot
    observation ``i`` of the candidate refitted after deleting observation
    ``n``.  This interface requires real deletion refits; no influence-function
    shortcut is used.
    """
    g = _vector(anchor_rate)
    w = _vector(normalized_weights)
    contributions = deletion_contributions.to(torch.float64)
    count = g.numel()
    if contributions.shape != (count, count):
        raise ValueError("deletion_contributions must have shape [N,N]")
    if torch.any(w < 0) or float(w.sum()) <= 0:
        raise ValueError("weights must be nonnegative with positive mass")
    w = w / w.sum()
    residual = torch.empty_like(g)
    prediction = torch.empty_like(g)
    all_indices = torch.arange(count, device=g.device)
    for held_out in range(count):
        keep = all_indices != held_out
        deletion_weights = w[keep] / w[keep].sum()
        residual[held_out] = g[held_out] - torch.sum(deletion_weights * g[keep])
        row = contributions[held_out]
        prediction[held_out] = row[held_out] - torch.sum(deletion_weights * row[keep])
    constant = torch.sum(w * residual.square())
    linear = 2.0 * torch.sum(w * residual * prediction)
    curvature = torch.sum(w * prediction.square())
    loss_one = constant + linear + curvature
    if float(curvature) > curvature_epsilon:
        alpha = torch.clamp(-linear / (2.0 * curvature), 0.0, 1.0)
    else:
        alpha = constant.new_tensor(1.0 if float(loss_one) < float(constant) else 0.0)
    selected = constant + linear * alpha + curvature * alpha.square()
    return AuthorizationDecision(
        method="direct_deletion_loo",
        alpha=float(alpha),
        alpha_grid=(0.0, 1.0),
        mean_excess=(0.0, float(loss_one - constant)),
        constant=float(constant),
        linear=float(linear),
        curvature=float(curvature),
        loss_alpha_0=float(constant),
        loss_alpha_1=float(loss_one),
        loss_selected=float(selected),
    )
