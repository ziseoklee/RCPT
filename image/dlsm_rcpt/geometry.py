"""Probability-flow residual geometry for class-conditioned DLSM."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

Tensor = torch.Tensor


@dataclass(frozen=True)
class VESchedule:
    sigma_min: float = 0.01
    sigma_max: float = 50.0

    @classmethod
    def from_config(cls, config: object) -> "VESchedule":
        return cls(
            sigma_min=float(config.model.sigma_min),
            sigma_max=float(config.model.sigma_max),
        )

    @property
    def log_ratio(self) -> float:
        return math.log(self.sigma_max / self.sigma_min)

    def sigma(self, t: Tensor) -> Tensor:
        return self.sigma_min * torch.exp(t * self.log_ratio)

    def diffusion_squared(self, t: Tensor) -> Tensor:
        return 2.0 * self.log_ratio * self.sigma(t).square()

    def probability_flow_scale(self, t: Tensor) -> Tensor:
        return 0.5 * self.diffusion_squared(t)


@dataclass
class ResidualGeometry:
    anchor_response: Tensor
    stein_features: Tensor
    class_gradients: Tensor
    target_gradient: Tensor
    base_score: Tensor
    log_probabilities: Tensor
    laplacian_estimates: Tensor
    time_derivative: Tensor
    hutchinson_probe: Tensor


def rademacher_like(x: Tensor, *, seed: int) -> Tensor:
    generator = torch.Generator(device=x.device)
    generator.manual_seed(int(seed))
    return (
        torch.randint(
            0,
            2,
            x.shape,
            device=x.device,
            generator=generator,
            dtype=torch.int8,
        ).to(x.dtype)
        .mul_(2)
        .sub_(1)
    )


def _batched_class_gradients(log_probs: Tensor, x: Tensor) -> Tensor:
    """Return [classes,batch,C,H,W] without mixing independent samples."""
    classes = log_probs.shape[1]
    identity = torch.eye(
        classes, device=log_probs.device, dtype=log_probs.dtype
    )
    cotangents = identity[:, None, :].expand(
        classes, log_probs.shape[0], classes
    )
    return torch.autograd.grad(
        log_probs,
        x,
        grad_outputs=cotangents,
        is_grads_batched=True,
        create_graph=True,
        retain_graph=True,
    )[0]


def classifier_residual_geometry(
    *,
    classifier: torch.nn.Module,
    base_score: Tensor,
    x: Tensor,
    t: Tensor,
    target_class: int,
    schedule: VESchedule,
    class_power: float = 1.0,
    hutchinson_seed: int = 0,
    include_base_score_cross: bool = True,
) -> ResidualGeometry:
    """Compute the Anchor response and ten candidate Stein features.

    The target path is q_t(x) p_phi(c|x,t)^gamma.  In increasing generation
    time s=1-t, the classifier-guided probability-flow Anchor response is

        g_A = -partial_t h + a(t) s_q dot grad h
              + 0.5 a(t) [laplacian h + |grad h|^2],

    where h=gamma log p_phi(c|x,t).  Candidate field j is

        phi_j = 0.5 a(t) grad log p_phi(j|x,t),

    with affine response div(phi_j) + phi_j dot score_target.  Laplacians use
    one shared Rademacher Hutchinson probe.  The identical realized geometry is
    supplied to Anchor, VCG, and RCPT within each fitted cell.
    """
    if not 0 <= target_class < 10:
        raise ValueError("target_class must be in [0,9]")
    if x.ndim != 4 or t.shape != (x.shape[0],):
        raise ValueError("x must be [N,C,H,W] and t must be [N]")
    if base_score.shape != x.shape:
        raise ValueError("base_score must have the same shape as x")
    x_var = x.detach().requires_grad_(True)
    t_var = t.detach().requires_grad_(True)
    sigma = schedule.sigma(t_var)
    logits = classifier(x_var, sigma)
    log_probs = torch.log_softmax(logits, dim=-1)
    class_gradients = _batched_class_gradients(log_probs, x_var)

    target_log_prob = log_probs[:, target_class]
    time_derivative = torch.autograd.grad(
        target_log_prob.sum(),
        t_var,
        create_graph=False,
        retain_graph=True,
    )[0]
    probe = rademacher_like(x_var, seed=hutchinson_seed)
    directional = torch.sum(
        class_gradients * probe[None],
        dim=tuple(range(2, class_gradients.ndim)),
    )
    identity = torch.eye(
        directional.shape[0],
        device=x_var.device,
        dtype=x_var.dtype,
    )
    hvp = torch.autograd.grad(
        directional.sum(dim=1),
        x_var,
        grad_outputs=identity,
        is_grads_batched=True,
        create_graph=False,
        retain_graph=False,
    )[0]
    laplacians = torch.sum(
        hvp * probe[None], dim=tuple(range(2, hvp.ndim))
    )

    power = float(class_power)
    target_gradient = power * class_gradients[target_class]
    target_score = base_score.detach() + target_gradient.detach()
    scale = schedule.probability_flow_scale(t.detach())
    reduce_dims = tuple(range(2, class_gradients.ndim))
    gradient_dot_target = torch.sum(
        class_gradients.detach() * target_score[None],
        dim=reduce_dims,
    )
    stein_features = scale[:, None] * (
        laplacians.detach().transpose(0, 1)
        + gradient_dot_target.transpose(0, 1)
    )
    target_gradient_sq = torch.sum(
        target_gradient.detach().square(), dim=tuple(range(1, x.ndim))
    )
    base_cross = torch.sum(
        base_score.detach() * target_gradient.detach(),
        dim=tuple(range(1, x.ndim)),
    )
    anchor_response = (
        -power * time_derivative.detach()
        + (
            schedule.diffusion_squared(t.detach()) * base_cross
            if include_base_score_cross
            else torch.zeros_like(base_cross)
        )
        + scale
        * (
            power * laplacians[target_class].detach()
            + target_gradient_sq
        )
    )
    return ResidualGeometry(
        anchor_response=anchor_response,
        stein_features=stein_features,
        class_gradients=class_gradients.detach().transpose(0, 1),
        target_gradient=target_gradient.detach(),
        base_score=base_score.detach(),
        log_probabilities=log_probs.detach(),
        laplacian_estimates=laplacians.detach().transpose(0, 1),
        time_derivative=time_derivative.detach(),
        hutchinson_probe=probe.detach(),
    )


def classifier_residual_geometry_legacy(
    **kwargs,
) -> ResidualGeometry:
    """Reproduce the pre-audit CIFAR response used by archived PFO runs.

    This intentionally omits ``a(t) s_q dot grad h``.  It is retained only for
    provenance checks and must not be used for new fitting or risk evaluation.
    """
    return classifier_residual_geometry(
        **kwargs,
        include_base_score_cross=False,
    )


def classifier_reverse_sde_residual_geometry(
    *,
    classifier: torch.nn.Module,
    base_score: Tensor,
    x: Tensor,
    t: Tensor,
    target_class: int,
    schedule: VESchedule,
    class_power: float = 1.0,
    hutchinson_seed: int = 0,
) -> ResidualGeometry:
    """Return continuous FK geometry for the guided reverse VE SDE.

    Write ``q_t`` for the unconditional noised law, ``s_q=grad log q_t``,
    and ``h=gamma log p(c|x,t)``.  In increasing generation time ``tau=1-t``,
    the Anchor reverse SDE has drift ``a(t)(s_q+grad h)`` and diffusion
    ``sqrt(a(t))``.  Its unnormalised FK rate for ``q_t exp(h)`` is

        g_A = -partial_t h
              + a s_q dot grad h
              + 0.5 a (Delta h + |grad h|^2).

    The selectable physical drift fields remain the probability-flow-sized
    fields ``phi_j=0.5*a*grad log p(j|x,t)``.  This makes a frozen coefficient
    schedule represent the same additive drift in the PFO and reverse-SDE
    implementations.  Their response is the usual Stein contribution
    ``div(phi_j)+phi_j dot grad log(q_t exp(h))``.

    At unit target/guidance power the reverse-SDE and probability-flow
    generators have the same raw FK rate.  Archived PFO response reproduction
    is exposed separately through :func:`classifier_residual_geometry_legacy`.
    """
    geometry = classifier_residual_geometry(
        classifier=classifier,
        base_score=base_score,
        x=x,
        t=t,
        target_class=target_class,
        schedule=schedule,
        class_power=class_power,
        hutchinson_seed=hutchinson_seed,
    )
    # At unit target/guidance power the reverse-SDE and probability-flow
    # generators induce the same raw FK rate.  The common helper above already
    # contains the required base-score--classifier-gradient cross term.
    return geometry


def residual_at_alpha(
    geometry: ResidualGeometry,
    coefficients: Tensor,
    alpha: float | Tensor,
) -> Tensor:
    coefficients = coefficients.to(
        device=geometry.stein_features.device,
        dtype=geometry.stein_features.dtype,
    )
    return geometry.anchor_response + torch.as_tensor(
        alpha,
        device=coefficients.device,
        dtype=coefficients.dtype,
    ) * (geometry.stein_features @ coefficients)
