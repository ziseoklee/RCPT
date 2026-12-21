"""Historical PC terminal potential, kept for revised-main protocol matching.

This uses log(softmax + 1e-8), not the stable-log-softmax field used
by the PF fitting helper.
"""
from __future__ import annotations
import torch
from .geometry import VESchedule


def controlled_score(
    *, models, x: torch.Tensor, t: torch.Tensor, target_class: int,
    coefficients: torch.Tensor, anchor_scale: float, schedule: VESchedule,
) -> torch.Tensor:
    with torch.enable_grad():
        x_var = x.detach().requires_grad_(True)
        sigma = schedule.sigma_min * (schedule.sigma_max / schedule.sigma_min) ** t
        probabilities = torch.softmax(models.classifier(x_var, sigma), dim=-1)
        log_probabilities = torch.log(probabilities + 1e-8)
        coefficient = coefficients.to(device=x.device, dtype=x.dtype)
        potential = float(anchor_scale) * log_probabilities[:, target_class]
        if bool(torch.count_nonzero(coefficient) != 0):
            potential = potential + log_probabilities @ coefficient
        classifier_gradient = torch.autograd.grad(potential.sum(), x_var)[0]
    with torch.no_grad():
        base_score = models.score(x.detach(), sigma)
    return base_score + classifier_gradient.detach()
