"""Executable Reward-SMC ECG runner with ECG-specific acceptance semantics."""

from __future__ import annotations

import torch

import run_reward_tilted_ecg_multi as ecg
import run_reward_tilted_rcpt_pilot as pilot
from rcpt.controller import ControlDecision, weighted_residual_variance


class ECGController:
    """Deploy the finite ECG/Ritz solution without imposing VCG improvement.

    The common NoCalibration controller includes a safeguard requiring every
    candidate to reduce the empirical VCG residual.  That safeguard is correct
    for VCG but would redefine ECG, whose Ritz objective is different.  ECG
    retains coefficient clipping and strict finite-value checks here.
    """

    def __init__(self, *, residual_tolerance: float = 1e-8):
        self.residual_tolerance = residual_tolerance

    def apply(self, fit, *, coefficient_clip=None):
        coefficient = fit.coefficients
        clipped = False
        if coefficient_clip is not None:
            clipped_coefficient = coefficient.clamp(
                -float(coefficient_clip), float(coefficient_clip)
            )
            clipped = bool(torch.any(clipped_coefficient != coefficient).item())
            coefficient = clipped_coefficient
        if not torch.isfinite(coefficient).all():
            raise FloatingPointError("ECG produced nonfinite deployment coefficients")
        selected = weighted_residual_variance(
            fit.centered_response,
            fit.centered_features,
            coefficient,
            fit.normalized_weights,
        )
        if not torch.isfinite(selected):
            raise FloatingPointError("ECG produced a nonfinite residual diagnostic")
        zero = fit.anchor_residual.new_zeros(())
        one = fit.anchor_residual.new_ones(())
        n_eff = 1.0 / torch.sum(fit.normalized_weights.square())
        return ControlDecision(
            coefficients=coefficient,
            alpha=one,
            H_hat=fit.anchor_residual - selected,
            P_hat=zero,
            empirical_gain=coefficient @ fit.covariance @ coefficient,
            loo_residual=selected,
            effective_rank=fit.effective_rank,
            regression_effective_count=n_eff,
            max_leverage=zero,
            anchor_residual=fit.anchor_residual,
            selected_training_residual=selected,
            coefficient_norm=torch.linalg.vector_norm(coefficient),
            clip_event=clipped,
            fallback_event=False,
            solve_status=fit.solve_status,
            loo_method="ecg_ritz",
        )


def run(args):
    pilot.NoCalibration = ECGController
    pilot.sample_multi_reward_arm.__globals__["NoCalibration"] = ECGController
    return ecg.run(args)


if __name__ == "__main__":
    run(ecg.build_parser().parse_args())
