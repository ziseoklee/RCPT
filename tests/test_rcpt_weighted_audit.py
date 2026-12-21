from __future__ import annotations

import pytest
import torch

from rcpt.controller import (
    RCPTRiskCalibration,
    fit_weighted_vcg,
    weighted_deletion_loo_residuals,
)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("ridge", [0.0, 1e-8, 1e-4, 1e-2])
def test_batched_weighted_deletion_matches_literal_refits(seed: int, ridge: float):
    generator = torch.Generator().manual_seed(seed)
    n, m = 9, 4
    features = torch.randn(n, m, generator=generator, dtype=torch.float64)
    response = torch.randn(n, generator=generator, dtype=torch.float64)
    raw_weights = torch.rand(n, generator=generator, dtype=torch.float64).square()
    weights = raw_weights / raw_weights.sum()

    actual, _ = weighted_deletion_loo_residuals(
        features, response, weights, ridge=ridge
    )
    expected = []
    for held_out in range(n):
        keep = torch.arange(n) != held_out
        deletion_weights = weights[keep] / weights[keep].sum()
        deletion_fit = fit_weighted_vcg(
            features[keep], response[keep], deletion_weights, ridge=ridge
        )
        fitted_training_residual = (
            response[keep]
            + features[keep] @ deletion_fit.coefficients
        )
        intercept = torch.sum(deletion_weights * fitted_training_residual)
        expected.append(
            -(
                response[held_out]
                + features[held_out] @ deletion_fit.coefficients
                - intercept
            )
        )

    torch.testing.assert_close(
        actual, torch.stack(expected), rtol=2e-6, atol=2e-8
    )


def test_structured_alpha_uses_unclipped_ray_then_clips_coefficients():
    generator = torch.Generator().manual_seed(31)
    features = torch.randn(12, 3, generator=generator)
    response = torch.randn(12, generator=generator)
    weights = torch.softmax(torch.randn(12, generator=generator), dim=0)
    fit = fit_weighted_vcg(features, response, weights, ridge=1e-4)

    calibration = RCPTRiskCalibration(ridge=1e-4)
    unconstrained = calibration.apply(fit, coefficient_clip=None)
    clipped = calibration.apply(fit, coefficient_clip=1e-5)

    torch.testing.assert_close(clipped.alpha, unconstrained.alpha)
    torch.testing.assert_close(
        clipped.coefficients,
        (unconstrained.alpha * fit.coefficients).clamp(-1e-5, 1e-5),
    )
    assert clipped.clip_event
