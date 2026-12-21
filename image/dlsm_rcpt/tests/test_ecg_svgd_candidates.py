from __future__ import annotations

import torch

from image.dlsm_rcpt.ecg_svgd_candidates import (
    ImageSVGDCandidate,
    direct_loo_ecg_alpha,
    fit_image_ecg,
    split_scalar_alpha,
)


def test_image_svgd_divergence_matches_autodiff() -> None:
    torch.manual_seed(7)
    centers = torch.randn(5, 2, 2, dtype=torch.float64)
    scores = torch.randn_like(centers)
    candidate = ImageSVGDCandidate.fit(centers, scores)
    x = torch.randn(3, 2, 2, dtype=torch.float64, requires_grad=True)
    flat_field = candidate.flat_field(x)
    trace = torch.zeros(x.shape[0], dtype=torch.float64)
    for coordinate in range(flat_field.shape[1]):
        derivative = torch.autograd.grad(
            flat_field[:, coordinate].sum(), x, retain_graph=True
        )[0].reshape(x.shape[0], -1)[:, coordinate]
        trace += derivative
    assert torch.allclose(candidate.divergence(x), trace, atol=1e-8, rtol=1e-7)


def test_split_scalar_is_no_worse_than_endpoints() -> None:
    response = torch.tensor([2.0, -1.0, 0.5, -0.5], dtype=torch.float64)
    contribution = torch.tensor([-1.0, 0.2, -0.4, 0.3], dtype=torch.float64)
    weights = torch.full((4,), .25, dtype=torch.float64)
    alpha = split_scalar_alpha(response, contribution, weights)
    centered_response = response - response.mean()
    centered_contribution = contribution - contribution.mean()
    selected = torch.mean((centered_response + alpha * centered_contribution) ** 2)
    endpoint0 = torch.mean(centered_response**2)
    endpoint1 = torch.mean((centered_response + centered_contribution) ** 2)
    assert 0 <= alpha <= 1
    assert selected <= min(endpoint0, endpoint1) + 1e-12


def test_ecg_fit_and_direct_loo_are_finite() -> None:
    torch.manual_seed(11)
    n, classes, dimension = 8, 3, 5
    response = torch.randn(n, dtype=torch.float64)
    values = torch.randn(n, classes, dtype=torch.float64)
    gradients = torch.randn(n, classes, dimension, dtype=torch.float64)
    features = torch.randn(n, classes, dtype=torch.float64)
    weights = torch.full((n,), 1.0 / n, dtype=torch.float64)
    coefficients = fit_image_ecg(
        anchor_response=response,
        log_probabilities=values,
        class_gradients=gradients,
        probability_flow_scale=.7,
        weights=weights,
        ridge=1e-4,
    )
    alpha, diagnostics = direct_loo_ecg_alpha(
        anchor_response=response,
        stein_features=features,
        log_probabilities=values,
        class_gradients=gradients,
        probability_flow_scale=.7,
        weights=weights,
        ridge=1e-4,
    )
    assert torch.isfinite(coefficients).all()
    assert 0 <= alpha <= 1
    assert diagnostics["loo_loss_selected"] <= diagnostics["loo_loss_alpha0"] + 1e-12
    assert diagnostics["loo_loss_selected"] <= diagnostics["loo_loss_alpha1"] + 1e-12
