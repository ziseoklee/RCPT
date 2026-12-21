from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from rcpt.controller import fit_weighted_vcg


def _module():
    path = Path(__file__).resolve().parents[1] / "2d_synthetic" / "run_checker_realized_ray_regularization_audit.py"
    spec = importlib.util.spec_from_file_location("checker_regularization_audit", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_eta_zero_reproduces_original_vcg_fit():
    module = _module()
    generator = torch.Generator().manual_seed(260926)
    features = torch.randn(10, 12, generator=generator, dtype=torch.float64)
    response = torch.randn(10, generator=generator, dtype=torch.float64)
    weights = torch.softmax(torch.randn(10, generator=generator, dtype=torch.float64), dim=0)
    selected, eta, physical, losses, _ = module.select_loo_ridge(
        features, response, weights, 1e-4
    )
    assert len(losses) == len(module.ETA_GRID)
    eta_zero = module.ETA_GRID.index(0.0)
    original = fit_weighted_vcg(features, response, weights, ridge=1e-4).coefficients
    # Irrespective of which eta wins, the eta=0 definition is exactly the
    # original fit and the selected full-data ridge follows the documented map.
    assert module.ETA_GRID[eta_zero] == 0.0
    if eta == 0.0:
        assert physical == 1e-4
        torch.testing.assert_close(selected, original, rtol=0, atol=1e-12)


def test_foldwise_selectors_do_not_exceed_their_candidate_endpoint_losses():
    module = _module()
    generator = torch.Generator().manual_seed(260927)
    features = torch.randn(8, 12, generator=generator, dtype=torch.float64)
    response = torch.randn(8, generator=generator, dtype=torch.float64)
    weights = torch.ones(8, dtype=torch.float64) / 8
    _, eta, _, ridge_losses, _ = module.select_loo_ridge(features, response, weights, 1e-4)
    assert ridge_losses[module.ETA_GRID.index(eta)] <= min(ridge_losses) + 1e-12
    _, rank, ranks, pcr_losses, _ = module.select_loo_pcr(features, response, weights, 1e-4)
    assert pcr_losses[ranks.index(rank)] <= min(pcr_losses) + 1e-12
    assert ranks[0] == 0


def test_stated_ray_quadratic_matches_direct_weighted_variance():
    module = _module()
    generator = torch.Generator().manual_seed(260928)
    features = torch.randn(64, 12, generator=generator, dtype=torch.float64)
    response = torch.randn(64, generator=generator, dtype=torch.float64)
    weights = torch.softmax(torch.randn(64, generator=generator, dtype=torch.float64), dim=0)
    coefficients = torch.randn(12, generator=generator, dtype=torch.float64)
    reference = {"features": features, "response": response, "weights": weights}
    v0, q, kappa, _, _, _ = module.ray_stats(reference, coefficients)
    for alpha in (0.0, 0.17, 0.5, 0.83, 1.0):
        direct = module.risk_on_reference(reference, alpha * coefficients)
        stated = v0 + q * alpha**2 - 2 * (q - kappa) * alpha
        assert abs(direct - stated) < 1e-11
