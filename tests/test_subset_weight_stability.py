from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_ROOT = ROOT / "2d_synthetic"
if str(SYNTHETIC_ROOT) not in sys.path:
    sys.path.insert(0, str(SYNTHETIC_ROOT))

from ace_lib.ace_plus import normalized_subset_weights
from rcpt.controller import fit_weighted_vcg


def test_subset_log_softmax_survives_global_float32_underflow():
    log_weights = torch.full((10_000, 1), -1_000.0, dtype=torch.float32)
    log_weights[0] = 0.0
    fit_indices = torch.arange(1, 9)

    globally_normalized = torch.softmax(log_weights.reshape(-1), dim=0)
    assert float(globally_normalized[fit_indices].sum()) == 0.0

    subset_weights = normalized_subset_weights(log_weights, fit_indices)
    torch.testing.assert_close(
        subset_weights,
        torch.full((8, 1), 1.0 / 8.0, dtype=torch.float64),
    )

    features = torch.randn(8, 3, generator=torch.Generator().manual_seed(1))
    response = torch.randn(8, 1, generator=torch.Generator().manual_seed(2))
    fit = fit_weighted_vcg(features, response, subset_weights)
    assert torch.isfinite(fit.coefficients).all()
