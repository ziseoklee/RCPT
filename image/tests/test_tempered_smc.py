import unittest

import torch

from tempered_smc import (
    effective_sample_size,
    largest_ess_safe_fraction,
    systematic_resample,
)


class TemperedSMCTest(unittest.TestCase):
    def test_fraction_holds_requested_ess(self) -> None:
        logw = torch.zeros(8)
        increment = torch.tensor([20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        fraction = largest_ess_safe_fraction(
            logw, increment, remaining=1.0, target_ess=5.6
        )
        self.assertGreater(fraction, 0.0)
        self.assertLess(fraction, 1.0)
        self.assertGreaterEqual(
            float(effective_sample_size(logw + fraction * increment)), 5.6 - 1e-5
        )

    def test_full_fraction_when_safe(self) -> None:
        fraction = largest_ess_safe_fraction(
            torch.zeros(8),
            torch.linspace(-0.01, 0.01, 8),
            remaining=1.0,
            target_ess=5.6,
        )
        self.assertEqual(fraction, 1.0)

    def test_systematic_uniform_preserves_every_particle(self) -> None:
        indices = systematic_resample(
            torch.ones(8), torch.Generator().manual_seed(4)
        )
        self.assertEqual(torch.unique(indices).numel(), 8)


if __name__ == "__main__":
    unittest.main()
