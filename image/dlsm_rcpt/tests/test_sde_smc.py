from __future__ import annotations

import torch

from image.dlsm_rcpt.geometry import (
    VESchedule,
    classifier_reverse_sde_residual_geometry,
)
from image.dlsm_rcpt.sde_smc import (
    normalized_weights,
    systematic_resample,
    weight_diagnostics,
)


class ExactGaussianMixtureClassifier(torch.nn.Module):
    """Exact posterior logits for ten equally weighted 1-D Gaussian classes."""

    def __init__(self, schedule: VESchedule, base_variance: float = 0.4):
        super().__init__()
        self.schedule = schedule
        self.base_variance = base_variance
        self.register_buffer("means", torch.linspace(-1.2, 1.2, 10))

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        value = x.reshape(len(x), -1)[:, 0]
        variance = self.base_variance + sigma.square()
        return -0.5 * (value[:, None] - self.means[None]) ** 2 / variance[:, None]

    def marginal_score(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        value = x.reshape(len(x), -1)[:, 0]
        sigma = self.schedule.sigma(t)
        variance = self.base_variance + sigma.square()
        logits = self.forward(x, sigma)
        posterior = torch.softmax(logits, dim=-1)
        component_scores = -(
            value[:, None] - self.means[None]
        ) / variance[:, None]
        score = torch.sum(posterior * component_scores, dim=-1)
        return score.reshape_as(x)


def test_exact_conditional_reverse_sde_has_zero_fk_rate() -> None:
    schedule = VESchedule(sigma_min=0.1, sigma_max=2.0)
    classifier = ExactGaussianMixtureClassifier(schedule).to(torch.float64)
    x = torch.tensor(
        [[[[-1.0]]], [[[-0.2]]], [[[0.4]]], [[[1.1]]]],
        dtype=torch.float64,
    )
    t = torch.tensor([0.12, 0.31, 0.62, 0.87], dtype=torch.float64)
    geometry = classifier_reverse_sde_residual_geometry(
        classifier=classifier,
        base_score=classifier.marginal_score(x, t),
        x=x,
        t=t,
        target_class=3,
        schedule=schedule,
        hutchinson_seed=7,
    )
    torch.testing.assert_close(
        geometry.anchor_response,
        torch.zeros_like(geometry.anchor_response),
        rtol=2e-8,
        atol=2e-8,
    )


def test_weight_normalization_and_systematic_resampling() -> None:
    log_weights = torch.log(torch.tensor([0.1, 0.2, 0.3, 0.4]))
    weights = normalized_weights(log_weights)
    torch.testing.assert_close(weights.sum(), torch.tensor(1.0, dtype=torch.float64))
    diagnostics = weight_diagnostics(log_weights)
    assert 1.0 <= diagnostics["ess"] <= 4.0
    first = systematic_resample(weights, seed=17)
    second = systematic_resample(weights, seed=17)
    torch.testing.assert_close(first, second)
    assert first.shape == (4,)
    assert int(first.min()) >= 0 and int(first.max()) < 4
