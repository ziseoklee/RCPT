from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from configs.config_sampler import ACEPlusSamplerConfig
from sampling.probability_path import MoEProbabilityPath
from sampling.sampler import MoEPDESampler


class _ConstantScheduler:
    def drift_coeff(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)

    def drift_divergence(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)

    def diffusion_coeff(self, t: torch.Tensor) -> torch.Tensor:
        return torch.full_like(t, 0.15)


class _LinearExpert:
    def __init__(self, dimension: int, velocity: float, score: float):
        self.velocity_scale = velocity
        self.score_scale = score
        self.reverse = False
        self.mask_list = [torch.ones(dimension, dtype=torch.bool)]

    def v(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.velocity_scale * x

    def v_from_score(self, t: torch.Tensor, x: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
        return self.velocity_scale * x

    def velocity_divergence_from_score_divergence(
        self, t: torch.Tensor, x: torch.Tensor, score_divergence: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        return x.new_full((x.shape[0], 1), self.velocity_scale * x.shape[1])

    def score_divergence_from_velocity_divergence(
        self, t: torch.Tensor, x: torch.Tensor, velocity_divergence: torch.Tensor
    ) -> torch.Tensor:
        return x.new_full((x.shape[0], 1), -self.score_scale * x.shape[1])

    def score(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return -self.score_scale * x


def _path() -> MoEProbabilityPath:
    dimension = 8
    mask = torch.ones(dimension, dtype=torch.bool)
    experts = [
        _LinearExpert(dimension, 0.25, 0.8),
        _LinearExpert(dimension, -0.10, 1.2),
        _LinearExpert(dimension, 0.15, 0.6),
        _LinearExpert(dimension, -0.05, 1.0),
    ]
    return MoEProbabilityPath(
        scheduler=_ConstantScheduler(),
        q_list=experts,
        mask_list=[mask] * 4,
        exponent_list=[
            lambda t: torch.ones_like(t),
            lambda t: 0.6 + 0.2 * t,
            lambda t: -0.3 * torch.ones_like(t),
            lambda t: 0.2 + 0.1 * t,
        ],
        sample_size=dimension,
    )


def _config(*, correction: bool, shadow: bool) -> ACEPlusSamplerConfig:
    return ACEPlusSamplerConfig(
        batch_size=8,
        device="cuda:0",
        seed=91,
        num_sampling_steps=4,
        ode_start_t=1.0,
        do_resample=False,
        apply_feynman_kac_correction=correction,
        ace_plus_fit_only=True,
        ace_plus_track_shadow_feynman_kac_weights=shadow,
        ace_plus_diagnostics=False,
    )


def test_shadow_weights_reuse_canonical_increment_and_do_not_change_states() -> None:
    prior = torch.zeros(8, 8, device="cuda:0")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        baseline = MoEPDESampler.sample(
            _path(), _config(correction=False, shadow=False), prior_sbdd=prior
        )
        shadow = MoEPDESampler.sample(
            _path(),
            _config(correction=False, shadow=True),
            prior_sbdd=prior,
            diagnostics_dir=root,
        )
        corrected = MoEPDESampler.sample(
            _path(), _config(correction=True, shadow=False), prior_sbdd=prior
        )

        # Shadow bookkeeping is observational: every propagated state, log-q,
        # ordinary Proposal-Only weight, and ancestry choice is unchanged.
        for index in (0, 1, 2, 3):
            torch.testing.assert_close(shadow[index], baseline[index])
        np.testing.assert_array_equal(shadow[4], baseline[4])
        torch.testing.assert_close(shadow[2], torch.zeros_like(shadow[2]))

        payload = torch.load(root / "shadow_feynman_kac_weights.pt", weights_only=False)
        # With fit-only Anchor dynamics and no resampling, corrected and shadow
        # paths consume the exact same canonical per-step FK increment.
        torch.testing.assert_close(
            payload["cumulative_log_weights"], corrected[2], rtol=1e-6, atol=1e-6
        )
        assert torch.any(payload["max_normalized_weight"] > 1.0 / 8.0 + 1e-6)
        assert torch.any(payload["ess"] < 8.0 - 1e-6)

        final_state = shadow[1][-1]
        uniform_mean = final_state.mean(dim=0)
        target_mean = (
            payload["normalized_weights"][-1, :, None] * final_state
        ).sum(dim=0)
        assert torch.linalg.vector_norm(target_mean - uniform_mean) > 1e-6
