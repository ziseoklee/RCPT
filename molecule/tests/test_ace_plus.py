from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

SRC_ROOT = Path(__file__).parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from configs.config_sampler import ACEPlusSamplerConfig, ACESamplerConfig  # noqa: E402
from sampling.ace_plus import build_molecule_basis  # noqa: E402
from sampling.probability_path import (  # noqa: E402
    MoEProbabilityPath,
    ProbabilityPath,
    divergence_hutchinson,
    estimate_velocity_trick_divergence,
)
from sampling.sampler import (  # noqa: E402
    ACEPlusDivergenceCache,
    MoEPDESampler,
    VelocityTrickHistory,
)
from sampling.resampling_diagnostics import (  # noqa: E402
    aggregate_resampling_logs,
    resampling_checkpoint_met,
    resampling_criterion_met,
)
from sampling.scheduler import EDMScheduler  # noqa: E402


class _ConstantScheduler:
    def drift_coeff(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)

    def drift_divergence(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)

    def diffusion_coeff(self, t: torch.Tensor) -> torch.Tensor:
        return torch.full_like(t, 0.15)


class _LinearExpertPath:
    def __init__(self, data_dim: int, velocity_scale: float, score_scale: float):
        self.velocity_scale = velocity_scale
        self.score_scale = score_scale
        self.reverse = False
        self.mask_list = [torch.ones(data_dim, dtype=torch.bool)]

    def v(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.velocity_scale * x

    def v_from_score(self, t: torch.Tensor, x: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
        return self.velocity_scale * x

    def velocity_divergence_from_score_divergence(
        self,
        t: torch.Tensor,
        x: torch.Tensor,
        score_divergence: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return x.new_full((x.shape[0], 1), self.velocity_scale * x.shape[1])

    def score_divergence_from_velocity_divergence(
        self,
        t: torch.Tensor,
        x: torch.Tensor,
        velocity_divergence: torch.Tensor,
    ) -> torch.Tensor:
        return x.new_full((x.shape[0], 1), -self.score_scale * x.shape[1])

    def score(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return -self.score_scale * x


class _CountingLinearPath(_LinearExpertPath):
    def __init__(self, data_dim: int):
        super().__init__(data_dim, velocity_scale=0.25, score_scale=0.5)
        self.score_calls = 0
        self.v_calls = 0

    def v(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        self.v_calls += 1
        return self.v_from_score(t, x, self.score(t, x))

    def score(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        self.score_calls += 1
        return super().score(t, x)


def _make_path() -> MoEProbabilityPath:
    data_dim = 8
    mask = torch.ones(data_dim, dtype=torch.bool)
    experts = [
        _LinearExpertPath(data_dim, 0.25, 0.8),
        _LinearExpertPath(data_dim, -0.10, 1.2),
        _LinearExpertPath(data_dim, 0.15, 0.6),
        _LinearExpertPath(data_dim, -0.05, 1.0),
    ]
    return MoEProbabilityPath(
        scheduler=_ConstantScheduler(),
        q_list=experts,
        mask_list=[mask, mask, mask, mask],
        exponent_list=[
            lambda t: torch.ones_like(t),
            lambda t: 0.6 + 0.2 * t,
            lambda t: -0.3 * torch.ones_like(t),
            lambda t: 0.2 + 0.1 * t,
        ],
        sample_size=data_dim,
    )


class ACEPlusSmokeTest(unittest.TestCase):
    def test_relative_logq_legendre_basis_has_twelve_exact_fields(self) -> None:
        batch, experts, data_dim = 3, 4, 5
        x = torch.randn(batch, data_dim, dtype=torch.float64, requires_grad=True)
        velocity_scales = torch.tensor(
            [0.2, -0.1, 0.35, -0.25], dtype=x.dtype
        )
        score_scales = torch.tensor(
            [0.7, 1.1, 0.5, 1.4], dtype=x.dtype
        )
        velocities = x[:, None, :] * velocity_scales[None, :, None]
        velocity_divergences = (
            velocity_scales[None, :, None]
            .expand(batch, -1, -1)
            * data_dim
        )
        scores = -x[:, None, :] * score_scales[None, :, None]
        score_divergences = (
            -score_scales[None, :, None]
            .expand(batch, -1, -1)
            * data_dim
        )
        logq = (
            -0.5
            * x.square().sum(dim=1, keepdim=True)
            * score_scales[None, :]
        )
        basis = build_molecule_basis(
            "component_relative_logq_legendre3",
            x=x,
            expert_velocities=velocities,
            expert_velocity_divergences=velocity_divergences,
            anchor_velocity=velocities.mean(dim=1),
            anchor_divergence=velocity_divergences.mean(dim=1),
            expert_scores=scores,
            expert_score_divergences=score_divergences,
            expert_log_densities=logq,
        )
        self.assertEqual(len(basis.names), 12)
        self.assertEqual(tuple(basis.velocities.shape), (batch, 12, data_dim))
        for particle in range(batch):
            for field in range(12):
                diagonal = []
                for coordinate in range(data_dim):
                    gradient = torch.autograd.grad(
                        basis.velocities[particle, field, coordinate],
                        x,
                        retain_graph=True,
                    )[0]
                    diagonal.append(gradient[particle, coordinate])
                expected = torch.stack(diagonal).sum()
                torch.testing.assert_close(
                    basis.divergences[particle, field, 0], expected
                )

    def test_interval_hutchinson_refreshes_on_schedule_and_runs_finite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            diagnostics_path = Path(tmpdir) / "ace_plus_diagnostics.csv"
            config = ACEPlusSamplerConfig(
                batch_size=6,
                device="cpu",
                seed=37,
                num_sampling_steps=5,
                ode_start_t=1.0,
                resampling_strategy="ess_threshold",
                resampling_ess_threshold=0.7,
                divergence_method="hutchinson",
                ace_plus_divergence_interval=2,
                ace_plus_save_diagnostics=str(diagnostics_path),
            )
            path = _make_path()
            prior_sbdd = torch.zeros(config.batch_size, path.sample_size)
            output = MoEPDESampler.sample(path, config, prior_sbdd=prior_sbdd)
            self.assertTrue(torch.isfinite(output[0]).all())

            with diagnostics_path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(row["divergence_refreshed"]) for row in rows], [1, 0, 1, 0, 1])
            self.assertTrue(all(int(row["ace_plus_divergence_interval"]) == 2 for row in rows))
            summary = json.loads(diagnostics_path.with_name("ace_plus_summary.json").read_text())
            self.assertEqual(summary["ace_plus_divergence_interval"], 2)
            self.assertEqual(summary["number_of_divergence_refresh_steps"], 3)

    def test_interval_divergence_cache_follows_resampling_ancestry(self) -> None:
        cache = ACEPlusDivergenceCache(
            div_velocity=torch.arange(12, dtype=torch.float32).reshape(4, 3, 1),
            div_score=torch.arange(12, 24, dtype=torch.float32).reshape(4, 3, 1),
        )
        ancestry = np.array([3, 1, 1, 0])
        expected_velocity = cache.div_velocity[ancestry]
        expected_score = cache.div_score[ancestry]
        cache.resample(ancestry)
        torch.testing.assert_close(cache.div_velocity, expected_velocity)
        torch.testing.assert_close(cache.div_score, expected_score)

    def test_resampling_trigger_preserves_fixed_interval_and_supports_ess_threshold(self) -> None:
        fixed_events = [
            resampling_criterion_met(
                strategy="fixed_interval",
                step=step,
                step_interval=2,
                ess=5.0,
                batch_size=5,
                ess_threshold=0.7,
            )
            for step in range(5)
        ]
        self.assertEqual(fixed_events, [True, False, True, False, True])
        self.assertFalse(
            resampling_criterion_met(
                strategy="ess_threshold",
                step=3,
                step_interval=2,
                ess=3.5,
                batch_size=5,
                ess_threshold=0.7,
            )
        )
        self.assertTrue(
            resampling_criterion_met(
                strategy="ess_threshold",
                step=3,
                step_interval=2,
                ess=3.49,
                batch_size=5,
                ess_threshold=0.7,
            )
        )
        periodic_checkpoints = [
            resampling_checkpoint_met(
                strategy="ess_threshold_interval",
                step=step,
                step_interval=2,
            )
            for step in range(5)
        ]
        self.assertEqual(periodic_checkpoints, [False, True, False, True, False])
        self.assertFalse(
            resampling_criterion_met(
                strategy="ess_threshold_interval",
                step=0,
                step_interval=2,
                ess=1.0,
                batch_size=5,
                ess_threshold=0.7,
            )
        )
        self.assertTrue(
            resampling_criterion_met(
                strategy="ess_threshold_interval",
                step=1,
                step_interval=2,
                ess=3.49,
                batch_size=5,
                ess_threshold=0.7,
            )
        )

    def test_resampling_event_log_is_written_for_vanilla_ace_and_aggregates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            diagnostics_dir = Path(tmpdir) / "inference" / "3" / "trial_000_diagnostics"
            config = ACESamplerConfig(
                batch_size=4,
                device="cpu",
                seed=29,
                num_sampling_steps=4,
                ode_start_t=0.75,
                dlogq_calc_interval=1,
                resampling_strategy="ess_threshold",
                resampling_ess_threshold=0.7,
                resampling_diagnostics=True,
            )
            path = _make_path()
            prior_sbdd = torch.zeros(config.batch_size, path.sample_size)
            MoEPDESampler.sample(path, config, prior_sbdd=prior_sbdd, diagnostics_dir=diagnostics_dir)

            event_path = diagnostics_dir / "resampling_events.csv"
            self.assertTrue(event_path.exists())
            with event_path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), config.num_sampling_steps)
            self.assertEqual(rows[-1]["phase"], "ode")
            self.assertTrue(all(row["resampling_strategy"] == "ess_threshold" for row in rows))

            summary = aggregate_resampling_logs([event_path], Path(tmpdir) / "run")
            self.assertEqual(summary["num_condition_trials"], 1)
            self.assertTrue((Path(tmpdir) / "run" / "resampling_events.csv").exists())
            self.assertTrue((Path(tmpdir) / "run" / "resampling_summary.json").exists())

    def test_fixed_interval_logging_does_not_change_sampler_trajectory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            common = dict(
                batch_size=5,
                device="cpu",
                seed=31,
                num_sampling_steps=5,
                ode_start_t=1.0,
                dlogq_calc_interval=1,
                resampling_strategy="fixed_interval",
                resampling_step_interval=2,
            )
            baseline_config = ACESamplerConfig(**common, resampling_diagnostics=False)
            logged_config = ACESamplerConfig(**common, resampling_diagnostics=True)
            path = _make_path()
            prior_sbdd = torch.zeros(baseline_config.batch_size, path.sample_size)

            baseline = MoEPDESampler.sample(path, baseline_config, prior_sbdd=prior_sbdd)
            logged = MoEPDESampler.sample(
                _make_path(),
                logged_config,
                prior_sbdd=prior_sbdd,
                diagnostics_dir=Path(tmpdir),
            )
            for baseline_tensor, logged_tensor in zip(baseline[:4], logged[:4]):
                torch.testing.assert_close(baseline_tensor, logged_tensor)
            np.testing.assert_array_equal(baseline[4], logged[4])

            with (Path(tmpdir) / "resampling_events.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(row["resampled"]) for row in rows], [1, 0, 1, 0, 1])

    def test_velocity_trick_formula_and_warm_start(self) -> None:
        previous_velocity = torch.tensor(
            [
                [[1.0, 2.0], [0.0, 1.0]],
                [[-1.0, 0.5], [2.0, -2.0]],
            ]
        )
        current_velocity = previous_velocity + torch.tensor(
            [
                [[0.5, -1.0], [2.0, 0.5]],
                [[1.0, 2.0], [-0.5, 1.5]],
            ]
        )
        noise = torch.tensor([[1.0, -2.0], [0.5, 1.0]])
        sigma = torch.tensor([[2.0], [0.5]])
        dt = 0.25

        estimate, warm_start = estimate_velocity_trick_divergence(
            current_velocity,
            previous_expert_velocity=previous_velocity,
            previous_noise=noise,
            previous_sigma=sigma,
            dt=dt,
        )
        expected = torch.einsum("bd,bed->be", noise, current_velocity - previous_velocity)
        expected = expected[:, :, None] / (sigma[:, None] * np.sqrt(dt))
        torch.testing.assert_close(estimate, expected)
        self.assertEqual(warm_start.item(), 0.0)

        initial, warm_start = estimate_velocity_trick_divergence(
            current_velocity,
            previous_expert_velocity=None,
            previous_noise=None,
            previous_sigma=None,
            dt=dt,
        )
        torch.testing.assert_close(initial, torch.zeros_like(initial))
        self.assertEqual(warm_start.item(), 1.0)

    def test_velocity_and_divergence_reuse_matches_direct_evaluation(self) -> None:
        scheduler = EDMScheduler(num_discretization_steps=100)
        path = ProbabilityPath(scheduler, lambda t, x: -0.4 * x + 0.03 * torch.sin(x), reverse=True)
        x = torch.randn(5, 8)
        t = torch.full((5, 1), 0.25)
        score = path.score(t, x).clamp(-20.0, 20.0)

        torch.testing.assert_close(path.v_from_score(t, x, score), path.v(t, x))

        score_generator = torch.Generator().manual_seed(19)
        velocity_generator = torch.Generator().manual_seed(19)
        score_divergence = divergence_hutchinson(
            lambda curr_t, curr_x: path.score(curr_t, curr_x).clamp(-20.0, 20.0),
            t,
            x,
            generator=score_generator,
            jitter=0.0,
        )
        reused = path.velocity_divergence_from_score_divergence(t, x, score_divergence)
        direct = divergence_hutchinson(path.v, t, x, generator=velocity_generator, jitter=0.0)
        torch.testing.assert_close(reused, direct)

    def test_single_step_evaluates_each_expert_score_once(self) -> None:
        data_dim = 8
        expert = _CountingLinearPath(data_dim)
        path = MoEProbabilityPath(
            scheduler=_ConstantScheduler(),
            q_list=[expert],
            mask_list=[torch.ones(data_dim, dtype=torch.bool)],
            exponent_list=[lambda t: torch.ones_like(t)],
            sample_size=data_dim,
        )
        config = ACEPlusSamplerConfig(
            batch_size=5,
            device="cpu",
            seed=7,
            num_sampling_steps=2,
            ode_start_t=1.0,
            ace_plus_diagnostics=False,
        )
        generator = torch.Generator(device="cpu").manual_seed(config.seed)
        x = torch.randn(config.batch_size, data_dim, generator=generator)
        logq = torch.zeros(config.batch_size, 1, 1)
        logweight = torch.zeros(config.batch_size)

        MoEPDESampler._ace_plus_sde_step(
            moe_probability_path=path,
            sampler_cfg=config,
            step=0,
            t=torch.full((config.batch_size, 1), 0.25),
            dt=0.5,
            x=x,
            logq_tensor=logq,
            logweight_tensor=logweight,
            generator=generator,
        )
        self.assertEqual(expert.score_calls, 1)
        self.assertEqual(expert.v_calls, 0)

    def test_legacy_ace_reuses_one_score_forward_for_velocity_and_score(self) -> None:
        data_dim = 8
        expert = _CountingLinearPath(data_dim)
        path = MoEProbabilityPath(
            scheduler=_ConstantScheduler(),
            q_list=[expert],
            mask_list=[torch.ones(data_dim, dtype=torch.bool)],
            exponent_list=[lambda t: torch.ones_like(t)],
            sample_size=data_dim,
        )
        batch_size = 5
        t = torch.full((batch_size, 1), 0.25)
        x = torch.randn(batch_size, data_dim)
        zero_divergence = torch.zeros(batch_size, 1, 1)

        path.drift_coeff(t, x)
        path.get_dlog_weight(t, x, use_logq=True, logq_tensor=torch.zeros(batch_size, 1, 1))
        path.get_dlogq(t, x, div_v=zero_divergence, div_s=zero_divergence)

        self.assertEqual(expert.score_calls, 1)
        self.assertEqual(expert.v_calls, 0)

    def test_shared_field_cache_preserves_legacy_drift_value(self) -> None:
        data_dim = 8
        mask = torch.ones(data_dim, dtype=torch.bool)
        expert = _LinearExpertPath(data_dim, velocity_scale=0.25, score_scale=0.5)
        path = MoEProbabilityPath(
            scheduler=_ConstantScheduler(),
            q_list=[expert],
            mask_list=[mask],
            exponent_list=[lambda t: torch.ones_like(t)],
            sample_size=data_dim,
        )
        t = torch.full((5, 1), 0.25)
        x = torch.randn(5, data_dim)
        expected_score = expert.score(t, x)
        expected_velocity = expert.v(t, x)
        expected_drift = expected_velocity + 0.5 * path.sigma(t).square() * expected_score

        torch.testing.assert_close(path.drift_coeff(t, x), expected_drift)

    def test_sampler_runs_writes_diagnostics_and_reduces_same_particle_variance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            diagnostics_path = Path(tmpdir) / "ace_plus_diagnostics.csv"
            config = ACEPlusSamplerConfig(
                batch_size=8,
                device="cpu",
                seed=7,
                num_sampling_steps=4,
                ode_start_t=1.0,
                resampling_step_interval=1,
                ace_plus_ridge=1e-4,
                ace_plus_num_hutchinson=1,
                ace_plus_save_diagnostics=str(diagnostics_path),
            )
            prior_sbdd = torch.zeros(config.batch_size, _make_path().sample_size)
            with torch.no_grad():
                output = MoEPDESampler.sample(_make_path(), config, prior_sbdd=prior_sbdd)

            samples, _, _, logq_trajectory, choices = output
            self.assertTrue(torch.isfinite(samples).all())
            self.assertTrue(torch.isfinite(logq_trajectory).all())
            self.assertEqual(choices.shape, (config.num_sampling_steps, config.batch_size))
            self.assertTrue(diagnostics_path.exists())

            with diagnostics_path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), config.num_sampling_steps)
            for row in rows:
                var_anchor = float(row["var_anchor"])
                var_selected = float(row["var_selected"])
                tolerance = 1e-5 * max(1.0, abs(var_anchor))
                self.assertLessEqual(var_selected, var_anchor + tolerance)
                self.assertTrue(np.isfinite(float(row["lambda_norm"])))

            summary = json.loads(diagnostics_path.with_name("ace_plus_summary.json").read_text())
            self.assertEqual(summary["method"], "VCG-SMC")
            self.assertEqual(summary["number_of_resampling_steps"], config.num_sampling_steps)

    def test_rank_restricted_rcpt_writes_finite_gain_and_rank(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            diagnostics_path = Path(tmpdir) / "ace_plus_diagnostics.csv"
            config = ACEPlusSamplerConfig(
                batch_size=8,
                device="cpu",
                seed=71,
                num_sampling_steps=3,
                ode_start_t=1.0,
                resampling_strategy="ess_threshold",
                risk_controller="rcpt",
                ace_plus_max_rank=2,
                ace_plus_penalty_scale=0.5,
                ace_plus_save_diagnostics=str(diagnostics_path),
            )
            prior_sbdd = torch.zeros(config.batch_size, _make_path().sample_size)
            output = MoEPDESampler.sample(
                _make_path(), config, prior_sbdd=prior_sbdd
            )
            self.assertTrue(torch.isfinite(output[0]).all())
            with diagnostics_path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertTrue(np.isfinite(float(row["empirical_gain"])))
                self.assertLessEqual(float(row["effective_rank"]), 2.0 + 1e-6)
                self.assertGreaterEqual(float(row["alpha"]), 0.0)
                self.assertLessEqual(float(row["alpha"]), 1.0)

    def test_velocity_trick_ace_plus_is_backward_free(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            diagnostics_path = Path(tmpdir) / "ace_plus_diagnostics.csv"
            config = ACEPlusSamplerConfig(
                batch_size=8,
                device="cpu",
                seed=11,
                num_sampling_steps=4,
                ode_start_t=1.0,
                resampling_step_interval=1,
                divergence_method="velocitytrick",
                ace_plus_save_diagnostics=str(diagnostics_path),
            )
            prior_sbdd = torch.zeros(config.batch_size, _make_path().sample_size)
            with patch("torch.autograd.grad", side_effect=AssertionError("unexpected backward divergence")):
                output = MoEPDESampler.sample(_make_path(), config, prior_sbdd=prior_sbdd)
            self.assertTrue(torch.isfinite(output[0]).all())

            with diagnostics_path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(row["velocity_trick_warm_start"]) for row in rows], [1, 0, 0, 0])
            self.assertTrue(all(row["divergence_method"] == "velocitytrick" for row in rows))

    def test_divergence_comparison_writes_errors_without_changing_trajectory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            diagnostics_path = Path(tmpdir) / "ace_plus_diagnostics.csv"
            common = dict(
                batch_size=6,
                device="cpu",
                seed=17,
                num_sampling_steps=4,
                ode_start_t=1.0,
                resampling_step_interval=1,
                divergence_method="velocitytrick",
            )
            baseline_config = ACEPlusSamplerConfig(**common, ace_plus_diagnostics=False)
            diagnostic_config = ACEPlusSamplerConfig(
                **common,
                ace_plus_compare_divergence=True,
                ace_plus_save_diagnostics=str(diagnostics_path),
            )
            prior_sbdd = torch.zeros(baseline_config.batch_size, _make_path().sample_size)

            baseline = MoEPDESampler.sample(_make_path(), baseline_config, prior_sbdd=prior_sbdd)
            diagnostic = MoEPDESampler.sample(_make_path(), diagnostic_config, prior_sbdd=prior_sbdd)
            for baseline_tensor, diagnostic_tensor in zip(baseline[:4], diagnostic[:4]):
                torch.testing.assert_close(baseline_tensor, diagnostic_tensor)
            np.testing.assert_array_equal(baseline[4], diagnostic[4])

            with diagnostics_path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(row["divergence_error_valid"]) for row in rows], [0, 1, 1, 1])
            self.assertTrue(
                all(np.isfinite(float(row["divergence_relative_l2_error"])) for row in rows)
            )
            summary = json.loads(diagnostics_path.with_name("ace_plus_summary.json").read_text())
            self.assertEqual(summary["divergence_comparison_valid_rows"], 3)

    def test_ode_phase_uses_default_proposal_and_freezes_smc_state(self) -> None:
        config = ACEPlusSamplerConfig(
            batch_size=5,
            device="cpu",
            seed=23,
            num_sampling_steps=4,
            ode_start_t=0.5,
            resampling_step_interval=1,
            ace_plus_diagnostics=False,
        )
        path = _make_path()
        prior_sbdd = torch.zeros(config.batch_size, path.sample_size)
        _, x_trajectory, logweight_trajectory, logq_trajectory, choices = MoEPDESampler.sample(
            path,
            config,
            prior_sbdd=prior_sbdd,
        )

        identity = np.arange(config.batch_size)
        np.testing.assert_array_equal(choices[2], identity)
        np.testing.assert_array_equal(choices[3], identity)
        torch.testing.assert_close(logweight_trajectory[2], logweight_trajectory[1])
        torch.testing.assert_close(logweight_trajectory[3], logweight_trajectory[2])
        torch.testing.assert_close(logq_trajectory[2], logq_trajectory[1])
        torch.testing.assert_close(logq_trajectory[3], logq_trajectory[2])

        dt = 1 / config.num_sampling_steps
        for step in (2, 3):
            previous_x = x_trajectory[step - 1]
            t = torch.full((config.batch_size, 1), step * dt)
            expected_x = previous_x + path.v(t, previous_x) * dt
            torch.testing.assert_close(x_trajectory[step], expected_x)

    def test_velocity_trick_legacy_ace_is_backward_free(self) -> None:
        config = ACESamplerConfig(
            batch_size=4,
            device="cpu",
            seed=13,
            num_sampling_steps=3,
            ode_start_t=1.0,
            dlogq_calc_interval=1,
            resampling_step_interval=1,
            divergence_method="velocitytrick",
        )
        prior_sbdd = torch.zeros(config.batch_size, _make_path().sample_size)
        with patch("torch.autograd.grad", side_effect=AssertionError("unexpected backward divergence")):
            output = MoEPDESampler.sample(_make_path(), config, prior_sbdd=prior_sbdd)
        self.assertTrue(torch.isfinite(output[0]).all())

    def test_velocity_trick_history_uses_resampling_ancestry(self) -> None:
        history = VelocityTrickHistory(
            expert_velocity=torch.arange(24, dtype=torch.float32).reshape(4, 2, 3),
            noise=torch.arange(12, dtype=torch.float32).reshape(4, 3),
            sigma=torch.arange(4, dtype=torch.float32).reshape(4, 1),
        )
        ancestry = np.array([3, 1, 1, 0])
        expected_velocity = history.expert_velocity[ancestry]
        expected_noise = history.noise[ancestry]
        expected_sigma = history.sigma[ancestry]
        history.resample(ancestry)
        torch.testing.assert_close(history.expert_velocity, expected_velocity)
        torch.testing.assert_close(history.noise, expected_noise)
        torch.testing.assert_close(history.sigma, expected_sigma)

    def test_resampling_applies_same_ancestry_to_logq(self) -> None:
        x = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        logq = torch.arange(8, dtype=torch.float32).reshape(4, 2, 1)
        ancestry = np.array([3, 1, 1, 0])
        x_resampled, logq_resampled = MoEPDESampler.resample_particle_tensors(x, logq, ancestry)
        torch.testing.assert_close(x_resampled, x[ancestry])
        torch.testing.assert_close(logq_resampled, logq[ancestry])

    def test_legacy_ace_return_contract_is_unchanged(self) -> None:
        config = ACESamplerConfig(
            batch_size=4,
            device="cpu",
            seed=3,
            num_sampling_steps=2,
            ode_start_t=1.0,
            dlogq_calc_interval=1,
            resampling_step_interval=1,
        )
        prior_sbdd = torch.zeros(config.batch_size, _make_path().sample_size)
        output = MoEPDESampler.sample(_make_path(), config, prior_sbdd=prior_sbdd)
        self.assertEqual(len(output), 5)
        self.assertTrue(torch.isfinite(output[0]).all())


if __name__ == "__main__":
    unittest.main()
