from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from rcpt.controller import (
    DirectCVCalibration,
    NoCalibration,
    ProposalFit,
    RCPTRiskCalibration,
    RegularizedDirectCalibration,
    apply_common_ancestry,
    fit_weighted_vcg,
    weighted_deletion_loo_diagnostics,
    weighted_deletion_loo_residuals,
    weighted_deletion_loo_scalar_predictions,
    weighted_loo_sandwich_penalty,
    weighted_residual_variance,
)
from rcpt.correction import PilotResidualGate, remaining_residual_budget, select_gate_step
from rcpt.methods import canonical_display_name


def problem(n=32, seed=0, noise=0.2):
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(n, 3, generator=generator)
    truth = torch.tensor([0.8, -0.4, 0.2])
    response = -(features @ truth) + noise * torch.randn(n, generator=generator)
    weights = torch.ones(n) / n
    return features, response, weights


def test_alpha_is_bounded():
    a, g, w = problem(8)
    decision = RCPTRiskCalibration().apply(fit_weighted_vcg(a, g, w))
    assert 0 <= float(decision.alpha) <= 1


def test_weighted_deletion_loo_matches_brute_force_refits():
    a, g, w = problem(8, noise=0.7)
    ridge = 1e-4
    actual, _ = weighted_deletion_loo_diagnostics(a, g, w, ridge=ridge)
    residuals = []
    for index in range(len(a)):
        keep = torch.arange(len(a)) != index
        fit = fit_weighted_vcg(a[keep], g[keep], w[keep], ridge=ridge)
        intercept = -torch.sum(
            (w[keep] / w[keep].sum()).to(torch.float64)
            * (
                g[keep].to(torch.float64)
                + a[keep].to(torch.float64) @ fit.coefficients
            )
        )
        prediction = intercept + a[index].to(torch.float64) @ fit.coefficients
        residuals.append(-g[index].to(torch.float64) - prediction)
    expected = torch.sum((w / w.sum()).to(torch.float64) * torch.stack(residuals).square())
    torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-10)


def test_rank_restricted_fit_and_deletion_loo_are_finite():
    a, g, w = problem(8, noise=0.7)
    fit = fit_weighted_vcg(a, g, w, max_rank=2)
    assert fit.projection.shape == (a.shape[1], 2)
    assert float(fit.effective_rank) <= 2.0 + 1e-8
    sigma2, leverage = weighted_deletion_loo_diagnostics(
        a, g, w, max_rank=2
    )
    assert torch.isfinite(sigma2)
    assert torch.isfinite(leverage).all()
    assert float(leverage.max()) < 1.0


def test_loo_sandwich_penalty_matches_direct_ridge_formula():
    a, g, w = problem(16, noise=0.7)
    ridge = 1e-4
    fit = fit_weighted_vcg(a, g, w, ridge=ridge)
    residual, _ = weighted_deletion_loo_residuals(a, g, w, ridge=ridge)
    actual = weighted_loo_sandwich_penalty(fit, residual, ridge=ridge)
    z = fit.centered_features @ fit.projection
    normalized = fit.normalized_weights
    covariance = fit.projection.T @ fit.covariance @ fit.projection
    omega = z.T @ ((normalized * residual.square())[:, None] * z)
    inverse = torch.linalg.pinv(
        covariance + ridge * torch.eye(covariance.shape[0], dtype=torch.float64)
    )
    n_eff = 1.0 / torch.sum(normalized.square())
    expected = torch.trace(covariance @ inverse @ omega @ inverse) / n_eff
    torch.testing.assert_close(actual, expected)


def test_sandwich_rcpt_is_finite_and_labeled():
    a, g, w = problem(16, noise=0.7)
    fit = fit_weighted_vcg(a, g, w)
    decision = RCPTRiskCalibration(penalty_method="sandwich").apply(fit)
    assert torch.isfinite(decision.P_hat)
    assert float(decision.P_hat) >= 0.0
    assert 0.0 <= float(decision.alpha) <= 1.0
    assert decision.loo_method == "deletion_sandwich"


def test_direct_cv_alpha_minimizes_deletion_loo_scalar_objective():
    a, g, w = problem(8, noise=0.7)
    fit = fit_weighted_vcg(a, g, w, max_rank=2)
    residual, prediction = weighted_deletion_loo_scalar_predictions(
        a, g, w, max_rank=2
    )
    normalized = (w / w.sum()).to(torch.float64)
    expected = torch.clamp(
        -torch.sum(normalized * residual * prediction)
        / torch.sum(normalized * prediction.square()),
        0.0,
        1.0,
    )
    controller = DirectCVCalibration()
    decision = controller.apply(fit)
    torch.testing.assert_close(decision.alpha, expected)
    assert controller.last_quadratic is not None
    assert decision.loo_method == "direct_deletion_cv"
    assert 0.0 <= float(decision.alpha) <= 1.0


def test_direct_cv_scalar_predictions_match_alpha_dependent_intercept():
    a, g, w = problem(8, noise=0.7)
    ridge = 1e-4
    residual, prediction = weighted_deletion_loo_scalar_predictions(
        a, g, w, ridge=ridge, max_rank=2
    )
    for alpha in (0.0, 0.37, 1.0):
        expected = []
        for index in range(len(a)):
            keep = torch.arange(len(a)) != index
            deletion_weights = (w[keep] / w[keep].sum()).to(torch.float64)
            deletion_fit = fit_weighted_vcg(
                a[keep], g[keep], w[keep], ridge=ridge, max_rank=2
            )
            training_value = (
                g[keep].to(torch.float64)
                + alpha
                * a[keep].to(torch.float64) @ deletion_fit.coefficients
            )
            intercept = torch.sum(deletion_weights * training_value)
            expected.append(
                g[index].to(torch.float64)
                + alpha * (a[index].to(torch.float64) @ deletion_fit.coefficients)
                - intercept
            )
        torch.testing.assert_close(
            residual + alpha * prediction, torch.stack(expected)
        )


def test_direct_cv_records_exact_quadratic_and_endpoint_losses():
    a, g, w = problem(8, noise=0.7)
    fit = fit_weighted_vcg(a, g, w)
    controller = DirectCVCalibration()
    decision = controller.apply(fit)
    assert controller.last_quadratic is not None
    quadratic = controller.last_quadratic
    alpha = decision.alpha
    reconstructed = (
        quadratic["constant"]
        + quadratic["linear"] * alpha
        + quadratic["curvature"] * alpha.square()
    )
    torch.testing.assert_close(reconstructed, quadratic["loss_selected"])
    assert float(quadratic["loss_selected"]) <= float(quadratic["loss_alpha_0"]) + 1e-10
    assert float(quadratic["loss_selected"]) <= float(quadratic["loss_alpha_1"]) + 1e-10


def test_regularized_direct_matches_closed_form_before_clipping():
    a, g, w = problem(8, noise=0.7)
    fit = fit_weighted_vcg(a, g, w)
    gamma = 2.5
    controller = RegularizedDirectCalibration(regularization_strength=gamma)
    decision = controller.apply(fit)
    assert controller.last_quadratic is not None
    q = controller.last_quadratic
    expected_unclipped = (
        q["alpha_direct_unclipped"] + gamma * q["alpha_structured"]
    ) / (1.0 + gamma)
    torch.testing.assert_close(q["alpha_unclipped"], expected_unclipped)
    torch.testing.assert_close(
        decision.alpha, torch.clamp(expected_unclipped, 0.0, 1.0)
    )
    torch.testing.assert_close(
        decision.coefficients, decision.alpha * fit.coefficients
    )


def test_regularized_direct_gamma_zero_recovers_direct():
    a, g, w = problem(8, noise=0.7)
    fit = fit_weighted_vcg(a, g, w, max_rank=2)
    direct = DirectCVCalibration().apply(fit)
    regularized = RegularizedDirectCalibration(
        regularization_strength=0.0
    ).apply(fit)
    torch.testing.assert_close(regularized.alpha, direct.alpha)
    torch.testing.assert_close(regularized.coefficients, direct.coefficients)


def test_regularized_direct_large_gamma_approaches_structured():
    a, g, w = problem(8, noise=0.7)
    fit = fit_weighted_vcg(a, g, w)
    structured = RCPTRiskCalibration().apply(fit)
    regularized = RegularizedDirectCalibration(
        regularization_strength=1e8
    ).apply(fit)
    torch.testing.assert_close(
        regularized.alpha, structured.alpha, atol=1e-7, rtol=1e-7
    )


def test_regularized_direct_rejects_componentwise_coefficient_clip():
    a, g, w = problem(8, noise=0.7)
    fit = fit_weighted_vcg(a, g, w)
    with pytest.raises(ValueError, match="coefficient_clip=None"):
        RegularizedDirectCalibration().apply(fit, coefficient_clip=0.3)



def test_penalty_scale_zero_recovers_rank_restricted_vcg():
    a, g, w = problem(8, noise=0.7)
    fit = fit_weighted_vcg(a, g, w, max_rank=2)
    decision = RCPTRiskCalibration(penalty_scale=0.0).apply(fit)
    assert float(decision.P_hat) == pytest.approx(0.0, abs=1e-12)
    torch.testing.assert_close(
        decision.coefficients, fit.coefficients, atol=1e-10, rtol=1e-10
    )


def test_zero_penalty_recovers_vcg():
    a, g, w = problem(noise=0.0)
    fit = fit_weighted_vcg(a, g, w, ridge=0.0)
    decision = RCPTRiskCalibration(ridge=0.0, alpha_epsilon=0.0).apply(fit)
    assert float(decision.P_hat) == pytest.approx(0.0, abs=1e-12)
    torch.testing.assert_close(decision.coefficients, fit.coefficients, atol=1e-12, rtol=1e-12)


def test_zero_headroom_returns_anchor():
    a, _, w = problem(8)
    fit = fit_weighted_vcg(a, torch.zeros(8), w)
    decision = RCPTRiskCalibration().apply(fit)
    assert float(decision.H_hat) == 0.0
    assert torch.count_nonzero(decision.coefficients) == 0


def test_disabling_rcpt_is_exact_vcg_path():
    a, g, w = problem()
    fit = fit_weighted_vcg(a, g, w)
    decision = NoCalibration().apply(fit)
    torch.testing.assert_close(decision.coefficients, fit.coefficients)


def test_same_coefficient_defines_drift_and_potential():
    a, g, w = problem()
    basis = torch.randn(32, 3, 2, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    decision = RCPTRiskCalibration().apply(fit_weighted_vcg(a, g, w))
    drift = torch.einsum("nkd,k->nd", basis, decision.coefficients)
    a = a.to(torch.float64)
    potential = a @ decision.coefficients
    for k in range(3):
        torch.testing.assert_close(drift[:, 0], sum(basis[:, j, 0] * decision.coefficients[j] for j in range(3)))
        break
    torch.testing.assert_close(potential, sum(a[:, j] * decision.coefficients[j] for j in range(3)))


def test_common_ancestry_all_tracked_tensors():
    indices = torch.tensor([2, 2, 0])
    result = apply_common_ancestry(indices, state=torch.tensor([[0], [1], [2]]), log_q=torch.tensor([10, 11, 12]))
    assert result["state"].squeeze().tolist() == [2, 2, 0]
    assert result["log_q"].tolist() == [12, 12, 10]


def test_gate_resamples_once_and_only_stops_correction():
    gate = PilotResidualGate(gate_step=2)
    assert [gate.correction_active(i) for i in range(5)] == [True, True, False, False, False]
    assert [gate.final_resample_due(i) for i in range(5)] == [False, False, True, False, False]
    # Proposal propagation is intentionally not represented by the correction policy.
    assert not hasattr(gate, "proposal_active")


def test_gate_disabled_matches_full_horizon():
    gate = PilotResidualGate(gate_step=5)
    assert all(gate.correction_active(i) for i in range(5))
    assert not any(gate.final_resample_due(i) for i in range(5))


def test_remaining_budget_and_gate():
    budget = remaining_residual_budget([4.0, 1.0], [0.0, 0.5, 1.0])
    np.testing.assert_allclose(budget, [0.75, 0.25])
    assert select_gate_step([4.0, 1.0], [0.0, 0.5, 1.0], 0.3) == 1


def test_more_independent_information_moves_alpha_toward_one():
    a, g, w = problem(16, noise=0.4)
    small = RCPTRiskCalibration().apply(fit_weighted_vcg(a, g, w))
    # Controlled test: duplicate design with independent response noise.
    generator = torch.Generator().manual_seed(19)
    aa = a.repeat(16, 1)
    truth = torch.tensor([0.8, -0.4, 0.2])
    gg = -(aa @ truth) + 0.4 * torch.randn(aa.shape[0], generator=generator)
    large = RCPTRiskCalibration().apply(fit_weighted_vcg(aa, gg, torch.ones(len(aa))))
    assert large.regression_effective_count > small.regression_effective_count
    assert large.alpha > small.alpha


def test_shuffling_reduces_headroom():
    a, g, w = problem(128, noise=0.1)
    aligned = RCPTRiskCalibration().apply(fit_weighted_vcg(a, g, w))
    shuffled = RCPTRiskCalibration().apply(fit_weighted_vcg(a, g[torch.randperm(128)], w))
    assert shuffled.H_hat < aligned.H_hat


def test_nonfinite_coefficients_are_logged_fallback():
    a, g, w = problem()
    fit = fit_weighted_vcg(a, g, w)
    bad = ProposalFit(**{**fit.__dict__, "coefficients": torch.full_like(fit.coefficients, float("nan"))})
    decision = NoCalibration().apply(bad)
    assert decision.fallback_event
    assert torch.count_nonzero(decision.coefficients) == 0


def test_nonfinite_rcpt_calibration_is_finite_anchor_fallback():
    a, g, w = problem()
    fit = fit_weighted_vcg(a, g, w)
    bad = ProposalFit(
        **{
            **fit.__dict__,
            "covariance": torch.full_like(fit.covariance, float("inf")),
        }
    )
    decision = RCPTRiskCalibration().apply(bad)
    assert decision.fallback_event
    assert torch.count_nonzero(decision.coefficients) == 0
    for value in (
        decision.alpha,
        decision.H_hat,
        decision.P_hat,
        decision.loo_residual,
        decision.effective_rank,
        decision.regression_effective_count,
        decision.max_leverage,
        decision.anchor_residual,
        decision.selected_training_residual,
        decision.coefficient_norm,
    ):
        assert torch.isfinite(value)


def test_old_name_mapping_is_presentation_only(tmp_path):
    raw = {"method": "PIVOT-RC"}
    path = tmp_path / "historical.json"
    path.write_text(json.dumps(raw))
    assert canonical_display_name(raw["method"]) == "RCPT"
    assert json.loads(path.read_text()) == raw


def test_applied_coefficient_never_increases_same_particle_residual():
    a, g, w = problem(8, noise=4.0)
    fit = fit_weighted_vcg(a, g, w)
    decision = RCPTRiskCalibration().apply(fit, coefficient_clip=0.3)
    selected = weighted_residual_variance(g, a, decision.coefficients, w)
    assert torch.isfinite(selected)
    assert selected <= fit.anchor_residual + 1e-8 * max(float(fit.anchor_residual), 1.0)
