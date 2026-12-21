import unittest

import torch

from ace_plus import (
    apply_frozen_proposal,
    conditional_ess,
    log_weight_features,
    select_proposal,
    solve_instantaneous_wls,
    weighted_var,
)


class ACEPlusTest(unittest.TestCase):
    def test_wls_removes_correlated_increment(self) -> None:
        features = torch.tensor([[-1.0], [0.0], [1.0]])
        response = features.clone()
        weights = torch.full((3, 1), 1.0 / 3.0)
        solution = solve_instantaneous_wls(features, response, weights, ridge=0.0)
        coefficients = solution["coefficients"]
        self.assertIsInstance(coefficients, torch.Tensor)
        self.assertAlmostEqual(float(coefficients.item()), -1.0, places=6)
        self.assertLess(float(solution["var_selected"].item()), 1e-10)

    def test_feature_is_divergence_plus_score_dot_field(self) -> None:
        basis = torch.tensor(
            [
                [[[1.0, 2.0]]],
                [[[3.0, 4.0]]],
            ]
        )
        divergence = torch.tensor([[0.5], [-0.5]])
        score = torch.tensor([[[2.0, -1.0]], [[1.0, 1.0]]])
        features = log_weight_features(basis, divergence, score)
        torch.testing.assert_close(features, torch.tensor([[0.5], [6.5]]))

    def test_selected_proposal_uses_same_coefficients_as_weights(self) -> None:
        anchor = torch.zeros(3, 1)
        basis = torch.tensor([[[-1.0]], [[0.0]], [[1.0]]])
        divergence = torch.zeros(3, 1)
        score = torch.ones(3, 1)
        response = torch.tensor([-1.0, 0.0, 1.0])
        selection = select_proposal(
            anchor_displacement=anchor,
            anchor_log_weight_increment=response,
            basis_displacements=basis,
            basis_divergences=divergence,
            target_score=score,
            log_weights=torch.zeros(3),
            ridge=0.0,
            coefficient_clip=None,
        )
        torch.testing.assert_close(selection.coefficients, torch.tensor([-1.0]))
        torch.testing.assert_close(selection.displacement.squeeze(-1), torch.tensor([1.0, 0.0, -1.0]))
        torch.testing.assert_close(selection.log_weight_increment, torch.zeros(3))
        self.assertLessEqual(float(selection.var_selected), float(selection.var_anchor))

    def test_conditional_ess_prefers_constant_increment(self) -> None:
        log_weights = torch.zeros(3)
        constant = conditional_ess(log_weights, torch.ones(3))
        dispersed = conditional_ess(log_weights, torch.tensor([-2.0, 0.0, 2.0]))
        self.assertAlmostEqual(float(constant), 3.0, places=6)
        self.assertGreater(float(constant), float(dispersed))

    def test_weighted_variance_is_nonnegative(self) -> None:
        value = torch.tensor([[1.0], [2.0], [4.0]])
        weights = torch.tensor([[0.2], [0.3], [0.5]])
        self.assertGreaterEqual(float(weighted_var(value, weights)), 0.0)

    def test_frozen_proposal_applies_exact_coefficients_without_fit(self) -> None:
        result = apply_frozen_proposal(
            anchor_displacement=torch.zeros(3, 1),
            anchor_log_weight_increment=torch.tensor([-1.0, 0.0, 1.0]),
            basis_displacements=torch.tensor([[[-1.0]], [[0.0]], [[1.0]]]),
            basis_divergences=torch.zeros(3, 1),
            target_score=torch.ones(3, 1),
            log_weights=torch.zeros(3),
            coefficients=torch.tensor([-1.0]),
            pilot_diagnostics={"alpha": 0.5},
        )
        torch.testing.assert_close(
            result.displacement.squeeze(-1), torch.tensor([1.0, 0.0, -1.0])
        )
        torch.testing.assert_close(result.log_weight_increment, torch.zeros(3))
        self.assertEqual(result.solve_status, "frozen_pilot_schedule")
        self.assertAlmostEqual(float(result.alpha), 0.5)


if __name__ == "__main__":
    unittest.main()
