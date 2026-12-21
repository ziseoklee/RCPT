import unittest

import numpy as np

from terminal_ha import fisher_radius_candidate, fit_score_geometry, fixed_prompt_split


class TerminalHATest(unittest.TestCase):
    def test_gaussian_mean_score_matches_finite_difference(self):
        mean = 0.7
        field = -1.3
        sigma = 0.4
        sample = -0.2
        expected = field * (sample - mean) / sigma**2

        def log_density(beta):
            residual = sample - (mean + beta * field)
            return -0.5 * residual**2 / sigma**2

        step = 1e-6
        observed = (log_density(step) - log_density(-step)) / (2 * step)
        self.assertAlmostEqual(observed, expected, places=7)

    def test_fisher_candidate_has_requested_radius_and_positive_prediction(self):
        scores = np.array(
            [[-2.0, 0.0], [-1.0, 1.0], [1.0, -1.0], [2.0, 0.0]]
        )
        utilities = np.array([-2.0, -1.0, 1.0, 2.0])
        geometry = fit_score_geometry(scores, utilities)
        candidate = fisher_radius_candidate(geometry, 0.01)
        self.assertAlmostEqual(float(candidate["fisher_distance"]), 0.01, places=10)
        self.assertGreater(float(candidate["predicted_utility_change"]), 0.0)

    def test_prompt_split_is_reproducible_and_disjoint(self):
        first = fixed_prompt_split(list(range(320, 480)))
        second = fixed_prompt_split(list(range(320, 480)))
        self.assertEqual(first, second)
        cohorts = [set(first[name]) for name in ("fit", "calibration", "test")]
        self.assertFalse(cohorts[0] & cohorts[1])
        self.assertFalse(cohorts[0] & cohorts[2])
        self.assertFalse(cohorts[1] & cohorts[2])


if __name__ == "__main__":
    unittest.main()
