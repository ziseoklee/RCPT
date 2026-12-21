import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "compare_ace_plus_results.py"
SPEC = importlib.util.spec_from_file_location("compare_ace_plus_results", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CompareACEPlusResultsTest(unittest.TestCase):
    def test_flatten_and_compare_level_metrics(self) -> None:
        ace = MODULE.flatten_metrics({"miou": 0.3, "miou_level": [0.1, 0.2]})
        plus = MODULE.flatten_metrics({"miou": 0.4, "miou_level": [0.2, 0.1]})
        rows = MODULE.comparison_rows("sd21", ace, plus)
        indexed = {row["metric"]: row for row in rows}
        self.assertEqual(indexed["miou"]["winner"], "ACE+")
        self.assertEqual(indexed["miou_level_1"]["winner"], "ACE")
        self.assertAlmostEqual(indexed["miou"]["delta_ACE_PLUS_minus_ACE"], 0.1)

    def test_level_filter_and_diagnostic_summary(self) -> None:
        metrics = MODULE.flatten_metrics(
            {
                "miou": 0.3,
                "miou_level": [0.1, 0.2],
                "success_level_ratio": [0.4, 0.5],
            }
        )
        selected = MODULE.keep_requested_level(metrics, 1)
        self.assertIn("miou", selected)
        self.assertIn("miou_level_1", selected)
        self.assertIn("success_level_ratio_1", selected)
        self.assertNotIn("miou_level_0", selected)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "diagnostics.jsonl"
            records = [
                {"sample_key": "0:0", "level": 0, "mean_var_anchor": 9.0},
                {"sample_key": "160:0", "level": 1, "mean_var_anchor": 2.0},
                {"sample_key": "161:0", "level": 1, "mean_var_anchor": 4.0},
            ]
            path.write_text("".join(json.dumps(record) + "\n" for record in records))
            summary = MODULE.summarize_diagnostics(path, 1)
            self.assertIsNotNone(summary)
            self.assertEqual(summary["num_images_with_diagnostics"], 2)
            self.assertEqual(summary["mean_var_anchor"], 3.0)

    def test_resampling_summary_filters_level(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resampling.jsonl"
            records = [
                {
                    "sample_key": "0:0",
                    "level": 0,
                    "resample_mode": "ess",
                    "ess_threshold": 0.7,
                    "ess_threshold_particles": 2.1,
                    "number_of_resampling_steps": 1,
                    "mean_normalized_ess_after_increment": 0.8,
                    "minimum_normalized_ess_after_increment": 0.6,
                },
                {
                    "sample_key": "160:0",
                    "level": 1,
                    "resample_mode": "ess",
                    "ess_threshold": 0.7,
                    "ess_threshold_particles": 2.1,
                    "number_of_resampling_steps": 2,
                    "mean_normalized_ess_after_increment": 0.75,
                    "minimum_normalized_ess_after_increment": 0.5,
                },
            ]
            path.write_text("".join(json.dumps(record) + "\n" for record in records))
            summary = MODULE.summarize_resampling_records(path, 1)
            self.assertIsNotNone(summary)
            self.assertEqual(summary["num_images_with_diagnostics"], 1)
            self.assertEqual(summary["total_resampling_events"], 2)
            self.assertEqual(summary["minimum_normalized_ess_after_increment"], 0.5)


if __name__ == "__main__":
    unittest.main()
