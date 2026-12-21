from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS_ROOT = Path(__file__).parents[1] / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

import summarize_divergence_diagnostics  # noqa: E402


class DivergenceDiagnosticsSummaryTest(unittest.TestCase):
    def test_aggregates_valid_rows_by_timestep(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            run_dir = root / "run"
            output_dir = root / "summary"
            for task, error in (("0", 0.2), ("1", 0.4)):
                path = run_dir / "inference" / task / "trial_000_diagnostics" / "ace_plus_diagnostics.csv"
                path.parent.mkdir(parents=True)
                self._write_rows(path, error)

            argv = [
                "summarize_divergence_diagnostics.py",
                "--run-dir",
                str(run_dir),
                "--output-dir",
                str(output_dir),
            ]
            with patch.object(sys, "argv", argv):
                summarize_divergence_diagnostics.main()

            with (output_dir / "divergence_error_by_timestep.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(int(rows[0]["num_valid_rows"]), 0)
            self.assertEqual(int(rows[1]["num_valid_rows"]), 2)
            self.assertAlmostEqual(float(rows[1]["divergence_relative_l2_error_mean"]), 0.3)

            summary = json.loads((output_dir / "divergence_error_summary.json").read_text())
            self.assertEqual(summary["num_source_files"], 2)
            self.assertEqual(summary["num_valid_rows"], 2)
            self.assertAlmostEqual(summary["mean_relative_l2_error"], 0.3)

    @staticmethod
    def _write_rows(path: Path, error: float) -> None:
        rows = [
            {
                "step": 0,
                "t": 0.0,
                "divergence_error_valid": 0,
                "divergence_relative_l2_error": 1.0,
                "divergence_relative_abs_error_mean": 1.0,
                "divergence_relative_abs_error_median": 1.0,
                "divergence_relative_abs_error_max": 1.0,
                "divergence_rmse": 1.0,
                "velocitytrick_divergence_rms": 0.0,
                "hutchinson_divergence_rms": 1.0,
                "divergence_relative_l2_error_expert_0": 1.0,
            },
            {
                "step": 1,
                "t": 0.25,
                "divergence_error_valid": 1,
                "divergence_relative_l2_error": error,
                "divergence_relative_abs_error_mean": error,
                "divergence_relative_abs_error_median": error,
                "divergence_relative_abs_error_max": error,
                "divergence_rmse": error,
                "velocitytrick_divergence_rms": 2.0,
                "hutchinson_divergence_rms": 2.1,
                "divergence_relative_l2_error_expert_0": error,
            },
        ]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
