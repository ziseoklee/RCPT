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

import compare_crossdocked_runs  # noqa: E402


class CompareCrossDockedRunsTest(unittest.TestCase):
    def test_writes_csv_json_and_markdown_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ace_run = root / "ace"
            ace_plus_run = root / "ace_plus"
            output_dir = root / "comparison"
            self._write_summary(
                ace_run / "evaluation" / "summary.csv",
                {"validity_mean": 0.7, "QED_mean": 0.4, "qvina_mean": -7.0},
            )
            self._write_summary(
                ace_plus_run / "evaluation" / "summary.csv",
                {"validity_mean": 0.8, "QED_mean": 0.5, "qvina_mean": -8.0},
            )
            (ace_plus_run / "ace_plus_summary.json").write_text(
                json.dumps({"mean_r2": 0.6, "mean_cess_improvement": 1.2})
            )
            (ace_run / "resampling_summary.json").write_text(
                json.dumps(
                    {
                        "resampling_strategy": "ess_threshold",
                        "ess_threshold_fraction": 0.7,
                        "number_of_resampling_events": 12,
                    }
                )
            )
            (ace_plus_run / "resampling_summary.json").write_text(
                json.dumps(
                    {
                        "resampling_strategy": "ess_threshold",
                        "ess_threshold_fraction": 0.7,
                        "number_of_resampling_events": 9,
                    }
                )
            )

            argv = [
                "compare_crossdocked_runs.py",
                "--ace-run",
                str(ace_run),
                "--ace-plus-run",
                str(ace_plus_run),
                "--output-dir",
                str(output_dir),
            ]
            with patch.object(sys, "argv", argv):
                compare_crossdocked_runs.main()

            self.assertTrue((output_dir / "ace_vs_ace_plus.csv").exists())
            self.assertTrue((output_dir / "ace_vs_ace_plus.json").exists())
            markdown = (output_dir / "ace_vs_ace_plus.md").read_text()
            self.assertIn("ACE vs ACE+ CrossDocked2020 comparison", markdown)
            self.assertIn("| qvina_mean | -7 | -8 | -1", markdown)
            self.assertIn("| lower | ACE+ |", markdown)
            self.assertIn("## Resampling diagnostics", markdown)
            self.assertIn("| number_of_resampling_events | 12 | 9 |", markdown)

    @staticmethod
    def _write_summary(path: Path, row: dict[str, float]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    unittest.main()
