from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class StabilizedScheduleTest(unittest.TestCase):
    def test_build_and_disjoint_selection(self) -> None:
        scripts = Path(__file__).parents[1] / "scripts"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pilot = root / "pilot.csv"
            fieldnames = [
                "step",
                "t",
                "empirical_gain",
                "loo_residual",
                "effective_rank",
                "regression_effective_count",
                "max_leverage",
                "fallback_event",
                "basis_0_name",
                "basis_1_name",
                "raw_lambda_0",
                "raw_lambda_1",
            ]
            with pilot.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for step in range(5):
                    writer.writerow(
                        {
                            "step": step,
                            "t": step / 5,
                            "empirical_gain": 4.0,
                            "loo_residual": 2.0,
                            "effective_rank": 2.0,
                            "regression_effective_count": 8.0,
                            "max_leverage": 0.5,
                            "fallback_event": 0,
                            "basis_0_name": "a",
                            "basis_1_name": "b",
                            "raw_lambda_0": 0.8,
                            "raw_lambda_1": -0.4,
                        }
                    )
            candidates = root / "candidates"
            reference_payload = {
                "schema_version": 1,
                "controller_name": "reference",
                "num_sampling_steps": 5,
                "num_sde_steps": 5,
                "basis_names": ["a", "b"],
                "steps": [
                    {
                        "step": step,
                        "t": step / 5,
                        "coefficients": [0.0, 0.0],
                    }
                    for step in range(5)
                ],
            }
            full_vcg = root / "vcg.json"
            anchor = root / "anchor.json"
            full_vcg.write_text(json.dumps(reference_payload))
            anchor.write_text(json.dumps(reference_payload))
            subprocess.run(
                [
                    sys.executable,
                    str(scripts / "build_stabilized_controller_schedules.py"),
                    "--pilot-csv",
                    str(pilot),
                    "--output-dir",
                    str(candidates),
                    "--num-sampling-steps",
                    "5",
                    "--pilot-particles",
                    "8",
                    "--pilot-seed",
                    "11",
                    "--max-rank",
                    "2",
                    "--full-vcg-schedule",
                    str(full_vcg),
                    "--anchor-schedule",
                    str(anchor),
                    "--penalty-scales",
                    "0",
                    "1",
                    "--risk-window",
                    "3",
                    "--coefficient-window",
                    "3",
                ],
                check=True,
            )
            manifest = json.loads((candidates / "manifest.json").read_text())
            names = [
                row["controller_name"].removeprefix("frozen_")
                for row in manifest["candidates"]
            ]
            calibration = root / "calibration.csv"
            with calibration.open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "step",
                        *(f"shadow_var_{name}" for name in names),
                    ],
                )
                writer.writeheader()
                for step in range(5):
                    writer.writerow(
                        {
                            "step": step,
                            **{
                                f"shadow_var_{name}": (
                                    1.0 if name == names[1] else 2.0
                                )
                                for name in names
                            },
                        }
                    )
            selected = root / "rcpt.json"
            report = root / "selection.json"
            subprocess.run(
                [
                    sys.executable,
                    str(scripts / "select_stabilized_controller_schedule.py"),
                    "--candidate-manifest",
                    str(candidates / "manifest.json"),
                    "--calibration-csv",
                    str(calibration),
                    "--output",
                    str(selected),
                    "--report",
                    str(report),
                    "--calibration-particles",
                    "16",
                    "--calibration-seed",
                    "13",
                ],
                check=True,
            )
            payload = json.loads(selected.read_text())
            self.assertEqual(payload["controller_name"], "frozen_rcpt")
            self.assertEqual(
                payload["stabilization"]["selection"]["selected_penalty_scale"],
                1.0,
            )
            self.assertTrue(
                payload["stabilization"]["selected_on_disjoint_calibration"]
            )


if __name__ == "__main__":
    unittest.main()
