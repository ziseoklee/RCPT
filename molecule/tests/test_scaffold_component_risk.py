from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ScaffoldComponentRiskTest(unittest.TestCase):
    def test_build_and_aggregate_component_matrix(self) -> None:
        molecule_root = Path(__file__).parents[1]
        scripts = molecule_root / "scripts"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trace = root / "pilot.csv"
            fields = [
                "step",
                "t",
                "alpha",
                "H_hat",
                "P_hat",
                "empirical_gain",
                "loo_residual",
                "effective_rank",
                "regression_effective_count",
                "max_leverage",
                "fallback_event",
                "clip_event",
                "basis_0_name",
                "basis_1_name",
                "lambda_0",
                "lambda_1",
                "raw_lambda_0",
                "raw_lambda_1",
            ]
            with trace.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for step in range(3):
                    writer.writerow(
                        {
                            "step": step,
                            "t": step / 3,
                            "alpha": 0.5,
                            "H_hat": 1,
                            "P_hat": 1,
                            "empirical_gain": 2,
                            "loo_residual": 1,
                            "effective_rank": 2,
                            "regression_effective_count": 8,
                            "max_leverage": 0.25,
                            "fallback_event": 0,
                            "clip_event": 0,
                            "basis_0_name": "a",
                            "basis_1_name": "b",
                            "lambda_0": 0.2,
                            "lambda_1": -0.1,
                            "raw_lambda_0": 0.4,
                            "raw_lambda_1": -0.2,
                        }
                    )

            reference = {
                "schema_version": 1,
                "controller_name": "reference",
                "num_sampling_steps": 3,
                "num_sde_steps": 3,
                "basis_names": ["a", "b"],
                "steps": [
                    {
                        "step": step,
                        "t": step / 3,
                        "coefficients": [0.0, 0.0],
                    }
                    for step in range(3)
                ],
            }
            anchor = root / "anchor.json"
            vcg = root / "vcg.json"
            ridge_b = root / "ridge_b.json"
            for path in (anchor, vcg, ridge_b):
                path.write_text(json.dumps(reference))

            stabilized = root / "stabilized"
            subprocess.run(
                [
                    sys.executable,
                    str(scripts / "build_stabilized_controller_schedules.py"),
                    "--pilot-csv",
                    str(trace),
                    "--output-dir",
                    str(stabilized),
                    "--num-sampling-steps",
                    "3",
                    "--pilot-particles",
                    "8",
                    "--pilot-seed",
                    "11",
                    "--max-rank",
                    "2",
                    "--full-vcg-schedule",
                    str(vcg),
                    "--anchor-schedule",
                    str(anchor),
                    "--penalty-scales",
                    "0",
                    "0.125",
                    "0.25",
                    "0.5",
                    "1",
                    "2",
                    "--risk-window",
                    "3",
                    "--coefficient-window",
                    "3",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            schedules = root / "study" / "task_33" / "seed_0" / "component_schedules"
            subprocess.run(
                [
                    sys.executable,
                    str(scripts / "build_scaffold_component_schedules.py"),
                    "--full-core-pilot-csv",
                    str(trace),
                    "--rank2-pilot-csv",
                    str(trace),
                    "--stabilized-manifest",
                    str(stabilized / "manifest.json"),
                    "--anchor-schedule",
                    str(anchor),
                    "--reference-vcg-schedule",
                    str(vcg),
                    "--num-sampling-steps",
                    "3",
                    "--ridge-schedule",
                    f"1e2={ridge_b}",
                    "--output-dir",
                    str(schedules),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            manifest = json.loads((schedules / "manifest.json").read_text())
            self.assertEqual(len(manifest["candidates"]), 24)
            self.assertEqual(len(manifest["selectors"]["direct_cv_alpha"]), 9)

            unit = schedules.parent
            for stage in ("calibration", "holdout"):
                run_dir = root / f"{stage}_run"
                diagnostic_dir = (
                    run_dir / "inference" / "33" / "trial_000_diagnostics"
                )
                diagnostic_dir.mkdir(parents=True)
                (run_dir / "inference_status.json").write_text(
                    json.dumps({"status": "complete"})
                )
                pointer = (
                    unit
                    / stage
                    / "deployment"
                    / "anchor"
                    / "status"
                    / "ace_plus.run_dir"
                )
                pointer.parent.mkdir(parents=True)
                pointer.write_text(str(run_dir))
                candidate_fields = [
                    "step",
                    *(
                        "shadow_var_"
                        + str(candidate["controller_name"]).removeprefix("frozen_")
                        for candidate in manifest["candidates"]
                    ),
                ]
                with (
                    diagnostic_dir / "ace_plus_diagnostics.csv"
                ).open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=candidate_fields)
                    writer.writeheader()
                    for step in range(3):
                        row: dict[str, float | int] = {"step": step}
                        for index, candidate in enumerate(manifest["candidates"]):
                            key = (
                                "shadow_var_"
                                + str(candidate["controller_name"]).removeprefix(
                                    "frozen_"
                                )
                            )
                            row[key] = 1.0 + index / 100
                        writer.writerow(row)

            study_root = root / "study"
            subprocess.run(
                [
                    sys.executable,
                    str(scripts / "analyze_scaffold_component_risk.py"),
                    "--study-root",
                    str(study_root),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            report = (study_root / "analysis" / "report.md").read_text()
            self.assertIn("No 64-particle deployment", report)
            self.assertIn("Full S-RCPT+Select", report)
            with (
                study_root / "analysis" / "component_selected_raw.csv"
            ).open(newline="") as handle:
                selected = list(csv.DictReader(handle))
            self.assertTrue(
                any(row["method"] == "direct_cv_alpha" for row in selected)
            )


if __name__ == "__main__":
    unittest.main()
