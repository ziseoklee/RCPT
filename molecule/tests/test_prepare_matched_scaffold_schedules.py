from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_matched_scaffold_schedules.py"


class PrepareMatchedScaffoldSchedulesTest(unittest.TestCase):
    def _schedule(
        self,
        path: Path,
        *,
        basis_names: list[str],
        coefficients: list[float],
        controller: str,
        context: bool,
    ) -> None:
        steps = []
        for step in range(3):
            entry: dict[str, object] = {
                "step": step,
                "t": step / 4,
                "coefficients": coefficients,
                "alpha": 0.5,
                "effective_rank": len(basis_names) - 0.25,
            }
            if context:
                entry["basis_context"] = {
                    "relative_logq_center": [0.0] * 4,
                    "relative_logq_scale": [1.0] * 4,
                }
            steps.append(entry)
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "controller_name": controller,
                    "num_sampling_steps": 4,
                    "basis_names": basis_names,
                    "pilot": {"particles": 16, "seed": 7},
                    "steps": steps,
                }
            )
        )

    def _diagnostics(self, path: Path, basis_size: int, offset: float = 0.0) -> None:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["step", "t", "basis_size", "var_anchor"]
            )
            writer.writeheader()
            for step in range(3):
                writer.writerow(
                    {
                        "step": step,
                        "t": step / 4,
                        "basis_size": basis_size,
                        "var_anchor": 2.0 + step + offset,
                    }
                )

    def test_embeds_four_fields_and_preserves_twelve_field_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            basis4 = root / "basis4"
            basis12 = root / "basis12"
            output = root / "output"
            basis4.mkdir()
            basis12.mkdir()
            names4 = [f"velocity:expert_{index}" for index in range(4)]
            names12 = [
                f"velocity:expert_{index}:relative_logq_legendre{degree}"
                for degree in range(3)
                for index in range(4)
            ]
            self._schedule(
                basis4 / "vcg.json",
                basis_names=names4,
                coefficients=[1.0, 2.0, 3.0, 4.0],
                controller="frozen_vcg",
                context=False,
            )
            self._schedule(
                basis4 / "rcpt.json",
                basis_names=names4,
                coefficients=[0.1, 0.2, 0.3, 0.4],
                controller="frozen_rcpt",
                context=False,
            )
            for name, controller, coefficient in (
                ("anchor.json", "frozen_anchor", 0.0),
                ("vcg.json", "frozen_vcg", 0.7),
                ("rcpt.json", "frozen_rcpt", 0.4),
            ):
                self._schedule(
                    basis12 / name,
                    basis_names=names12,
                    coefficients=[coefficient] * 12,
                    controller=controller,
                    context=True,
                )
            pilot4 = root / "pilot4.csv"
            pilot12 = root / "pilot12.csv"
            self._diagnostics(pilot4, 4)
            self._diagnostics(pilot12, 12)
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--basis4-schedule-dir",
                    str(basis4),
                    "--basis12-schedule-dir",
                    str(basis12),
                    "--basis4-pilot-csv",
                    str(pilot4),
                    "--basis12-pilot-csv",
                    str(pilot12),
                    "--output-dir",
                    str(output),
                ],
                check=True,
            )
            vcg4 = json.loads((output / "vcg4.json").read_text())
            self.assertEqual(vcg4["controller_name"], "frozen_vcg4")
            self.assertEqual(vcg4["basis_names"], names12)
            self.assertEqual(
                vcg4["steps"][0]["coefficients"],
                [1.0, 2.0, 3.0, 4.0] + [0.0] * 8,
            )
            self.assertIn("basis_context", vcg4["steps"][0])
            self.assertEqual(
                json.loads((output / "rcpt12.json").read_text())["controller_name"],
                "frozen_rcpt12",
            )

    def test_rejects_unmatched_anchor_pilots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            basis4 = root / "basis4"
            basis12 = root / "basis12"
            basis4.mkdir()
            basis12.mkdir()
            names4 = [f"velocity:expert_{index}" for index in range(4)]
            names12 = [
                f"velocity:expert_{index}:relative_logq_legendre{degree}"
                for degree in range(3)
                for index in range(4)
            ]
            for directory, names, context in (
                (basis4, names4, False),
                (basis12, names12, True),
            ):
                for name in ("anchor.json", "vcg.json", "rcpt.json"):
                    self._schedule(
                        directory / name,
                        basis_names=names,
                        coefficients=[0.0] * len(names),
                        controller=f"frozen_{name.removesuffix('.json')}",
                        context=context,
                    )
            pilot4 = root / "pilot4.csv"
            pilot12 = root / "pilot12.csv"
            self._diagnostics(pilot4, 4)
            self._diagnostics(pilot12, 12, offset=0.1)
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--basis4-schedule-dir",
                    str(basis4),
                    "--basis12-schedule-dir",
                    str(basis12),
                    "--basis4-pilot-csv",
                    str(pilot4),
                    "--basis12-pilot-csv",
                    str(pilot12),
                    "--output-dir",
                    str(root / "output"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("did not follow matched Anchor states", result.stderr)


if __name__ == "__main__":
    unittest.main()
