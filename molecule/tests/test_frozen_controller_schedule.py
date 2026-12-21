from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch

from configs.config_sampler import ACEPlusSamplerConfig
from sampling.sampler import MoEPDESampler, load_frozen_controller_schedule
from tests.test_ace_plus import _make_path


class FrozenControllerScheduleTest(unittest.TestCase):
    def _write_schedule(
        self,
        path: Path,
        *,
        num_steps: int,
        basis_size: int = 4,
        controller_name: str = "frozen_anchor",
        coefficient: float = 0.0,
    ) -> None:
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "controller_name": controller_name,
                    "num_sampling_steps": num_steps,
                    "basis_names": [
                        f"velocity:expert_{index}" for index in range(basis_size)
                    ],
                    "steps": [
                        {
                            "step": step,
                            "t": step / num_steps,
                            "coefficients": [coefficient] * basis_size,
                        }
                        for step in range(num_steps)
                    ],
                }
            )
        )

    def test_frozen_schedule_skips_online_solve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            schedule_path = root / "anchor.json"
            self._write_schedule(schedule_path, num_steps=3)
            config = ACEPlusSamplerConfig(
                batch_size=4,
                device="cpu",
                seed=11,
                num_sampling_steps=3,
                ode_start_t=1.0,
                dlogq_calc_interval=1,
                resampling_step_interval=10,
                ace_plus_controller_schedule_path=str(schedule_path),
                profile_runtime=True,
            )
            path = _make_path()
            prior = torch.zeros(config.batch_size, path.sample_size)
            output = MoEPDESampler.sample(path, config, prior_sbdd=prior, diagnostics_dir=root)
            self.assertEqual(len(output), 5)

            runtime = json.loads((root / "runtime_profile.json").read_text())
            self.assertEqual(runtime["proposal_solve_calls"], 0)
            with (root / "ace_plus_diagnostics.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertEqual({row["risk_controller"] for row in rows}, {"frozen_anchor"})
            self.assertEqual({row["proposal_solve_performed"] for row in rows}, {"0"})

    def test_shadow_schedules_are_evaluated_on_the_same_particles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anchor_path = root / "anchor.json"
            vcg_path = root / "vcg.json"
            rcpt_path = root / "rcpt.json"
            self._write_schedule(anchor_path, num_steps=3)
            self._write_schedule(
                vcg_path,
                num_steps=3,
                controller_name="frozen_vcg",
                coefficient=0.05,
            )
            self._write_schedule(
                rcpt_path,
                num_steps=3,
                controller_name="frozen_rcpt",
                coefficient=0.02,
            )
            config = ACEPlusSamplerConfig(
                batch_size=4,
                device="cpu",
                seed=17,
                num_sampling_steps=3,
                ode_start_t=1.0,
                dlogq_calc_interval=1,
                ace_plus_controller_schedule_path=str(anchor_path),
                ace_plus_shadow_schedule_paths=[
                    str(anchor_path),
                    str(vcg_path),
                    str(rcpt_path),
                ],
            )
            path = _make_path()
            prior = torch.zeros(config.batch_size, path.sample_size)
            MoEPDESampler.sample(path, config, prior_sbdd=prior, diagnostics_dir=root)

            summary = json.loads((root / "ace_plus_summary.json").read_text())
            self.assertAlmostEqual(
                summary["integrated_shadow_var_anchor"],
                summary["integrated_same_particle_var_anchor"],
                places=6,
            )
            self.assertIn("integrated_shadow_var_vcg", summary)
            self.assertIn("integrated_shadow_var_rcpt", summary)
            with (root / "ace_plus_diagnostics.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertTrue(
                all(
                    {"shadow_var_anchor", "shadow_var_vcg", "shadow_var_rcpt"}
                    <= set(row)
                    for row in rows
                )
            )

    def test_schedule_grid_is_strictly_validated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            schedule_path = Path(tmp) / "bad.json"
            self._write_schedule(schedule_path, num_steps=2)
            with self.assertRaisesRegex(ValueError, "exactly 3 SDE entries"):
                load_frozen_controller_schedule(
                    str(schedule_path),
                    num_sampling_steps=2,
                    num_sde_steps=3,
                )

    def test_frozen_and_online_controllers_are_mutually_exclusive(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires risk_controller='none'"):
            ACEPlusSamplerConfig(
                risk_controller="rcpt",
                ace_plus_controller_schedule_path="/tmp/controller.json",
            )


if __name__ == "__main__":
    unittest.main()
