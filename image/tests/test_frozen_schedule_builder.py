import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class FrozenScheduleBuilderTest(unittest.TestCase):
    def test_prompt_specific_schedule_and_anchor_zeroing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            diagnostics = root / "steps.jsonl"
            rows = [
                {
                    "sample_index": 320,
                    "step": step,
                    "coefficients": [0.1 + step, -0.2],
                    "alpha": 0.5,
                    "fallback_event": 0,
                    "coefficients_clipped": 0,
                    "loo_method": "deletion",
                }
                for step in range(2)
            ]
            diagnostics.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            output = root / "anchor"
            subprocess.run(
                [
                    sys.executable,
                    "scripts/build_prompt_frozen_schedules.py",
                    "--pilot-diagnostics",
                    str(diagnostics),
                    "--output-dir",
                    str(output),
                    "--steps",
                    "2",
                    "--controller",
                    "anchor",
                    "--zero-coefficients",
                ],
                check=True,
            )
            schedule = json.loads((output / "sample_320.json").read_text())
            self.assertEqual(len(schedule["steps"]), 2)
            self.assertEqual(
                [entry["coefficients"] for entry in schedule["steps"]],
                [[0.0, 0.0], [0.0, 0.0]],
            )
            self.assertEqual(
                json.loads((output / "manifest.json").read_text())[
                    "sample_indices"
                ],
                [320],
            )


if __name__ == "__main__":
    unittest.main()
