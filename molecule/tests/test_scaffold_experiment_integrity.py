from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


def _load_analyzer():
    path = Path(__file__).parents[1] / "scripts" / "analyze_scaffold_pilot_deployment.py"
    spec = importlib.util.spec_from_file_location("scaffold_analyzer", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ANALYZER = _load_analyzer()


class ScaffoldExperimentIntegrityTest(unittest.TestCase):
    def test_joint_yields_keep_invalid_slots_in_denominator(self) -> None:
        rows = [
            {
                "validity": "1",
                "docking_success": "1",
                "reference_affinity": "-7",
                "qvina_affinity": "-8",
                "QED": "0.7",
                "SA": "0.8",
                "Lipinski": "5",
            },
            {
                "validity": "1",
                "docking_success": "1",
                "reference_affinity": "-7",
                "qvina_affinity": "-6",
                "QED": "0.6",
                "SA": "0.7",
                "Lipinski": "4",
            },
            {
                "validity": "0",
                "docking_success": "0",
                "reference_affinity": "-7",
                "qvina_affinity": "nan",
                "QED": "nan",
                "SA": "nan",
                "Lipinski": "nan",
            },
        ]
        summary = ANALYZER.summarize_rows(
            rows,
            smiles=["CC", "CCC", ""],
            scaffold_retained=[1, 1, 0],
        )
        self.assertEqual(summary["num_candidates"], 3)
        self.assertAlmostEqual(summary["valid_scaffold_yield"], 2 / 3)
        self.assertAlmostEqual(
            summary["valid_scaffold_affinity_improved_yield"], 1 / 3
        )
        self.assertAlmostEqual(summary["unique_useful_yield"], 1 / 3)
        self.assertAlmostEqual(
            summary["qvina_improvement_vs_reference_mean_valid_scaffold"],
            0.0,
        )

    def test_incomplete_inference_manifest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inference_status.json").write_text(
                json.dumps(
                    {
                        "status": "failed",
                        "tasks": [
                            {
                                "task_id": 12,
                                "completed_trials": [0],
                                "failed_trials": [1],
                                "expected_particles_per_trial": 8,
                                "num_particle_slots": 8,
                            }
                        ],
                    }
                )
            )
            with self.assertRaisesRegex(RuntimeError, "not complete"):
                ANALYZER.require_complete_inference(
                    root,
                    task_id=12,
                    expected_trials=2,
                    expected_particles=8,
                )


if __name__ == "__main__":
    unittest.main()
