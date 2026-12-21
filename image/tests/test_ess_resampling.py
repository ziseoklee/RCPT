import unittest

from baselines.demo_sd_ace import ess_resampling_trigger, summarize_resampling_diagnostics
from configs.config_method import SD15ACEConfig, SD15ACEESSConfig, SD15ACEPlusESSConfig


class ESSResamplingTest(unittest.TestCase):
    def test_threshold_is_normalized_and_strict(self) -> None:
        kwargs = {
            "particles": 3,
            "threshold": 0.7,
            "progress": 0.5,
            "resample_start": 0.0,
            "resample_end": 1.0,
        }
        self.assertTrue(ess_resampling_trigger(2.09, **kwargs))
        self.assertFalse(ess_resampling_trigger(2.1, **kwargs))
        self.assertFalse(ess_resampling_trigger(2.5, **kwargs))

    def test_trigger_respects_window(self) -> None:
        self.assertFalse(
            ess_resampling_trigger(
                1.0,
                particles=3,
                threshold=0.7,
                progress=0.1,
                resample_start=0.2,
                resample_end=0.8,
            )
        )

    def test_ess_configs_preserve_sampler_and_change_only_resampling(self) -> None:
        scheduled = SD15ACEConfig().generate_kwargs
        ace = SD15ACEESSConfig().generate_kwargs
        plus = SD15ACEPlusESSConfig().generate_kwargs
        self.assertEqual(scheduled["resample_mode"], "scheduled")
        self.assertEqual(scheduled["resample_at"], [0.3])
        self.assertEqual(ace["sampler"], "ace")
        self.assertEqual(plus["sampler"], "ace_plus")
        self.assertEqual(ace["resample_mode"], "ess")
        self.assertEqual(plus["ess_threshold"], 0.7)
        self.assertEqual(ace["B"], 5.0)

    def test_summary_records_events_and_normalized_ess(self) -> None:
        rows = [
            {
                "step": 0,
                "progress": 0.0,
                "resampled": 0,
                "normalized_ess_after_increment": 0.9,
                "normalized_ess_after_resampling": 0.9,
                "accepted_correction_fraction": 1.0,
            },
            {
                "step": 1,
                "progress": 0.5,
                "resampled": 1,
                "normalized_ess_after_increment": 0.6,
                "normalized_ess_after_resampling": 1.0,
                "accepted_correction_fraction": 0.4,
                "minimum_stage_ess": 1.8,
                "unique_ancestors": 2,
            },
        ]
        summary = summarize_resampling_diagnostics(
            rows,
            sampler="ace",
            particles=3,
            resample_mode="ess",
            ess_threshold=0.7,
            resample_start=0.0,
            resample_end=1.0,
        )
        self.assertEqual(summary["number_of_resampling_steps"], 1)
        self.assertEqual(summary["resampling_steps"], [1])
        self.assertAlmostEqual(summary["minimum_normalized_ess_after_increment"], 0.6)
        self.assertAlmostEqual(summary["mean_accepted_correction_fraction"], 0.7)
        self.assertAlmostEqual(summary["minimum_accepted_correction_fraction"], 0.4)
        self.assertAlmostEqual(
            summary["fraction_steps_with_truncated_correction"], 0.5
        )

    def test_gate_event_is_counted_without_incremental_ess(self):
        rows = [
            {
                "step": 0,
                "progress": 0.0,
                "resampled": 0,
                "normalized_ess_after_increment": 0.75,
                "normalized_ess_after_resampling": 0.75,
            },
            {
                "step": 1,
                "progress": 0.5,
                "resampled": 1,
                "event": "pilot_gate_final_resample",
            },
        ]
        summary = summarize_resampling_diagnostics(
            rows,
            sampler="rcpt",
            particles=8,
            resample_mode="scheduled",
            ess_threshold=0.7,
            resample_start=0.0,
            resample_end=1.0,
        )
        self.assertEqual(summary["number_of_resampling_steps"], 1)
        self.assertEqual(summary["resampling_steps"], [1])
        self.assertAlmostEqual(summary["mean_normalized_ess_after_increment"], 0.75)
        self.assertEqual(summary["final_normalized_ess"], 1.0)


if __name__ == "__main__":
    unittest.main()
