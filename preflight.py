from __future__ import annotations

from pathlib import Path


REQUIRED = (
    "rcpt/controller.py",
    "molecule/scripts/prepare_matched_scaffold_schedules.py",
    "molecule/scripts/build_frozen_controller_schedule.py",
    "molecule/scripts/build_stabilized_controller_schedules.py",
    "molecule/scripts/build_scaffold_component_schedules.py",
    "molecule/scripts/build_scaffold_loo_simple_schedules.py",
    "molecule/scripts/build_scaffold_matched_selector_schedules.py",
    "image/dlsm_rcpt/compute_all_cleanfid.py",
    "image/dlsm_rcpt/compute_dinov2_clip_metrics.py",
    "image/scripts/build_prompt_frozen_schedules.py",
    "third_party/EEGSDE/analyze_reward_tilted_rcpt_multi.py",
    "third_party/EEGSDE/analyze_reward_tilted_rcpt_replicates.py",
    "third_party/EEGSDE/analyze_reward_tilted_rcpt_unique_hits.py",
    "scripts/analyze_reward_smc_basis12_stress.py",
    "image/dlsm_rcpt/geometry.py",
    "image/dlsm_rcpt/historical_pc.py",
    "image/dlsm_rcpt/revision_pc.py",
    "image/tests/test_cifar_fk_residual_identity.py",
    "rcpt/binary_calibration.py",
    "rcpt/ridge_path_audit.py",
    "scripts/run_revision.py",
    "scripts/prepare_cifar_sweep.py",
    "figures/figure1.svg",
    "third_party/EEGSDE/qm9/analyze.py",
    "third_party/EEGSDE/qm9/visualizer.py",
    "third_party/EEGSDE/qm9/data/prepare/__init__.py",
    "third_party/EEGSDE/qm9/data/prepare/qm9.py",
)


def main() -> None:
    root = Path(__file__).resolve().parent
    missing = [path for path in REQUIRED if not (root / path).is_file()]
    tsv_files = sorted(root.rglob("*.tsv"))
    if missing:
        raise SystemExit("Missing required local files:\n" + "\n".join(missing))
    if tsv_files:
        names = "\n".join(str(path.relative_to(root)) for path in tsv_files)
        raise SystemExit("Unexpected TSV files:\n" + names)
    print(f"Preflight passed: {len(REQUIRED)} required files present; no TSV files.")


if __name__ == "__main__":
    main()
