#!/usr/bin/env python3
"""Analyze matched frozen-controller scaffold-decoration deployments."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from rdkit import Chem

ARMS = ("anchor", "vcg", "rcpt")
DISPLAY = {"anchor": "Anchor", "vcg": "Frozen VCG", "rcpt": "Frozen RCPT"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/crossdocked"))
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--pilot-particles", type=int, required=True)
    parser.add_argument("--pilot-seed", type=int, required=True)
    parser.add_argument("--deploy-seed", type=int, required=True)
    parser.add_argument("--deploy-batch", type=int, required=True)
    parser.add_argument("--deploy-trials", type=int, required=True)
    parser.add_argument(
        "--experiment-mode",
        choices=("corrected", "proposal_only"),
        default="corrected",
    )
    parser.add_argument("--smc-min-median-ess-fraction", type=float, default=0.20)
    parser.add_argument("--smc-min-mean-unique-ancestor-fraction", type=float, default=0.25)
    parser.add_argument("--smc-min-terminal-lineage-fraction", type=float, default=0.10)
    return parser.parse_args()


def read_run_dir(arm_root: Path) -> Path:
    pointer = arm_root / "status" / "ace_plus.run_dir"
    if not pointer.is_file():
        raise FileNotFoundError(f"Missing completed-run pointer: {pointer}")
    path = Path(pointer.read_text().strip())
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def as_float(row: dict[str, str], key: str) -> float:
    try:
        value = float(row.get(key, "nan"))
    except (TypeError, ValueError):
        return float("nan")
    return value


def mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def molecule_annotations(
    rows: list[dict[str, str]],
    *,
    scaffold: Chem.Mol,
) -> tuple[list[str], list[int]]:
    smiles: list[str] = []
    retained: list[int] = []
    for row in rows:
        path = Path(row["ligand_sdf_path"])
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        molecule = Chem.MolFromMolFile(str(path), sanitize=True, removeHs=True) if path.is_file() else None
        if molecule is None:
            smiles.append("")
            retained.append(0)
            continue
        smiles.append(Chem.MolToSmiles(molecule, isomericSmiles=True))
        retained.append(int(molecule.HasSubstructMatch(scaffold)))
    return smiles, retained


def summarize_rows(
    rows: list[dict[str, str]],
    *,
    smiles: list[str],
    scaffold_retained: list[int],
) -> dict[str, float | int]:
    valid_indices = [idx for idx, row in enumerate(rows) if as_float(row, "validity") > 0.5]
    docked_indices = [idx for idx, row in enumerate(rows) if as_float(row, "docking_success") > 0.5]
    valid_docked_indices = sorted(set(valid_indices) & set(docked_indices))
    valid_scaffold_indices = [
        idx for idx in valid_indices if scaffold_retained[idx] > 0
    ]
    valid_scaffold_docked_indices = sorted(
        set(valid_scaffold_indices) & set(docked_indices)
    )
    affinity_improved_indices = [
        idx
        for idx in valid_scaffold_docked_indices
        if math.isfinite(as_float(rows[idx], "reference_affinity"))
        and math.isfinite(as_float(rows[idx], "qvina_affinity"))
        and as_float(rows[idx], "qvina_affinity")
        <= as_float(rows[idx], "reference_affinity")
    ]
    valid_smiles = [smiles[idx] for idx in valid_indices if smiles[idx]]
    useful_smiles = [smiles[idx] for idx in affinity_improved_indices if smiles[idx]]
    candidate_count = max(len(rows), 1)
    return {
        "num_candidates": len(rows),
        "num_valid": len(valid_indices),
        "validity": len(valid_indices) / candidate_count,
        "qed_mean_valid": mean([as_float(rows[idx], "QED") for idx in valid_indices]),
        "sa_mean_valid": mean([as_float(rows[idx], "SA") for idx in valid_indices]),
        "lipinski_mean_valid": mean([as_float(rows[idx], "Lipinski") for idx in valid_indices]),
        "docking_success": len(docked_indices) / candidate_count,
        "qvina_mean_success": mean([as_float(rows[idx], "qvina_affinity") for idx in docked_indices]),
        "qvina_best": min(
            (as_float(rows[idx], "qvina_affinity") for idx in docked_indices),
            default=float("nan"),
        ),
        "valid_and_docked": len(valid_docked_indices) / candidate_count,
        "qvina_mean_valid_success": mean(
            [as_float(rows[idx], "qvina_affinity") for idx in valid_docked_indices]
        ),
        "qvina_best_valid": min(
            (as_float(rows[idx], "qvina_affinity") for idx in valid_docked_indices),
            default=float("nan"),
        ),
        "uniqueness_valid": len(set(valid_smiles)) / max(len(valid_smiles), 1),
        "scaffold_retention_valid": (
            sum(scaffold_retained[idx] for idx in valid_indices) / max(len(valid_indices), 1)
        ),
        "valid_scaffold_yield": len(valid_scaffold_indices) / candidate_count,
        "valid_scaffold_docked_yield": len(valid_scaffold_docked_indices) / candidate_count,
        "valid_scaffold_affinity_improved_yield": len(affinity_improved_indices) / candidate_count,
        "unique_useful_yield": len(set(useful_smiles)) / candidate_count,
        "qvina_improvement_vs_reference_mean_valid_scaffold": mean(
            [
                as_float(rows[idx], "reference_affinity")
                - as_float(rows[idx], "qvina_affinity")
                for idx in valid_scaffold_docked_indices
                if math.isfinite(as_float(rows[idx], "reference_affinity"))
                and math.isfinite(as_float(rows[idx], "qvina_affinity"))
            ]
        ),
    }


def paired_interval(deltas: list[float]) -> tuple[float, float, float]:
    finite = np.asarray([value for value in deltas if math.isfinite(value)], dtype=float)
    if finite.size == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(finite.mean())
    if finite.size == 1:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(20260723)
    draws = rng.choice(finite, size=(10000, finite.size), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return point, float(low), float(high)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def correction_flags(run_dir: Path, task_id: int) -> list[bool]:
    flags: list[bool] = []
    pattern = f"inference/{task_id}/trial_*_diagnostics/ace_plus_diagnostics.csv"
    for path in sorted(run_dir.glob(pattern)):
        with path.open(newline="") as handle:
            row = next(csv.DictReader(handle), None)
        if row is not None:
            flags.append(bool(int(row.get("apply_feynman_kac_correction", "1"))))
    return flags


def require_complete_inference(
    run_dir: Path,
    *,
    task_id: int,
    expected_trials: int,
    expected_particles: int,
) -> dict[str, object]:
    manifest_path = run_dir / "inference_status.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing strict inference manifest: {manifest_path}. "
            "Legacy runs cannot certify complete trial execution."
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Inference manifest is not complete: {manifest_path}")
    tasks = [
        row for row in manifest.get("tasks", [])
        if int(row.get("task_id", -1)) == task_id
    ]
    if len(tasks) != 1:
        raise ValueError(f"Manifest must contain exactly one task {task_id}: {manifest_path}")
    task = tasks[0]
    completed = sorted(int(value) for value in task.get("completed_trials", []))
    if completed != list(range(expected_trials)) or task.get("failed_trials"):
        raise RuntimeError(
            f"Incomplete trial set for task {task_id}: completed={completed}, "
            f"failed={task.get('failed_trials')}"
        )
    if int(task.get("expected_particles_per_trial", -1)) != expected_particles:
        raise ValueError(f"Manifest particle count mismatch: {manifest_path}")
    if int(task.get("num_particle_slots", -1)) != expected_trials * expected_particles:
        raise ValueError(f"Manifest particle-slot count mismatch: {manifest_path}")
    return manifest


def trial_transport_rows(
    run_dir: Path,
    *,
    task_id: int,
    arm: str,
    expected_trials: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for trial in range(expected_trials):
        summary_path = (
            run_dir
            / "inference"
            / str(task_id)
            / f"trial_{trial:03d}_diagnostics"
            / "ace_plus_summary.json"
        )
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing deployment transport summary: {summary_path}")
        summary = json.loads(summary_path.read_text())
        anchor_risk = float(summary["integrated_same_particle_var_anchor"])
        active_risk = float(summary["integrated_same_particle_var_selected"])
        anchor_cess = float(summary["mean_cess_anchor"])
        active_cess = float(summary["mean_cess_selected"])
        rows.extend(
            [
                {
                    "evaluation_path_arm": arm,
                    "trial": trial,
                    "controller": "anchor",
                    "integrated_transport_risk": anchor_risk,
                    "risk_ratio_to_anchor": 1.0,
                    "mean_conditional_ess": anchor_cess,
                },
                {
                    "evaluation_path_arm": arm,
                    "trial": trial,
                    "controller": arm,
                    "integrated_transport_risk": active_risk,
                    "risk_ratio_to_anchor": active_risk / max(anchor_risk, 1e-12),
                    "mean_conditional_ess": active_cess,
                },
            ]
        )
        for key, value in summary.items():
            if not key.startswith("integrated_shadow_var_"):
                continue
            controller = key.removeprefix("integrated_shadow_var_")
            risk = float(value)
            shadow_cess = float(summary[f"mean_shadow_cess_{controller}"])
            rows.append(
                {
                    "evaluation_path_arm": arm,
                    "trial": trial,
                    "controller": controller,
                    "integrated_transport_risk": risk,
                    "risk_ratio_to_anchor": risk / max(anchor_risk, 1e-12),
                    "mean_conditional_ess": shadow_cess,
                }
            )
    # Active and shadow schedules can describe the same controller. Keep one
    # same-state measurement per path/trial/controller after checking agreement.
    deduplicated: dict[tuple[str, int, str], dict[str, object]] = {}
    for row in rows:
        key = (
            str(row["evaluation_path_arm"]),
            int(row["trial"]),
            str(row["controller"]),
        )
        previous = deduplicated.get(key)
        if previous is not None and not np.isclose(
            float(previous["integrated_transport_risk"]),
            float(row["integrated_transport_risk"]),
            rtol=1e-5,
            atol=1e-8,
        ):
            raise ValueError(f"Active/shadow transport-risk disagreement for {key}.")
        if previous is not None and not np.isclose(
            float(previous["mean_conditional_ess"]),
            float(row["mean_conditional_ess"]),
            rtol=1e-5,
            atol=1e-8,
        ):
            raise ValueError(f"Active/shadow conditional-ESS disagreement for {key}.")
        deduplicated[key] = row
    return list(deduplicated.values())


def main() -> None:
    args = parse_args()
    root = args.experiment_root.expanduser().resolve()
    analysis_dir = root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    task = torch.load(
        args.data_root.expanduser().resolve() / "processed" / f"{args.task_id}.pt",
        weights_only=False,
    )
    scaffold = Chem.RemoveHs(task["scaffold"])

    all_candidates: list[dict[str, object]] = []
    arm_summaries: list[dict[str, object]] = []
    trial_summaries: dict[str, list[dict[str, object]]] = {}
    runtime_by_arm: dict[str, dict[str, object]] = {}
    pilot_runtime_by_arm: dict[str, dict[str, object]] = {}
    resampling_by_arm: dict[str, dict[str, object]] = {}
    correction_by_arm: dict[str, list[bool]] = {}
    transport_rows: list[dict[str, object]] = []
    inference_manifest_by_arm: dict[str, dict[str, object]] = {}
    for arm in ARMS:
        run_dir = read_run_dir(root / "deployment" / arm)
        inference_manifest_by_arm[arm] = require_complete_inference(
            run_dir,
            task_id=args.task_id,
            expected_trials=args.deploy_trials,
            expected_particles=args.deploy_batch,
        )
        transport_rows.extend(
            trial_transport_rows(
                run_dir,
                task_id=args.task_id,
                arm=arm,
                expected_trials=args.deploy_trials,
            )
        )
        samples_path = run_dir / "evaluation" / "samples.csv"
        with samples_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows = [row for row in rows if int(row["task_id"]) == args.task_id]
        expected = args.deploy_batch * args.deploy_trials
        if len(rows) != expected:
            raise ValueError(f"{arm} has {len(rows)} evaluated rows; expected {expected}.")
        sample_ids = sorted(int(row["sample_id"]) for row in rows)
        if sample_ids != list(range(expected)):
            raise ValueError(
                f"{arm} evaluation sample IDs do not preserve all particle slots: {sample_ids}"
            )
        smiles, retained = molecule_annotations(rows, scaffold=scaffold)
        for idx, row in enumerate(rows):
            row["arm"] = arm
            row["trial"] = int(row["sample_id"]) // args.deploy_batch
            row["canonical_smiles"] = smiles[idx]
            row["scaffold_retained"] = retained[idx]
            all_candidates.append(row)

        overall = summarize_rows(rows, smiles=smiles, scaffold_retained=retained)
        runtime_path = run_dir / "runtime_profile_summary.json"
        runtime = json.loads(runtime_path.read_text())
        runtime_by_arm[arm] = runtime
        resampling_by_arm[arm] = json.loads((run_dir / "resampling_summary.json").read_text())
        correction_by_arm[arm] = correction_flags(run_dir, args.task_id)
        pilot_run_dir = read_run_dir(root / "pilot" / arm)
        pilot_runtime_by_arm[arm] = json.loads(
            (pilot_run_dir / "runtime_profile_summary.json").read_text()
        )
        schedule = json.loads((root / "schedules" / f"{arm}.json").read_text())
        coefficient_norms = [
            float(np.linalg.norm(entry["coefficients"])) for entry in schedule["steps"]
        ]
        arm_summaries.append(
            {
                "arm": arm,
                "display_name": DISPLAY[arm],
                **overall,
                "mean_schedule_coefficient_norm": float(np.mean(coefficient_norms)),
                "max_schedule_coefficient_norm": float(np.max(coefficient_norms)),
                "mean_sampling_seconds": runtime["mean_sampling_seconds"],
                "mean_cached_expert_field_evaluations": runtime[
                    "mean_cached_expert_field_evaluations"
                ],
                "mean_proposal_solve_calls": runtime["mean_proposal_solve_calls"],
                "mean_resampling_events_per_trial": resampling_by_arm[arm][
                    "mean_events_per_condition_trial"
                ],
                "resampling_event_rate": resampling_by_arm[arm]["resampling_event_rate"],
                "median_ess_fraction": resampling_by_arm[arm].get(
                    "median_ess_fraction_before_resampling"
                ),
                "mean_unique_ancestor_fraction_at_resampling": resampling_by_arm[arm].get(
                    "mean_unique_ancestor_fraction_at_resampling"
                ),
                "terminal_unique_initial_lineage_fraction": resampling_by_arm[arm].get(
                    "mean_terminal_unique_initial_lineage_fraction"
                ),
            }
        )

        trial_rows: list[dict[str, object]] = []
        for trial in range(args.deploy_trials):
            indices = [
                idx for idx, row in enumerate(rows)
                if int(row["sample_id"]) // args.deploy_batch == trial
            ]
            trial_metrics = summarize_rows(
                [rows[idx] for idx in indices],
                smiles=[smiles[idx] for idx in indices],
                scaffold_retained=[retained[idx] for idx in indices],
            )
            trial_rows.append({"arm": arm, "trial": trial, **trial_metrics})
        trial_summaries[arm] = trial_rows

    write_csv(analysis_dir / "candidate_metrics.csv", all_candidates)
    write_csv(analysis_dir / "arm_summary.csv", arm_summaries)
    write_csv(
        analysis_dir / "trial_summary.csv",
        [row for arm in ARMS for row in trial_summaries[arm]],
    )
    write_csv(analysis_dir / "transport_same_state_risk.csv", transport_rows)

    same_state_expected = {
        (evaluation_arm, trial, controller)
        for evaluation_arm in ARMS
        for trial in range(args.deploy_trials)
        for controller in ARMS
    }
    same_state_observed = {
        (
            str(row["evaluation_path_arm"]),
            int(row["trial"]),
            str(row["controller"]),
        )
        for row in transport_rows
    }
    same_state_shadow_complete = same_state_observed == same_state_expected
    if not same_state_shadow_complete:
        missing = sorted(same_state_expected - same_state_observed)
        extra = sorted(same_state_observed - same_state_expected)
        raise RuntimeError(
            "The same-state transport comparison is incomplete. "
            f"Missing={missing}; extra={extra}. Deployment must evaluate all three "
            "frozen schedules as shadows on every arm/trial."
        )

    transport_summary_rows: list[dict[str, object]] = []
    for evaluation_arm in ARMS:
        path_rows = [
            row for row in transport_rows if row["evaluation_path_arm"] == evaluation_arm
        ]
        for controller in ARMS:
            controller_rows = [
                row for row in path_rows if row["controller"] == controller
            ]
            if len(controller_rows) != args.deploy_trials:
                continue
            ratios = [float(row["risk_ratio_to_anchor"]) for row in controller_rows]
            cess = [float(row["mean_conditional_ess"]) for row in controller_rows]
            transport_summary_rows.append(
                {
                    "evaluation_path_arm": evaluation_arm,
                    "controller": controller,
                    "num_independent_trials": len(ratios),
                    "mean_risk_ratio_to_anchor": mean(ratios),
                    "mean_variance_reduction_vs_anchor": 1.0 - mean(ratios),
                    "mean_conditional_ess": mean(cess),
                }
            )
    write_csv(analysis_dir / "transport_same_state_summary.csv", transport_summary_rows)

    comparison_rows: list[dict[str, object]] = []
    metric_directions = {
        "validity": "higher",
        "qed_mean_valid": "higher",
        "sa_mean_valid": "higher",
        "docking_success": "higher",
        "valid_and_docked": "higher",
        "qvina_best_valid": "lower",
        "uniqueness_valid": "higher",
        "scaffold_retention_valid": "higher",
        "valid_scaffold_yield": "higher",
        "valid_scaffold_docked_yield": "higher",
        "valid_scaffold_affinity_improved_yield": "higher",
        "unique_useful_yield": "higher",
        "qvina_improvement_vs_reference_mean_valid_scaffold": "higher",
    }
    for baseline in ("anchor", "vcg"):
        for metric, direction in metric_directions.items():
            deltas = [
                float(trial_summaries["rcpt"][trial][metric])
                - float(trial_summaries[baseline][trial][metric])
                for trial in range(args.deploy_trials)
            ]
            estimate, low, high = paired_interval(deltas)
            comparison_rows.append(
                {
                    "comparison": f"rcpt_minus_{baseline}",
                    "metric": metric,
                    "preferred_direction": direction,
                    "mean_paired_delta": estimate,
                    "bootstrap_95_low": low,
                    "bootstrap_95_high": high,
                    "num_independent_trials": args.deploy_trials,
                }
            )
    write_csv(analysis_dir / "paired_comparisons.csv", comparison_rows)

    nfe_values = [
        float(runtime_by_arm[arm]["mean_cached_expert_field_evaluations"]) for arm in ARMS
    ]
    total_nfe_values = [
        float(pilot_runtime_by_arm[arm]["mean_cached_expert_field_evaluations"])
        + args.deploy_trials
        * float(runtime_by_arm[arm]["mean_cached_expert_field_evaluations"])
        for arm in ARMS
    ]
    stabilization_selection_path = root / "calibration" / "selection.json"
    stabilization_selection = (
        json.loads(stabilization_selection_path.read_text())
        if stabilization_selection_path.is_file()
        else None
    )
    calibration_nfe = 0.0
    calibration_seed_disjoint = True
    if stabilization_selection is not None:
        calibration_run_dir = read_run_dir(root / "calibration" / "anchor")
        calibration_runtime = json.loads(
            (calibration_run_dir / "runtime_profile_summary.json").read_text()
        )
        calibration_nfe = float(
            calibration_runtime["mean_cached_expert_field_evaluations"]
        )
        total_nfe_values[ARMS.index("rcpt")] += calibration_nfe
        calibration_seed = int(stabilization_selection["calibration_seed"])
        calibration_seed_disjoint = calibration_seed not in {
            args.pilot_seed,
            *(args.deploy_seed + trial for trial in range(args.deploy_trials)),
        }
    solve_values = [float(runtime_by_arm[arm]["mean_proposal_solve_calls"]) for arm in ARMS]
    expected_correction = args.experiment_mode == "corrected"
    observed_corrections = [
        value for arm in ARMS for value in correction_by_arm[arm]
    ]
    resampling_rates = {
        arm: float(resampling_by_arm[arm]["resampling_event_rate"]) for arm in ARMS
    }
    correction_trace_complete = all(
        len(correction_by_arm[arm]) == args.deploy_trials for arm in ARMS
    )

    def minimum_resampling_value(
        key: str,
        *,
        no_event_default: float | None = None,
    ) -> float:
        values = []
        for arm in ARMS:
            value = resampling_by_arm[arm].get(key)
            if (
                value is None
                and no_event_default is not None
                and int(resampling_by_arm[arm]["number_of_resampling_events"]) == 0
            ):
                value = no_event_default
            if value is None:
                return float("nan")
            values.append(float(value))
        return min(values)

    median_ess_floor = minimum_resampling_value(
        "median_ess_fraction_before_resampling"
    )
    unique_ancestor_floor = minimum_resampling_value(
        "mean_unique_ancestor_fraction_at_resampling",
        no_event_default=1.0,
    )
    terminal_lineage_floor = minimum_resampling_value(
        "mean_terminal_unique_initial_lineage_fraction"
    )
    if args.experiment_mode == "corrected":
        smc_ess_gate = (
            math.isfinite(median_ess_floor)
            and median_ess_floor >= args.smc_min_median_ess_fraction
        )
        smc_ancestor_gate = (
            math.isfinite(unique_ancestor_floor)
            and unique_ancestor_floor >= args.smc_min_mean_unique_ancestor_fraction
        )
        smc_lineage_gate = (
            math.isfinite(terminal_lineage_floor)
            and terminal_lineage_floor >= args.smc_min_terminal_lineage_fraction
        )
    else:
        smc_ess_gate = smc_ancestor_gate = smc_lineage_gate = True

    def json_finite_or_none(value: float) -> float | None:
        return value if math.isfinite(value) else None

    checks = {
        "experiment_mode": args.experiment_mode,
        "expected_feynman_kac_correction": expected_correction,
        "observed_feynman_kac_correction": correction_by_arm,
        "all_requested_trials_completed": all(
            manifest.get("status") == "complete"
            for manifest in inference_manifest_by_arm.values()
        ),
        "same_state_shadow_comparison_complete": same_state_shadow_complete,
        "correction_diagnostic_trace_complete": correction_trace_complete,
        "correction_mode_matched": correction_trace_complete
        and bool(observed_corrections)
        and all(value == expected_correction for value in observed_corrections),
        "deployment_nfe_matched": bool(np.allclose(nfe_values, nfe_values[0], rtol=0, atol=0)),
        "pilot_plus_deployment_nfe_matched": bool(
            np.allclose(total_nfe_values, total_nfe_values[0], rtol=0, atol=0)
        ),
        "stabilization_selection": stabilization_selection,
        "calibration_cached_expert_field_evaluations": calibration_nfe,
        "calibration_seed_disjoint": calibration_seed_disjoint,
        "controller_estimation_cost_matched_or_disclosed": (
            stabilization_selection is not None
            or bool(np.allclose(total_nfe_values, total_nfe_values[0], rtol=0, atol=0))
        ),
        "no_online_controller_fits_in_deployment": bool(np.allclose(solve_values, 0.0)),
        "deployment_cached_expert_field_evaluations": dict(zip(ARMS, nfe_values, strict=True)),
        "deployment_proposal_solve_calls": dict(zip(ARMS, solve_values, strict=True)),
        "pilot_plus_deployment_cached_expert_field_evaluations": dict(
            zip(ARMS, total_nfe_values, strict=True)
        ),
        "pilot_particles_per_arm": args.pilot_particles,
        "pilot_seed": args.pilot_seed,
        "deployment_seed_start": args.deploy_seed,
        "pilot_deployment_seeds_disjoint": args.pilot_seed not in {
            args.deploy_seed + trial for trial in range(args.deploy_trials)
        },
        "deployment_particles_per_trial": args.deploy_batch,
        "independent_deployment_trials": args.deploy_trials,
        "deployment_resampling_event_rate": resampling_rates,
        "resampling_event_times_matched": len(
            {
                float(resampling_by_arm[arm]["mean_events_per_condition_trial"])
                for arm in ARMS
            }
        )
        == 1,
        "no_excessive_resampling": max(
            float(resampling_by_arm[arm]["resampling_event_rate"]) for arm in ARMS
        )
        < 0.5,
        "smc_median_ess_gate": smc_ess_gate,
        "smc_unique_ancestor_gate": smc_ancestor_gate,
        "smc_terminal_lineage_gate": smc_lineage_gate,
        "smc_fidelity_gate_pass": smc_ess_gate and smc_ancestor_gate and smc_lineage_gate,
        "smc_gate_thresholds": {
            "minimum_median_ess_fraction": args.smc_min_median_ess_fraction,
            "minimum_mean_unique_ancestor_fraction": (
                args.smc_min_mean_unique_ancestor_fraction
            ),
            "minimum_terminal_lineage_fraction": args.smc_min_terminal_lineage_fraction,
        },
        "observed_smc_gate_floors": {
            "median_ess_fraction": json_finite_or_none(median_ess_floor),
            "mean_unique_ancestor_fraction_at_resampling": json_finite_or_none(
                unique_ancestor_floor
            ),
            "terminal_unique_initial_lineage_fraction": json_finite_or_none(
                terminal_lineage_floor
            ),
        },
        "no_resampling_in_proposal_only": (
            args.experiment_mode != "proposal_only"
            or all(value == 0.0 for value in resampling_rates.values())
        ),
    }
    checks["all_required_checks_pass"] = all(
        bool(checks[key])
        for key in (
            "all_requested_trials_completed",
            "same_state_shadow_comparison_complete",
            "correction_diagnostic_trace_complete",
            "correction_mode_matched",
            "deployment_nfe_matched",
            "controller_estimation_cost_matched_or_disclosed",
            "no_online_controller_fits_in_deployment",
            "pilot_deployment_seeds_disjoint",
            "calibration_seed_disjoint",
            "no_resampling_in_proposal_only",
            "smc_fidelity_gate_pass",
        )
    )
    (analysis_dir / "protocol_checks.json").write_text(
        json.dumps(checks, indent=2, allow_nan=False) + "\n"
    )

    figure_metrics = [
        ("valid_scaffold_yield", "Valid scaffold yield ↑"),
        ("qed_mean_valid", "QED (valid) ↑"),
        ("sa_mean_valid", "SA (valid) ↑"),
        ("valid_scaffold_affinity_improved_yield", "Useful hit yield ↑"),
        ("qvina_improvement_vs_reference_mean_valid_scaffold", "Affinity improvement ↑"),
        ("unique_useful_yield", "Unique useful yield ↑"),
    ]
    colors = ["#777777", "#4477AA", "#CC6677"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    for axis, (metric, title) in zip(axes.flat, figure_metrics, strict=True):
        values = [float(next(row[metric] for row in arm_summaries if row["arm"] == arm)) for arm in ARMS]
        axis.bar([DISPLAY[arm] for arm in ARMS], values, color=colors)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=18)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle(
        f"CrossDocked scaffold task {args.task_id}: frozen pilot→deployment "
        f"[{args.experiment_mode}] (pilot N={args.pilot_particles}, "
        f"deployment N={args.deploy_batch}×{args.deploy_trials})"
    )
    fig.tight_layout()
    fig.savefig(analysis_dir / "scaffold_pilot_deployment.pdf")
    fig.savefig(analysis_dir / "scaffold_pilot_deployment.png", dpi=180)
    plt.close(fig)

    summary_lookup = {row["arm"]: row for row in arm_summaries}
    report = [
        "# Frozen-controller scaffold pilot/deployment report",
        "",
        f"- CrossDocked task: `{args.task_id}`",
        f"- Sampling mode: `{args.experiment_mode}`",
        f"- Independent pilot: `N={args.pilot_particles}`; deployment: `N={args.deploy_batch}` × "
        f"`{args.deploy_trials}` seed-matched trial(s) per arm",
        f"- Deployment NFE matched: `{checks['deployment_nfe_matched']}`",
        f"- Pilot + deployment NFE matched: `{checks['pilot_plus_deployment_nfe_matched']}`",
        f"- Extra calibration NFE disclosed: `{checks['calibration_cached_expert_field_evaluations']}`",
        f"- Calibration seed disjoint: `{checks['calibration_seed_disjoint']}`",
        f"- Pilot/deployment seeds disjoint: `{checks['pilot_deployment_seeds_disjoint']}`",
        f"- Online controller fits during deployment: `{not checks['no_online_controller_fits_in_deployment']}`",
        f"- Resampling event times matched: `{checks['resampling_event_times_matched']}`",
        f"- No excessive resampling: `{checks['no_excessive_resampling']}`",
        f"- Correction mode matches request: `{checks['correction_mode_matched']}`",
        f"- No proposal-only resampling: `{checks['no_resampling_in_proposal_only']}`",
        f"- All requested trials completed: `{checks['all_requested_trials_completed']}`",
        f"- SMC fidelity gate: `{checks['smc_fidelity_gate_pass']}`",
        f"- All required checks pass: `{checks['all_required_checks_pass']}`",
        "",
        "| Arm | Validity | Valid scaffold | Useful hit | Unique useful | QED | SA | Scaffold retained |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        row = summary_lookup[arm]
        report.append(
            f"| {DISPLAY[arm]} | {row['validity']:.3f} | "
            f"{row['valid_scaffold_yield']:.3f} | "
            f"{row['valid_scaffold_affinity_improved_yield']:.3f} | "
            f"{row['unique_useful_yield']:.3f} | {row['qed_mean_valid']:.3f} | "
            f"{row['sa_mean_valid']:.3f} | "
            f"{row['scaffold_retention_valid']:.3f} |"
        )
    report.append("")
    if args.deploy_trials == 1:
        report.append(
            "With one deployment trial, comparisons are descriptive. Use `DEPLOY_TRIALS>=4` "
            "for paired trial-level uncertainty; candidates within one interacting particle "
            "ensemble are not independent replicates."
        )
    else:
        report.append(
            f"Uncertainty uses {args.deploy_trials} independent, seed-matched deployment ensembles. "
            "Candidates within an ensemble are not treated as independent replicates."
        )
    if args.experiment_mode == "proposal_only":
        report.extend(
            [
                "",
                "This is a direct-proposal ablation: Feynman–Kac path weighting and all "
                "resampling are disabled in both pilot and deployment. It measures generator "
                "quality under each frozen controller, not corrected SMC target fidelity.",
            ]
        )
    if stabilization_selection is not None:
        report.extend(
            [
                "",
                "The RCPT arm uses rank-restricted, temporally pooled candidates. "
                "Its penalty scale was chosen using only same-state transport risk "
                "on a disjoint calibration trajectory before deployment. This extra "
                "controller-estimation cost is disclosed rather than called matched "
                "and can be amortized over repeated generation for the same target.",
            ]
        )
    report.extend(
        [
            "",
            "The transport-primary files evaluate every frozen schedule on the same "
            "pre-propagation states and particle weights within each independent "
            "deployment path. These counterfactual diagnostics match the theorem's "
            "conditional drift-risk target more directly than downstream chemistry. "
            "They do not claim that three controllers induce identical future state paths.",
            "",
            "`Valid scaffold yield` is valid and scaffold-retaining output per requested "
            "particle slot. `Useful hit yield` additionally requires successful docking "
            "with QVina affinity no worse than the task's reference ligand. `Unique useful "
            "yield` counts unique SMILES satisfying all of those conditions. These are "
            "predeclared practical secondary outcomes, not controller-fitting objectives.",
            "",
            "See `transport_same_state_summary.csv`, `paired_comparisons.csv`, "
            "`protocol_checks.json`, and "
            "`scaffold_pilot_deployment.pdf` for the statistical and protocol checks.",
        ]
    )
    (analysis_dir / "report.md").write_text("\n".join(report) + "\n")
    print(f"wrote analysis to {analysis_dir}")
    print(f"read {analysis_dir / 'report.md'}")


if __name__ == "__main__":
    main()
