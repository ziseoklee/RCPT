#!/usr/bin/env python3
"""Audit the full matched-compute N_fit=24/N_deploy=64 VCG scaffold study."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from analyze_scaffold_pilot_deployment import (
    correction_flags,
    molecule_annotations,
    read_run_dir,
    require_complete_inference,
    summarize_rows,
    trial_transport_rows,
)


METRICS = (
    ("active_path_risk_ratio_to_anchor", "Held-out risk / Anchor", "lower"),
    ("failure_rate", "Invalid/failure rate", "lower"),
    ("validity", "Validity", "higher"),
    ("scaffold_retention_valid", "Scaffold retention among valid", "higher"),
    ("valid_scaffold_yield", "Valid scaffold yield", "higher"),
    (
        "valid_scaffold_affinity_improved_yield",
        "Affinity-improved scaffold yield",
        "higher",
    ),
    ("unique_useful_yield", "Unique useful yield", "higher"),
    ("qed_mean_valid", "QED among valid", "higher"),
    ("sa_mean_valid", "SA among valid", "higher"),
    ("docking_success", "Docking success", "higher"),
    ("qvina_best_valid", "Best valid QVina", "lower"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/crossdocked"))
    parser.add_argument("--task-ids", type=int, nargs="+", required=True)
    parser.add_argument("--pilot-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--pilot-particles", type=int, default=24)
    parser.add_argument("--deploy-particles", type=int, default=64)
    parser.add_argument("--deploy-trials", type=int, default=1)
    parser.add_argument("--bootstrap-draws", type=int, default=20_000)
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="write an explicitly incomplete audit instead of failing",
    )
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_samples(run_dir: Path, task_id: int) -> list[dict[str, str]]:
    path = run_dir / "evaluation" / "samples.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return [
            row for row in csv.DictReader(handle)
            if int(row["task_id"]) == task_id
        ]


def finite(values: list[float]) -> np.ndarray:
    return np.asarray([value for value in values if math.isfinite(value)], dtype=float)


def bootstrap_mean_intervals(
    rows: list[dict[str, object]],
    *,
    key: str,
    task_ids: list[int],
    draws: int,
    seed: int,
) -> dict[str, float | int]:
    by_task: dict[int, np.ndarray] = {}
    for task_id in task_ids:
        values = finite(
            [
                float(row[key])
                for row in rows
                if int(row["task_id"]) == task_id
            ]
        )
        if values.size:
            by_task[task_id] = values
    if not by_task:
        return {
            "mean": float("nan"),
            "pocket_bootstrap_95_low": float("nan"),
            "pocket_bootstrap_95_high": float("nan"),
            "pocket_pilot_bootstrap_95_low": float("nan"),
            "pocket_pilot_bootstrap_95_high": float("nan"),
            "num_finite_pockets": 0,
            "num_finite_units": 0,
        }

    tasks = np.asarray(sorted(by_task), dtype=int)
    pocket_means = np.asarray(
        [by_task[int(task_id)].mean() for task_id in tasks],
        dtype=float,
    )
    point = float(pocket_means.mean())
    rng = np.random.default_rng(seed)
    pocket_draws = np.empty(draws, dtype=float)
    hierarchical_draws = np.empty(draws, dtype=float)
    for draw in range(draws):
        selected = rng.integers(0, len(tasks), size=len(tasks))
        pocket_draws[draw] = float(pocket_means[selected].mean())
        within = []
        for index in selected:
            values = by_task[int(tasks[index])]
            within.append(
                float(rng.choice(values, size=values.size, replace=True).mean())
            )
        hierarchical_draws[draw] = float(np.mean(within))
    pocket_low, pocket_high = np.quantile(pocket_draws, (0.025, 0.975))
    hierarchical_low, hierarchical_high = np.quantile(
        hierarchical_draws, (0.025, 0.975)
    )
    return {
        "mean": point,
        "pocket_bootstrap_95_low": float(pocket_low),
        "pocket_bootstrap_95_high": float(pocket_high),
        "pocket_pilot_bootstrap_95_low": float(hierarchical_low),
        "pocket_pilot_bootstrap_95_high": float(hierarchical_high),
        "num_finite_pockets": len(tasks),
        "num_finite_units": int(sum(len(values) for values in by_task.values())),
    }


def summarize_unit(
    unit_root: Path,
    *,
    data_root: Path,
    task_id: int,
    pilot_seed: int,
    pilot_particles: int,
    deploy_particles: int,
    deploy_trials: int,
) -> dict[str, object]:
    run_dir = read_run_dir(unit_root / "deployment" / "vcg")
    require_complete_inference(
        run_dir,
        task_id=task_id,
        expected_trials=deploy_trials,
        expected_particles=deploy_particles,
    )
    rows = read_samples(run_dir, task_id)
    expected = deploy_particles * deploy_trials
    if len(rows) != expected:
        raise ValueError(f"{unit_root} has {len(rows)} evaluated rows; expected {expected}")
    sample_ids = sorted(int(row["sample_id"]) for row in rows)
    if sample_ids != list(range(expected)):
        raise ValueError(f"{unit_root} does not retain every deployment particle slot")
    required_columns = {
        "validity",
        "QED",
        "SA",
        "docking_success",
        "qvina_affinity",
        "reference_affinity",
        "ligand_sdf_path",
    }
    missing_columns = required_columns - set(rows[0])
    if missing_columns:
        raise ValueError(
            f"{unit_root} is missing full-evaluation columns: {sorted(missing_columns)}"
        )

    task = torch.load(
        data_root / "processed" / f"{task_id}.pt",
        weights_only=False,
    )
    scaffold = Chem.RemoveHs(task["scaffold"])
    smiles, retained = molecule_annotations(rows, scaffold=scaffold)
    downstream = summarize_rows(
        rows,
        smiles=smiles,
        scaffold_retained=retained,
    )

    transport = trial_transport_rows(
        run_dir,
        task_id=task_id,
        arm="vcg",
        expected_trials=deploy_trials,
    )
    risk = [
        float(row["risk_ratio_to_anchor"])
        for row in transport
        if row["evaluation_path_arm"] == "vcg" and row["controller"] == "vcg"
    ]
    if len(risk) != deploy_trials or not np.all(np.isfinite(risk)):
        raise ValueError(f"{unit_root} lacks a finite VCG risk ratio for every trial")

    schedule_path = unit_root / "schedules" / "vcg.json"
    schedule = json.loads(schedule_path.read_text())
    pilot = schedule.get("pilot", {})
    if int(pilot.get("particles", -1)) != pilot_particles:
        raise ValueError(f"{schedule_path} has the wrong pilot particle count")
    if int(pilot.get("seed", -1)) != pilot_seed:
        raise ValueError(f"{schedule_path} has the wrong pilot seed")
    if schedule.get("controller_name") != "frozen_vcg_fit24":
        raise ValueError(f"{schedule_path} is not the matched-compute VCG schedule")

    if any(correction_flags(run_dir, task_id)):
        raise ValueError(f"{unit_root} unexpectedly enabled Feynman--Kac correction")
    resampling = json.loads((run_dir / "resampling_summary.json").read_text())
    if float(resampling.get("mean_events_per_condition_trial", -1)) != 0.0:
        raise ValueError(f"{unit_root} unexpectedly resampled in proposal-only mode")
    runtime = json.loads((run_dir / "runtime_profile_summary.json").read_text())
    coefficient_norms = [
        float(np.linalg.norm(step["coefficients"])) for step in schedule["steps"]
    ]
    effective_ranks = [
        float(step["effective_rank"]) for step in schedule["steps"]
    ]
    return {
        "task_id": task_id,
        "pilot_seed": pilot_seed,
        "run_dir": str(run_dir),
        **downstream,
        "failure_rate": 1.0 - float(downstream["validity"]),
        "active_path_risk_ratio_to_anchor": float(np.mean(risk)),
        "mean_schedule_coefficient_norm": float(np.mean(coefficient_norms)),
        "max_schedule_coefficient_norm": float(np.max(coefficient_norms)),
        "mean_effective_rank": float(np.mean(effective_ranks)),
        "mean_sampling_seconds": float(runtime["mean_sampling_seconds"]),
        "mean_cached_expert_field_evaluations": float(
            runtime["mean_cached_expert_field_evaluations"]
        ),
    }


def main() -> None:
    args = parse_args()
    root = args.study_root.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    output = root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    task_ids = list(dict.fromkeys(args.task_ids))
    pilot_seeds = list(dict.fromkeys(args.pilot_seeds))
    if len(task_ids) != len(args.task_ids) or len(pilot_seeds) != len(args.pilot_seeds):
        raise ValueError("Task IDs and pilot seeds must be unique")

    unit_rows: list[dict[str, object]] = []
    missing: list[dict[str, object]] = []
    for task_id in task_ids:
        for pilot_seed in pilot_seeds:
            unit_root = root / f"task_{task_id}" / f"pilot_{pilot_seed}"
            try:
                unit_rows.append(
                    summarize_unit(
                        unit_root,
                        data_root=data_root,
                        task_id=task_id,
                        pilot_seed=pilot_seed,
                        pilot_particles=args.pilot_particles,
                        deploy_particles=args.deploy_particles,
                        deploy_trials=args.deploy_trials,
                    )
                )
            except (FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
                missing.append(
                    {
                        "task_id": task_id,
                        "pilot_seed": pilot_seed,
                        "error": repr(error),
                    }
                )

    expected_units = len(task_ids) * len(pilot_seeds)
    if missing and not args.allow_missing:
        preview = "\n".join(
            f"task={row['task_id']} seed={row['pilot_seed']}: {row['error']}"
            for row in missing[:10]
        )
        raise RuntimeError(
            f"Matched-compute audit is incomplete: {len(missing)}/{expected_units} "
            f"units missing or invalid.\n{preview}"
        )
    if not unit_rows:
        raise RuntimeError("No complete matched-compute VCG units were found")

    write_csv(output / "unit_summary.csv", unit_rows)
    if missing:
        write_csv(output / "missing_or_invalid_units.csv", missing)

    pocket_rows: list[dict[str, object]] = []
    for task_id in task_ids:
        selected = [row for row in unit_rows if int(row["task_id"]) == task_id]
        if not selected:
            continue
        row: dict[str, object] = {
            "task_id": task_id,
            "num_pilot_seeds": len(selected),
        }
        for key, _, _ in METRICS:
            values = finite([float(item[key]) for item in selected])
            row[key] = float(values.mean()) if values.size else float("nan")
        pocket_rows.append(row)
    write_csv(output / "pocket_summary.csv", pocket_rows)

    pilot_rows: list[dict[str, object]] = []
    for pilot_seed in pilot_seeds:
        selected = [
            row for row in unit_rows if int(row["pilot_seed"]) == pilot_seed
        ]
        if not selected:
            continue
        row = {
            "pilot_seed": pilot_seed,
            "num_pockets": len({int(item["task_id"]) for item in selected}),
        }
        for key, _, _ in METRICS:
            values = finite([float(item[key]) for item in selected])
            row[key] = float(values.mean()) if values.size else float("nan")
        pilot_rows.append(row)
    write_csv(output / "pilot_summary.csv", pilot_rows)

    aggregate_rows: list[dict[str, object]] = []
    for metric_index, (key, label, direction) in enumerate(METRICS):
        interval = bootstrap_mean_intervals(
            unit_rows,
            key=key,
            task_ids=task_ids,
            draws=args.bootstrap_draws,
            seed=20260730 + metric_index,
        )
        values = finite([float(row[key]) for row in unit_rows])
        aggregate_rows.append(
            {
                "metric": key,
                "label": label,
                "direction": direction,
                **interval,
                "unit_median": (
                    float(np.median(values)) if values.size else float("nan")
                ),
                "unit_p90": (
                    float(np.quantile(values, 0.90)) if values.size else float("nan")
                ),
                "unit_p95": (
                    float(np.quantile(values, 0.95)) if values.size else float("nan")
                ),
            }
        )
    write_csv(output / "aggregate_summary.csv", aggregate_rows)

    risk_values = finite(
        [float(row["active_path_risk_ratio_to_anchor"]) for row in unit_rows]
    )
    checks = {
        "schema_version": 1,
        "experiment": "matched_compute_vcg_fit24_deploy64",
        "proposal_only": True,
        "fit_particles": args.pilot_particles,
        "deploy_particles": args.deploy_particles,
        "deploy_trials": args.deploy_trials,
        "task_ids": task_ids,
        "pilot_seeds": pilot_seeds,
        "expected_units": expected_units,
        "completed_valid_units": len(unit_rows),
        "missing_or_invalid_units": len(missing),
        "all_required_checks_pass": not missing and len(unit_rows) == expected_units,
        "total_deployment_candidates": int(
            sum(int(row["num_candidates"]) for row in unit_rows)
        ),
        "vcg_risk_below_anchor_units": int(np.count_nonzero(risk_values < 1.0)),
        "vcg_risk_units": int(risk_values.size),
        "uncertainty_units": {
            "primary": "pocket means over fit seeds",
            "pocket_bootstrap": "resample pockets after averaging fit seeds",
            "pocket_pilot_bootstrap": (
                "resample pockets, then fit-seed units within selected pockets"
            ),
        },
    }
    (output / "protocol_checks.json").write_text(json.dumps(checks, indent=2))

    lookup = {row["metric"]: row for row in aggregate_rows}
    lines = [
        "# Matched-compute VCG scaffold audit",
        "",
        f"- Controller fit: ordinary frozen VCG on `N={args.pilot_particles}` particles.",
        f"- Independent deployment: proposal-only `N={args.deploy_particles}`.",
        f"- Complete pocket–fit-seed units: `{len(unit_rows)}/{expected_units}`.",
        f"- Pockets: `{len(pocket_rows)}`; fit seeds: `{len(pilot_rows)}`.",
        f"- Evaluated deployment candidates: `{checks['total_deployment_candidates']}`.",
        "- Point estimates give equal weight to pockets after averaging fit seeds.",
        "- Both pocket-only and pocket×fit-seed hierarchical bootstrap intervals "
        "are reported; deployment particles are never treated as replicates.",
        "",
        "| Metric | Pocket mean | Pocket bootstrap 95% CI | Pocket×fit-seed 95% CI |",
        "|---|---:|---:|---:|",
    ]
    for key, label, _ in METRICS:
        row = lookup[key]
        lines.append(
            f"| {label} | {row['mean']:.4f} | "
            f"[{row['pocket_bootstrap_95_low']:.4f}, "
            f"{row['pocket_bootstrap_95_high']:.4f}] | "
            f"[{row['pocket_pilot_bootstrap_95_low']:.4f}, "
            f"{row['pocket_pilot_bootstrap_95_high']:.4f}] |"
        )
    risk = lookup["active_path_risk_ratio_to_anchor"]
    lines.extend(
        [
            "",
            "## Risk distribution",
            "",
            f"- Unit median: `{risk['unit_median']:.4f}`.",
            f"- Unit P90 / P95: `{risk['unit_p90']:.4f}` / `{risk['unit_p95']:.4f}`.",
            f"- Risk below Anchor: `{checks['vcg_risk_below_anchor_units']}/"
            f"{checks['vcg_risk_units']}` units.",
            "",
            "This experiment matches the total 24 trajectory controller-estimation "
            "budget of the scaffold RCPT-S protocol. It does not by itself match "
            "RCPT-S's rank-2 candidate class or held-out selection mechanism; those "
            "remain separate method-attribution controls.",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines))
    print(f"wrote {output / 'report.md'}")
    print(f"wrote {output / 'unit_summary.csv'}")
    print(f"wrote {output / 'aggregate_summary.csv'}")


if __name__ == "__main__":
    main()
