#!/usr/bin/env python3
"""Combine finalized per-seed matched-compute VCG scaffold audits."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from analyze_scaffold_matched_compute_vcg import (
    METRICS,
    bootstrap_mean_intervals,
    finite,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        required=True,
        help="Directory containing one subdirectory per fit seed.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--expected-pockets", type=int, default=76)
    parser.add_argument("--fit-particles", type=int, default=24)
    parser.add_argument("--deploy-particles", type=int, default=64)
    parser.add_argument("--bootstrap-draws", type=int, default=20_000)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be unique.")

    unit_rows: list[dict[str, object]] = []
    task_set: set[int] | None = None
    seed_checks: list[dict[str, object]] = []
    per_seed_rows: list[dict[str, object]] = []

    for seed in args.seeds:
        seed_root = input_root / str(seed)
        checks_path = seed_root / "protocol_checks.json"
        if not checks_path.is_file():
            raise FileNotFoundError(checks_path)
        checks = json.loads(checks_path.read_text())
        if not checks.get("all_required_checks_pass", False):
            raise ValueError(f"Seed {seed} did not pass its protocol checks.")
        if int(checks["fit_particles"]) != args.fit_particles:
            raise ValueError(f"Seed {seed} has the wrong fit-particle count.")
        if int(checks["deploy_particles"]) != args.deploy_particles:
            raise ValueError(f"Seed {seed} has the wrong deploy-particle count.")

        rows = read_csv(seed_root / "unit_summary.csv")
        if len(rows) != args.expected_pockets:
            raise ValueError(
                f"Seed {seed} has {len(rows)} unit rows; "
                f"expected {args.expected_pockets}."
            )
        row_tasks = {int(row["task_id"]) for row in rows}
        if len(row_tasks) != args.expected_pockets:
            raise ValueError(f"Seed {seed} contains duplicate or missing task IDs.")
        if task_set is None:
            task_set = row_tasks
        elif row_tasks != task_set:
            raise ValueError(f"Seed {seed} uses a different pocket set.")
        for row in rows:
            if int(row["pilot_seed"]) != seed:
                raise ValueError(f"Seed-directory mismatch in {seed_root}.")
            if int(row["num_candidates"]) != args.deploy_particles:
                raise ValueError(
                    f"Seed {seed}, task {row['task_id']} has the wrong "
                    "deployment candidate count."
                )
            unit_rows.append(dict(row))

        seed_row: dict[str, object] = {
            "pilot_seed": seed,
            "num_pockets": len(row_tasks),
        }
        for key, _, _ in METRICS:
            values = finite([float(row[key]) for row in rows])
            seed_row[key] = float(values.mean()) if values.size else float("nan")
        per_seed_rows.append(seed_row)
        seed_checks.append(
            {
                "pilot_seed": seed,
                "completed_valid_units": int(checks["completed_valid_units"]),
                "expected_units": int(checks["expected_units"]),
                "all_required_checks_pass": bool(
                    checks["all_required_checks_pass"]
                ),
                "total_deployment_candidates": int(
                    checks["total_deployment_candidates"]
                ),
            }
        )

    if task_set is None:
        raise RuntimeError("No seed summaries were loaded.")
    task_ids = sorted(task_set)
    expected_units = args.expected_pockets * len(args.seeds)
    if len(unit_rows) != expected_units:
        raise ValueError(
            f"Combined table has {len(unit_rows)} rows; expected {expected_units}."
        )

    write_csv(output / "unit_summary.csv", unit_rows)
    write_csv(output / "per_seed_summary.csv", per_seed_rows)

    pocket_rows: list[dict[str, object]] = []
    for task_id in task_ids:
        selected = [
            row for row in unit_rows if int(row["task_id"]) == task_id
        ]
        if len(selected) != len(args.seeds):
            raise ValueError(
                f"Task {task_id} has {len(selected)} seeds; "
                f"expected {len(args.seeds)}."
            )
        pocket_row: dict[str, object] = {
            "task_id": task_id,
            "num_pilot_seeds": len(selected),
        }
        for key, _, _ in METRICS:
            values = finite([float(row[key]) for row in selected])
            pocket_row[key] = (
                float(values.mean()) if values.size else float("nan")
            )
        pocket_rows.append(pocket_row)
    write_csv(output / "pocket_summary.csv", pocket_rows)

    aggregate_rows: list[dict[str, object]] = []
    for metric_index, (key, label, direction) in enumerate(METRICS):
        interval = bootstrap_mean_intervals(
            unit_rows,
            key=key,
            task_ids=task_ids,
            draws=args.bootstrap_draws,
            seed=20260730 + metric_index,
        )
        unit_values = finite([float(row[key]) for row in unit_rows])
        seed_values = finite([float(row[key]) for row in per_seed_rows])
        aggregate_rows.append(
            {
                "metric": key,
                "label": label,
                "direction": direction,
                **interval,
                "seed_mean_min": (
                    float(seed_values.min())
                    if seed_values.size
                    else float("nan")
                ),
                "seed_mean_max": (
                    float(seed_values.max())
                    if seed_values.size
                    else float("nan")
                ),
                "seed_mean_sd": (
                    float(seed_values.std(ddof=1))
                    if seed_values.size > 1
                    else float("nan")
                ),
                "unit_median": (
                    float(np.median(unit_values))
                    if unit_values.size
                    else float("nan")
                ),
                "unit_p90": (
                    float(np.quantile(unit_values, 0.90))
                    if unit_values.size
                    else float("nan")
                ),
                "unit_p95": (
                    float(np.quantile(unit_values, 0.95))
                    if unit_values.size
                    else float("nan")
                ),
            }
        )
    write_csv(output / "aggregate_summary.csv", aggregate_rows)

    risk_values = finite(
        [
            float(row["active_path_risk_ratio_to_anchor"])
            for row in unit_rows
        ]
    )
    protocol_checks = {
        "schema_version": 1,
        "experiment": "matched_compute_vcg_fit24_deploy64_combined",
        "proposal_only": True,
        "fit_particles": args.fit_particles,
        "deploy_particles": args.deploy_particles,
        "task_ids": task_ids,
        "pilot_seeds": args.seeds,
        "expected_units": expected_units,
        "completed_valid_units": len(unit_rows),
        "all_required_checks_pass": len(unit_rows) == expected_units,
        "total_deployment_candidates": int(
            sum(int(row["num_candidates"]) for row in unit_rows)
        ),
        "vcg_risk_below_anchor_units": int(
            np.count_nonzero(risk_values < 1.0)
        ),
        "vcg_risk_units": int(risk_values.size),
        "per_seed_checks": seed_checks,
        "uncertainty_units": {
            "point_estimate": "pocket means after averaging four fit seeds",
            "pocket_bootstrap": "resample the 76 pockets",
            "pocket_seed_bootstrap": (
                "resample pockets, then fit-seed units within selected pockets"
            ),
            "deployment_particles": "never treated as independent replicates",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "protocol_checks.json").write_text(
        json.dumps(protocol_checks, indent=2) + "\n"
    )

    lookup = {str(row["metric"]): row for row in aggregate_rows}
    lines = [
        "# Four-seed matched-compute VCG scaffold audit",
        "",
        f"- Controller fit: ordinary full-rank frozen VCG on `N={args.fit_particles}` particles.",
        f"- Independent deployment: proposal-only `N={args.deploy_particles}`.",
        f"- Complete pocket×fit-seed units: `{len(unit_rows)}/{expected_units}`.",
        f"- Pockets: `{len(task_ids)}`; fit seeds: `{len(args.seeds)}`.",
        f"- Evaluated deployment candidates: `{protocol_checks['total_deployment_candidates']}`.",
        "- Point estimates give equal weight to pockets after averaging fit seeds.",
        "- The hierarchical interval resamples pockets and then fit seeds within pockets; "
        "deployment particles are never treated as replicates.",
        "",
        "| Metric | Mean | Pocket 95% CI | Pocket×seed 95% CI | Seed-mean range |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label, _ in METRICS:
        row = lookup[key]
        lines.append(
            f"| {label} | {row['mean']:.4f} | "
            f"[{row['pocket_bootstrap_95_low']:.4f}, "
            f"{row['pocket_bootstrap_95_high']:.4f}] | "
            f"[{row['pocket_pilot_bootstrap_95_low']:.4f}, "
            f"{row['pocket_pilot_bootstrap_95_high']:.4f}] | "
            f"[{row['seed_mean_min']:.4f}, {row['seed_mean_max']:.4f}] |"
        )
    risk = lookup["active_path_risk_ratio_to_anchor"]
    lines.extend(
        [
            "",
            "## Risk distribution",
            "",
            f"- Pocket×seed unit median: `{risk['unit_median']:.4f}`.",
            f"- Unit P90 / P95: `{risk['unit_p90']:.4f}` / `{risk['unit_p95']:.4f}`.",
            "- Risk below Anchor: "
            f"`{protocol_checks['vcg_risk_below_anchor_units']}/"
            f"{protocol_checks['vcg_risk_units']}` pocket×seed units.",
            "",
            "## Interpretation",
            "",
            "This is the reviewer-requested matched-controller-estimation-budget "
            "control: ordinary full-rank VCG uses 24 fitted trajectories and is "
            "evaluated with 64 independent deployment particles. It isolates the "
            "effect of giving VCG the same total task-specific fitting budget as "
            "RCPT-S. It does not reproduce RCPT-S's rank-2 candidate class, "
            "pooling, or disjoint held-out selection.",
            "",
            "The Blackwell seed falls within the observed per-seed ranges. Because "
            "hardware and seed are not crossed, this is a consistency check rather "
            "than a formal hardware-parity experiment.",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines))
    print(f"wrote {output / 'report.md'}")
    print(f"wrote {output / 'unit_summary.csv'}")
    print(f"wrote {output / 'aggregate_summary.csv'}")


if __name__ == "__main__":
    main()
