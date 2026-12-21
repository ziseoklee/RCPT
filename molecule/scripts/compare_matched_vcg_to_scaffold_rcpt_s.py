#!/usr/bin/env python3
"""Compare fit-24 VCG with the existing fit-8 VCG and RCPT-S deployments."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np


METRICS = (
    ("active_path_risk_ratio_to_anchor", "Active-path risk / Anchor", "lower"),
    ("validity", "Validity", "higher"),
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
    parser.add_argument("--matched-unit-summary", type=Path, required=True)
    parser.add_argument("--rcpt-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument(
        "--task-ids",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit pocket subset. By default all common tasks are used.",
    )
    parser.add_argument(
        "--expected-units",
        type=int,
        default=301,
        help="Required number of common pocket-by-seed units.",
    )
    parser.add_argument(
        "--scope-name",
        default="full-benchmark stabilized-study overlap",
        help="Human-readable scope used in the report title.",
    )
    parser.add_argument(
        "--scope-note",
        default="",
        help="Optional protocol note placed above the comparison table.",
    )
    parser.add_argument("--bootstrap-draws", type=int, default=20_000)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def hierarchical_difference_interval(
    paired_rows: list[dict[str, object]],
    *,
    metric: str,
    reference: str,
    draws: int,
    seed: int,
) -> tuple[float, float, float, int]:
    by_task: dict[int, np.ndarray] = {}
    left_key = f"fit24_vcg_{metric}"
    right_key = f"{reference}_{metric}"
    for task_id in sorted({int(row["task_id"]) for row in paired_rows}):
        values = [
            float(row[left_key]) - float(row[right_key])
            for row in paired_rows
            if int(row["task_id"]) == task_id
            and finite(row[left_key])
            and finite(row[right_key])
        ]
        if values:
            by_task[task_id] = np.asarray(values, dtype=float)
    tasks = np.asarray(sorted(by_task), dtype=int)
    if not len(tasks):
        return float("nan"), float("nan"), float("nan"), 0
    pocket_means = np.asarray([by_task[int(task)].mean() for task in tasks])
    point = float(pocket_means.mean())
    rng = np.random.default_rng(seed)
    samples = np.empty(draws, dtype=float)
    for draw in range(draws):
        selected = rng.integers(0, len(tasks), size=len(tasks))
        within = []
        for index in selected:
            values = by_task[int(tasks[index])]
            within.append(
                float(rng.choice(values, size=values.size, replace=True).mean())
            )
        samples[draw] = float(np.mean(within))
    low, high = np.quantile(samples, (0.025, 0.975))
    return point, float(low), float(high), int(
        sum(len(values) for values in by_task.values())
    )


def method_mean(
    paired_rows: list[dict[str, object]],
    *,
    metric: str,
    method: str,
) -> float:
    key = f"{method}_{metric}"
    pocket_means = []
    for task_id in sorted({int(row["task_id"]) for row in paired_rows}):
        values = [
            float(row[key])
            for row in paired_rows
            if int(row["task_id"]) == task_id and finite(row[key])
        ]
        if values:
            pocket_means.append(float(np.mean(values)))
    return float(np.mean(pocket_means)) if pocket_means else float("nan")


def main() -> None:
    args = parse_args()
    if args.expected_units <= 0:
        raise ValueError("--expected-units must be positive")
    selected_tasks = set(args.task_ids) if args.task_ids is not None else None
    if selected_tasks is not None:
        if not selected_tasks or any(task_id <= 0 for task_id in selected_tasks):
            raise ValueError("--task-ids must contain positive task IDs")
        if len(selected_tasks) != len(args.task_ids):
            raise ValueError("--task-ids contains duplicates")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds contains duplicates")

    matched_rows = read_csv(args.matched_unit_summary.expanduser().resolve())
    matched = {
        (int(row["task_id"]), int(row["pilot_seed"])): row
        for row in matched_rows
        if selected_tasks is None or int(row["task_id"]) in selected_tasks
    }

    vcg_transport: dict[tuple[int, int], float] = {}
    rcpt_transport: dict[tuple[int, int], float] = {}
    vcg_arms: dict[tuple[int, int], dict[str, str]] = {}
    rcpt_arms: dict[tuple[int, int], dict[str, str]] = {}
    rcpt_root = args.rcpt_root.expanduser().resolve()
    for seed in args.seeds:
        analysis = (
            rcpt_root
            / f"full76_pilot{seed}_cal16_deploy64"
            / "analysis"
        )
        for row in read_csv(analysis / "unit_transport_summary.csv"):
            key = (int(row["task_id"]), int(row["pilot_seed"]))
            if selected_tasks is not None and key[0] not in selected_tasks:
                continue
            if row["controller"] == "vcg":
                vcg_transport[key] = float(
                    row["vcg_path_risk_ratio_to_anchor"]
                )
            elif row["controller"] == "rcpt":
                rcpt_transport[key] = float(
                    row["rcpt_path_risk_ratio_to_anchor"]
                )
        for row in read_csv(analysis / "unit_arm_summary.csv"):
            key = (int(row["task_id"]), int(row["pilot_seed"]))
            if selected_tasks is not None and key[0] not in selected_tasks:
                continue
            if row["arm"] == "vcg":
                vcg_arms[key] = row
            elif row["arm"] == "rcpt":
                rcpt_arms[key] = row

    reference_keys = (
        set(vcg_transport)
        & set(rcpt_transport)
        & set(vcg_arms)
        & set(rcpt_arms)
    )
    keys = sorted(set(matched) & reference_keys)
    if len(keys) != args.expected_units:
        raise ValueError(
            f"Expected {args.expected_units} complete paired units; "
            f"found {len(keys)}."
        )
    if selected_tasks is not None:
        observed_tasks = {task_id for task_id, _ in keys}
        if observed_tasks != selected_tasks:
            raise ValueError(
                "The common paired keys do not contain exactly the requested "
                f"tasks: observed {sorted(observed_tasks)}, requested "
                f"{sorted(selected_tasks)}."
            )

    paired_rows: list[dict[str, object]] = []
    for task_id, seed in keys:
        left = matched[(task_id, seed)]
        vcg = vcg_arms[(task_id, seed)]
        rcpt = rcpt_arms[(task_id, seed)]
        row: dict[str, object] = {
            "task_id": task_id,
            "pilot_seed": seed,
            "fit24_vcg_active_path_risk_ratio_to_anchor": left[
                "active_path_risk_ratio_to_anchor"
            ],
            "fit8_vcg_active_path_risk_ratio_to_anchor": vcg_transport[
                (task_id, seed)
            ],
            "rcpt_s_active_path_risk_ratio_to_anchor": rcpt_transport[
                (task_id, seed)
            ],
        }
        for metric, _, _ in METRICS[1:]:
            row[f"fit24_vcg_{metric}"] = left[metric]
            row[f"fit8_vcg_{metric}"] = vcg[metric]
            row[f"rcpt_s_{metric}"] = rcpt[metric]
        paired_rows.append(row)

    summary_rows: list[dict[str, object]] = []
    for metric_index, (metric, label, direction) in enumerate(METRICS):
        vcg_diff, vcg_low, vcg_high, vcg_units = (
            hierarchical_difference_interval(
                paired_rows,
                metric=metric,
                reference="fit8_vcg",
                draws=args.bootstrap_draws,
                seed=20260760 + metric_index,
            )
        )
        rcpt_diff, rcpt_low, rcpt_high, rcpt_units = (
            hierarchical_difference_interval(
                paired_rows,
                metric=metric,
                reference="rcpt_s",
                draws=args.bootstrap_draws,
                seed=20260790 + metric_index,
            )
        )
        summary_rows.append(
            {
                "metric": metric,
                "label": label,
                "direction": direction,
                "fit24_vcg_mean": method_mean(
                    paired_rows, metric=metric, method="fit24_vcg"
                ),
                "fit8_vcg_mean": method_mean(
                    paired_rows, metric=metric, method="fit8_vcg"
                ),
                "rcpt_s_mean": method_mean(
                    paired_rows, metric=metric, method="rcpt_s"
                ),
                "fit24_minus_fit8_vcg": vcg_diff,
                "fit24_minus_fit8_vcg_95_low": vcg_low,
                "fit24_minus_fit8_vcg_95_high": vcg_high,
                "fit24_minus_rcpt_s": rcpt_diff,
                "fit24_minus_rcpt_s_95_low": rcpt_low,
                "fit24_minus_rcpt_s_95_high": rcpt_high,
                "paired_units_fit8_vcg": vcg_units,
                "paired_units_rcpt_s": rcpt_units,
            }
        )

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    for path, rows in (
        (output / "paired_unit_comparison.csv", paired_rows),
        (output / "comparison_summary.csv", summary_rows),
    ):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    scope_tasks = sorted({int(row["task_id"]) for row in paired_rows})
    scope_seeds = sorted({int(row["pilot_seed"]) for row in paired_rows})
    lines = [
        f"# Matched-compute VCG comparison: {args.scope_name}",
        "",
        f"- Complete paired overlap: `{len(paired_rows)}` pocket×seed units "
        f"across `{len(scope_tasks)}` pockets.",
        f"- Pockets: `{', '.join(str(value) for value in scope_tasks)}`.",
        f"- Pilot seeds: `{', '.join(str(value) for value in scope_seeds)}`.",
        "- Fit-24 VCG uses the new matched-compute runs.",
        "- Fit-8 VCG and RCPT-S use the full-benchmark stabilized-study "
        "deployments on the identical pocket–seed keys.",
        "- Differences are Fit-24 VCG minus the named reference.",
        "- Intervals hierarchically resample pockets and paired fit seeds.",
        "",
    ]
    if args.scope_note:
        lines.extend([f"> **Scope note.** {args.scope_note}", ""])
    lines.extend(
        [
            "| Metric | Fit-24 VCG | Fit-8 VCG | RCPT-S | Δ vs Fit-8 VCG (95% CI) | Δ vs RCPT-S (95% CI) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['label']} | {row['fit24_vcg_mean']:.4f} | "
            f"{row['fit8_vcg_mean']:.4f} | {row['rcpt_s_mean']:.4f} | "
            f"{row['fit24_minus_fit8_vcg']:+.4f} "
            f"[{row['fit24_minus_fit8_vcg_95_low']:+.4f}, "
            f"{row['fit24_minus_fit8_vcg_95_high']:+.4f}] | "
            f"{row['fit24_minus_rcpt_s']:+.4f} "
            f"[{row['fit24_minus_rcpt_s_95_low']:+.4f}, "
            f"{row['fit24_minus_rcpt_s_95_high']:+.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Endpoint caveat",
            "",
            "The risk comparison above is an end-to-end active-path comparison: "
            "each controller is evaluated on the path it deploys. The paper's "
            "primary transport table instead averages same-state shadow risk over "
            "Anchor, VCG, and RCPT deployment paths. The matched Fit-24 experiment "
            "contains only the VCG deployment path, so it cannot reconstruct that "
            "three-path primary endpoint without an additional evaluation.",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines))
    print(f"wrote {output / 'report.md'}")
    print(f"wrote {output / 'comparison_summary.csv'}")


if __name__ == "__main__":
    main()
