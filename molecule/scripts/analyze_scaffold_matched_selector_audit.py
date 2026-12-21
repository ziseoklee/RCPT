#!/usr/bin/env python3
"""Analyze the 76-pocket rank/pooling/clipping-matched selector audit."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DISPLAY = {
    "anchor": "Anchor",
    "rank2_pooled_vcg": "Rank-2 pooled VCG",
    "cal_selected_fixed_alpha": "Calibration-selected fixed alpha",
    "cal_selected_native_ridge": "Calibration-selected native ridge",
    "cal_selected_norm_cap": "Calibration-selected norm cap",
    "hard_anchor_vcg": "Hard Anchor/VCG selector",
    "rcpt_a_gamma_1": "RCPT-A gamma=1",
    "cal_selected_rcpt_a": "Calibration-selected RCPT-A gamma",
    "rcpt_cv": "RCPT-CV",
    "matched_rcpt_s": "Matched RCPT-S",
    "holdout_oracle_all": "Holdout oracle (all candidates)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--expected-units", type=int, default=76)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260730)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    for row in rows:
        for field in row:
            if field not in fieldnames:
                fieldnames.append(field)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_run_dir(pointer: Path) -> Path:
    if not pointer.is_file():
        raise FileNotFoundError(pointer)
    run_dir = Path(pointer.read_text().strip())
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    status_path = run_dir / "inference_status.json"
    status = json.loads(status_path.read_text())
    if status.get("status") != "complete":
        raise RuntimeError(f"incomplete inference: {run_dir}")
    return run_dir


def integrated_risks(
    *,
    unit_root: Path,
    stage: str,
    task_id: int,
    candidates: list[dict[str, Any]],
) -> dict[str, float]:
    run_dir = read_run_dir(
        unit_root
        / stage
        / "deployment"
        / "anchor"
        / "status"
        / "ace_plus.run_dir"
    )
    paths = sorted(
        run_dir.glob(
            f"inference/{task_id}/trial_*_diagnostics/ace_plus_diagnostics.csv"
        )
    )
    if not paths:
        raise FileNotFoundError(f"no diagnostics below {run_dir}")
    totals = {str(candidate["candidate_id"]): 0.0 for candidate in candidates}
    counts = {str(candidate["candidate_id"]): 0 for candidate in candidates}
    for path in paths:
        with path.open(newline="") as handle:
            for record in csv.DictReader(handle):
                for candidate in candidates:
                    candidate_id = str(candidate["candidate_id"])
                    shadow_name = str(candidate["controller_name"]).removeprefix(
                        "frozen_"
                    )
                    field = f"shadow_var_{shadow_name}"
                    if field not in record:
                        raise KeyError(f"{field} missing from {path}")
                    value = float(record[field])
                    if not math.isfinite(value):
                        raise ValueError(f"nonfinite {field} in {path}")
                    totals[candidate_id] += value
                    counts[candidate_id] += 1
    if len(set(counts.values())) != 1 or not next(iter(counts.values()), 0):
        raise RuntimeError(f"inconsistent shadow counts below {run_dir}")
    return totals


def percentile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q))


def bootstrap_mean_interval(
    values: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float]:
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(values), size=(replicates, len(values)))
    draws = values[indices].mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def correlation(x: list[float], y: list[float], *, rank: bool) -> float:
    left = pd.Series(x, dtype=float)
    right = pd.Series(y, dtype=float)
    if rank:
        left = left.rank(method="average")
        right = right.rank(method="average")
    value = left.corr(right)
    return float(value) if pd.notna(value) else float("nan")


def main() -> None:
    args = parse_args()
    if args.expected_units <= 0 or args.bootstrap_replicates <= 0:
        raise ValueError("expected-units and bootstrap-replicates must be positive")
    study_root = args.study_root.expanduser().resolve()
    candidate_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    correlation_rows: list[dict[str, Any]] = []
    missing: list[str] = []

    for task_root in sorted(study_root.glob("task_*")):
        try:
            task_id = int(task_root.name.removeprefix("task_"))
        except ValueError:
            continue
        for unit_root in sorted(task_root.glob("seed_*")):
            manifest_path = unit_root / "matched_schedules" / "manifest.json"
            try:
                manifest = json.loads(manifest_path.read_text())
                candidates = list(manifest["candidates"])
                calibration = integrated_risks(
                    unit_root=unit_root,
                    stage="calibration",
                    task_id=task_id,
                    candidates=candidates,
                )
                holdout = integrated_risks(
                    unit_root=unit_root,
                    stage="holdout",
                    task_id=task_id,
                    candidates=candidates,
                )
            except (FileNotFoundError, KeyError, ValueError, RuntimeError) as error:
                missing.append(f"{unit_root}: {error}")
                continue

            anchor_id = str(manifest["fixed_methods"]["anchor"])
            calibration_anchor = calibration[anchor_id]
            holdout_anchor = holdout[anchor_id]
            if calibration_anchor <= 0 or holdout_anchor <= 0:
                missing.append(f"{unit_root}: nonpositive Anchor risk")
                continue
            replicate = unit_root.name.removeprefix("seed_")
            metadata = {
                "task_id": task_id,
                "replicate": replicate,
                "unit_root": str(unit_root),
            }
            candidate_lookup = {
                str(candidate["candidate_id"]): candidate for candidate in candidates
            }
            for candidate in candidates:
                candidate_id = str(candidate["candidate_id"])
                candidate_rows.append(
                    {
                        **metadata,
                        **candidate,
                        "calibration_risk": calibration[candidate_id],
                        "calibration_risk_ratio_to_anchor": (
                            calibration[candidate_id] / calibration_anchor
                        ),
                        "holdout_risk": holdout[candidate_id],
                        "holdout_risk_ratio_to_anchor": (
                            holdout[candidate_id] / holdout_anchor
                        ),
                    }
                )

            def append_method(
                method: str,
                candidate_id: str,
                *,
                selection_source: str,
                candidate_pool: list[str],
                variant: str = "full_grid",
            ) -> None:
                oracle_id = min(candidate_pool, key=lambda value: holdout[value])
                selected_rows.append(
                    {
                        **metadata,
                        "method": method,
                        "display_name": DISPLAY.get(method, method),
                        "variant": variant,
                        "selection_source": selection_source,
                        "selected_candidate": candidate_id,
                        "selected_family": candidate_lookup[candidate_id]["family"],
                        "candidate_count": len(candidate_pool),
                        "calibration_risk_ratio_to_anchor": (
                            calibration[candidate_id] / calibration_anchor
                        ),
                        "holdout_risk_ratio_to_anchor": (
                            holdout[candidate_id] / holdout_anchor
                        ),
                        "holdout_oracle_candidate": oracle_id,
                        "selection_regret": (
                            holdout[candidate_id] - holdout[oracle_id]
                        )
                        / holdout_anchor,
                    }
                )

            for method, candidate_id in manifest["fixed_methods"].items():
                append_method(
                    str(method),
                    str(candidate_id),
                    selection_source="fixed",
                    candidate_pool=[str(candidate_id)],
                )
            for method, pool in manifest["selectors"].items():
                candidate_pool = [str(value) for value in pool]
                selected_id = min(
                    candidate_pool,
                    key=lambda value: (
                        calibration[value],
                        candidate_pool.index(value),
                    ),
                )
                append_method(
                    str(method),
                    selected_id,
                    selection_source="calibration",
                    candidate_pool=candidate_pool,
                )
                cal_values = [
                    calibration[value] / calibration_anchor
                    for value in candidate_pool
                ]
                holdout_values = [
                    holdout[value] / holdout_anchor for value in candidate_pool
                ]
                correlation_rows.append(
                    {
                        **metadata,
                        "method": method,
                        "variant": "full_grid",
                        "candidate_count": len(candidate_pool),
                        "pearson_calibration_holdout": correlation(
                            cal_values, holdout_values, rank=False
                        ),
                        "spearman_calibration_holdout": correlation(
                            cal_values, holdout_values, rank=True
                        ),
                    }
                )
            for method, pool in manifest["cardinality_matched_selectors"].items():
                candidate_pool = [str(value) for value in pool]
                selected_id = min(
                    candidate_pool,
                    key=lambda value: (
                        calibration[value],
                        candidate_pool.index(value),
                    ),
                )
                append_method(
                    str(method),
                    selected_id,
                    selection_source="calibration",
                    candidate_pool=candidate_pool,
                    variant="cardinality4",
                )

            all_ids = [str(candidate["candidate_id"]) for candidate in candidates]
            oracle_id = min(all_ids, key=lambda value: holdout[value])
            append_method(
                "holdout_oracle_all",
                oracle_id,
                selection_source="holdout_oracle",
                candidate_pool=all_ids,
            )

    units = sorted(
        {
            (int(row["task_id"]), str(row["replicate"]))
            for row in selected_rows
            if row["method"] == "anchor" and row["variant"] == "full_grid"
        }
    )
    if not units:
        raise RuntimeError(f"no complete units below {study_root}")
    if len(units) != args.expected_units and not args.allow_incomplete:
        raise RuntimeError(
            f"found {len(units)} complete units, expected {args.expected_units}; "
            "use --allow-incomplete only for a progress snapshot"
        )

    analysis = study_root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    write_csv(analysis / "candidate_risks.csv", candidate_rows)
    write_csv(analysis / "selected_methods.csv", selected_rows)
    write_csv(analysis / "calibration_holdout_correlations.csv", correlation_rows)
    (analysis / "missing_or_incomplete.txt").write_text(
        "\n".join(missing) + ("\n" if missing else "")
    )

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in selected_rows:
        grouped[(str(row["variant"]), str(row["method"]))].append(row)
    summary_rows = []
    for group_index, ((variant, method), rows) in enumerate(sorted(grouped.items())):
        risks = [float(row["holdout_risk_ratio_to_anchor"]) for row in rows]
        regrets = [float(row["selection_regret"]) for row in rows]
        low, high = bootstrap_mean_interval(
            np.asarray(risks),
            replicates=args.bootstrap_replicates,
            seed=args.bootstrap_seed + group_index,
        )
        summary_rows.append(
            {
                "variant": variant,
                "method": method,
                "display_name": DISPLAY.get(method, method),
                "num_units": len(rows),
                "candidate_count": int(rows[0]["candidate_count"]),
                "mean_holdout_risk_ratio_to_anchor": statistics.fmean(risks),
                "mean_ci_low": low,
                "mean_ci_high": high,
                "median_holdout_risk_ratio_to_anchor": statistics.median(risks),
                "p90_holdout_risk_ratio_to_anchor": percentile(risks, 0.90),
                "p95_holdout_risk_ratio_to_anchor": percentile(risks, 0.95),
                "units_below_anchor": sum(value < 1.0 for value in risks),
                "mean_selection_regret": statistics.fmean(regrets),
                "median_selection_regret": statistics.median(regrets),
                "p95_selection_regret": percentile(regrets, 0.95),
            }
        )
    write_csv(analysis / "method_summary.csv", summary_rows)

    correlation_summary = []
    correlation_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in correlation_rows:
        correlation_grouped[str(row["method"])].append(row)
    for method, rows in sorted(correlation_grouped.items()):
        pearson = [
            float(row["pearson_calibration_holdout"])
            for row in rows
            if math.isfinite(float(row["pearson_calibration_holdout"]))
        ]
        spearman = [
            float(row["spearman_calibration_holdout"])
            for row in rows
            if math.isfinite(float(row["spearman_calibration_holdout"]))
        ]
        correlation_summary.append(
            {
                "method": method,
                "num_units": len(rows),
                "mean_pearson_calibration_holdout": (
                    statistics.fmean(pearson) if pearson else float("nan")
                ),
                "mean_spearman_calibration_holdout": (
                    statistics.fmean(spearman) if spearman else float("nan")
                ),
            }
        )
    write_csv(analysis / "correlation_summary.csv", correlation_summary)

    full_rows = [
        row for row in selected_rows if row["variant"] == "full_grid"
    ]
    by_unit_method = {
        (int(row["task_id"]), str(row["replicate"]), str(row["method"])): row
        for row in full_rows
    }
    reference_method = "matched_rcpt_s"
    comparison_rows = []
    comparison_methods = sorted(
        {
            str(row["method"])
            for row in full_rows
            if row["method"] != reference_method
        }
    )
    for comparison_index, method in enumerate(comparison_methods):
        deltas = []
        for task_id, replicate in units:
            reference = by_unit_method.get(
                (task_id, replicate, reference_method)
            )
            other = by_unit_method.get((task_id, replicate, method))
            if reference is None or other is None:
                continue
            deltas.append(
                float(reference["holdout_risk_ratio_to_anchor"])
                - float(other["holdout_risk_ratio_to_anchor"])
            )
        if not deltas:
            continue
        low, high = bootstrap_mean_interval(
            np.asarray(deltas),
            replicates=args.bootstrap_replicates,
            seed=args.bootstrap_seed + 1000 + comparison_index,
        )
        comparison_rows.append(
            {
                "reference_method": reference_method,
                "comparison_method": method,
                "num_paired_units": len(deltas),
                "mean_reference_minus_comparison": statistics.fmean(deltas),
                "ci_low": low,
                "ci_high": high,
                "reference_better": sum(value < 0 for value in deltas),
                "tied": sum(value == 0 for value in deltas),
                "reference_worse": sum(value > 0 for value in deltas),
            }
        )
    write_csv(analysis / "paired_vs_matched_rcpt_s.csv", comparison_rows)

    selection_counts = []
    for (variant, method), rows in sorted(grouped.items()):
        if rows[0]["selection_source"] == "fixed":
            continue
        counts = Counter(str(row["selected_candidate"]) for row in rows)
        for candidate, count in sorted(counts.items()):
            selection_counts.append(
                {
                    "variant": variant,
                    "method": method,
                    "selected_candidate": candidate,
                    "count": count,
                }
            )
    write_csv(analysis / "selection_counts.csv", selection_counts)

    summary_lookup = {
        (str(row["variant"]), str(row["method"])): row for row in summary_rows
    }
    order = [
        "anchor",
        "rank2_pooled_vcg",
        "cal_selected_fixed_alpha",
        "cal_selected_native_ridge",
        "cal_selected_norm_cap",
        "hard_anchor_vcg",
        "rcpt_a_gamma_1",
        "cal_selected_rcpt_a",
        "rcpt_cv",
        "matched_rcpt_s",
        "holdout_oracle_all",
    ]
    lines = [
        "# Matched scaffold selector audit",
        "",
        f"- Complete pocket units: `{len(units)}` / `{args.expected_units}`",
        f"- Missing/incomplete units: `{len(missing)}`",
        "- Common protocol: Npilot=8, rank=2, centered median pooling, "
        "elementwise coefficient clip=1, Ncal=16, and a second disjoint "
        "Nholdout=16 common-Anchor-state evaluation.",
        "- No molecular decoding, docking, or downstream chemistry metric enters "
        "selection or this risk evaluation.",
        "- Ridge is the scaffold implementation's native physical-parameter ridge "
        "grid, as predeclared in the paper.",
        "",
        "| Method | Grid | Mean risk/Anchor (95% pocket bootstrap) | Median | P90 | P95 | < Anchor | Mean regret |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in order:
        row = summary_lookup.get(("full_grid", method))
        if row is None:
            continue
        lines.append(
            f"| {row['display_name']} | {row['candidate_count']} | "
            f"{row['mean_holdout_risk_ratio_to_anchor']:.4f} "
            f"[{row['mean_ci_low']:.4f}, {row['mean_ci_high']:.4f}] | "
            f"{row['median_holdout_risk_ratio_to_anchor']:.4f} | "
            f"{row['p90_holdout_risk_ratio_to_anchor']:.4f} | "
            f"{row['p95_holdout_risk_ratio_to_anchor']:.4f} | "
            f"{row['units_below_anchor']}/{row['num_units']} | "
            f"{row['mean_selection_regret']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Four-candidate cardinality-matched sensitivity",
            "",
            "| Selector | Mean risk/Anchor | Median | P95 | Mean regret |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in (
        "cal_selected_fixed_alpha",
        "cal_selected_native_ridge",
        "cal_selected_norm_cap",
        "cal_selected_rcpt_a",
    ):
        row = summary_lookup.get(("cardinality4", method))
        if row is None:
            continue
        lines.append(
            f"| {row['display_name']} | "
            f"{row['mean_holdout_risk_ratio_to_anchor']:.4f} | "
            f"{row['median_holdout_risk_ratio_to_anchor']:.4f} | "
            f"{row['p95_holdout_risk_ratio_to_anchor']:.4f} | "
            f"{row['mean_selection_regret']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Candidate-level calibration and holdout risks, selection counts, "
            "calibration-to-holdout correlations, paired comparisons, and every "
            "holdout oracle are retained in the adjacent CSV files.",
            "",
        ]
    )
    (analysis / "report.md").write_text("\n".join(lines))
    print(f"wrote {analysis / 'report.md'}")
    print(f"complete_units={len(units)} missing={len(missing)}")


if __name__ == "__main__":
    main()
