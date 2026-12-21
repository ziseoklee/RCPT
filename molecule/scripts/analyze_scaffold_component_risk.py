#!/usr/bin/env python3
"""Aggregate held-out same-state risk for the scaffold component matrix."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DISPLAY = {
    "anchor": "Anchor",
    "full_rank_vcg": "Full-rank VCG (same pilot)",
    "full_rank_rcpt": "Full-rank core RCPT",
    "rank2_vcg": "Rank-2 VCG (same pilot)",
    "rank2_rcpt": "Rank-2 core RCPT",
    "rank2_pooled_vcg": "Rank-2 + pooled VCG",
    "rank2_pooled_rcpt": "Rank-2 + pooled RCPT (gamma=1)",
    "reference_full_vcg": "Full-rank VCG reference",
    "direct_cv_alpha": "Direct-CV alpha",
    "calibration_selected_ridge": "Calibration-selected ridge",
    "srcpt_no_reference": "S-RCPT without reference fallback",
    "full_srcpt_select": "Full S-RCPT+Select",
}

WATERFALL = (
    ("loo_full_rank", "full_rank_vcg", "full_rank_rcpt"),
    ("rank_restriction_vcg", "full_rank_vcg", "rank2_vcg"),
    ("loo_after_rank2", "rank2_vcg", "rank2_rcpt"),
    ("temporal_pooling_vcg", "rank2_vcg", "rank2_pooled_vcg"),
    ("loo_after_rank2_pooling", "rank2_pooled_vcg", "rank2_pooled_rcpt"),
    ("calibrate_gamma", "rank2_pooled_rcpt", "srcpt_no_reference"),
    ("allow_anchor_vcg_fallback", "srcpt_no_reference", "full_srcpt_select"),
    ("direct_cv_alpha", "rank2_pooled_vcg", "direct_cv_alpha"),
    (
        "calibration_selected_ridge",
        "reference_full_vcg",
        "calibration_selected_ridge",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", type=Path, required=True)
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def read_run_dir(pointer: Path) -> Path:
    if not pointer.is_file():
        raise FileNotFoundError(pointer)
    run_dir = Path(pointer.read_text().strip())
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    status = json.loads((run_dir / "inference_status.json").read_text())
    if status.get("status") != "complete":
        raise RuntimeError(f"incomplete inference: {run_dir}")
    return run_dir


def integrated_shadow_risks(
    *, unit_root: Path, stage: str, task_id: int, candidates: list[dict[str, Any]]
) -> dict[str, float]:
    run_dir = read_run_dir(
        unit_root / stage / "deployment" / "anchor" / "status" / "ace_plus.run_dir"
    )
    paths = sorted(
        run_dir.glob(
            f"inference/{task_id}/trial_*_diagnostics/ace_plus_diagnostics.csv"
        )
    )
    if not paths:
        raise FileNotFoundError(f"no diagnostics below {run_dir}")
    totals = {str(row["candidate_id"]): 0.0 for row in candidates}
    counts = {str(row["candidate_id"]): 0 for row in candidates}
    for path in paths:
        with path.open(newline="") as handle:
            for record in csv.DictReader(handle):
                for candidate in candidates:
                    candidate_id = str(candidate["candidate_id"])
                    shadow_name = str(candidate["controller_name"]).removeprefix(
                        "frozen_"
                    )
                    key = f"shadow_var_{shadow_name}"
                    if key not in record:
                        raise KeyError(f"{key} missing from {path}")
                    value = float(record[key])
                    if not math.isfinite(value):
                        raise ValueError(f"nonfinite {key} in {path}")
                    totals[candidate_id] += value
                    counts[candidate_id] += 1
    if len(set(counts.values())) != 1 or not next(iter(counts.values()), 0):
        raise RuntimeError(f"inconsistent shadow counts below {run_dir}: {counts}")
    return totals


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def schedule_statistics(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text())
    steps = list(payload["steps"])
    coefficient_rows = [
        [float(value) for value in step["coefficients"]] for step in steps
    ]
    norms = [
        math.sqrt(sum(value * value for value in coefficients))
        for coefficients in coefficient_rows
    ]
    roughness = [
        math.sqrt(
            sum(
                (current - previous) ** 2
                for current, previous in zip(
                    coefficient_rows[index], coefficient_rows[index - 1]
                )
            )
        )
        for index in range(1, len(coefficient_rows))
    ]
    return {
        "mean_alpha": mean([float(step.get("alpha", 1.0)) for step in steps]),
        "median_effective_rank": median(
            [float(step.get("effective_rank", 0.0)) for step in steps]
        ),
        "mean_coefficient_norm": mean(norms),
        "mean_coefficient_roughness": mean(roughness) if roughness else 0.0,
        "numerical_fallback_fraction": mean(
            [float(step.get("fallback_event", 0)) for step in steps]
        ),
        "clip_fraction": mean(
            [float(step.get("clip_event", 0)) for step in steps]
        ),
    }


def main() -> None:
    args = parse_args()
    study_root = args.study_root.expanduser().resolve()
    selected_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    missing: list[str] = []

    for task_root in sorted(study_root.glob("task_*")):
        try:
            task_id = int(task_root.name.removeprefix("task_"))
        except ValueError:
            continue
        for unit_root in sorted(task_root.glob("seed_*")):
            replicate = unit_root.name.removeprefix("seed_")
            manifest_path = unit_root / "component_schedules" / "manifest.json"
            try:
                manifest = json.loads(manifest_path.read_text())
                candidates = list(manifest["candidates"])
                calibration = integrated_shadow_risks(
                    unit_root=unit_root,
                    stage="calibration",
                    task_id=task_id,
                    candidates=candidates,
                )
                holdout = integrated_shadow_risks(
                    unit_root=unit_root,
                    stage="holdout",
                    task_id=task_id,
                    candidates=candidates,
                )
                candidate_statistics = {
                    str(candidate["candidate_id"]): schedule_statistics(
                        Path(str(candidate["path"]))
                    )
                    for candidate in candidates
                }
            except (FileNotFoundError, KeyError, ValueError, RuntimeError) as error:
                missing.append(f"{unit_root}: {error}")
                continue
            anchor_id = str(manifest["fixed_methods"]["anchor"])
            anchor_risk = holdout[anchor_id]
            if anchor_risk <= 0:
                missing.append(f"{unit_root}: nonpositive holdout Anchor risk")
                continue
            metadata = {
                "task_id": task_id,
                "replicate": replicate,
                "unit_root": str(unit_root),
            }
            for candidate in candidates:
                candidate_id = str(candidate["candidate_id"])
                candidate_rows.append(
                    {
                        **metadata,
                        **candidate,
                        "calibration_risk": calibration[candidate_id],
                        "holdout_risk": holdout[candidate_id],
                        "holdout_risk_ratio_to_anchor": (
                            holdout[candidate_id] / anchor_risk
                        ),
                        **candidate_statistics[candidate_id],
                    }
                )

            method_to_candidate = {
                str(method): str(candidate_id)
                for method, candidate_id in manifest["fixed_methods"].items()
            }
            for method, candidate_ids in manifest["selectors"].items():
                ordered_ids = [str(value) for value in candidate_ids]
                method_to_candidate[str(method)] = min(
                    ordered_ids,
                    key=lambda candidate_id: (
                        calibration[candidate_id],
                        ordered_ids.index(candidate_id),
                    ),
                )
            for method, candidate_id in method_to_candidate.items():
                selected_rows.append(
                    {
                        **metadata,
                        "method": method,
                        "display_name": DISPLAY.get(method, method),
                        "selected_candidate": candidate_id,
                        "calibration_risk": calibration[candidate_id],
                        "holdout_risk": holdout[candidate_id],
                        "holdout_risk_ratio_to_anchor": (
                            holdout[candidate_id] / anchor_risk
                        ),
                        **candidate_statistics[candidate_id],
                    }
                )

    if not selected_rows:
        raise RuntimeError(f"no complete component units below {study_root}")

    analysis = study_root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    write_csv(analysis / "component_candidate_raw.csv", candidate_rows)
    write_csv(analysis / "component_selected_raw.csv", selected_rows)
    (analysis / "missing_or_incomplete.txt").write_text(
        "\n".join(missing) + ("\n" if missing else "")
    )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected_rows:
        grouped[str(row["method"])].append(row)
    summary_rows: list[dict[str, Any]] = []
    for method, rows in grouped.items():
        ratios = [float(row["holdout_risk_ratio_to_anchor"]) for row in rows]
        summary_rows.append(
            {
                "method": method,
                "display_name": DISPLAY.get(method, method),
                "num_units": len(rows),
                "num_pockets": len({int(row["task_id"]) for row in rows}),
                "mean_holdout_risk_ratio_to_anchor": mean(ratios),
                "median_holdout_risk_ratio_to_anchor": median(ratios),
                "units_below_anchor": sum(value < 1 for value in ratios),
                "mean_alpha": mean(
                    [float(row["mean_alpha"]) for row in rows]
                ),
                "median_effective_rank": median(
                    [float(row["median_effective_rank"]) for row in rows]
                ),
                "mean_coefficient_norm": mean(
                    [float(row["mean_coefficient_norm"]) for row in rows]
                ),
                "mean_coefficient_roughness": mean(
                    [float(row["mean_coefficient_roughness"]) for row in rows]
                ),
                "mean_numerical_fallback_fraction": mean(
                    [
                        float(row["numerical_fallback_fraction"])
                        for row in rows
                    ]
                ),
                "mean_clip_fraction": mean(
                    [float(row["clip_fraction"]) for row in rows]
                ),
            }
        )
    write_csv(analysis / "component_summary.csv", summary_rows)

    by_unit_method = {
        (int(row["task_id"]), str(row["replicate"]), str(row["method"])): row
        for row in selected_rows
    }
    units = sorted(
        {(int(row["task_id"]), str(row["replicate"])) for row in selected_rows}
    )
    waterfall_rows: list[dict[str, Any]] = []
    for label, before, after in WATERFALL:
        deltas: list[float] = []
        for task_id, replicate in units:
            before_row = by_unit_method.get((task_id, replicate, before))
            after_row = by_unit_method.get((task_id, replicate, after))
            if before_row is None or after_row is None:
                continue
            deltas.append(
                float(after_row["holdout_risk_ratio_to_anchor"])
                - float(before_row["holdout_risk_ratio_to_anchor"])
            )
        waterfall_rows.append(
            {
                "component_contrast": label,
                "before_method": before,
                "after_method": after,
                "num_paired_units": len(deltas),
                "mean_after_minus_before": mean(deltas),
                "median_after_minus_before": median(deltas),
                "units_improved": sum(value < 0 for value in deltas),
                "units_tied": sum(value == 0 for value in deltas),
                "units_worsened": sum(value > 0 for value in deltas),
            }
        )
    write_csv(analysis / "component_waterfall.csv", waterfall_rows)

    selection_rows: list[dict[str, Any]] = []
    for method in (
        "direct_cv_alpha",
        "calibration_selected_ridge",
        "srcpt_no_reference",
        "full_srcpt_select",
    ):
        counts = Counter(
            str(row["selected_candidate"])
            for row in selected_rows
            if row["method"] == method
        )
        for candidate, count in sorted(counts.items()):
            selection_rows.append(
                {
                    "method": method,
                    "selected_candidate": candidate,
                    "count": count,
                }
            )
    write_csv(analysis / "component_selection_counts.csv", selection_rows)

    lines = [
        "# Scaffold risk-only component attribution",
        "",
        f"- Complete pocket–seed units: `{len(units)}`",
        f"- Pockets: `{len({task for task, _ in units})}`",
        f"- Missing/incomplete units: `{len(missing)}`",
        "- Selection uses the 16-particle calibration ensemble; every reported "
        "risk uses a second disjoint common-state holdout ensemble.",
        "- No 64-particle deployment, molecular decoding, docking, or downstream "
        "metric is used.",
        "",
        "| Method | Units | Held-out risk / Anchor ↓ | Median ↓ | Wins vs Anchor |",
        "|---|---:|---:|---:|---:|",
    ]
    summary_lookup = {str(row["method"]): row for row in summary_rows}
    report_order = [
        "anchor",
        "full_rank_vcg",
        "full_rank_rcpt",
        "rank2_vcg",
        "rank2_rcpt",
        "rank2_pooled_vcg",
        "rank2_pooled_rcpt",
        "direct_cv_alpha",
        "calibration_selected_ridge",
        "srcpt_no_reference",
        "full_srcpt_select",
        "reference_full_vcg",
    ]
    for method in report_order:
        row = summary_lookup.get(method)
        if row is None:
            continue
        lines.append(
            f"| {row['display_name']} | {row['num_units']} | "
            f"{row['mean_holdout_risk_ratio_to_anchor']:.4f} | "
            f"{row['median_holdout_risk_ratio_to_anchor']:.4f} | "
            f"{row['units_below_anchor']}/{row['num_units']} |"
        )
    lines.extend(
        [
            "",
            "## Component waterfall",
            "",
            "Negative changes favor the method after adding the named component.",
            "",
            "| Contrast | Paired units | Mean change ↓ | Improved | Worsened |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in waterfall_rows:
        lines.append(
            f"| {row['component_contrast']} | {row['num_paired_units']} | "
            f"{row['mean_after_minus_before']:.4f} | "
            f"{row['units_improved']} | {row['units_worsened']} |"
        )
    lines.extend(
        [
            "",
            "Candidate-level risks and every calibration selection are retained "
            "in the adjacent CSV files.",
            "",
            "## Selected-schedule diagnostics",
            "",
            "| Method | Mean alpha | Median rank | Coeff. norm | Roughness | Numerical fallback |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for method in report_order:
        row = summary_lookup.get(method)
        if row is None:
            continue
        lines.append(
            f"| {row['display_name']} | {row['mean_alpha']:.3f} | "
            f"{row['median_effective_rank']:.2f} | "
            f"{row['mean_coefficient_norm']:.3f} | "
            f"{row['mean_coefficient_roughness']:.3f} | "
            f"{row['mean_numerical_fallback_fraction']:.3f} |"
        )
    lines.extend(
        [
            "",
            "A reference fallback is a calibration selection, not a numerical "
            "fallback. Its frequency is given by `component_selection_counts.csv`.",
            "",
        ]
    )
    (analysis / "report.md").write_text("\n".join(lines))
    print(f"wrote {analysis / 'report.md'}")


if __name__ == "__main__":
    main()
