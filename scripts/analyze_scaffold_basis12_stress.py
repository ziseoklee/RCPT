#!/usr/bin/env python3
"""Analyze the predeclared full-pocket twelve-field scaffold stress."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path


ENGINEERING_SMOKE_TASKS = {45}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty diagnostics: {path}")
    return rows


def run_dir(pointer: Path) -> Path:
    path = Path(pointer.read_text().strip())
    status = json.loads((path / "inference_status.json").read_text())
    if status.get("status") != "complete":
        raise RuntimeError(f"incomplete inference: {path}")
    return path


def diagnostics(unit: Path, stage: str, task: int) -> list[dict[str, str]]:
    root = run_dir(unit / "run" / stage / "status" / "ace_plus.run_dir")
    paths = sorted(
        root.glob(f"inference/{task}/trial_*_diagnostics/ace_plus_diagnostics.csv")
    )
    if not paths:
        raise FileNotFoundError(f"no diagnostics for task {task} below {root}")
    rows: list[dict[str, str]] = []
    for path in paths:
        rows.extend(read_rows(path))
    return rows


def ratio(rows: list[dict[str, str]], numerator: str, denominator: str) -> float:
    top = sum(float(row[numerator]) for row in rows)
    bottom = sum(float(row[denominator]) for row in rows)
    if not math.isfinite(top) or not math.isfinite(bottom) or bottom <= 0:
        raise ValueError(f"invalid integrated ratio {numerator}/{denominator}")
    return top / bottom


def is_numerical_fallback(row: dict[str, str]) -> bool:
    """Distinguish failed numerics from the controller's safe Anchor choice."""
    solve_status = row.get("solve_status", "").lower()
    loo_method = row.get("loo_method", "").lower()
    return (
        "numerical" in solve_status
        or "rank_fallback" in solve_status
        or "numerical" in loo_method
    )


def sign_tail(favorable: int, total: int) -> float:
    if total == 0:
        return float("nan")
    return sum(math.comb(total, k) for k in range(favorable, total + 1)) / 2**total


def bootstrap(values: list[float], draws: int = 100_000) -> tuple[float, float]:
    generator = random.Random(20260820)
    sampled = sorted(
        statistics.fmean(generator.choice(values) for _ in values)
        for _ in range(draws)
    )
    return sampled[int(0.025 * draws)], sampled[int(0.975 * draws)]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.study_root.resolve()
    rows: list[dict[str, object]] = []
    missing: list[str] = []
    for task_root in sorted(root.glob("task_*")):
        try:
            task = int(task_root.name.removeprefix("task_"))
        except ValueError:
            continue
        for unit in sorted(task_root.glob("seed_*")):
            try:
                fit = diagnostics(unit, "pilot/rcpt", task)
                holdout = diagnostics(unit, "deployment/anchor", task)
                basis_sizes = {int(float(row["basis_size"])) for row in fit + holdout}
                if basis_sizes != {12}:
                    raise ValueError(f"basis sizes are {basis_sizes}, expected 12")
                record: dict[str, object] = {
                    "task_id": task,
                    "fit_seed": int(unit.name.removeprefix("seed_")),
                    "primary_inference": int(task not in ENGINEERING_SMOKE_TASKS),
                    "fit_vcg_risk": ratio(fit, "var_raw_selected", "var_anchor"),
                    "fit_rcpt_risk": ratio(fit, "var_selected", "var_anchor"),
                    "holdout_anchor_risk": 1.0,
                    "holdout_vcg_risk": ratio(
                        holdout, "shadow_var_vcg", "var_anchor"
                    ),
                    "holdout_rcpt_risk": ratio(
                        holdout, "shadow_var_rcpt", "var_anchor"
                    ),
                    "mean_alpha": statistics.fmean(
                        float(row["alpha"]) for row in fit
                    ),
                    "mean_effective_rank": statistics.fmean(
                        float(row["effective_rank"]) for row in fit
                    ),
                    "fallback_fraction": statistics.fmean(
                        float(row["fallback_event"]) for row in fit
                    ),
                    "numerical_fallback_fraction": statistics.fmean(
                        float(is_numerical_fallback(row)) for row in fit
                    ),
                }
                record["rcpt_minus_vcg"] = (
                    float(record["holdout_rcpt_risk"])
                    - float(record["holdout_vcg_risk"])
                )
                record["vcg_harm"] = int(float(record["holdout_vcg_risk"]) > 1)
                record["rcpt_prevented"] = int(
                    float(record["holdout_vcg_risk"]) > 1
                    and float(record["holdout_rcpt_risk"]) <= 1
                )
                rows.append(record)
            except (FileNotFoundError, KeyError, ValueError, RuntimeError) as error:
                missing.append(f"{unit}: {error}")

    if not rows:
        raise RuntimeError(f"no complete units below {root}")
    analysis = root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    write_csv(analysis / "paired_pocket_results.csv", rows)
    (analysis / "missing_or_incomplete.txt").write_text(
        "\n".join(missing) + ("\n" if missing else "")
    )

    vcg = [float(row["holdout_vcg_risk"]) for row in rows]
    rcpt = [float(row["holdout_rcpt_risk"]) for row in rows]
    delta = [right - left for right, left in zip(rcpt, vcg, strict=True)]
    primary_rows = [row for row in rows if int(row["primary_inference"])]
    primary_vcg = [float(row["holdout_vcg_risk"]) for row in primary_rows]
    primary_rcpt = [float(row["holdout_rcpt_risk"]) for row in primary_rows]
    primary_delta = [
        right - left
        for right, left in zip(primary_rcpt, primary_vcg, strict=True)
    ]
    vcg_harm = sum(value > 1 for value in primary_vcg)
    rcpt_favorable = sum(value < 0 for value in primary_delta)
    vcg_non_ties = sum(value != 1 for value in primary_vcg)
    rcpt_non_ties = sum(value != 0 for value in primary_delta)
    vcg_p = sign_tail(vcg_harm, vcg_non_ties)
    rcpt_p = sign_tail(rcpt_favorable, rcpt_non_ties)
    interval = bootstrap(primary_delta) if primary_delta else (float("nan"),) * 2
    prevented = sum(int(row["rcpt_prevented"]) for row in primary_rows)
    finite = all(
        math.isfinite(float(value))
        for row in rows
        for key, value in row.items()
        if key not in {"task_id", "fit_seed"}
    )
    fallback = sum(float(row["fallback_fraction"]) for row in rows)
    numerical_fallback = sum(
        float(row["numerical_fallback_fraction"]) for row in rows
    )
    success = (
        len(rows) == 76
        and len(primary_rows) == 75
        and vcg_p < 0.05
        and rcpt_p < 0.05
        and statistics.median(float(row["fit_vcg_risk"]) for row in rows) < 1
        and finite
        and numerical_fallback == 0
    )
    summary = {
        "complete_units": len(rows),
        "missing_units": len(missing),
        "primary_units": len(primary_rows),
        "engineering_smoke_tasks_excluded_from_primary": sorted(
            ENGINEERING_SMOKE_TASKS
        ),
        "vcg": {
            "mean_fit_risk": statistics.fmean(
                float(row["fit_vcg_risk"]) for row in rows
            ),
            "median_fit_risk": statistics.median(
                float(row["fit_vcg_risk"]) for row in rows
            ),
            "mean_holdout_risk": statistics.fmean(vcg),
            "median_holdout_risk": statistics.median(vcg),
            "harmful_pockets": vcg_harm,
            "one_sided_sign_p": vcg_p,
        },
        "rcpt": {
            "mean_holdout_risk": statistics.fmean(rcpt),
            "median_holdout_risk": statistics.median(rcpt),
            "mean_alpha": statistics.fmean(float(row["mean_alpha"]) for row in rows),
            "mean_effective_rank": statistics.fmean(
                float(row["mean_effective_rank"]) for row in rows
            ),
            "favorable_pockets": rcpt_favorable,
            "one_sided_sign_p": rcpt_p,
            "mean_minus_vcg_primary": (
                statistics.fmean(primary_delta) if primary_delta else float("nan")
            ),
            "bootstrap95": interval,
            "vcg_failures_prevented": prevented,
        },
        "all_finite": finite,
        "summed_fallback_fraction": fallback,
        "summed_numerical_fallback_fraction": numerical_fallback,
        "predeclared_mechanism_success": success,
    }
    (analysis / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    report = f"""# Twelve-field scaffold stress

Status: **{'complete' if len(rows) == 76 else 'interim'}** ({len(rows)}/76 pockets).

| Method | Mean fit risk | Median fit risk | Mean holdout risk | Median holdout risk |
|---|---:|---:|---:|---:|
| Anchor | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 12-field VCG | {summary['vcg']['mean_fit_risk']:.4f} | {summary['vcg']['median_fit_risk']:.4f} | {summary['vcg']['mean_holdout_risk']:.4f} | {summary['vcg']['median_holdout_risk']:.4f} |
| 12-field RCPT | {statistics.fmean(float(row['fit_rcpt_risk']) for row in rows):.4f} | {statistics.median(float(row['fit_rcpt_risk']) for row in rows):.4f} | {summary['rcpt']['mean_holdout_risk']:.4f} | {summary['rcpt']['median_holdout_risk']:.4f} |

- Primary inference excludes engineering-smoke pocket 45 ({len(primary_rows)}/75
  untouched pockets currently complete).
- VCG exceeds Anchor on {vcg_harm}/{vcg_non_ties} primary non-tied pockets; one-sided exact sign p={vcg_p:.6g}.
- RCPT improves on VCG on {rcpt_favorable}/{rcpt_non_ties} primary non-tied pockets; one-sided exact sign p={rcpt_p:.6g}.
- Primary mean RCPT-minus-VCG risk is {(statistics.fmean(primary_delta) if primary_delta else float('nan')):+.4f}, bootstrap 95% [{interval[0]:+.4f}, {interval[1]:+.4f}].
- RCPT prevents {prevented}/{vcg_harm} primary strict VCG failures relative to Anchor.
- Mean RCPT alpha is {summary['rcpt']['mean_alpha']:.4f}; mean effective rank is {summary['rcpt']['mean_effective_rank']:.2f}.
- All values finite: {finite}; summed numerical-fallback fraction: {numerical_fallback:.4f}.
- Summed safe Anchor-fallback fraction: {fallback:.4f}. These events are the
  controller rejecting a clipped proposal whose fitted residual exceeds Anchor,
  rather than a failed solve or LOO calculation.

Predeclared mechanism criterion: **{'PASS' if success else 'NOT MET'}**.

This is a risk-only common-state stress over all 76 benchmark pockets. It does
not decode molecules or measure downstream chemical diversity.
"""
    (analysis / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
