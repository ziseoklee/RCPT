#!/usr/bin/env python3
"""Analyze the predeclared paired one-versus-twelve basis reward-SMC stress."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any


def sign_test(favorable: int, total: int) -> float:
    if total == 0:
        return float("nan")
    return sum(math.comb(total, index) for index in range(favorable, total + 1)) / 2**total


def bootstrap_interval(values: list[float], draws: int = 100000) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    generator = random.Random(20260819)
    samples = sorted(
        statistics.fmean(generator.choice(values) for _ in values)
        for _ in range(draws)
    )
    return samples[int(0.025 * draws)], samples[int(0.975 * draws)]


def method_values(payload: dict[str, Any], method: str) -> dict[str, float]:
    row = payload["methods"][method]
    return {
        "test_risk": float(row["controller"]["mean_selected_to_anchor_ratio"]),
        "fit_risk": float(row.get("fit_controller", {}).get("mean_selected_to_anchor_ratio", 1.0)),
        "alpha": float(row["controller"]["mean_alpha"]),
        "effective_rank": float(row["controller"]["mean_effective_rank"]),
        "fallback_fraction": float(row["controller"]["fallback_fraction"]),
        "evaluator_mae": float(row["evaluator_mae"]),
        "weighted_evaluator_mae": float(row["weighted_evaluator_mae"]),
        "mol_stable": float(row["mol_stable"]),
        "terminal_ess": float(row["feynman_kac"]["mean_terminal_ess"]),
        "terminal_lineages": float(row["feynman_kac"]["mean_terminal_lineages"]),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float) -> str:
    return "NA" if not math.isfinite(value) else f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for p1_path in sorted((root / "basis1").glob("seed_*/summary.json")):
        seed = int(p1_path.parent.name.removeprefix("seed_"))
        p12_path = root / "basis12" / f"seed_{seed}" / "summary.json"
        if not p12_path.is_file():
            continue
        p1 = json.loads(p1_path.read_text())
        p12 = json.loads(p12_path.read_text())
        methods = {
            "anchor": method_values(p1, "anchor_proposal"),
            "p1_vcg": method_values(p1, "vcg_proposal"),
            "p1_rcpt": method_values(p1, "rcpt_proposal"),
            "p12_vcg": method_values(p12, "vcg_proposal"),
            "p12_rcpt": method_values(p12, "rcpt_proposal"),
        }
        row: dict[str, Any] = {"fit_seed": seed}
        for method, values in methods.items():
            for metric, value in values.items():
                row[f"{method}_{metric}"] = value
        row["p12_vcg_minus_p1_vcg_risk"] = row["p12_vcg_test_risk"] - row["p1_vcg_test_risk"]
        row["p12_rcpt_minus_vcg_risk"] = row["p12_rcpt_test_risk"] - row["p12_vcg_test_risk"]
        row["p12_vcg_failure"] = int(row["p12_vcg_test_risk"] > 1.0)
        row["p12_rcpt_prevented"] = int(
            row["p12_vcg_test_risk"] > 1.0 and row["p12_rcpt_test_risk"] <= 1.0
        )
        rows.append(row)

    write_csv(output / "paired_seed_results.csv", rows)
    p1_to_p12 = [float(row["p12_vcg_minus_p1_vcg_risk"]) for row in rows]
    rcpt_to_vcg = [float(row["p12_rcpt_minus_vcg_risk"]) for row in rows]
    expansion_favorable = sum(value > 0 for value in p1_to_p12)
    rcpt_favorable = sum(value < 0 for value in rcpt_to_vcg)
    expansion_n = sum(value != 0 for value in p1_to_p12)
    rcpt_n = sum(value != 0 for value in rcpt_to_vcg)
    expansion_p = sign_test(expansion_favorable, expansion_n)
    rcpt_p = sign_test(rcpt_favorable, rcpt_n)
    expansion_ci = bootstrap_interval(p1_to_p12)
    rcpt_ci = bootstrap_interval(rcpt_to_vcg)
    failures = sum(int(row["p12_vcg_failure"]) for row in rows)
    prevented = sum(int(row["p12_rcpt_prevented"]) for row in rows)
    finite = all(
        math.isfinite(float(value))
        for row in rows
        for key, value in row.items()
        if key != "fit_seed"
    )
    fallbacks = sum(
        float(row[method + "_fallback_fraction"])
        for row in rows
        for method in ("p12_vcg", "p12_rcpt")
    )
    success = (
        len(rows) == 8
        and expansion_p < 0.05
        and rcpt_p < 0.05
        and failures > 0
        and prevented > failures / 2
        and finite
        and fallbacks == 0
    )
    summary = {
        "complete_pairs": len(rows),
        "basis_expansion": {
            "favorable_pairs": expansion_favorable,
            "non_tied_pairs": expansion_n,
            "one_sided_sign_p": expansion_p,
            "mean_risk_increase": statistics.fmean(p1_to_p12) if rows else float("nan"),
            "bootstrap95": expansion_ci,
        },
        "rcpt_vs_vcg_with_12_fields": {
            "favorable_pairs": rcpt_favorable,
            "non_tied_pairs": rcpt_n,
            "one_sided_sign_p": rcpt_p,
            "mean_rcpt_minus_vcg_risk": statistics.fmean(rcpt_to_vcg) if rows else float("nan"),
            "bootstrap95": rcpt_ci,
            "vcg_failures": failures,
            "rcpt_prevented": prevented,
        },
        "all_finite": finite,
        "summed_fallback_fraction": fallbacks,
        "predeclared_mechanism_success": success,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")

    report = f"""# Reward-SMC 12-basis stress test

Status: **{'complete' if len(rows) == 8 else 'interim'}** ({len(rows)}/8 paired seeds).
The fixed protocol is in `protocol.md`.

## Primary results

- Basis expansion, 12-field VCG minus one-field VCG risk: mean
  {fmt(statistics.fmean(p1_to_p12) if rows else float('nan'))}, bootstrap 95%
  [{fmt(expansion_ci[0])}, {fmt(expansion_ci[1])}], favorable pairs
  {expansion_favorable}/{expansion_n}, one-sided exact sign p={fmt(expansion_p)}.
- Twelve-field RCPT minus VCG risk: mean
  {fmt(statistics.fmean(rcpt_to_vcg) if rows else float('nan'))}, bootstrap 95%
  [{fmt(rcpt_ci[0])}, {fmt(rcpt_ci[1])}], RCPT-favorable pairs
  {rcpt_favorable}/{rcpt_n}, one-sided exact sign p={fmt(rcpt_p)}.
- Twelve-field VCG failures versus Anchor: {failures}; RCPT prevented {prevented}.
- All recorded values finite: {finite}; summed VCG/RCPT fallback fraction: {fmt(fallbacks)}.

Predeclared mechanism criterion: **{'PASS' if success else 'NOT MET'}**.

The sign tests operate on independent fit seeds, not on diffusion steps.  No
additional seeds or hyperparameters were selected after observing outcomes.
"""
    (output / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
