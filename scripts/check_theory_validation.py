"""Check completeness and print the main theory-validation comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def finite(value: object) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/theory_validation"))
    args = parser.parse_args()
    errors: list[str] = []
    report: dict[str, object] = {}

    frozen_summary = args.root / "frozen_holdout/finite_particle_summary.csv"
    frozen_theory = args.root / "frozen_holdout/theory_diagnostics.json"
    if not frozen_summary.exists() or not frozen_theory.exists():
        errors.append("frozen-holdout outputs are missing")
    else:
        summary = pd.read_csv(frozen_summary)
        diagnostics = json.loads(frozen_theory.read_text())
        report["frozen_holdout"] = {
            "particle_counts": summary.fit_particles.astype(int).tolist(),
            "observed_log_log_slope_vs_particles": diagnostics.get(
                "observed_log_log_slope_vs_particles"
            ),
            "predicted_log_log_slope_vs_particles": -1.0,
            "n8_naive_heldout_ratio": float(
                summary.iloc[(summary.fit_particles - 8).abs().argsort()[:1]][
                    "heldout_residual_ratio_mean"
                ].iloc[0]
            ),
            "n8_rcpt_heldout_ratio": float(
                summary.iloc[(summary.fit_particles - 8).abs().argsort()[:1]][
                    "practical_shrunk_residual_ratio_mean"
                ].iloc[0]
            ),
        }

    controlled_path = args.root / "fit8_eval10000/ablation_summary.csv"
    if not controlled_path.exists():
        errors.append("8-fit/10k outputs are missing")
    else:
        controlled = pd.read_csv(controlled_path)
        required = {"vcg_smc", "rcpt_smc", "vcg_smc_gate", "rcpt_smc_gate"}
        missing = required - set(controlled.method_slug)
        if missing:
            errors.append(f"8-fit/10k methods are missing: {sorted(missing)}")
        report["fit8_eval10000"] = {
            row.method_slug: {
                "w2_mean": float(row.W2_mean),
                "w2_se": float(row.W2_se) if finite(row.W2_se) else None,
                "holdout_residual_mean": float(row.integrated_holdout_residual_mean),
                "alpha_mean": float(row.alpha_mean_mean),
            }
            for row in controlled.itertuples()
        }

    ensemble_path = (
        args.root / "closed_loop_n8/checker/ensemble_n8/ensemble_cluster_bootstrap.csv"
    )
    tails_path = (
        args.root / "closed_loop_n8/checker/ensemble_n8/paired_run_tail_summary.csv"
    )
    if not ensemble_path.exists() or not tails_path.exists():
        errors.append("closed-loop N=8 ensemble outputs are missing")
    else:
        ensemble = pd.read_csv(ensemble_path)
        tails = pd.read_csv(tails_path)
        w2 = ensemble[ensemble.metric == "w2"]
        report["closed_loop_n8"] = {
            row.method_slug: {
                "ensemble_w2": float(row.point_estimate),
                "cluster_ci95": [
                    float(row.cluster_bootstrap_ci95_low),
                    float(row.cluster_bootstrap_ci95_high),
                ],
                "paired_difference_vs_anchor_ci95": (
                    [
                        float(row.paired_difference_vs_anchor_ci95_low),
                        float(row.paired_difference_vs_anchor_ci95_high),
                    ]
                    if finite(getattr(row, "paired_difference_vs_anchor_ci95_low"))
                    else None
                ),
                "run_probability_below_anchor": float(
                    tails[tails.method_slug == row.method_slug][
                        "probability_run_w2_below_anchor"
                    ].iloc[0]
                ),
            }
            for row in w2.itertuples()
        }

    report["status"] = "incomplete" if errors else "complete"
    report["errors"] = errors
    output = args.root / "validation_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Wrote {output}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
