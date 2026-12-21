#!/usr/bin/env python3
"""Render one self-contained Markdown report for a certified multiseed run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DISPLAY = {"anchor": "Anchor", "vcg": "VCG", "rcpt": "RCPT"}
METRIC_LABELS = {
    "validity_mean": "Validity ↑",
    "QED_mean_valid": "QED among valid ↑",
    "SA_mean_valid": "SA among valid ↑",
    "qvina_best": "Best QVina ↓",
    "qvina_mean": "Mean QVina ↓",
    "qvina_optimized_rate": "Optimized rate ↑",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def ci(row: pd.Series, prefix: str, *, scale: float = 1.0) -> str:
    low = float(row[f"{prefix}_ci95_low"]) * scale
    high = float(row[f"{prefix}_ci95_high"]) * scale
    return f"[{low:+.3f}, {high:+.3f}]"


def main() -> None:
    args = parse_args()
    analysis = args.analysis_dir.expanduser().resolve()
    output = (
        args.output.expanduser().resolve()
        if args.output
        else analysis / "aggregate_8seed_report.md"
    )

    protocol = json.loads((analysis / "protocol_certificate.json").read_text())
    freeze = json.loads((analysis / "freeze_assessment.json").read_text())
    arm_summary = pd.read_csv(analysis / "seed_arm_summary.csv")
    seed_contrasts = pd.read_csv(analysis / "seed_contrasts.csv")
    hierarchical = pd.read_csv(analysis / "hierarchical_paired_contrasts.csv")
    confirmatory = pd.read_csv(analysis / "confirmatory_new_seed_contrasts.csv")
    controllers = pd.read_csv(analysis / "seed_controller_summary.csv")

    seeds = [int(seed) for seed in protocol["seeds"]]
    exploratory_seed = int(protocol["exploratory_seed"])
    confirmatory_seeds = [int(seed) for seed in protocol["confirmatory_seeds"]]
    num_pockets = int(protocol["expected_tasks"])
    num_clusters = int(protocol["protein_clusters"])
    particles = int(protocol["evaluated_slots_per_task"])
    total_per_arm = len(seeds) * num_pockets * particles

    arm_means = arm_summary.groupby("arm", sort=False).agg(
        validity=("validity_mean", "mean"),
        validity_sd=("validity_mean", "std"),
        qed=("QED_mean", "mean"),
        qed_sd=("QED_mean", "std"),
        sa=("SA_mean", "mean"),
        sa_sd=("SA_mean", "std"),
        qvina_fail=("qvina_fail_rate", "mean"),
        qvina_best=("qvina_best_mean", "mean"),
        qvina_best_sd=("qvina_best_mean", "std"),
        qvina_mean=("qvina_mean", "mean"),
        qvina_mean_sd=("qvina_mean", "std"),
        optimized=("qvina_optimized_rate_mean", "mean"),
        missing=("missing_sample_rate", "max"),
    )

    def contrast_row(contrast: str, metric: str) -> pd.Series:
        return hierarchical.loc[
            (hierarchical["contrast"] == contrast)
            & (hierarchical["metric"] == metric)
        ].iloc[0]

    validity = contrast_row("rcpt_vs_vcg", "validity_mean")
    qed = contrast_row("rcpt_vs_vcg", "QED_mean_valid")
    mean_docking = contrast_row("rcpt_vs_vcg", "qvina_mean")
    vcg_anchor_validity = contrast_row("vcg_vs_anchor", "validity_mean")
    rcpt_anchor_validity = contrast_row("rcpt_vs_anchor", "validity_mean")
    recovered_fraction = (
        float(validity["point_difference"])
        / -float(vcg_anchor_validity["point_difference"])
    )

    primary = seed_contrasts.loc[
        seed_contrasts["contrast"] == "rcpt_vs_vcg"
    ].pivot(index="seed", columns="metric", values="point_difference")
    win_counts = {}
    for metric, direction in (
        ("validity_mean", "higher"),
        ("QED_mean_valid", "higher"),
        ("SA_mean_valid", "higher"),
        ("qvina_best", "lower"),
        ("qvina_mean", "lower"),
        ("qvina_optimized_rate", "higher"),
    ):
        values = primary[metric]
        win_counts[metric] = int((values > 0).sum() if direction == "higher" else (values < 0).sum())

    rcpt_controller = controllers.loc[controllers["controller"] == "rcpt"]
    vcg_controller = controllers.loc[controllers["controller"] == "vcg"]

    lines = [
        "# Aggregate eight-seed ACE-protocol scaffold result",
        "",
        "## Executive conclusion",
        "",
        (
            f"Across {len(seeds)} generation seeds, RCPT has a **+"
            f"{100 * float(validity['point_difference']):.2f} percentage-point** "
            "paired validity difference versus unshrunk VCG. The direction is "
            f"favorable in {win_counts['validity_mean']}/{len(seeds)} seeds, but "
            "the pocket, protein-cluster, and seed×pocket 95% intervals all cross "
            "zero. This is a directional, non-confirmatory result."
        ),
        "",
        (
            "The most defensible molecular interpretation is that shrinkage "
            f"recovers approximately **{100 * recovered_fraction:.1f}%** of VCG's "
            "average validity loss relative to Anchor, while leaving RCPT "
            f"{100 * -float(rcpt_anchor_validity['point_difference']):.2f} "
            "percentage points below Anchor. Downstream docking and drug-likeness "
            "signals are mixed and not seed-general statistically significant."
        ),
        "",
        f"Predeclared positive freeze decision: **{freeze['freeze_positive_conclusion']}**.",
        "",
        "## Certified protocol",
        "",
        f"- Seeds: {', '.join(str(seed) for seed in seeds)}.",
        f"- {num_pockets} paired CrossDocked pockets and {num_clusters} protein clusters.",
        f"- {particles} interacting particles per pocket and {total_per_arm} requested samples per arm.",
        "- Online controller fitting at every sampling step; no independent frozen pilot.",
        "- Proposal-only: Feynman–Kac correction and resampling disabled in every arm.",
        "- Primary statistical unit: pocket after averaging paired seed replicates.",
        "- Sensitivity analysis: protein-cluster and two-way seed×pocket bootstrap.",
        f"- Maximum missing-sample rate: {100 * float(arm_means['missing'].max()):.2f}%.",
        "",
        "## Aggregate arm outcomes",
        "",
        "Values are means across seed-level benchmark summaries; ± is the standard deviation across seeds.",
        "",
        "| Arm | Validity | QED | SA | QVina failure | Best QVina ↓ | Mean QVina ↓ | Optimized rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("anchor", "vcg", "rcpt"):
        row = arm_means.loc[arm]
        lines.append(
            f"| {DISPLAY[arm]} | {100 * row['validity']:.2f}% ± "
            f"{100 * row['validity_sd']:.2f} | {row['qed']:.3f} ± "
            f"{row['qed_sd']:.3f} | {row['sa']:.3f} ± {row['sa_sd']:.3f} | "
            f"{100 * row['qvina_fail']:.2f}% | {row['qvina_best']:.3f} ± "
            f"{row['qvina_best_sd']:.3f} | {row['qvina_mean']:.3f} ± "
            f"{row['qvina_mean_sd']:.3f} | {100 * row['optimized']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## RCPT versus VCG by generation seed",
            "",
            "Differences are RCPT minus VCG. Negative QVina differences are favorable.",
            "",
            "| Seed | Validity (pp) | QED | SA | Best QVina | Mean QVina | Optimized rate (pp) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for seed in seeds:
        row = primary.loc[seed]
        lines.append(
            f"| {seed} | {100 * row['validity_mean']:+.2f} | "
            f"{row['QED_mean_valid']:+.3f} | {row['SA_mean_valid']:+.3f} | "
            f"{row['qvina_best']:+.3f} | {row['qvina_mean']:+.3f} | "
            f"{100 * row['qvina_optimized_rate']:+.2f} |"
        )
    lines.extend(
        [
            "",
            "Win counts across the eight seeds: "
            f"validity {win_counts['validity_mean']}/8, "
            f"QED {win_counts['QED_mean_valid']}/8, "
            f"SA {win_counts['SA_mean_valid']}/8, "
            f"best QVina {win_counts['qvina_best']}/8, "
            f"mean QVina {win_counts['qvina_mean']}/8, and "
            f"optimized rate {win_counts['qvina_optimized_rate']}/8.",
            "",
            "## Hierarchical paired inference: RCPT versus VCG",
            "",
            "The two-way interval is the most conservative interval for generalizing across both pockets and generation seeds.",
            "",
            "| Metric | Difference | Pocket 95% CI | Protein-cluster 95% CI | Seed×pocket 95% CI | Two-way P(favorable) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for metric in METRIC_LABELS:
        row = contrast_row("rcpt_vs_vcg", metric)
        scale = 100.0 if metric in {"validity_mean", "qvina_optimized_rate"} else 1.0
        lines.append(
            f"| {METRIC_LABELS[metric]} | "
            f"{scale * float(row['point_difference']):+.3f} | "
            f"{ci(row, 'pocket_bootstrap', scale=scale)} | "
            f"{ci(row, 'protein_cluster', scale=scale)} | "
            f"{ci(row, 'two_way_seed_pocket', scale=scale)} | "
            f"{float(row['two_way_probability_first_better']):.3f} |"
        )

    lines.extend(
        [
            "",
            "## Comparisons with Anchor",
            "",
            "| Contrast | Validity difference (pp) | Pocket 95% CI (pp) | Seed×pocket 95% CI (pp) | Mean-QVina difference | Seed×pocket 95% CI |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for contrast, label in (
        ("rcpt_vs_anchor", "RCPT − Anchor"),
        ("vcg_vs_anchor", "VCG − Anchor"),
    ):
        valid_row = contrast_row(contrast, "validity_mean")
        dock_row = contrast_row(contrast, "qvina_mean")
        lines.append(
            f"| {label} | {100 * float(valid_row['point_difference']):+.3f} | "
            f"{ci(valid_row, 'pocket_bootstrap', scale=100)} | "
            f"{ci(valid_row, 'two_way_seed_pocket', scale=100)} | "
            f"{float(dock_row['point_difference']):+.3f} | "
            f"{ci(dock_row, 'two_way_seed_pocket')} |"
        )

    confirmatory_primary = confirmatory.loc[
        (confirmatory["contrast"] == "rcpt_vs_vcg")
        & (confirmatory["metric"] == "validity_mean")
    ].iloc[0]
    lines.extend(
        [
            "",
            f"## Confirmatory sensitivity excluding exploratory seed {exploratory_seed}",
            "",
            f"- Included seeds: {', '.join(str(seed) for seed in confirmatory_seeds)}.",
            (
                "- RCPT − VCG validity: "
                f"{100 * float(confirmatory_primary['point_difference']):+.2f} "
                "percentage points."
            ),
            (
                "- Pocket-bootstrap 95% CI: "
                f"{ci(confirmatory_primary, 'pocket_bootstrap', scale=100)} "
                "percentage points."
            ),
            (
                "- Protein-cluster 95% CI: "
                f"{ci(confirmatory_primary, 'protein_cluster', scale=100)} "
                "percentage points."
            ),
            (
                "- Seed×pocket 95% CI: "
                f"{ci(confirmatory_primary, 'two_way_seed_pocket', scale=100)} "
                "percentage points."
            ),
            "- Conclusion: the favorable validity point estimate persists after excluding seed 42, but confirmation fails because all intervals cross zero.",
            "",
            "## Controller stability",
            "",
            "| Controller | Mean alpha | Selected/Anchor risk | Fallback fraction | Effective rank |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, frame in (("RCPT", rcpt_controller), ("VCG", vcg_controller)):
        lines.append(
            f"| {name} | {frame['mean_alpha'].mean():.3f} ± "
            f"{frame['mean_alpha'].std(ddof=1):.3f} | "
            f"{frame['selected_over_anchor_risk'].mean():.3f} ± "
            f"{frame['selected_over_anchor_risk'].std(ddof=1):.3f} | "
            f"{frame['fallback_fraction'].mean():.3f} ± "
            f"{frame['fallback_fraction'].std(ddof=1):.3f} | "
            f"{frame['mean_effective_rank'].mean():.3f} |"
        )

    lines.extend(
        [
            "",
            "RCPT's alpha and diagnostics are nearly invariant across seeds, while molecular outcomes fluctuate. This argues against a numerical or failure-handling anomaly and indicates that the remaining uncertainty is downstream generation variability.",
            "",
            "## Paper-facing interpretation",
            "",
            "Supported:",
            "",
            "- RCPT is substantially shrunk relative to VCG at N=5, with stable controller diagnostics.",
            "- RCPT directionally improves validity and mean docking relative to unshrunk VCG.",
            "- RCPT recovers a substantial fraction of VCG's validity degradation relative to the strong Anchor.",
            "",
            "Not supported:",
            "",
            "- A statistically confirmed seed-general improvement in molecular validity.",
            "- A statistically confirmed advantage over Anchor.",
            "- A uniformly improved docking or optimized-hit rate.",
            "",
            "This benchmark is suitable as a transparent finite-particle real-world stress test or secondary result. It should not be described as a confirmed molecular state-of-the-art improvement.",
            "",
            "## Source artifacts",
            "",
            "- [Protocol certificate](protocol_certificate.json)",
            "- [Freeze assessment](freeze_assessment.json)",
            "- [Seed-level arm summaries](seed_arm_summary.csv)",
            "- [Seed-level paired contrasts](seed_contrasts.csv)",
            "- [Hierarchical paired contrasts](hierarchical_paired_contrasts.csv)",
            "- [Confirmatory contrasts](confirmatory_new_seed_contrasts.csv)",
            "- [Controller summaries](seed_controller_summary.csv)",
            "- [Arm metrics figure](multiseed_arm_metrics.pdf)",
            "- [RCPT–VCG consistency figure](multiseed_rcpt_vcg_consistency.pdf)",
            "",
        ]
    )
    output.write_text("\n".join(lines))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
