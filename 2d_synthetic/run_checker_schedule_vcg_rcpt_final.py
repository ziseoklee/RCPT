"""Production launcher with failure-aware paired analysis."""

from __future__ import annotations

import pandas as pd

import run_checker_schedule_vcg_rcpt as experiment
import run_checker_schedule_vcg_rcpt_fixed as fixes  # installs replay/metric fixes


def analyze(frame: pd.DataFrame, output_dir) -> None:
    numeric = [
        "final_unique_ancestors", "final_lineage_fraction", "resampling_count",
        "min_ess_fraction", "integrated_active_residual", "W1", "W2", "MMD", "TV",
    ]
    summary = frame.groupby("method")[numeric].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(output_dir / "summary.csv", index=False)

    comparisons = []
    anchor = frame[frame.method == "Anchor"].set_index("seed")
    for method in experiment.METHODS[1:]:
        candidate = frame[frame.method == method].set_index("seed")
        shared = anchor.index.intersection(candidate.index)
        if shared.empty:
            continue
        for metric in ["final_unique_ancestors", "resampling_count", "W2", "MMD"]:
            difference = candidate.loc[shared, metric].to_numpy() - anchor.loc[shared, metric].to_numpy()
            low, high = experiment.paired_bootstrap(difference, 410000 + len(comparisons))
            favorable = difference > 0 if metric == "final_unique_ancestors" else difference < 0
            comparisons.append({
                "method": method, "metric": metric,
                "mean_difference_vs_anchor": float(difference.mean()),
                "ci_low": low, "ci_high": high,
                "favorable_seeds": int(favorable.sum()), "paired_seeds": len(difference),
            })
    pd.DataFrame(comparisons).to_csv(output_dir / "paired_vs_anchor.csv", index=False)

    order = list(experiment.METHODS)
    fig, axes = experiment.plt.subplots(1, 3, figsize=(10.2, 3.25))
    for position, (metric, label) in enumerate([
        ("final_unique_ancestors", "Final unique ancestors"),
        ("resampling_count", "Resampling events"),
        ("W2", "Terminal W2"),
    ]):
        labels = [method for method in order if method in set(frame.method)]
        values = [frame[frame.method == method][metric].to_numpy() for method in labels]
        axes[position].boxplot(values, tick_labels=labels, showmeans=True)
        axes[position].set_ylabel(label)
        axes[position].tick_params(axis="x", rotation=35, labelsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "method_comparison.png", dpi=220)
    fig.savefig(output_dir / "method_comparison.pdf")
    experiment.plt.close(fig)

    means = frame.groupby("method")[numeric].mean().reindex(order)
    counts = frame.groupby("method").size().reindex(order, fill_value=0)
    report = [
        "# VCG/Online-VCG/RCPT on the Checker Anchor-collapse schedule", "",
        "## Fixed protocol", "",
        "- Schedules: `default_linear / ddpm_linear / ddpm_linear` (expert 1 / Anchor / expert 3)",
        "- 64 deployment particles, 200 native steps, ESS threshold 0.7",
        "- Frozen VCG/RCPT: independent N_fit=16 reference schedule per seed",
        "- Online VCG/RCPT: refit from all 64 live deployment particles at every step",
        "- Ten fresh seeds, paired initial particles and initial RNG seed across deployment arms",
        "- Terminal metrics use one fixed target cohort; the schedule passed the path-normalizability audit",
        "", "## Completed runs", "", counts.rename("completed_seeds").reset_index().to_markdown(index=False),
        "", "## Mean outcomes", "", means.reset_index().to_markdown(index=False, floatfmt=".4f"),
        "", "## Interpretation", "",
        "Frozen methods include an independent N_fit=16 reference fit. Online methods use all live N=64 particles. Genealogy and endpoint transport are separate outcomes. Online all-fit residual is an in-sample diagnostic; failed/non-finite arms are retained in `per_seed_results.csv` and are not silently dropped.",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(report) + "\n")


experiment.terminal_metrics = fixes.terminal_metrics
experiment.analyze = analyze


if __name__ == "__main__":
    experiment.main()
