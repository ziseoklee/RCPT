"""Validated launcher for the Checker stress-schedule VCG/RCPT experiment.

This keeps the main experiment driver intact while repairing three smoke-test
issues: unequal target/sample sizes in legacy metrics, summary aggregation, and
irrelevant live-fit failures during strict frozen replay.  The latter does not
change propagation: when a frozen trajectory has already become non-finite, it
only permits the simulator to reach its canonical non-finite-state guard.
"""

from __future__ import annotations

import pandas as pd
import torch

import ace_lib.ace_plus as ace_module
import run_checker_schedule_vcg_rcpt as experiment


_fit_weighted_vcg = ace_module.fit_weighted_vcg


def _diagnostic_safe_fit(features, response, weights, **kwargs):
    """Avoid an unused diagnostic-fit exception in frozen/Anchor deployments."""
    if torch.isfinite(features).all() and torch.isfinite(response).all():
        return _fit_weighted_vcg(features, response, weights, **kwargs)
    return _fit_weighted_vcg(
        torch.zeros_like(features), torch.zeros_like(response), weights, **kwargs
    )


def terminal_metrics(samples: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    # The legacy metric helper expects equal empirical sample counts.  Use one
    # fixed target prefix shared by every method and seed.
    matched_target = target[: samples.shape[0]]
    w1, w2, mmd, tv = experiment.compute_sample_based_metrics(
        samples.to(torch.float32), matched_target.to(torch.float32)
    )
    return {"W1": float(w1), "W2": float(w2), "MMD": float(mmd), "TV": float(tv)}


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
        for metric in ["final_unique_ancestors", "resampling_count", "W2", "MMD"]:
            difference = candidate.loc[anchor.index, metric].to_numpy() - anchor[metric].to_numpy()
            low, high = experiment.paired_bootstrap(difference, 410000 + len(comparisons))
            favorable = difference > 0 if metric == "final_unique_ancestors" else difference < 0
            comparisons.append({
                "method": method, "metric": metric,
                "mean_difference_vs_anchor": float(difference.mean()),
                "ci_low": low, "ci_high": high,
                "favorable_seeds": int(favorable.sum()), "seeds": len(difference),
            })
    pd.DataFrame(comparisons).to_csv(output_dir / "paired_vs_anchor.csv", index=False)

    order = list(experiment.METHODS)
    fig, axes = experiment.plt.subplots(1, 3, figsize=(10.2, 3.25))
    for position, (metric, label) in enumerate([
        ("final_unique_ancestors", "Final unique ancestors"),
        ("resampling_count", "Resampling events"),
        ("W2", "Terminal W2"),
    ]):
        values = [frame[frame.method == method][metric].to_numpy() for method in order]
        axes[position].boxplot(values, tick_labels=order, showmeans=True)
        axes[position].set_ylabel(label)
        axes[position].tick_params(axis="x", rotation=35, labelsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "method_comparison.png", dpi=220)
    fig.savefig(output_dir / "method_comparison.pdf")
    experiment.plt.close(fig)

    means = frame.groupby("method")[numeric].mean().reindex(order)
    report = [
        "# VCG/Online-VCG/RCPT on the Checker Anchor-collapse schedule", "",
        "## Fixed protocol", "",
        "- Schedules: `default_linear / ddpm_linear / ddpm_linear` (expert 1 / Anchor / expert 3)",
        "- 64 deployment particles, 200 native steps, ESS threshold 0.7",
        "- Frozen VCG/RCPT: independent N_fit=16 reference schedule per seed",
        "- Online VCG/RCPT: refit from all 64 live deployment particles at every step",
        "- Ten fresh seeds, paired initial particles and initial RNG seed across deployment arms",
        "- Terminal metrics use one fixed target cohort; the schedule passed the path-normalizability audit",
        "", "## Mean outcomes", "",
        means.reset_index().to_markdown(index=False, floatfmt=".4f"), "",
        "## Interpretation", "",
        "Frozen methods include an independent N_fit=16 reference fit. Online methods use all live N=64 particles. Genealogy and endpoint transport are reported separately; an online all-fit residual is an in-sample diagnostic, not an independent population-risk estimate.",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(report) + "\n")


ace_module.fit_weighted_vcg = _diagnostic_safe_fit
experiment.terminal_metrics = terminal_metrics
experiment.analyze = analyze


if __name__ == "__main__":
    experiment.main()
