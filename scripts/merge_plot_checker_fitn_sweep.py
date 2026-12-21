#!/usr/bin/env python3
"""Merge checker fit-N shards and plot six-baseline scaling curves."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHODS = (
    ("anchor_proposal", "Anchor-Proposal", "#8c8c8c", "o"),
    ("anchor_smc", "Anchor-SMC", "#3f3f3f", "o"),
    ("vcg_proposal", "VCG-Proposal", "#78a7d2", "s"),
    ("vcg_smc", "VCG-SMC", "#28679e", "s"),
    ("rcpt_proposal", "RCPT-Proposal", "#e8a35b", "D"),
    ("rcpt_smc", "RCPT-SMC", "#c65d16", "D"),
    ("fixed_alpha_025", r"Fixed $\alpha=0.25$", "#b3cde3", "v"),
    ("fixed_alpha_050", r"Fixed $\alpha=0.50$", "#6497b1", "v"),
    ("fixed_alpha_075", r"Fixed $\alpha=0.75$", "#005b96", "v"),
    ("hard_selector", "Hard selector", "#7b3294", "X"),
)
METRICS = (
    ("W1", r"$W_1$", False),
    ("W2", r"$W_2$", False),
    ("MMD", "MMD", True),
    ("TV", "TV", False),
    ("alpha_mean", r"Mean shrinkage $\alpha$", False),
    ("integrated_holdout_residual", "Integrated held-out residual", True),
    ("minimum_ess", "Minimum ESS", True),
    ("resampling_count", "Resampling events", False),
)
TERMINAL_METRICS = ("W1", "W2", "MMD", "TV")


def _completed_mask(frame: pd.DataFrame) -> pd.Series:
    """Use one population for terminal and trajectory summaries.

    A diverged run can retain a very large but finite prefix integral even
    though its terminal metrics are undefined.  Mixing that prefix into a
    trajectory mean while dropping the same run from terminal metrics creates
    an apples-to-oranges spike.  We preserve every raw record and report
    completion separately, but condition all performance summaries on the
    declared run status.
    """
    finite_terminal = np.logical_and.reduce(
        [np.isfinite(frame[metric].to_numpy(dtype=float)) for metric in TERMINAL_METRICS]
    )
    return frame["run_status"].eq("complete") & finite_terminal


def _save_proposal_figures(
    *,
    raw: pd.DataFrame,
    analysis: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    # The main mechanism panel isolates the theorem-relevant comparison:
    # calibration of the noisy VCG proposal fit.  Anchor is a separate,
    # fit-independent proposal and is reported in the numerical appendix.
    proposal_slugs = ("vcg_proposal", "rcpt_proposal")
    style = {slug: (label, color, marker) for slug, label, color, marker in METHODS}
    fit_sizes = sorted(raw["fit_particles"].astype(int).unique())

    # Main-paper mechanism figure: the terminal quantity predicted by the
    # proposal theorem and the trust schedule predicted by finite-N risk.
    fig, ax = plt.subplots(figsize=(3.45, 2.65))
    for slug in proposal_slugs:
        label, color, marker = style[slug]
        selected = summary[summary["method_slug"] == slug].sort_values("fit_particles")
        ax.errorbar(
            selected["fit_particles"],
            selected["TV_mean"],
            yerr=selected["TV_se"],
            label=label,
            color=color,
            marker=marker,
            linewidth=1.7,
            markersize=5,
            capsize=2,
        )
    rcpt = summary[summary["method_slug"] == "rcpt_proposal"].sort_values("fit_particles")
    trust_ax = ax.twinx()
    trust_ax.errorbar(
        rcpt["fit_particles"],
        rcpt["alpha_mean_mean"],
        yerr=rcpt["alpha_mean_se"],
        color="#9f3513",
        marker="^",
        linestyle="--",
        linewidth=1.4,
        markersize=4,
        capsize=2,
        label=r"RCPT trust $\alpha$",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(fit_sizes, [str(value) for value in fit_sizes])
    ax.set_xlabel(r"Fit particles $N_{\rm fit}$")
    ax.set_ylabel("Proposal-only TV")
    ax.grid(alpha=0.25)
    trust_ax.set_ylabel(r"Mean RCPT trust $\alpha$", color="#9f3513")
    trust_ax.tick_params(axis="y", colors="#9f3513")
    trust_ax.set_ylim(0, 1.02)
    handles, labels = ax.get_legend_handles_labels()
    trust_handles, trust_labels = trust_ax.get_legend_handles_labels()
    ax.legend(
        handles + trust_handles, labels + trust_labels,
        frameon=False, fontsize=6.3, ncol=2, loc="upper center",
    )
    fig.tight_layout()
    fig.savefig(output_dir / "proposal_theory_vs_fitn.png", dpi=220)
    fig.savefig(output_dir / "proposal_theory_vs_fitn.pdf")
    plt.close(fig)

    # Appendix audit: pair conditional performance with explicit completion.
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.0))
    for slug in proposal_slugs:
        label, color, marker = style[slug]
        selected = summary[summary["method_slug"] == slug].sort_values("fit_particles")
        axes[0, 0].errorbar(
            selected["fit_particles"], selected["TV_mean"],
            yerr=selected["TV_se"], label=label, color=color, marker=marker,
            linewidth=1.5, markersize=4, capsize=2,
        )

        medians = (
            analysis[analysis["method_slug"] == slug]
            .groupby("fit_particles")["integrated_holdout_residual"]
            .agg(
                median="median",
                q25=lambda values: values.quantile(0.25),
                q75=lambda values: values.quantile(0.75),
            )
            .reindex(fit_sizes)
        )
        axes[0, 1].plot(
            fit_sizes, medians["median"], label=label, color=color,
            marker=marker, linewidth=1.5, markersize=4,
        )
        axes[0, 1].fill_between(
            fit_sizes, medians["q25"], medians["q75"], color=color, alpha=0.12,
        )

        selected_completion = (
            raw[raw["method_slug"] == slug]
            .groupby("fit_particles")["completed"]
            .mean()
            .reindex(fit_sizes)
        )
        axes[1, 1].plot(
            fit_sizes, selected_completion, label=label, color=color,
            marker=marker, linewidth=1.5, markersize=4,
        )

    axes[1, 0].errorbar(
        rcpt["fit_particles"], rcpt["alpha_mean_mean"],
        yerr=rcpt["alpha_mean_se"], color=style["rcpt_proposal"][1],
        marker=style["rcpt_proposal"][2], linewidth=1.5, markersize=4, capsize=2,
    )
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_xticks(fit_sizes, [str(value) for value in fit_sizes])
        ax.set_xlabel(r"Fit particles $N_{\rm fit}$")
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Proposal-only TV")
    axes[0, 0].set_title("(a) Terminal error (mean $\\pm$ SE)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_ylabel("Integrated held-out residual")
    axes[0, 1].set_title("(b) Completed-run median and IQR")
    axes[1, 0].set_ylim(0, 1.02)
    axes[1, 0].set_ylabel(r"Mean RCPT trust $\alpha$")
    axes[1, 0].set_title("(c) Risk calibration")
    axes[1, 1].set_ylim(-0.02, 1.04)
    axes[1, 1].set_ylabel("Completion fraction")
    axes[1, 1].set_title("(d) Numerical stability")
    fig.tight_layout()
    fig.savefig(output_dir / "proposal_fitn_diagnostics.png", dpi=220)
    fig.savefig(output_dir / "proposal_fitn_diagnostics.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.run_root.glob("*/n_*/ablation_raw.csv"))
    if not paths:
        raise FileNotFoundError(f"No checker shards below {args.run_root}")
    raw = (
        pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
        .drop_duplicates(["fit_particles", "method_slug", "seed"], keep="last")
        .sort_values(["fit_particles", "method_slug", "seed"])
    )
    raw["completed"] = _completed_mask(raw)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.output_dir / "checker_fitn_raw.csv", index=False)

    # Keep failures in the raw artifact and completion denominator.  Exclude
    # them consistently from all conditional performance summaries.
    analysis = raw.copy()
    analysis.loc[~analysis["completed"], [metric for metric, _, _ in METRICS]] = np.nan
    grouped = analysis.groupby(["fit_particles", "method_slug"], sort=True)
    summary = grouped[[metric for metric, _, _ in METRICS]].agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    for metric, _, _ in METRICS:
        summary[f"{metric}_se"] = summary[f"{metric}_std"] / np.sqrt(
            summary[f"{metric}_count"]
        )
    completion = (
        raw.groupby(["fit_particles", "method_slug"], sort=True)["completed"]
        .agg(completed_count="sum", total_count="count", completion_rate="mean")
        .reset_index()
    )
    summary = summary.merge(completion, on=["fit_particles", "method_slug"], how="left")
    summary.to_csv(args.output_dir / "checker_fitn_summary.csv", index=False)

    for metric, ylabel, log_y in METRICS:
        fig, ax = plt.subplots(figsize=(7.2, 4.5))
        for slug, label, color, marker in METHODS:
            selected = summary[summary["method_slug"] == slug].sort_values("fit_particles")
            if selected.empty:
                continue
            x = selected["fit_particles"].to_numpy()
            y = selected[f"{metric}_mean"].to_numpy()
            se = selected[f"{metric}_se"].to_numpy()
            counts = selected[f"{metric}_count"].to_numpy()
            totals = selected["total_count"].to_numpy()
            ax.errorbar(
                x, y, yerr=se, label=label, color=color, marker=marker,
                linewidth=1.6, markersize=5, capsize=2,
            )
            for xi, yi, count, total in zip(x, y, counts, totals):
                if count < total and np.isfinite(yi):
                    ax.annotate(
                        f"{int(count)}/{int(total)}", (xi, yi), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=6,
                        color="#b2182b",
                    )
        ax.set_xscale("log", base=2)
        fit_sizes = sorted(raw["fit_particles"].astype(int).unique())
        ax.set_xticks(fit_sizes, [str(value) for value in fit_sizes])
        ax.set_xlabel("Fit particles N")
        ax.set_ylabel(ylabel)
        if log_y:
            positive = summary[f"{metric}_mean"] > 0
            if positive.any():
                ax.set_yscale("log")
        ax.set_title(f"Checkerboard fit-size sweep: {ylabel} (evaluate 10k)")
        ax.grid(alpha=0.25)
        ax.legend(ncol=3, fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(args.output_dir / f"{metric.lower()}_vs_fitn.png", dpi=220)
        fig.savefig(args.output_dir / f"{metric.lower()}_vs_fitn.pdf")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for slug, label, color, marker in METHODS:
        selected = summary[summary["method_slug"] == slug].sort_values("fit_particles")
        if selected.empty:
            continue
        ax.plot(
            selected["fit_particles"], selected["completion_rate"],
            label=label, color=color, marker=marker, linewidth=1.6, markersize=5,
        )
    fit_sizes = sorted(raw["fit_particles"].astype(int).unique())
    ax.set_xscale("log", base=2)
    ax.set_xticks(fit_sizes, [str(value) for value in fit_sizes])
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("Fit particles N")
    ax.set_ylabel("Completion fraction")
    ax.set_title("Checkerboard fit-size sweep: numerical completion")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(args.output_dir / "completion_rate_vs_fitn.png", dpi=220)
    fig.savefig(args.output_dir / "completion_rate_vs_fitn.pdf")
    plt.close(fig)

    if {"vcg_proposal", "rcpt_proposal"}.issubset(set(raw["method_slug"])):
        _save_proposal_figures(
            raw=raw, analysis=analysis, summary=summary, output_dir=args.output_dir,
        )
    print(f"Merged {len(raw)} rows and refreshed {args.output_dir}")


if __name__ == "__main__":
    main()
