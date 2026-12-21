"""Plot means, seed variation, utility, and particle health for RCPT replicates."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METHODS = ("anchor_proposal", "vcg_proposal", "rcpt_proposal")
LABELS = {"anchor_proposal": "Anchor", "vcg_proposal": "VCG", "rcpt_proposal": "RCPT"}
COLORS = {"anchor_proposal": "#777777", "vcg_proposal": "#d95f02", "rcpt_proposal": "#1b9e77"}
METRICS = (
    ("evaluator_joint_standardized_mae", "Independent target MAE ↓"),
    ("evaluator_joint_success_rate", "Joint success ↑"),
    ("reward_evaluator_disagreement", "Reward/evaluator gap ↓"),
    ("molecule_stability", "Molecule stability ↑"),
    ("minimum_ess", "Minimum ESS ↑"),
    ("terminal_lineages", "Terminal lineages ↑"),
)


def number(row, key):
    value = row.get(key)
    return np.nan if value in (None, "", "None") else float(value)


def run(root):
    root = Path(root)
    path = root / "analysis" / "replicate_metrics.csv"
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    modes = [mode for mode in ("smc", "proposal_n64") if any(x["mode"] == mode for x in rows)]
    fig, axes = plt.subplots(len(modes), len(METRICS), figsize=(20, 4.3 * len(modes)), squeeze=False)
    rng = np.random.default_rng(20260727)
    for mode_index, mode in enumerate(modes):
        for metric_index, (key, title) in enumerate(METRICS):
            axis = axes[mode_index, metric_index]
            means, errors = [], []
            for method_index, method in enumerate(METHODS):
                values = np.asarray([
                    number(row, key) for row in rows
                    if row["mode"] == mode and row["method"] == method
                ])
                values = values[np.isfinite(values)]
                means.append(values.mean() if len(values) else np.nan)
                errors.append(values.std(ddof=1) if len(values) > 1 else 0.0)
                if len(values):
                    jitter = rng.uniform(-0.07, 0.07, len(values))
                    axis.scatter(
                        method_index + jitter, values, color="black", s=22,
                        zorder=3, alpha=0.8,
                    )
            axis.bar(
                range(len(METHODS)), means, yerr=errors,
                color=[COLORS[x] for x in METHODS], capsize=4, alpha=0.85,
            )
            axis.set_xticks(range(len(METHODS)), [LABELS[x] for x in METHODS], rotation=24, ha="right")
            axis.set_title(title)
            if metric_index == 0:
                axis.set_ylabel(mode.replace("_", " ").title())
            axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Normalized three-basis RCPT: mean ± SD and individual fit seeds", fontsize=15)
    fig.tight_layout()
    fig.savefig(root / "analysis" / "replicate_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(modes), figsize=(6.5 * len(modes), 4.8), squeeze=False)
    for mode_index, mode in enumerate(modes):
        axis = axes[0, mode_index]
        for method in METHODS:
            selected = [row for row in rows if row["mode"] == mode and row["method"] == method]
            x = [number(row, "guidance_joint_standardized_mae") for row in selected]
            y = [number(row, "evaluator_joint_standardized_mae") for row in selected]
            axis.scatter(x, y, s=55, color=COLORS[method], label=LABELS[method], alpha=0.85)
        finite = [number(row, key) for row in rows if row["mode"] == mode for key in (
            "guidance_joint_standardized_mae", "evaluator_joint_standardized_mae"
        )]
        finite = [x for x in finite if np.isfinite(x)]
        if finite:
            low, high = min(finite), max(finite)
            pad = max(0.05, 0.1 * (high - low))
            axis.plot([low - pad, high + pad], [low - pad, high + pad], "k--", alpha=0.45)
        axis.set_xlabel("Guidance-model target MAE")
        axis.set_ylabel("Independent-evaluator target MAE")
        axis.set_title(mode.replace("_", " ").title())
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(root / "analysis" / "replicate_reward_hacking.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote replicated figures to {root / 'analysis'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    run(parser.parse_args().root)
