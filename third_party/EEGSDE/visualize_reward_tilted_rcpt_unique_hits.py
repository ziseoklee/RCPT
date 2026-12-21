"""Visualize duplicate-penalized unique hit yield across benchmark seeds."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METHODS = ("anchor_proposal", "vcg_proposal", "rcpt_proposal")
LABELS = {"anchor_proposal": "Anchor", "vcg_proposal": "VCG", "rcpt_proposal": "RCPT"}
COLORS = {"anchor_proposal": "#7f8c8d", "vcg_proposal": "#e67e22", "rcpt_proposal": "#2b6cb0"}


def load_rows(path):
    with path.open() as handle:
        return [
            {
                key: (
                    value
                    if key in {"method", "display_name"}
                    else float(value)
                )
                for key, value in row.items()
            }
            for row in csv.DictReader(handle)
        ]


def values(rows, method, metric):
    return np.asarray(
        [row[metric] for row in rows if row["method"] == method], dtype=float
    )


def bar_points(axis, rows, metric, ylabel, scale=1.0):
    rng = np.random.default_rng(2027)
    for index, method in enumerate(METHODS):
        data = values(rows, method, metric) * scale
        axis.bar(
            index,
            data.mean(),
            yerr=data.std(ddof=1),
            color=COLORS[method],
            alpha=0.78,
            capsize=4,
        )
        jitter = rng.normal(0, 0.035, size=len(data))
        axis.scatter(
            index + jitter,
            data,
            color="black",
            s=18,
            alpha=0.72,
            zorder=3,
        )
    axis.set_xticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", alpha=0.2)


def run(root):
    root = Path(root)
    analysis_dir = root / "analysis"
    rows = load_rows(analysis_dir / "unique_hit_metrics.csv")
    seeds = sorted({int(row["seed"]) for row in rows})

    plt.rcParams.update({
        "font.size": 14,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    figure, axes = plt.subplots(2, 2, figsize=(10, 7.2), constrained_layout=True)
    bar_points(
        axes[0, 0], rows, "unique_target_hit_count",
        "Unique target hits per 128",
    )
    axes[0, 0].set_title("A. Quality–diversity endpoint")

    bar_points(
        axes[0, 1], rows, "unique_valid_count",
        "Unique valid molecules per 128",
    )
    axes[0, 1].set_title("B. Distinct valid candidates")

    x = np.arange(len(METHODS))
    width = 0.36
    for offset, metric, label, hatch in (
        (-width / 2, "unique_identity_mae", "Unique identity", ""),
        (width / 2, "sample_level_mae_valid", "Valid sample", "//"),
    ):
        means = [values(rows, method, metric).mean() for method in METHODS]
        sds = [values(rows, method, metric).std(ddof=1) for method in METHODS]
        axes[1, 0].bar(
            x + offset,
            means,
            width,
            yerr=sds,
            color=[COLORS[m] for m in METHODS],
            alpha=0.78,
            capsize=3,
            hatch=hatch,
            label=label,
        )
    axes[1, 0].set_xticks(x, [LABELS[m] for m in METHODS])
    axes[1, 0].set_ylabel("Joint standardized evaluator MAE")
    axes[1, 0].set_title("C. Identity-level vs occurrence-level error")
    axes[1, 0].legend(frameon=False)
    axes[1, 0].grid(axis="y", alpha=0.2)

    lookup = {
        (int(row["seed"]), row["method"]): row["unique_target_hit_count"]
        for row in rows
    }
    for index, comparator in enumerate(("anchor_proposal", "vcg_proposal")):
        gains = np.asarray([
            lookup[(seed, "rcpt_proposal")] - lookup[(seed, comparator)]
            for seed in seeds
        ])
        jitter = np.linspace(-0.09, 0.09, len(gains))
        axes[1, 1].scatter(
            index + jitter,
            gains,
            color=COLORS["rcpt_proposal"],
            edgecolor="white",
            linewidth=0.5,
            s=35,
            zorder=3,
        )
        axes[1, 1].plot(
            [index - 0.17, index + 0.17],
            [gains.mean(), gains.mean()],
            color="black",
            linewidth=2,
        )
    axes[1, 1].axhline(0, color="black", linewidth=0.8, alpha=0.7)
    axes[1, 1].set_xticks([0, 1], ["RCPT − Anchor", "RCPT − VCG"])
    axes[1, 1].set_ylabel("Paired unique-hit gain per 128")
    axes[1, 1].set_title("D. Seed-level paired effects")
    axes[1, 1].grid(axis="y", alpha=0.2)

    figure.suptitle(
        "Reward-guided EEGSDE: duplicate-penalized molecular screening",
        fontsize=16,
    )
    png_path = analysis_dir / "unique_hit_yield.png"
    pdf_path = analysis_dir / "unique_hit_yield.pdf"
    figure.savefig(png_path, dpi=220)
    figure.savefig(pdf_path)
    plt.close(figure)
    print(png_path)
    print(pdf_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    run(parser.parse_args().root)
