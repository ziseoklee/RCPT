"""Ensemble-level evaluation for repeated, fully closed-loop checker runs.

The independent unit is one complete particle system.  Point estimates pool
each run with equal mass to estimate the marginal terminal law.  Confidence
intervals resample complete runs with a common bootstrap draw across methods,
preserving within-system particle dependence and paired seeds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot as pot
import pandas as pd
import torch

from ace_lib.sample_data import ground_truth_hcg
from ace_lib.utils import set_seed
from rcpt.methods import METHOD_REGISTRY


DEFAULT_METHODS = (
    "anchor_smc",
    "vcg_smc",
    "rcpt_smc",
    "vcg_smc_gate",
    "rcpt_smc_gate",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--particle-count", type=int, default=8)
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--target-seed", type=int, default=9_100_027)
    parser.add_argument("--bootstrap-seed", type=int, default=2_027)
    parser.add_argument("--bootstrap-draws", type=int, default=200)
    parser.add_argument("--swd-projections", type=int, default=256)
    parser.add_argument("--require-runs", type=int, default=20)
    return parser.parse_args()


def load_complete_runs(
    run_root: Path, method: str, particle_count: int
) -> dict[int, dict[str, object]]:
    base = run_root / "checker" / method / f"n_{particle_count}"
    output: dict[int, dict[str, object]] = {}
    for record_path in sorted(base.glob("seed_*/run_record.json")):
        record = json.loads(record_path.read_text())
        if record.get("status") != "complete":
            continue
        seed = int(record["seed"])
        sample_path = record_path.parent / "samples" / "terminal_samples.npz"
        metrics_path = record_path.parent / "metrics.json"
        if not sample_path.exists() or not metrics_path.exists():
            continue
        archive = np.load(sample_path)
        samples = np.asarray(archive["samples"], dtype=np.float64)
        if samples.shape != (particle_count, 2) or not np.isfinite(samples).all():
            continue
        weights = (
            np.asarray(archive["weights"], dtype=np.float64).reshape(-1)
            if "weights" in archive
            else np.full(particle_count, 1.0 / particle_count)
        )
        if (
            weights.shape != (particle_count,)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or weights.sum() <= 0
        ):
            continue
        weights = weights / weights.sum()
        output[seed] = {
            "samples": samples,
            "weights": weights,
            "metrics": json.loads(metrics_path.read_text()),
            "record": record,
            "path": str(record_path.parent),
        }
    return output


def projection_matrix(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(count, 2))
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def weighted_ot(
    first: np.ndarray,
    first_weights: np.ndarray,
    second: np.ndarray,
    second_weights: np.ndarray,
    power: int,
) -> float:
    cost = np.linalg.norm(first[:, None, :] - second[None, :, :], axis=2)
    if power == 2:
        cost = cost**2
    value = pot.emd2(
        first_weights,
        second_weights,
        cost,
        numItermax=10_000_000,
    )
    return float(np.sqrt(value) if power == 2 else value)


def weighted_1d_wasserstein2(
    first: np.ndarray,
    first_weights: np.ndarray,
    second: np.ndarray,
    second_weights: np.ndarray,
) -> float:
    first_order = np.argsort(first)
    second_order = np.argsort(second)
    first = first[first_order]
    second = second[second_order]
    first_weights = first_weights[first_order].copy()
    second_weights = second_weights[second_order].copy()
    first_index = second_index = 0
    first_mass = float(first_weights[0])
    second_mass = float(second_weights[0])
    cost = 0.0
    tolerance = 1e-15
    while first_index < len(first) and second_index < len(second):
        moved = min(first_mass, second_mass)
        cost += moved * float((first[first_index] - second[second_index]) ** 2)
        first_mass -= moved
        second_mass -= moved
        if first_mass <= tolerance:
            first_index += 1
            if first_index < len(first):
                first_mass = float(first_weights[first_index])
        if second_mass <= tolerance:
            second_index += 1
            if second_index < len(second):
                second_mass = float(second_weights[second_index])
    return cost


def sliced_wasserstein(
    first: np.ndarray,
    first_weights: np.ndarray,
    second: np.ndarray,
    second_weights: np.ndarray,
    projections: np.ndarray,
) -> float:
    costs = [
        weighted_1d_wasserstein2(
            first @ direction,
            first_weights,
            second @ direction,
            second_weights,
        )
        for direction in projections
    ]
    return float(np.sqrt(np.mean(costs)))


def weighted_mmd(
    first: np.ndarray,
    first_weights: np.ndarray,
    second: np.ndarray,
    second_weights: np.ndarray,
) -> float:
    squared_first = np.sum((first[:, None, :] - first[None, :, :]) ** 2, axis=2)
    squared_second = np.sum((second[:, None, :] - second[None, :, :]) ** 2, axis=2)
    squared_cross = np.sum((first[:, None, :] - second[None, :, :]) ** 2, axis=2)
    value = 0.0
    for sigma in 10 ** np.linspace(-2, 0, 10):
        gamma = 1.0 / (2.0 * sigma**2)
        first_kernel = np.exp(-gamma * squared_first)
        second_kernel = np.exp(-gamma * squared_second)
        cross_kernel = np.exp(-gamma * squared_cross)
        value += (
            first_weights @ first_kernel @ first_weights
            + second_weights @ second_kernel @ second_weights
            - 2.0 * first_weights @ cross_kernel @ second_weights
        )
    return float(value)


def weighted_tv_histogram(
    first: np.ndarray,
    first_weights: np.ndarray,
    second: np.ndarray,
    second_weights: np.ndarray,
) -> float:
    joined = np.concatenate([first, second], axis=0)
    low = joined.min(axis=0)
    high = joined.max(axis=0)
    span = np.maximum(high - low, 1e-8)
    edges = [
        np.linspace(low[dimension] - 1e-6 * span[dimension], high[dimension] + 1e-6 * span[dimension], 201)
        for dimension in range(2)
    ]
    first_histogram, _, _ = np.histogram2d(
        first[:, 0], first[:, 1], bins=edges, weights=first_weights
    )
    second_histogram, _, _ = np.histogram2d(
        second[:, 0], second[:, 1], bins=edges, weights=second_weights
    )
    return float(0.5 * np.abs(first_histogram - second_histogram).sum())


def metric_triplet(
    target: np.ndarray,
    target_weights: np.ndarray,
    samples: np.ndarray,
    sample_weights: np.ndarray,
    projections: np.ndarray,
) -> dict[str, float]:
    return {
        "w2": weighted_ot(target, target_weights, samples, sample_weights, power=2),
        "mmd": weighted_mmd(target, target_weights, samples, sample_weights),
        "swd": sliced_wasserstein(
            target,
            target_weights,
            samples,
            sample_weights,
            projections,
        ),
    }


def interval(values: np.ndarray) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    return tuple(float(value) for value in np.quantile(values, [0.025, 0.975]))


def write_ensemble_panel(
    target: np.ndarray,
    pooled: dict[str, np.ndarray],
    output_path: Path,
    particle_count: int,
    run_count: int,
    methods: list[str],
) -> None:
    figure, axes = plt.subplots(
        1, 1 + len(methods), figsize=(2.0 * (1 + len(methods)), 2.1),
        sharex=True, sharey=True,
    )
    axes[0].scatter(target[:, 0], target[:, 1], s=4, alpha=0.35, color="#222222")
    axes[0].set_title("Target", fontsize=8)
    for axis, method in zip(axes[1:], methods):
        spec = METHOD_REGISTRY[method]
        values = pooled[method]
        axis.scatter(values[:, 0], values[:, 1], s=7, alpha=0.5, color=spec.color)
        axis.set_title(spec.display_name, fontsize=8)
    for axis in axes:
        axis.set_xlim(-4.5, 4.5)
        axis.set_ylim(-4.5, 4.5)
        axis.set_aspect("equal")
        axis.tick_params(labelsize=6)
    figure.suptitle(
        f"Closed-loop checker ensembles: {run_count} independent N={particle_count} systems",
        fontsize=9,
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    unknown = [method for method in args.methods if method not in METHOD_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    proposal_methods = {"anchor_proposal", "vcg_proposal", "rcpt_proposal"}
    if set(args.methods) not in (set(DEFAULT_METHODS), proposal_methods):
        raise ValueError(
            "The comparison requires either the five canonical corrected methods "
            "or the three canonical proposal-only methods."
        )
    baseline_method = (
        "anchor_proposal" if "anchor_proposal" in args.methods else "anchor_smc"
    )

    output_dir = args.output_dir or args.run_root / "checker" / "ensemble_n8"
    output_dir.mkdir(parents=True, exist_ok=True)
    loaded = {
        method: load_complete_runs(args.run_root, method, args.particle_count)
        for method in args.methods
    }
    paired_seeds = sorted(set.intersection(*(set(runs) for runs in loaded.values())))
    if len(paired_seeds) < args.require_runs:
        counts = {method: len(runs) for method, runs in loaded.items()}
        raise RuntimeError(
            f"Need at least {args.require_runs} complete paired runs; found "
            f"{len(paired_seeds)}. Per-method counts: {counts}"
        )

    arrays = {
        method: np.stack(
            [loaded[method][seed]["samples"] for seed in paired_seeds], axis=0
        )
        for method in args.methods
    }
    weight_arrays = {
        method: np.stack(
            [loaded[method][seed]["weights"] for seed in paired_seeds], axis=0
        )
        for method in args.methods
    }
    pooled = {method: values.reshape(-1, 2) for method, values in arrays.items()}
    pooled_weights = {
        method: values.reshape(-1) / len(paired_seeds)
        for method, values in weight_arrays.items()
    }
    pooled_count = len(paired_seeds) * args.particle_count
    set_seed(args.target_seed)
    target = ground_truth_hcg(pooled_count, cond_A=1, cond_B=1).numpy().astype(np.float64)
    target_weights = np.full(pooled_count, 1.0 / pooled_count)
    projections = projection_matrix(args.swd_projections, args.bootstrap_seed + 1)

    point_rows: list[dict[str, object]] = []
    for method in args.methods:
        point_rows.append(
            {
                "method_slug": method,
                "method_display_name": METHOD_REGISTRY[method].display_name,
                "particle_count": args.particle_count,
                "independent_runs": len(paired_seeds),
                "pooled_terminal_particles": pooled_count,
                "w1": weighted_ot(
                    target, target_weights, pooled[method], pooled_weights[method], power=1
                ),
                "w2": weighted_ot(
                    target, target_weights, pooled[method], pooled_weights[method], power=2
                ),
                "mmd": weighted_mmd(
                    target, target_weights, pooled[method], pooled_weights[method]
                ),
                "swd": sliced_wasserstein(
                    target,
                    target_weights,
                    pooled[method],
                    pooled_weights[method],
                    projections,
                ),
                "tv_histogram_proxy": weighted_tv_histogram(
                    target, target_weights, pooled[method], pooled_weights[method]
                ),
            }
        )

    rng = np.random.default_rng(args.bootstrap_seed)
    bootstrap: dict[str, dict[str, list[float]]] = {
        method: {metric: [] for metric in ("w2", "mmd", "swd")}
        for method in args.methods
    }
    paired_differences: dict[str, dict[str, list[float]]] = {
        method: {metric: [] for metric in ("w2", "mmd", "swd")}
        for method in args.methods
        if method != baseline_method
    }
    for draw in range(args.bootstrap_draws):
        indices = rng.integers(0, len(paired_seeds), size=len(paired_seeds))
        draw_metrics: dict[str, dict[str, float]] = {}
        for method in args.methods:
            resampled = arrays[method][indices].reshape(-1, 2)
            resampled_weights = weight_arrays[method][indices].reshape(-1) / len(indices)
            draw_metrics[method] = metric_triplet(
                target,
                target_weights,
                resampled,
                resampled_weights,
                projections,
            )
            for metric, value in draw_metrics[method].items():
                bootstrap[method][metric].append(value)
        anchor = draw_metrics[baseline_method]
        for method in paired_differences:
            for metric in ("w2", "mmd", "swd"):
                paired_differences[method][metric].append(
                    draw_metrics[method][metric] - anchor[metric]
                )
        if args.bootstrap_draws >= 20 and (draw + 1) % max(1, args.bootstrap_draws // 10) == 0:
            print(f"cluster bootstrap {draw + 1}/{args.bootstrap_draws}")

    summary_rows: list[dict[str, object]] = []
    point_by_method = {row["method_slug"]: row for row in point_rows}
    for method in args.methods:
        for metric in ("w1", "w2", "mmd", "swd", "tv_histogram_proxy"):
            values = np.asarray(bootstrap[method].get(metric, []), dtype=np.float64)
            low, high = interval(values)
            row: dict[str, object] = {
                "method_slug": method,
                "method_display_name": METHOD_REGISTRY[method].display_name,
                "metric": metric,
                "point_estimate": point_by_method[method][metric],
                "cluster_bootstrap_ci95_low": low,
                "cluster_bootstrap_ci95_high": high,
                "bootstrap_draws": args.bootstrap_draws if metric in bootstrap[method] else 0,
                "independent_runs": len(paired_seeds),
            }
            if method != baseline_method and metric in paired_differences[method]:
                differences = np.asarray(paired_differences[method][metric])
                diff_low, diff_high = interval(differences)
                row.update(
                    {
                        "paired_difference_vs_anchor_mean": float(np.mean(differences)),
                        "paired_difference_vs_anchor_ci95_low": diff_low,
                        "paired_difference_vs_anchor_ci95_high": diff_high,
                        "bootstrap_probability_better_than_anchor": float(
                            np.mean(differences < 0)
                        ),
                    }
                )
            summary_rows.append(row)

    run_rows: list[dict[str, object]] = []
    run_targets: dict[int, np.ndarray] = {}
    for seed in paired_seeds:
        set_seed(7_000_000 + seed)
        run_targets[seed] = (
            ground_truth_hcg(args.particle_count, cond_A=1, cond_B=1)
            .numpy()
            .astype(np.float64)
        )
    run_target_weights = np.full(args.particle_count, 1.0 / args.particle_count)
    for method in args.methods:
        for seed in paired_seeds:
            metrics = loaded[method][seed]["metrics"]
            run_w2 = weighted_ot(
                run_targets[seed],
                run_target_weights,
                loaded[method][seed]["samples"],
                loaded[method][seed]["weights"],
                power=2,
            )
            run_rows.append(
                {
                    "method_slug": method,
                    "method_display_name": METHOD_REGISTRY[method].display_name,
                    "seed": seed,
                    "w2_eight_particle_cloud": run_w2,
                    "minimum_ess": metrics.get("minimum_ess"),
                    "resampling_count": metrics.get("resampling_count"),
                    "unique_ancestry_terminal": metrics.get("unique_ancestry_terminal"),
                    "alpha_mean": metrics.get("alpha_mean"),
                    "fallback_count": metrics.get("fallback_count"),
                }
            )
    run_frame = pd.DataFrame(run_rows)
    anchor_w2 = run_frame[run_frame.method_slug == baseline_method].set_index("seed")[
        "w2_eight_particle_cloud"
    ]
    tail_rows: list[dict[str, object]] = []
    for method in args.methods:
        selected = run_frame[run_frame.method_slug == method].set_index("seed")
        ratios = selected["w2_eight_particle_cloud"] / anchor_w2
        tail_rows.append(
            {
                "method_slug": method,
                "method_display_name": METHOD_REGISTRY[method].display_name,
                "paired_runs": len(ratios),
                "probability_run_w2_below_anchor": float(np.mean(ratios < 1.0)),
                "catastrophic_rate_run_w2_above_2x_anchor": float(np.mean(ratios > 2.0)),
                "median_run_w2_ratio_to_anchor": float(np.median(ratios)),
                "minimum_ess_median": float(selected["minimum_ess"].median()),
                "terminal_unique_ancestry_median": float(
                    selected["unique_ancestry_terminal"].median()
                ),
            }
        )

    pd.DataFrame(point_rows).to_csv(output_dir / "ensemble_point_metrics.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(output_dir / "ensemble_cluster_bootstrap.csv", index=False)
    run_frame.to_csv(output_dir / "run_level_diagnostics.csv", index=False)
    pd.DataFrame(tail_rows).to_csv(output_dir / "paired_run_tail_summary.csv", index=False)
    contrast_rows: list[dict[str, object]] = []
    contrast_pairs = []
    if {"rcpt_proposal", "vcg_proposal"} <= set(args.methods):
        contrast_pairs.append(("rcpt_vs_vcg", "rcpt_proposal", "vcg_proposal"))
    if {"rcpt_smc", "vcg_smc"} <= set(args.methods):
        contrast_pairs.append(("rcpt_vs_vcg", "rcpt_smc", "vcg_smc"))
    for contrast, first, second in contrast_pairs:
        for metric in ("w2", "mmd", "swd"):
            differences = np.asarray(bootstrap[first][metric]) - np.asarray(
                bootstrap[second][metric]
            )
            low, high = interval(differences)
            contrast_rows.append(
                {
                    "contrast": contrast,
                    "first_method_slug": first,
                    "second_method_slug": second,
                    "metric": metric,
                    "point_difference": (
                        point_by_method[first][metric] - point_by_method[second][metric]
                    ),
                    "paired_cluster_bootstrap_ci95_low": low,
                    "paired_cluster_bootstrap_ci95_high": high,
                    "bootstrap_probability_first_better": float(
                        np.mean(differences < 0)
                    ),
                    "independent_runs": len(paired_seeds),
                }
            )
    pd.DataFrame(contrast_rows).to_csv(
        output_dir / "paired_method_contrasts.csv", index=False
    )
    np.savez_compressed(
        output_dir / "ensemble_terminal_samples.npz",
        target=target,
        target_weights=target_weights,
        seeds=np.asarray(paired_seeds),
        **{method: values for method, values in pooled.items()},
        **{f"{method}_weights": values for method, values in pooled_weights.items()},
    )
    config = vars(args).copy()
    config["run_root"] = str(args.run_root)
    config["output_dir"] = str(output_dir)
    config["paired_seeds"] = paired_seeds
    config["statistical_unit"] = "independent closed-loop particle system"
    config["correction_and_resampling_disabled"] = baseline_method == "anchor_proposal"
    config["pooling"] = (
        "equal mass per run; normalized terminal SMC weights within each run; "
        "particles remain clustered within run"
    )
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    write_ensemble_panel(
        target,
        pooled,
        output_dir / "closed_loop_n8_ensemble",
        args.particle_count,
        len(paired_seeds),
        list(args.methods),
    )
    print(pd.DataFrame(point_rows).to_string(index=False))
    print(f"Wrote ensemble analysis to {output_dir}")


if __name__ == "__main__":
    main()
