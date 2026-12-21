"""Held-out residual and effective-rank analysis on the 2D ACE path.

A large ACE particle system supplies frozen per-step regression problems.  For
each problem, coefficients are fit on small pilot subsets and evaluated on a
disjoint held-out subset.  The fitted proposal is never propagated, which
isolates the finite-particle regression effect from closed-loop path changes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ace_lib.ace_plus import (
    make_polynomial_powers,
    simulate_ace_plus,
    solve_instantaneous_wls,
    weighted_var,
)
from ace_lib.utils import set_seed
from ace_plus_eval_script import load_models, make_gamma_fns, make_problem_fns
from rcpt.controller import weighted_deletion_loo_diagnostics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--particle-counts", type=int, nargs="+", default=[8, 12, 16, 24, 32, 64, 128, 256])
    parser.add_argument("--reference-particles", type=int, default=2048)
    parser.add_argument("--holdout-particles", type=int, default=512)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-steps", type=int, default=80)
    parser.add_argument("--basis-degree", type=int, default=2)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--ess-threshold", type=float, default=0.7)
    parser.add_argument("--bump", type=float, default=30.0)
    parser.add_argument("--ramp", type=float, default=2.0)
    parser.add_argument("--weight", type=float, default=1.0)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure-path", type=Path, default=None)
    parser.add_argument("--risk-figure-path", type=Path, default=None)
    parser.add_argument("--torch-threads", type=int, default=4)
    return parser.parse_args()


def subset_var(values: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return weighted_var(values[indices], weights[indices])


def weighted_loo_noise_variance(
    features: torch.Tensor,
    response: torch.Tensor,
    weights: torch.Tensor,
    ridge: float,
) -> torch.Tensor:
    """Compatibility wrapper for the shared online deletion-LOO estimator."""
    noise, _ = weighted_deletion_loo_diagnostics(
        features, response, weights, ridge=ridge
    )
    return noise


def quadratic_form(vector: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    vector = vector.to(dtype=matrix.dtype)
    return torch.dot(vector, matrix @ vector)


def run(args: argparse.Namespace) -> pd.DataFrame:
    counts = sorted(set(args.particle_counts))
    max_fit = max(counts)
    required = max_fit + args.holdout_particles + max(16, max_fit)
    if args.reference_particles < required:
        raise ValueError(
            f"reference-particles must be at least {required} to provide disjoint fit, holdout, and oracle pools."
        )
    if min(counts) < 3:
        raise ValueError("particle counts must be at least three.")

    torch.set_num_threads(max(1, args.torch_threads))
    device = torch.device(args.device)
    script_dir = Path(__file__).resolve().parent
    model_path = args.model_path or script_dir / "PretrainedToyModels"
    schedules = ["cos_t", "ddpm_linear", "default_linear"]
    models = load_models(device, str(model_path), schedules)
    v_fn_list, s_fn_list, proj_list, emb_list, sigma_fn, v_anchor = make_problem_fns(
        models, A_cond=1, B_cond=1
    )
    gamma_list, d_gamma_list = make_gamma_fns(args.bump, args.ramp, args.weight)
    basis_size = 2 * len(make_polynomial_powers(degree=args.basis_degree))
    dt = 1.0 / args.n_steps
    output_rows: list[dict[str, float | int]] = []

    for seed in args.seeds:
        set_seed(seed)
        accumulators: dict[int, dict[str, list[float]]] = {
            count: defaultdict(list) for count in counts
        }

        def diagnose(
            step: int,
            _time: float,
            features: torch.Tensor,
            response: torch.Tensor,
            weights: torch.Tensor,
        ) -> None:
            generator = torch.Generator(device="cpu").manual_seed(1000003 * seed + step + 991)
            permutation = torch.randperm(args.reference_particles, generator=generator).to(device)
            holdout = permutation[max_fit : max_fit + args.holdout_particles]
            oracle = permutation[max_fit + args.holdout_particles :]
            oracle_solution = solve_instantaneous_wls(
                features[oracle],
                response[oracle],
                weights[oracle],
                ridge=args.ridge,
            )
            oracle_lambda = oracle_solution["lambda"]
            oracle_selected = response + features @ oracle_lambda[:, None]
            test_anchor = subset_var(response, weights, holdout)
            test_oracle = subset_var(oracle_selected, weights, holdout)
            holdout_solution = solve_instantaneous_wls(
                features[holdout],
                response[holdout],
                weights[holdout],
                ridge=args.ridge,
            )
            holdout_covariance = holdout_solution["C"]
            oracle_headroom = quadratic_form(oracle_lambda, holdout_covariance)

            for count in counts:
                fit = permutation[:count]
                solution = solve_instantaneous_wls(
                    features[fit],
                    response[fit],
                    weights[fit],
                    ridge=args.ridge,
                )
                fitted_lambda = solution["lambda"]
                fitted_selected = response + features @ fitted_lambda[:, None]
                train_selected = subset_var(fitted_selected, weights, fit)
                test_selected = subset_var(fitted_selected, weights, holdout)

                estimation_error = fitted_lambda - oracle_lambda
                oracle_penalty = quadratic_form(estimation_error, holdout_covariance)
                oracle_alpha = oracle_headroom / torch.clamp(
                    oracle_headroom + oracle_penalty, min=1e-12
                )
                oracle_shrunk_selected = response + features @ (
                    oracle_alpha.to(fitted_lambda.dtype) * fitted_lambda
                )[:, None]
                test_oracle_shrunk = subset_var(oracle_shrunk_selected, weights, holdout)

                normalized_fit_weights = weights[fit].reshape(-1)
                normalized_fit_weights = normalized_fit_weights / torch.clamp(
                    normalized_fit_weights.sum(), min=1e-12
                )
                effective_sample_size = 1.0 / torch.sum(normalized_fit_weights.square())
                loo_noise = weighted_loo_noise_variance(
                    features[fit], response[fit], weights[fit], ridge=args.ridge
                )
                practical_penalty = loo_noise * solution["effective_rank"] / torch.clamp(
                    effective_sample_size.to(torch.float64), min=1.0
                )
                empirical_headroom = quadratic_form(fitted_lambda, solution["C"])
                practical_headroom = torch.clamp(empirical_headroom - practical_penalty, min=0.0)
                practical_alpha = practical_headroom / torch.clamp(
                    practical_headroom + practical_penalty, min=1e-12
                )
                practical_shrunk_selected = response + features @ (
                    practical_alpha.to(fitted_lambda.dtype) * fitted_lambda
                )[:, None]
                test_practical_shrunk = subset_var(practical_shrunk_selected, weights, holdout)

                bucket = accumulators[count]
                bucket["train_selected"].append(float(train_selected.item()))
                bucket["test_selected"].append(float(test_selected.item()))
                bucket["test_oracle_shrunk"].append(float(test_oracle_shrunk.item()))
                bucket["test_practical_shrunk"].append(float(test_practical_shrunk.item()))
                bucket["test_anchor"].append(float(test_anchor.item()))
                bucket["test_oracle"].append(float(test_oracle.item()))
                bucket["oracle_alpha"].append(float(oracle_alpha.item()))
                bucket["practical_alpha"].append(float(practical_alpha.item()))
                bucket["oracle_headroom"].append(float(oracle_headroom.item()))
                bucket["oracle_penalty"].append(float(oracle_penalty.item()))
                bucket["practical_headroom"].append(float(practical_headroom.item()))
                bucket["practical_penalty"].append(float(practical_penalty.item()))
                bucket["loo_noise_variance"].append(float(loo_noise.item()))
                bucket["effective_sample_size"].append(float(effective_sample_size.item()))
                bucket["effective_rank"].append(float(solution["effective_rank"].item()))
                bucket["matrix_rank"].append(float(solution["matrix_rank"].item()))
                bucket["lambda_norm"].append(float(torch.linalg.vector_norm(fitted_lambda).item()))

        x0 = torch.randn(args.reference_particles, 2, device=device)
        started = time.perf_counter()
        simulate_ace_plus(
            x0=x0,
            v_fn_list=v_fn_list,
            s_fn_list=s_fn_list,
            gamma_list=gamma_list,
            proj_list=proj_list,
            emb_list=emb_list,
            sigma_fn=sigma_fn,
            v_anchor=v_anchor,
            d_gamma_list=d_gamma_list,
            n_steps=args.n_steps,
            device=device,
            resample=True,
            ess_threshold=args.ess_threshold,
            use_ace_plus=False,
            basis_degree=args.basis_degree,
            ridge=args.ridge,
            collect_diagnostics=False,
            progress=False,
            diagnostic_callback=diagnose,
        )
        seed_seconds = time.perf_counter() - started

        for count in counts:
            bucket = accumulators[count]
            j_train = sum(bucket["train_selected"]) * dt
            j_test = sum(bucket["test_selected"]) * dt
            j_oracle_shrunk = sum(bucket["test_oracle_shrunk"]) * dt
            j_practical_shrunk = sum(bucket["test_practical_shrunk"]) * dt
            j_anchor = sum(bucket["test_anchor"]) * dt
            j_oracle = sum(bucket["test_oracle"]) * dt
            effective_rank = float(np.mean(bucket["effective_rank"]))
            output_rows.append(
                {
                    "fit_particles": count,
                    "seed": seed,
                    "reference_particles": args.reference_particles,
                    "holdout_particles": args.holdout_particles,
                    "basis_size": basis_size,
                    "mean_effective_rank": effective_rank,
                    "mean_matrix_rank": float(np.mean(bucket["matrix_rank"])),
                    "rank_over_fit_n": effective_rank / count,
                    "J_fit_selected": j_train,
                    "J_holdout_selected": j_test,
                    "J_holdout_oracle_shrunk": j_oracle_shrunk,
                    "J_holdout_practical_shrunk": j_practical_shrunk,
                    "J_holdout_anchor": j_anchor,
                    "J_holdout_oracle": j_oracle,
                    "heldout_residual_ratio": j_test / max(j_anchor, 1e-12),
                    "oracle_shrunk_residual_ratio": j_oracle_shrunk / max(j_anchor, 1e-12),
                    "practical_shrunk_residual_ratio": j_practical_shrunk / max(j_anchor, 1e-12),
                    "oracle_residual_ratio": j_oracle / max(j_anchor, 1e-12),
                    "normalized_optimism_gap": (j_test - j_train) / max(j_anchor, 1e-12),
                    "normalized_excess_over_oracle": (j_test - j_oracle) / max(j_anchor, 1e-12),
                    "heldout_reduction": 1.0 - j_test / max(j_anchor, 1e-12),
                    "mean_oracle_alpha": float(np.mean(bucket["oracle_alpha"])),
                    "mean_practical_alpha": float(np.mean(bucket["practical_alpha"])),
                    "mean_oracle_headroom": float(np.mean(bucket["oracle_headroom"])),
                    "mean_oracle_penalty": float(np.mean(bucket["oracle_penalty"])),
                    "mean_practical_headroom": float(np.mean(bucket["practical_headroom"])),
                    "mean_practical_penalty": float(np.mean(bucket["practical_penalty"])),
                    "mean_loo_noise_variance": float(np.mean(bucket["loo_noise_variance"])),
                    "mean_effective_sample_size": float(np.mean(bucket["effective_sample_size"])),
                    "mean_lambda_norm": float(np.mean(bucket["lambda_norm"])),
                    "trajectory_wall_seconds": seed_seconds,
                }
            )
            print(
                f"seed={seed} fit N={count:4d} rank={effective_rank:5.2f} "
                f"heldout/oracle-shrink/practical={j_test / max(j_anchor, 1e-12):.3f}/"
                f"{j_oracle_shrunk / max(j_anchor, 1e-12):.3f}/"
                f"{j_practical_shrunk / max(j_anchor, 1e-12):.3f}"
            )
    return pd.DataFrame(output_rows)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "mean_effective_rank",
        "mean_matrix_rank",
        "rank_over_fit_n",
        "J_fit_selected",
        "J_holdout_selected",
        "J_holdout_oracle_shrunk",
        "J_holdout_practical_shrunk",
        "J_holdout_anchor",
        "J_holdout_oracle",
        "heldout_residual_ratio",
        "oracle_shrunk_residual_ratio",
        "practical_shrunk_residual_ratio",
        "oracle_residual_ratio",
        "normalized_optimism_gap",
        "normalized_excess_over_oracle",
        "heldout_reduction",
        "mean_oracle_alpha",
        "mean_practical_alpha",
        "mean_oracle_headroom",
        "mean_oracle_penalty",
        "mean_practical_headroom",
        "mean_practical_penalty",
        "mean_loo_noise_variance",
        "mean_effective_sample_size",
        "mean_lambda_norm",
        "trajectory_wall_seconds",
    ]
    grouped = raw.groupby("fit_particles")[metrics].agg(["mean", "std", "count"])
    rows: list[dict[str, float | int]] = []
    for particles, values in grouped.iterrows():
        row: dict[str, float | int] = {"fit_particles": int(particles)}
        for metric in metrics:
            center = float(values[(metric, "mean")])
            spread = float(values[(metric, "std")])
            count = int(values[(metric, "count")])
            row[f"{metric}_mean"] = center
            row[f"{metric}_std"] = spread
            row[f"{metric}_se"] = spread / math.sqrt(count) if count > 1 else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def theory_diagnostics(summary: pd.DataFrame) -> dict[str, float | int | str | None]:
    """Summarize the observed scaling without turning it into a pass/fail test.

    The theorem concerns expected excess risk, so the most direct empirical
    check is the slope of held-out excess against N and the proportionality to
    r_eff / N.  Small-N points at or below the rank threshold are intentionally
    retained in the raw CSV but excluded from this asymptotic slope.
    """
    n = summary["fit_particles"].to_numpy(dtype=np.float64)
    excess = summary["normalized_excess_over_oracle_mean"].to_numpy(dtype=np.float64)
    rank_ratio = summary["rank_over_fit_n_mean"].to_numpy(dtype=np.float64)
    finite = np.isfinite(n) & np.isfinite(excess) & np.isfinite(rank_ratio)
    asymptotic = finite & (n >= 2.0 * summary["mean_effective_rank_mean"].to_numpy(dtype=np.float64))
    positive = asymptotic & (excess > 0) & (rank_ratio > 0)
    result: dict[str, float | int | str | None] = {
        "prediction": "expected held-out excess is proportional to effective_rank / fit_particles",
        "predicted_log_log_slope_vs_particles": -1.0,
        "asymptotic_points": int(np.sum(positive)),
        "observed_log_log_slope_vs_particles": None,
        "observed_correlation_with_rank_over_n": None,
        "median_excess_times_n_over_rank": None,
    }
    if np.sum(positive) >= 2:
        result["observed_log_log_slope_vs_particles"] = float(
            np.polyfit(np.log(n[positive]), np.log(excess[positive]), deg=1)[0]
        )
        result["observed_correlation_with_rank_over_n"] = float(
            np.corrcoef(excess[positive], rank_ratio[positive])[0, 1]
        )
        result["median_excess_times_n_over_rank"] = float(
            np.median(excess[positive] / rank_ratio[positive])
        )
    return result


def plot(summary: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7})
    figure, axes = plt.subplots(1, 2, figsize=(6.9, 2.15))
    n = summary["fit_particles"].to_numpy()

    axes[0].errorbar(
        n,
        summary["heldout_residual_ratio_mean"],
        yerr=summary["heldout_residual_ratio_se"],
        label="finite-particle fit",
        color="#1764ab",
        marker="s",
        linewidth=1.4,
        capsize=2,
    )
    axes[0].plot(
        n,
        summary["oracle_residual_ratio_mean"],
        label="large-pilot oracle",
        color="#d1495b",
        marker="o",
        linewidth=1.2,
    )
    axes[0].axhline(1.0, color="black", linestyle=":", linewidth=0.9, label="anchor")
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xticks(n, [str(value) for value in n])
    axes[0].set_xlabel("fit particles $N$")
    axes[0].set_ylabel("held-out residual / anchor")
    axes[0].set_title("(a) Held-out residual")
    axes[0].legend(frameon=False)

    x = summary["rank_over_fit_n_mean"].to_numpy()
    y = summary["normalized_excess_over_oracle_mean"].to_numpy()
    yerr = summary["normalized_excess_over_oracle_se"].to_numpy()
    axes[1].errorbar(x, y, yerr=yerr, color="#1764ab", marker="o", linewidth=1.2, capsize=2)
    finite = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    asymptotic = finite & (n >= 64)
    if asymptotic.any():
        scale = float(np.median(y[asymptotic] / x[asymptotic]))
        grid = np.geomspace(x[finite].min(), x[finite].max(), 100)
        axes[1].plot(grid, scale * grid, color="#d1495b", linestyle="--", linewidth=1.2, label=r"$\propto r_{\rm eff}/N$")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("effective rank / fit particles")
    axes[1].set_ylabel("held-out excess over oracle / anchor")
    axes[1].set_title("(b) Estimation penalty")
    axes[1].legend(frameon=False)
    figure.tight_layout(pad=0.7, w_pad=1.4)
    figure.savefig(output_path, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_risk_calibration(summary: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7})
    figure, axes = plt.subplots(1, 2, figsize=(8, 4))
    n = summary["fit_particles"].to_numpy()
    styles = [
        ("heldout_residual_ratio", "naive fit", "#8c2d04", "s"),
        ("oracle_shrunk_residual_ratio", "oracle-calibrated", "#1764ab", "o"),
        ("practical_shrunk_residual_ratio", "practical LOO-calibrated", "#2a9d8f", "^"),
    ]
    for metric, label, color, marker in styles:
        axes[0].errorbar(
            n,
            summary[f"{metric}_mean"],
            yerr=summary[f"{metric}_se"],
            label=label,
            color=color,
            marker=marker,
            linewidth=1.3,
            capsize=2,
        )
    axes[0].plot(
        n,
        summary["oracle_residual_ratio_mean"],
        label="large-pilot floor",
        color="#6c757d",
        linestyle="--",
        linewidth=1.1,
    )
    axes[0].axhline(1.0, color="black", linestyle=":", linewidth=0.9, label="anchor")
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xticks(n, [str(value) for value in n])
    axes[0].set_xlabel("fit particles $N$")
    axes[0].set_ylabel("held-out residual / anchor")
    axes[0].set_title("(a) Population-risk calibration")
    axes[0].legend(frameon=True, framealpha=1.0, facecolor="white", edgecolor="none", ncol=2)

    for metric, label, color, marker in [
        ("mean_oracle_alpha", "oracle-calibrated", "#1764ab", "o"),
        ("mean_practical_alpha", "practical LOO-calibrated", "#2a9d8f", "^"),
    ]:
        axes[1].errorbar(
            n,
            summary[f"{metric}_mean"],
            yerr=summary[f"{metric}_se"],
            label=label,
            color=color,
            marker=marker,
            linewidth=1.3,
            capsize=2,
        )
    axes[1].axhline(1.0, color="black", linestyle=":", linewidth=0.9)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(n, [str(value) for value in n])
    axes[1].set_ylim(-0.04, 1.04)
    axes[1].set_xlabel("fit particles $N$")
    axes[1].set_ylabel("shrinkage $\\alpha$")
    axes[1].set_title("(b) Data-adaptive trust in fitted drift")
    axes[1].legend(frameon=False)
    figure.tight_layout(pad=0.7, w_pad=1.4)
    figure.savefig(output_path, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = run(args)
    summary = summarize(raw)
    raw.to_csv(args.output_dir / "finite_particle_raw.csv", index=False)
    summary.to_csv(args.output_dir / "finite_particle_summary.csv", index=False)
    diagnostics = theory_diagnostics(summary)
    (args.output_dir / "theory_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n"
    )
    config = vars(args).copy()
    for key in ("model_path", "output_dir", "figure_path", "risk_figure_path"):
        config[key] = None if config[key] is None else str(config[key])
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    figure_path = args.figure_path or args.output_dir / "finite_particle_analysis.pdf"
    plot(summary, figure_path)
    risk_figure_path = args.risk_figure_path or args.output_dir / "risk_calibrated_analysis.pdf"
    plot_risk_calibration(summary, risk_figure_path)
    print(summary.to_string(index=False))
    print(f"wrote {args.output_dir / 'finite_particle_raw.csv'}")
    print(f"wrote {args.output_dir / 'finite_particle_summary.csv'}")
    print(f"wrote {args.output_dir / 'theory_diagnostics.json'}")
    print(f"wrote {figure_path}")
    print(f"wrote {risk_figure_path}")


if __name__ == "__main__":
    main()
