"""Monte Carlo audit of the coefficient-bias term in RCPT shrinkage.

The experiment freezes the Checker regression problem along one large anchor
trajectory.  At every frozen time, it draws many independent N-particle
training ensembles, refits DriftLite, and estimates

    b = E[lambda_hat - lambda_star]
    q = lambda_star^T C b.

It then compares the bias-neglecting oracle alpha H/(H+P) with the exact
quadratic-risk minimizer (H+q)/(H+P+2q).  All population risks are evaluated
on the large frozen reference system; fitted particles are never propagated.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ace_lib.ace_plus import simulate_ace_plus
from ace_lib.utils import set_seed
from ace_plus_eval_script import load_models, make_gamma_fns, make_problem_fns
from rcpt.controller import fit_weighted_vcg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--particle-counts", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--reference-particles", type=int, default=4096)
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--n-steps", type=int, default=40)
    parser.add_argument("--basis-degree", type=int, default=2)
    parser.add_argument("--fit-ridge", type=float, default=1e-4)
    parser.add_argument("--population-ridge", type=float, default=0.0)
    parser.add_argument("--ess-threshold", type=float, default=0.7)
    parser.add_argument("--bump", type=float, default=30.0)
    parser.add_argument("--ramp", type=float, default=2.0)
    parser.add_argument("--weight", type=float, default=1.0)
    parser.add_argument("--trajectory-seed", type=int, default=271828)
    parser.add_argument("--resample-seed", type=int, default=314159)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--torch-threads", type=int, default=4)
    return parser.parse_args()


def quadratic_rows(vectors: torch.Tensor, covariance: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ri,ij,rj->r", vectors, covariance, vectors)


def batched_refits(
    features: torch.Tensor,
    response: torch.Tensor,
    weights: torch.Tensor,
    *,
    particles: int,
    repetitions: int,
    ridge: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw empirical-population samples and solve all weighted fits in batch."""
    population = features.shape[0]
    indices = torch.randint(
        population,
        (repetitions, particles),
        generator=generator,
        device=features.device,
    )
    a = features[indices].to(torch.float64)
    g = response.reshape(-1)[indices].to(torch.float64)
    w = weights.reshape(-1)[indices].to(torch.float64)
    w = w / torch.clamp(w.sum(dim=1, keepdim=True), min=1e-300)
    ac = a - torch.sum(w[:, :, None] * a, dim=1, keepdim=True)
    gc = g - torch.sum(w * g, dim=1, keepdim=True)
    covariance = torch.einsum("rn,rni,rnj->rij", w, ac, ac)
    cross = torch.einsum("rn,rni,rn->ri", w, ac, gc)
    eye = torch.eye(a.shape[-1], dtype=torch.float64, device=a.device)
    regularized = covariance + float(ridge) * eye[None]
    try:
        return -torch.linalg.solve(regularized, cross[:, :, None]).squeeze(-1)
    except RuntimeError:
        return -(
            torch.linalg.pinv(regularized) @ cross[:, :, None]
        ).squeeze(-1)


def safe_alpha(numerator: float, denominator: float) -> float:
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        return math.nan
    if denominator <= 1e-15:
        return 0.0
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def run(args: argparse.Namespace) -> pd.DataFrame:
    counts = sorted(set(args.particle_counts))
    if min(counts) < 3:
        raise ValueError("particle counts must be at least three")
    if args.reference_particles <= max(counts):
        raise ValueError("reference-particles must exceed every fitted particle count")
    if args.repetitions < 2:
        raise ValueError("repetitions must be at least two")

    torch.set_num_threads(max(1, args.torch_threads))
    device = torch.device(args.device)
    set_seed(args.trajectory_seed)
    script_dir = Path(__file__).resolve().parent
    model_path = args.model_path or script_dir / "PretrainedToyModels"
    models = load_models(
        device, str(model_path), ["cos_t", "ddpm_linear", "default_linear"]
    )
    v_fn_list, s_fn_list, proj_list, emb_list, sigma_fn, v_anchor = make_problem_fns(
        models, A_cond=1, B_cond=1
    )
    gamma_list, d_gamma_list = make_gamma_fns(args.bump, args.ramp, args.weight)
    output: list[dict[str, float | int]] = []

    generators: dict[int, torch.Generator] = {}
    for count in counts:
        generator = torch.Generator(device=device)
        generator.manual_seed(args.resample_seed + 1009 * count)
        generators[count] = generator

    def diagnose(
        step: int,
        time_value: float,
        features: torch.Tensor,
        response: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        population_fit = fit_weighted_vcg(
            features,
            response,
            weights,
            ridge=args.population_ridge,
        )
        lambda_star = population_fit.coefficients
        covariance = population_fit.covariance
        headroom = float(
            torch.dot(lambda_star, covariance @ lambda_star).item()
        )

        for count in counts:
            fitted = batched_refits(
                features,
                response,
                weights,
                particles=count,
                repetitions=args.repetitions,
                ridge=args.fit_ridge,
                generator=generators[count],
            )
            errors = fitted - lambda_star[None]
            bias = errors.mean(dim=0)
            per_fit_penalty = quadratic_rows(errors, covariance)
            penalty = float(per_fit_penalty.mean().item())
            bias_c_norm = float(torch.dot(bias, covariance @ bias).item())
            projected_bias = torch.einsum(
                "i,ij,rj->r", lambda_star, covariance, errors
            )
            q_value = float(projected_bias.mean().item())
            q_se = float(
                projected_bias.std(unbiased=True).item()
                / math.sqrt(args.repetitions)
            )

            alpha_no_bias = safe_alpha(headroom, headroom + penalty)
            alpha_exact = safe_alpha(
                headroom + q_value,
                headroom + penalty + 2.0 * q_value,
            )
            error_no_bias = alpha_no_bias * fitted - lambda_star[None]
            error_exact = alpha_exact * fitted - lambda_star[None]
            risk_no_bias = float(
                quadratic_rows(error_no_bias, covariance).mean().item()
            )
            risk_exact = float(
                quadratic_rows(error_exact, covariance).mean().item()
            )
            predicted_no_bias = (
                (1.0 - alpha_no_bias) ** 2 * headroom
                + alpha_no_bias**2 * penalty
                - 2.0
                * alpha_no_bias
                * (1.0 - alpha_no_bias)
                * q_value
            )
            predicted_exact = (
                (1.0 - alpha_exact) ** 2 * headroom
                + alpha_exact**2 * penalty
                - 2.0
                * alpha_exact
                * (1.0 - alpha_exact)
                * q_value
            )
            leading_terms = (
                (1.0 - alpha_no_bias) ** 2 * headroom
                + alpha_no_bias**2 * penalty
            )
            cross_at_no_bias = (
                -2.0
                * alpha_no_bias
                * (1.0 - alpha_no_bias)
                * q_value
            )
            output.append(
                {
                    "step": step,
                    "time": time_value,
                    "fit_particles": count,
                    "repetitions": args.repetitions,
                    "basis_size": int(features.shape[1]),
                    "population_effective_rank": float(
                        population_fit.effective_rank.item()
                    ),
                    "H": headroom,
                    "P": penalty,
                    "q": q_value,
                    "q_se": q_se,
                    "q_ci95_low": q_value - 1.96 * q_se,
                    "q_ci95_high": q_value + 1.96 * q_se,
                    "bias_C_norm": bias_c_norm,
                    "bias_fraction_of_P": bias_c_norm / max(penalty, 1e-300),
                    "abs_q_over_P": abs(q_value) / max(penalty, 1e-300),
                    "n_times_q": count * q_value,
                    "alpha_no_bias": alpha_no_bias,
                    "alpha_exact": alpha_exact,
                    "alpha_difference": alpha_exact - alpha_no_bias,
                    "abs_alpha_difference": abs(alpha_exact - alpha_no_bias),
                    "cross_term_at_alpha_no_bias": cross_at_no_bias,
                    "abs_cross_over_leading_terms": abs(cross_at_no_bias)
                    / max(leading_terms, 1e-300),
                    "risk_no_bias": risk_no_bias,
                    "risk_exact": risk_exact,
                    "risk_regret": risk_no_bias - risk_exact,
                    "risk_regret_over_H": (risk_no_bias - risk_exact)
                    / max(headroom, 1e-300),
                    "risk_regret_fraction": (risk_no_bias - risk_exact)
                    / max(risk_exact, 1e-300),
                    "formula_error_no_bias": risk_no_bias - predicted_no_bias,
                    "formula_error_exact": risk_exact - predicted_exact,
                }
            )

    x0 = torch.randn(args.reference_particles, 2, device=device)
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
        ridge=args.fit_ridge,
        collect_diagnostics=False,
        progress=False,
        diagnostic_callback=diagnose,
    )
    return pd.DataFrame(output)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    for particles, frame in raw.groupby("fit_particles", sort=True):
        headroom = frame["H"].to_numpy(float)
        weights = headroom / max(headroom.sum(), 1e-300)

        def weighted_mean(column: str) -> float:
            return float(np.sum(weights * frame[column].to_numpy(float)))

        material = frame["H"] >= max(float(frame["H"].max()) * 1e-6, 1e-15)
        relevant = frame.loc[material]
        rows.append(
            {
                "fit_particles": int(particles),
                "time_points": len(frame),
                "material_time_points": int(material.sum()),
                "mean_alpha_no_bias": float(frame["alpha_no_bias"].mean()),
                "mean_alpha_exact": float(frame["alpha_exact"].mean()),
                "mean_abs_alpha_difference": float(
                    frame["abs_alpha_difference"].mean()
                ),
                "max_abs_alpha_difference": float(
                    frame["abs_alpha_difference"].max()
                ),
                "headroom_weighted_abs_alpha_difference": weighted_mean(
                    "abs_alpha_difference"
                ),
                "material_median_abs_alpha_difference": float(
                    relevant["abs_alpha_difference"].median()
                ),
                "material_p95_abs_alpha_difference": float(
                    relevant["abs_alpha_difference"].quantile(0.95)
                ),
                "mean_abs_q_over_P": float(frame["abs_q_over_P"].mean()),
                "headroom_weighted_abs_q_over_P": weighted_mean("abs_q_over_P"),
                "mean_bias_fraction_of_P": float(
                    frame["bias_fraction_of_P"].mean()
                ),
                "headroom_weighted_cross_fraction": weighted_mean(
                    "abs_cross_over_leading_terms"
                ),
                "max_cross_fraction": float(
                    relevant["abs_cross_over_leading_terms"].max()
                ),
                "integrated_risk_no_bias": float(frame["risk_no_bias"].mean()),
                "integrated_risk_exact": float(frame["risk_exact"].mean()),
                "relative_integrated_risk_regret": float(
                    (frame["risk_no_bias"].mean() - frame["risk_exact"].mean())
                    / max(frame["risk_exact"].mean(), 1e-300)
                ),
                "max_formula_abs_error": float(
                    max(
                        frame["formula_error_no_bias"].abs().max(),
                        frame["formula_error_exact"].abs().max(),
                    )
                ),
            }
        )
    return pd.DataFrame(rows)


def diagnostics(raw: pd.DataFrame, summary: pd.DataFrame) -> dict:
    n8 = summary.loc[summary["fit_particles"] == 8]
    if n8.empty:
        primary = None
    else:
        row = n8.iloc[0]
        primary = {
            key: float(row[key])
            for key in [
                "mean_alpha_no_bias",
                "mean_alpha_exact",
                "mean_abs_alpha_difference",
                "max_abs_alpha_difference",
                "headroom_weighted_abs_alpha_difference",
                "material_p95_abs_alpha_difference",
                "headroom_weighted_cross_fraction",
                "relative_integrated_risk_regret",
                "max_formula_abs_error",
            ]
        }
    slopes: dict[str, float | None] = {
        "log_abs_q_vs_N": None,
        "log_bias_C_norm_vs_N": None,
    }
    aggregated = raw.groupby("fit_particles", as_index=False).agg(
        abs_q=("q", lambda values: float(np.mean(np.abs(values)))),
        bias_C_norm=("bias_C_norm", "mean"),
    )
    for column, name in [
        ("abs_q", "log_abs_q_vs_N"),
        ("bias_C_norm", "log_bias_C_norm_vs_N"),
    ]:
        usable = (aggregated[column] > 0) & np.isfinite(aggregated[column])
        if usable.sum() >= 2:
            slopes[name] = float(
                np.polyfit(
                    np.log(aggregated.loc[usable, "fit_particles"]),
                    np.log(aggregated.loc[usable, column]),
                    1,
                )[0]
            )
    return {
        "status": "complete",
        "estimand": "q_t = lambda_star^T C_t E[lambda_hat-lambda_star]",
        "alpha_without_bias": "H/(H+P)",
        "alpha_with_bias": "(H+q)/(H+P+2q), clipped to [0,1]",
        "primary_particle_count": 8,
        "primary": primary,
        "scaling_diagnostics": slopes,
        "interpretation_guardrail": (
            "Pointwise alpha differences must be interpreted together with "
            "headroom-weighted differences and population-risk regret."
        ),
    }


def plot(raw: pd.DataFrame, summary: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 12,
        "legend.fontsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    figure, axes = plt.subplots(1, 3, figsize=(8.6, 2.35))
    n8 = raw.loc[raw["fit_particles"] == 8].sort_values("time")
    axes[0].plot(n8["time"], n8["alpha_no_bias"], label="ignore $b_t$", color="#777777")
    axes[0].plot(n8["time"], n8["alpha_exact"], label="include $b_t$", color="#1764ab")
    axes[0].set(xlabel="time", ylabel="oracle shrinkage $\\alpha$", ylim=(-0.03, 1.03))
    axes[0].legend(frameon=False)

    axes[1].plot(
        n8["time"],
        n8["abs_cross_over_leading_terms"],
        color="#d1495b",
    )
    axes[1].set(
        xlabel="time",
        ylabel="|bias cross-term| / leading risk",
        yscale="symlog",
    )

    axes[2].plot(
        summary["fit_particles"],
        summary["headroom_weighted_abs_alpha_difference"],
        marker="o",
        label="headroom-weighted $|\\Delta\\alpha|$",
        color="#1764ab",
    )
    axes[2].plot(
        summary["fit_particles"],
        summary["relative_integrated_risk_regret"],
        marker="s",
        label="relative risk regret",
        color="#d1495b",
    )
    axes[2].set(xlabel="fit particles $N$", xscale="log", yscale="symlog")
    axes[2].legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output, dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = run(args)
    summary = summarize(raw)
    report = diagnostics(raw, summary)
    raw_path = args.output_dir / "bias_term_by_time.csv"
    summary_path = args.output_dir / "bias_term_summary.csv"
    diagnostics_path = args.output_dir / "bias_term_diagnostics.json"
    raw.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)
    diagnostics_path.write_text(json.dumps(report, indent=2) + "\n")
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    plot(raw, summary, args.output_dir / "bias_term_analysis.png")
    print(summary.to_string(index=False))
    print(json.dumps(report, indent=2))
    print(f"Wrote bias-term audit to {args.output_dir}")


if __name__ == "__main__":
    main()
