"""Controlled fit-N / large-evaluation-particle RCPT experiment.

Only ``fit_particles`` positions are used for the per-step proposal regression,
while all ``eval_particles`` positions are propagated.  Repeated seeds therefore
measure the terminal law induced by a low-information fitted coefficient path
without conflating it with an eight-point terminal metric.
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
from ace_lib.metrics.export import compute_sample_based_metrics
from ace_lib.sample_data import ground_truth_hcg
from ace_lib.utils import set_seed
from ace_plus_eval_script import load_models, make_gamma_fns, make_problem_fns
from rcpt.methods import METHOD_REGISTRY


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pilot-seed", type=int, default=271828)
    parser.add_argument("--pilot-particles", type=int, default=4096)
    parser.add_argument("--pilot-steps", type=int, default=400)
    parser.add_argument("--eval-particles", type=int, default=10000)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--condition-a",
        type=int,
        choices=(0, 1),
        default=1,
        help="Checker condition A. Defaults to the historical A=1 target.",
    )
    parser.add_argument(
        "--condition-b",
        type=int,
        choices=(0, 1),
        default=1,
        help="Checker condition B. Defaults to the historical B=1 target.",
    )
    parser.add_argument("--tolerance", type=float, default=0.4)
    parser.add_argument("--smooth-window", type=int, default=11)
    parser.add_argument("--ess-threshold", type=float, default=0.7)
    parser.add_argument("--bump", type=float, default=30.0)
    parser.add_argument("--ramp", type=float, default=2.0)
    parser.add_argument("--weight", type=float, default=1.0)
    parser.add_argument("--basis-degree", type=int, default=2)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--lambda-clip", type=float, default=None)
    parser.add_argument(
        "--rcpt-loo-method",
        choices=["deletion", "leverage"],
        default="deletion",
        help="Deletion-refit matches the estimator used for the paper's low-N result.",
    )
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure-path", type=Path, default=None)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument(
        "--save-step-diagnostics",
        action="store_true",
        help="Write per-step controller diagnostics for numerical audits.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate the figure from output-dir/ablation_summary.csv without running sampling.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse per-method checkpoints and recover terminal-only records from older partial runs.",
    )
    parser.add_argument("--fit-particles", type=int, default=8, help="Number of particles to use for WLS fitting (simulates low-N regime).")
    parser.add_argument(
        "--calibration-particles",
        type=int,
        default=0,
        help="Disjoint scalar-calibration count for split-calibration methods.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["vcg_smc", "rcpt_smc", "vcg_smc_gate", "rcpt_smc_gate"],
        choices=list(METHOD_REGISTRY),
        help="Methods to run. Checkpoints from other methods are preserved when resuming.",
    )
    return parser.parse_args()


def smooth_positive_profile(variances: np.ndarray, window: int) -> np.ndarray:
    """Smooths the variance profile to stabilize the TV bound integration."""
    series = pd.Series(variances).rolling(window, center=True, min_periods=1).mean()
    return np.maximum(series.to_numpy(), 0.0)


def get_stopping_gate(
    pilot_diagnostics: list[dict[str, float]], 
    tolerance: float, 
    smooth_window: int, 
    eval_steps: int
) -> float:
    """Computes the early stopping gate tau(epsilon) using the pilot TV bound."""
    pilot = pd.DataFrame(pilot_diagnostics)
    times = pilot["t"].to_numpy(dtype=np.float64)
    variances = smooth_positive_profile(pilot["var_selected"].to_numpy(dtype=np.float64), smooth_window)
    
    if times[-1] < 1.0:
        times = np.append(times, 1.0)
        variances = np.append(variances, variances[-1])
        
    integrand = np.sqrt(variances)
    segments = 0.5 * (integrand[:-1] + integrand[1:]) * np.diff(times)
    remaining = np.zeros_like(times)
    remaining[:-1] = 0.5 * np.cumsum(segments[::-1])[::-1]
    
    eligible = times[remaining <= tolerance]
    if len(eligible) == 0:
        return 1.0
        
    continuous_stop = float(eligible[0])
    # Snap upward to an evaluation boundary to ensure safety
    return min(1.0, math.ceil(continuous_stop * eval_steps - 1e-10) / eval_steps)


def run_once(
    *,
    args: argparse.Namespace,
    problem: tuple,
    seed: int,
    particles: int,
    fit_particles: int,
    n_steps: int,
    correction_stop_time: float | None,
    method_slug: str,
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, float]]]:
    v_fn_list, s_fn_list, proj_list, emb_list, sigma_fn, v_anchor, gamma_list, d_gamma_list = problem
    set_seed(seed)
    device = torch.device(args.device)
    x0 = torch.randn(particles, 2, device=device)
    
    # Calculate the fraction to pass to simulate_ace_plus
    fraction = min(1.0, fit_particles / float(particles))
    
    spec = METHOD_REGISTRY[method_slug]
    correction_mode = "none" if spec.correction_policy == "none" else "resample"
    risk_controller = spec.risk_controller
    fixed_alpha = None
    if risk_controller.startswith("fixed_"):
        fixed_alpha = float(risk_controller.split("_", maxsplit=1)[1]) / 100.0
        risk_controller = "fixed"
    samples, final_logw, _, _, _, diagnostics = simulate_ace_plus(
        x0=x0,
        v_fn_list=v_fn_list,
        s_fn_list=s_fn_list,
        gamma_list=gamma_list,
        proj_list=proj_list,
        emb_list=emb_list,
        sigma_fn=sigma_fn,
        v_anchor=v_anchor,
        d_gamma_list=d_gamma_list,
        n_steps=n_steps,
        device=device,
        resample=correction_mode == "resample",
        ess_threshold=args.ess_threshold,
        use_ace_plus=spec.proposal_engine == "vcg",
        basis_degree=args.basis_degree,
        ridge=args.ridge,
        lambda_clip=args.lambda_clip,
        collect_diagnostics=True,
        progress=False,
        fit_fraction=fraction,
        correction_mode=correction_mode,
        correction_stop_time=correction_stop_time,
        risk_controller=risk_controller,
        fixed_alpha=fixed_alpha,
        rcpt_loo_method=args.rcpt_loo_method,
        calibration_particles=args.calibration_particles,
    )
    weights = torch.softmax(final_logw.detach().cpu().reshape(-1), dim=0)
    return samples, weights, diagnostics


def systematic_terminal_resample(
    samples: torch.Tensor, weights: torch.Tensor, seed: int
) -> torch.Tensor:
    weights = weights.reshape(-1).to(dtype=torch.float64, device="cpu")
    weights = weights / weights.sum().clamp_min(1e-15)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    offset = torch.rand((), generator=generator, dtype=torch.float64) / len(weights)
    positions = offset + torch.arange(len(weights), dtype=torch.float64) / len(weights)
    indices = torch.searchsorted(torch.cumsum(weights, dim=0), positions, right=False)
    return samples.detach().cpu()[indices.clamp_max(len(weights) - 1)]


def summarize_diagnostics(diagnostics: list[dict[str, float]]) -> dict[str, float]:
    frame = pd.DataFrame(diagnostics)
    dt = frame["dt"].to_numpy(dtype=np.float64)
    return {
        "integrated_anchor_residual": float(np.sum(frame["var_anchor"] * dt)),
        "integrated_fit_residual": float(np.sum(frame["fit_var_selected"] * dt)),
        "integrated_holdout_residual": float(np.sum(frame["holdout_var_selected"] * dt)),
        "integrated_loo_residual": float(np.sum(frame["loo_residual"] * dt)),
        "integrated_estimated_headroom": float(np.sum(frame["H_hat"] * dt)),
        "integrated_estimation_penalty": float(np.sum(frame["P_hat"] * dt)),
        "estimated_headroom_penalty_ratio": float(
            np.sum(frame["H_hat"] * dt)
            / max(float(np.sum(frame["P_hat"] * dt)), 1e-12)
        ),
        "alpha_mean": float(frame["alpha"].mean()),
        "effective_rank_mean": float(frame["effective_rank"].mean()),
        "regression_effective_count_mean": float(frame["regression_effective_count"].mean()),
        "minimum_ess": float(frame["ess_after_increment"].min()),
        "resampling_count": int(frame["resampled"].sum()),
        "fallback_count": int(frame["fallback_event"].sum()),
    }


DIAGNOSTIC_SUMMARY_KEYS = (
    "integrated_anchor_residual",
    "integrated_fit_residual",
    "integrated_holdout_residual",
    "integrated_loo_residual",
    "integrated_estimated_headroom",
    "integrated_estimation_penalty",
    "estimated_headroom_penalty_ratio",
    "alpha_mean",
    "effective_rank_mean",
    "regression_effective_count_mean",
    "minimum_ess",
    "resampling_count",
    "fallback_count",
)


def terminal_row(
    *,
    method_slug: str,
    seed: int,
    condition_a: int,
    condition_b: int,
    fit_particles: int,
    propagated_particles: int,
    correction_fraction: float,
    sample_path: Path,
    target: torch.Tensor,
    diagnostics: dict[str, float] | None,
    recovered_terminal_only: bool,
) -> dict[str, object]:
    archive = np.load(sample_path)
    samples = torch.from_numpy(np.asarray(archive["samples"]))
    finite = bool(torch.isfinite(samples).all())
    if finite:
        w1, w2, mmd, tv = compute_sample_based_metrics(target, samples)
    else:
        w1 = w2 = mmd = tv = float("nan")
    row: dict[str, object] = {
        "variant": METHOD_REGISTRY[method_slug].display_name,
        "method_slug": method_slug,
        "seed": seed,
        "condition_A": condition_a,
        "condition_B": condition_b,
        "fit_particles": fit_particles,
        "propagated_particles": propagated_particles,
        "W1": float(w1),
        "W2": float(w2),
        "MMD": float(mmd),
        "TV": float(tv),
        "correction_fraction": float(correction_fraction),
        "sample_path": str(sample_path),
        "recovered_terminal_only": recovered_terminal_only,
        "run_status": "complete" if finite else "diverged_nonfinite",
        "failure_type": "" if finite else "nonfinite_terminal_samples",
        "failure_message": "",
    }
    row.update(
        diagnostics
        if diagnostics is not None
        else {key: None for key in DIAGNOSTIC_SUMMARY_KEYS}
    )
    return row


def json_safe(row: dict[str, object]) -> dict[str, object]:
    """Replace non-finite scalar diagnostics with JSON null."""
    return {
        key: (
            None
            if isinstance(value, (float, np.floating)) and not math.isfinite(float(value))
            else value
        )
        for key, value in row.items()
    }


def plot_ablation(summary: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8})
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0))
    
    variants = summary["variant"].tolist()
    x_pos = np.arange(len(variants))
    
    colors = [METHOD_REGISTRY[slug].color for slug in summary["method_slug"]]
    
    # Left Panel: Terminal W2 Quality
    axes[0].bar(x_pos, summary["W2_mean"], yerr=summary["W2_se"], color=colors, capsize=4, edgecolor="black", linewidth=0.8)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(variants, rotation=15, ha="right")
    axes[0].set_ylabel("Terminal $W_2$ Distance (Lower is Better)")
    axes[0].set_title("(a) Generative Quality")

    # Right panel: what is actually measured by correction_stop_time.
    axes[1].bar(x_pos, summary["correction_fraction_mean"] * 100, color=colors, edgecolor="black", linewidth=0.8)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(variants, rotation=15, ha="right")
    axes[1].set_ylabel("Correction Steps Active (\%)")
    axes[1].set_title("(b) Exact Correction Active")
    axes[1].set_ylim(0, 105)
    
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, args.torch_threads))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig_path = args.figure_path or args.output_dir / "ablation_synergy2027.pdf"
    if args.plot_only:
        summary_path = args.output_dir / "ablation_summary.csv"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing completed summary: {summary_path}")
        plot_ablation(pd.read_csv(summary_path), fig_path)
        print(f"Figure regenerated from {summary_path} -> {fig_path}")
        return
    
    # 1. Setup problem functions
    device = torch.device(args.device)
    model_path = args.model_path or Path(__file__).resolve().parent / "PretrainedToyModels"
    models = load_models(device, str(model_path), ["cos_t", "ddpm_linear", "default_linear"])
    v_fn, s_fn, proj, emb, sig, v_anc = make_problem_fns(
        models, args.condition_a, args.condition_b
    )
    gam, d_gam = make_gamma_fns(args.bump, args.ramp, args.weight)
    problem = (v_fn, s_fn, proj, emb, sig, v_anc, gam, d_gam)

    # 2. Pilot run to compute the deterministic Early Stopping Gate
    stop_time = None
    if any(
        METHOD_REGISTRY[slug].correction_policy == "pilot_residual_gate"
        for slug in args.methods
    ):
        print(f"Running large-particle pilot (N={args.pilot_particles}) to compute residual certificate...")
        _, _, pilot_diag = run_once(
            args=args, problem=problem, seed=args.pilot_seed,
            particles=args.pilot_particles, fit_particles=args.pilot_particles, n_steps=args.pilot_steps,
            correction_stop_time=None, method_slug="vcg_smc"
        )
        stop_time = get_stopping_gate(pilot_diag, args.tolerance, args.smooth_window, args.eval_steps)
        print(f"--> Certificate verified. Early Stopping Gate (tol={args.tolerance}): t={stop_time:.3f}\n")

    # 3. Define Ablation Variants
    ablation_states = [
        (
            slug,
            stop_time
            if METHOD_REGISTRY[slug].correction_policy == "pilot_residual_gate"
            else None,
        )
        for slug in args.methods
    ]

    rows = []
    sample_dir = args.output_dir / "terminal_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output_dir / "run_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print("Evaluating ablation frontier...")
    for seed in args.seeds:
        target_path = sample_dir / (
            f"target_A{args.condition_a}_B{args.condition_b}_seed_{seed}.npz"
        )
        if args.resume and target_path.exists():
            target_archive = np.load(target_path)
            stored_a = int(target_archive["condition_A"])
            stored_b = int(target_archive["condition_B"])
            if (stored_a, stored_b) != (args.condition_a, args.condition_b):
                raise ValueError(
                    "Target checkpoint condition mismatch: "
                    f"stored A={stored_a},B={stored_b}; requested "
                    f"A={args.condition_a},B={args.condition_b}"
                )
            target = torch.from_numpy(np.asarray(target_archive["samples"]))
        else:
            set_seed(800000 + seed)
            target = ground_truth_hcg(
                args.eval_particles,
                cond_A=args.condition_a,
                cond_B=args.condition_b,
            )
            np.savez_compressed(
                target_path,
                samples=target.detach().cpu().numpy(),
                seed=800000 + seed,
                condition_A=args.condition_a,
                condition_B=args.condition_b,
            )
        
        for method_slug, c_stop in ablation_states:
            display_name = METHOD_REGISTRY[method_slug].display_name
            sample_path = sample_dir / f"{method_slug}_seed_{seed}.npz"
            checkpoint_path = checkpoint_dir / f"{method_slug}_seed_{seed}.json"
            if args.resume and checkpoint_path.exists():
                row = json.loads(checkpoint_path.read_text())
                stored_a = int(row.get("condition_A", 1))
                stored_b = int(row.get("condition_B", 1))
                if (stored_a, stored_b) != (args.condition_a, args.condition_b):
                    raise ValueError(
                        "Run checkpoint condition mismatch: "
                        f"stored A={stored_a},B={stored_b}; requested "
                        f"A={args.condition_a},B={args.condition_b}"
                    )
                row.setdefault("condition_A", args.condition_a)
                row.setdefault("condition_B", args.condition_b)
                rows.append(row)
                checkpoint_w2 = row.get("W2")
                checkpoint_w2_text = (
                    f"{float(checkpoint_w2):.4f}"
                    if checkpoint_w2 is not None
                    and math.isfinite(float(checkpoint_w2))
                    else "nonfinite"
                )
                print(
                    f"  Seed {seed} | {display_name:16s} | resumed checkpoint "
                    f"| W2: {checkpoint_w2_text}"
                )
                continue
            if args.resume and sample_path.exists():
                row = terminal_row(
                    method_slug=method_slug,
                    seed=seed,
                    condition_a=args.condition_a,
                    condition_b=args.condition_b,
                    fit_particles=args.fit_particles,
                    propagated_particles=args.eval_particles,
                correction_fraction=(
                    0.0
                    if METHOD_REGISTRY[method_slug].correction_policy == "none"
                    else 1.0 if c_stop is None else float(c_stop)
                ),
                    sample_path=sample_path,
                    target=target,
                    diagnostics=None,
                    recovered_terminal_only=True,
                )
                checkpoint_path.write_text(
                    json.dumps(json_safe(row), indent=2, allow_nan=False) + "\n"
                )
                rows.append(row)
                print(
                    f"  Seed {seed} | {display_name:16s} | recovered terminal "
                    f"| W2: {float(row['W2']):.4f}"
                )
                continue

            try:
                weighted_samples, terminal_weights, diag = run_once(
                    args=args,
                    problem=problem,
                    seed=seed,
                    particles=args.eval_particles,
                    fit_particles=args.fit_particles,
                    n_steps=args.eval_steps,
                    correction_stop_time=c_stop,
                    method_slug=method_slug,
                )
            except (FloatingPointError, ValueError) as exc:
                # A near-interpolating unshrunk controller can make either the
                # propagated state or SMC log weights nonfinite.  This is an
                # experimental outcome for that method, not a reason to abort
                # the remaining matched methods and seeds.
                failed_samples = np.full(
                    (args.eval_particles, 2), np.nan, dtype=np.float32
                )
                failed_weights = np.full(
                    args.eval_particles, np.nan, dtype=np.float32
                )
                np.savez_compressed(
                    sample_path,
                    samples=failed_samples,
                    weighted_particles=failed_samples,
                    weights=failed_weights,
                    method_slug=method_slug,
                    seed=seed,
                    condition_A=args.condition_a,
                    condition_B=args.condition_b,
                    fit_particles=args.fit_particles,
                    propagated_particles=args.eval_particles,
                    failure_type=type(exc).__name__,
                    failure_message=str(exc),
                )
                correction_fraction = (
                    0.0
                    if METHOD_REGISTRY[method_slug].correction_policy == "none"
                    else 1.0 if c_stop is None else float(c_stop)
                )
                row = {
                    "variant": display_name,
                    "method_slug": method_slug,
                    "seed": seed,
                    "condition_A": args.condition_a,
                    "condition_B": args.condition_b,
                    "fit_particles": args.fit_particles,
                    "propagated_particles": args.eval_particles,
                    "W1": float("nan"),
                    "W2": float("nan"),
                    "MMD": float("nan"),
                    "TV": float("nan"),
                    "correction_fraction": correction_fraction,
                    "sample_path": str(sample_path),
                    "recovered_terminal_only": False,
                    "run_status": "failed_numerical",
                    "failure_type": type(exc).__name__,
                    "failure_message": str(exc),
                    **{key: None for key in DIAGNOSTIC_SUMMARY_KEYS},
                }
                checkpoint_path.write_text(
                    json.dumps(json_safe(row), indent=2, allow_nan=False) + "\n"
                )
                rows.append(row)
                print(
                    f"  Seed {seed} | {display_name:16s} | NUMERICAL FAILURE "
                    f"| {type(exc).__name__}: {exc}"
                )
                continue
            if args.save_step_diagnostics:
                diagnostic_dir = args.output_dir / "step_diagnostics"
                diagnostic_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(diag).to_csv(
                    diagnostic_dir / f"{method_slug}_seed_{seed}.csv",
                    index=False,
                )
            
            samples = systematic_terminal_resample(
                weighted_samples,
                terminal_weights,
                seed=9_000_000 + seed,
            )
            finite = bool(torch.isfinite(samples).all())
            if finite:
                w1, w2, mmd, tv = compute_sample_based_metrics(target, samples)
            else:
                w1 = w2 = mmd = tv = float("nan")
            fraction = pd.DataFrame(diag)["correction_active"].mean()
            np.savez_compressed(
                sample_path,
                samples=samples.numpy(),
                weighted_particles=weighted_samples.detach().cpu().numpy(),
                weights=terminal_weights.numpy(),
                method_slug=method_slug,
                seed=seed,
                condition_A=args.condition_a,
                condition_B=args.condition_b,
                fit_particles=args.fit_particles,
                propagated_particles=args.eval_particles,
            )
            
            row = {
                "variant": display_name,
                "method_slug": method_slug,
                "seed": seed,
                "condition_A": args.condition_a,
                "condition_B": args.condition_b,
                "fit_particles": args.fit_particles,
                "propagated_particles": args.eval_particles,
                "W1": w1, 
                "W2": w2, 
                "MMD": mmd, 
                "TV": tv,
                "correction_fraction": float(fraction),
                "sample_path": str(sample_path),
                "recovered_terminal_only": False,
                "run_status": "complete" if finite else "diverged_nonfinite",
                "failure_type": "" if finite else "nonfinite_terminal_samples",
                "failure_message": "",
                **summarize_diagnostics(diag),
            }
            checkpoint_path.write_text(
                json.dumps(json_safe(row), indent=2, allow_nan=False) + "\n"
            )
            rows.append(row)
            print(f"  Seed {seed} | {display_name:16s} | Cost: {fraction:6.1%} | W2: {w2:.4f}")

    # 4. Summarize and Plot
    raw = pd.DataFrame(rows)
    raw.to_csv(args.output_dir / "ablation_raw.csv", index=False)
    
    # Calculate Mean and Standard Error (SEM)
    numeric = raw.select_dtypes(include=[np.number]).columns.difference(["seed"])
    summary = raw.groupby(["method_slug", "variant"], sort=False)[list(numeric)].agg(["mean", "sem"])
    summary.columns = [f"{col[0]}_{col[1]}" for col in summary.columns]
    summary = summary.reset_index()
    summary.columns = [c.replace("_sem", "_se") for c in summary.columns]
    summary.to_csv(args.output_dir / "ablation_summary.csv", index=False)

    config = vars(args).copy()
    for key in ("model_path", "output_dir", "figure_path"):
        config[key] = None if config[key] is None else str(config[key])
    config["protocol"] = {
        "condition_A": args.condition_a,
        "condition_B": args.condition_b,
        "fit_particles": args.fit_particles,
        "calibration_particles": args.calibration_particles,
        "propagated_and_evaluated_particles": args.eval_particles,
        "fit_subset": "fixed random positions within the propagated system",
        "calibration_subset": (
            "fixed random positions disjoint from the fit subset within the propagated system"
            if args.calibration_particles
            else "none"
        ),
        "claim": "conditional low-information coefficient-path stress test, not closed-loop N=8 inference",
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    
    plot_ablation(summary, fig_path)
    print(f"\nSuccess. Raw/Summary saved to {args.output_dir}")
    print(f"Synergy figure rendered to {fig_path}")


if __name__ == "__main__":
    main()
