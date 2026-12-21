"""Test whether VCG/Online-VCG/RCPT repair a valid Anchor-SMC schedule stress case.

The stress schedule is fixed to

    expert 1 = default_linear
    Anchor/expert 2 = ddpm_linear
    expert 3 = ddpm_linear

which passed the composed-path tail-normalizability audit.  Frozen VCG and
Frozen RCPT record a 12-field polynomial coefficient schedule from an
independent N_fit reference population and replay it on N=64.  Online variants
refit from the live N=64 deployment population at every native step.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ace_lib.ace_plus import (
    RCPTRiskCalibration,
    fit_weighted_vcg,
    polynomial_delta_velocity,
    simulate_ace_plus,
)
from ace_lib.metrics.export import compute_sample_based_metrics
from ace_lib.sample_data import ground_truth_hcg
from ace_lib.utils import set_seed
from ace_plus_eval_script import load_models, make_gamma_fns, make_problem_fns


SCHEDULE = ("default_linear", "ddpm_linear", "ddpm_linear")
METHODS = ("Anchor", "Frozen VCG", "Online VCG", "Frozen RCPT", "Online RCPT")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(260840, 260850)))
    parser.add_argument("--fit-particles", type=int, default=16)
    parser.add_argument("--deploy-particles", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--ess-threshold", type=float, default=0.7)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--target-particles", type=int, default=2000)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def systematic_readout(samples: torch.Tensor, log_weights: torch.Tensor, seed: int) -> torch.Tensor:
    weights = torch.softmax(log_weights.detach().cpu().reshape(-1).to(torch.float64), dim=0)
    count = weights.numel()
    generator = torch.Generator().manual_seed(seed)
    offset = torch.rand((), generator=generator, dtype=torch.float64) / count
    positions = offset + torch.arange(count, dtype=torch.float64) / count
    indices = torch.searchsorted(torch.cumsum(weights, dim=0), positions, right=False)
    return samples.detach().cpu()[indices.clamp_max(count - 1)]


def summarize_diagnostics(diagnostics: list[dict], particles: int) -> dict[str, float]:
    frame = pd.DataFrame(diagnostics)
    dt = frame.dt.to_numpy(dtype=float)
    return {
        "resampling_count": int(frame.resampled.sum()),
        "final_unique_ancestors": int(frame.unique_ancestors.iloc[-1]),
        "final_lineage_fraction": float(frame.unique_ancestors.iloc[-1] / particles),
        "min_ess_fraction": float(frame.ess_after_increment.min() / particles),
        "median_ess_fraction": float(frame.ess_after_increment.median() / particles),
        "integrated_active_residual": float(np.sum(frame.var_selected.to_numpy() * dt)),
        "mean_alpha": float(frame.alpha.mean()),
        "median_alpha": float(frame.alpha.median()),
        "mean_coefficient_norm": float(frame.coefficient_norm.mean()),
        "mean_velocity_update_rms": float(frame.velocity_update_rms.mean()),
    }


def terminal_metrics(samples: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    w1, w2, mmd, tv = compute_sample_based_metrics(
        samples.to(torch.float32), target.to(torch.float32)
    )
    return {"W1": float(w1), "W2": float(w2), "MMD": float(mmd), "TV": float(tv)}


def record_schedule(
    *, method: str, particles: int, seed: int, problem: tuple,
    gamma: list[Callable], args: argparse.Namespace,
) -> tuple[torch.Tensor, list[dict], list[dict]]:
    device = torch.device(args.device)
    coefficients: list[torch.Tensor | None] = [None] * args.steps
    fit_rows: list[dict] = []
    controller = RCPTRiskCalibration(ridge=args.ridge, loo_method="deletion")

    def callback(step: int, time_value: float, a: torch.Tensor, response: torch.Tensor, weights: torch.Tensor) -> None:
        fit = fit_weighted_vcg(a, response, weights, ridge=args.ridge)
        if method == "vcg":
            selected = fit.coefficients
            alpha = 1.0
        elif method == "rcpt":
            decision = controller.apply(fit)
            selected = decision.coefficients
            alpha = float(decision.alpha.item())
        else:
            raise ValueError(method)
        coefficients[step] = selected.detach().cpu()
        fit_rows.append({
            "step": step,
            "time": time_value,
            "fit_method": method,
            "alpha": alpha,
            "raw_coefficient_norm": float(torch.linalg.vector_norm(fit.coefficients).item()),
            "selected_coefficient_norm": float(torch.linalg.vector_norm(selected).item()),
        })

    v_fn, s_fn, proj, emb, sigma, anchor, d_gamma = problem
    set_seed(seed)
    x0 = torch.randn(particles, 2, device=device)
    _, _, _, _, _, diagnostics = simulate_ace_plus(
        x0=x0,
        v_fn_list=v_fn,
        s_fn_list=s_fn,
        gamma_list=gamma,
        proj_list=proj,
        emb_list=emb,
        sigma_fn=sigma,
        v_anchor=anchor,
        d_gamma_list=d_gamma,
        n_steps=args.steps,
        device=device,
        resample=True,
        ess_threshold=args.ess_threshold,
        use_ace_plus=True,
        basis_degree=2,
        ridge=args.ridge,
        collect_diagnostics=True,
        progress=False,
        fit_fraction=1.0,
        correction_mode="resample",
        risk_controller="none" if method == "vcg" else "rcpt",
        diagnostic_callback=callback,
    )
    if any(value is None for value in coefficients):
        raise RuntimeError(f"incomplete {method} coefficient schedule")
    return torch.stack([value for value in coefficients if value is not None]), diagnostics, fit_rows


def frozen_anchor(base_anchor: Callable, schedule: torch.Tensor, steps: int) -> Callable:
    def controlled(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        step = int(torch.clamp(torch.floor(t.reshape(-1)[0] * steps), 0, steps - 1).item())
        coefficient = schedule[step].to(x)
        return base_anchor(x, t) + polynomial_delta_velocity(x, coefficient, degree=2)
    return controlled


def deploy(
    *, method: str, x0: torch.Tensor, seed: int, problem: tuple,
    gamma: list[Callable], args: argparse.Namespace,
    schedule: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[dict]]:
    v_fn, s_fn, proj, emb, sigma, anchor, d_gamma = problem
    use_update = method in {"Online VCG", "Online RCPT"}
    deployed_anchor = anchor if schedule is None else frozen_anchor(anchor, schedule, args.steps)
    set_seed(seed)
    terminal, logw, _, _, _, diagnostics = simulate_ace_plus(
        x0=x0,
        v_fn_list=v_fn,
        s_fn_list=s_fn,
        gamma_list=gamma,
        proj_list=proj,
        emb_list=emb,
        sigma_fn=sigma,
        v_anchor=deployed_anchor,
        d_gamma_list=d_gamma,
        n_steps=args.steps,
        device=x0.device,
        resample=True,
        ess_threshold=args.ess_threshold,
        use_ace_plus=use_update,
        basis_degree=2,
        ridge=args.ridge,
        collect_diagnostics=True,
        progress=False,
        fit_fraction=1.0 if use_update else args.fit_particles / args.deploy_particles,
        correction_mode="resample",
        risk_controller="rcpt" if method == "Online RCPT" else "none",
    )
    evaluated = systematic_readout(terminal, logw, seed + 771)
    return evaluated, diagnostics


def zero_schedule_check(problem: tuple, gamma: list[Callable], args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    seed = 919191
    set_seed(seed)
    x0 = torch.randn(16, 2, device=device)
    anchor_terminal, anchor_diag = deploy(
        method="Anchor", x0=x0.clone(), seed=seed + 1,
        problem=problem, gamma=gamma, args=args,
    )
    zero = torch.zeros(args.steps, 12)
    replay_terminal, replay_diag = deploy(
        method="Frozen VCG", x0=x0.clone(), seed=seed + 1,
        problem=problem, gamma=gamma, args=args, schedule=zero,
    )
    max_error = float(torch.max(torch.abs(anchor_terminal - replay_terminal)).item())
    if max_error > 1e-6:
        raise AssertionError(f"zero frozen schedule does not reproduce Anchor: {max_error}")
    if [row["unique_ancestors"] for row in anchor_diag] != [row["unique_ancestors"] for row in replay_diag]:
        raise AssertionError("zero frozen schedule changes Anchor ancestry")


def paired_bootstrap(values: np.ndarray, seed: int, draws: int = 20000) -> tuple[float, float]:
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(values), size=(draws, len(values)))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def analyze(frame: pd.DataFrame, output_dir: Path) -> None:
    numeric = [
        "final_unique_ancestors", "final_lineage_fraction", "resampling_count",
        "min_ess_fraction", "integrated_active_residual", "W1", "W2", "MMD", "TV",
    ]
    summary = frame.groupby("method", as_index=False)[numeric].agg(["mean", "std"])
    summary.columns = ["method"] + [f"{a}_{b}" for a, b in summary.columns.tolist()[1:]]
    summary.to_csv(output_dir / "summary.csv", index=False)

    comparisons = []
    anchor = frame[frame.method == "Anchor"].set_index("seed")
    for method in METHODS[1:]:
        candidate = frame[frame.method == method].set_index("seed")
        for metric in ["final_unique_ancestors", "resampling_count", "W2", "MMD"]:
            difference = candidate.loc[anchor.index, metric].to_numpy() - anchor[metric].to_numpy()
            low, high = paired_bootstrap(difference, 410000 + len(comparisons))
            favorable = difference > 0 if metric == "final_unique_ancestors" else difference < 0
            comparisons.append({
                "method": method, "metric": metric,
                "mean_difference_vs_anchor": float(difference.mean()),
                "ci_low": low, "ci_high": high,
                "favorable_seeds": int(favorable.sum()), "seeds": len(difference),
            })
    pd.DataFrame(comparisons).to_csv(output_dir / "paired_vs_anchor.csv", index=False)

    order = list(METHODS)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.25))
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
    plt.close(fig)

    means = frame.groupby("method")[numeric].mean().reindex(order)
    report = [
        "# VCG/Online-VCG/RCPT on the Checker Anchor-collapse schedule",
        "",
        "## Fixed protocol",
        "",
        "- Schedules: `default_linear / ddpm_linear / ddpm_linear` (expert 1 / Anchor / expert 3)",
        "- 64 deployment particles, 200 native steps, ESS threshold 0.7",
        "- Frozen VCG/RCPT: independent N_fit=16 reference schedule per seed",
        "- Online VCG/RCPT: refit from all 64 live deployment particles at every step",
        "- Ten fresh seeds, paired initial particles and initial RNG seed across deployment arms",
        "- The schedule passed the composed-path tail-normalizability audit",
        "",
        "## Mean outcomes",
        "",
        means.reset_index().to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Interpretation",
        "",
        "The table distinguishes genealogy repair (more surviving ancestors and fewer resampling events) from terminal transport. Frozen methods include the cost of a separate N_fit=16 reference fit; Online methods use the full live N=64 deployment population.",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(report) + "\n")


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.seeds = args.seeds[:1]
        args.steps = min(args.steps, 20)
        args.deploy_particles = min(args.deploy_particles, 32)
        args.fit_particles = min(args.fit_particles, 8)
        args.target_particles = min(args.target_particles, 256)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "step_diagnostics").mkdir(exist_ok=True)
    (args.output_dir / "fit_diagnostics").mkdir(exist_ok=True)
    (args.output_dir / "terminal_samples").mkdir(exist_ok=True)
    device = torch.device(args.device)
    models = load_models(device, str(Path(__file__).resolve().parent / "PretrainedToyModels"), list(SCHEDULE))
    base_problem = make_problem_fns(models, A_cond=1, B_cond=1)
    gamma, d_gamma = make_gamma_fns(30.0, 2.0, 1.0)
    problem = (*base_problem, d_gamma)
    zero_schedule_check(problem, gamma, args)

    set_seed(707070)
    target = ground_truth_hcg(args.target_particles, cond_A=1, cond_B=1).cpu()
    rows = []
    started = time.perf_counter()
    for seed in args.seeds:
        schedules = {}
        for fit_method in ["vcg", "rcpt"]:
            schedule, reference_diag, fit_rows = record_schedule(
                method=fit_method,
                particles=args.fit_particles,
                seed=seed + 10000,
                problem=problem,
                gamma=gamma,
                args=args,
            )
            schedules[fit_method] = schedule
            torch.save(schedule, args.output_dir / f"{fit_method}_schedule_seed_{seed}.pt")
            pd.DataFrame(reference_diag).to_csv(
                args.output_dir / "fit_diagnostics" / f"{fit_method}_reference_seed_{seed}.csv", index=False
            )
            pd.DataFrame(fit_rows).to_csv(
                args.output_dir / "fit_diagnostics" / f"{fit_method}_coefficients_seed_{seed}.csv", index=False
            )

        set_seed(seed + 20000)
        x0 = torch.randn(args.deploy_particles, 2, device=device)
        for method in METHODS:
            schedule = None
            if method == "Frozen VCG":
                schedule = schedules["vcg"]
            elif method == "Frozen RCPT":
                schedule = schedules["rcpt"]
            run_started = time.perf_counter()
            try:
                samples, diagnostics = deploy(
                    method=method, x0=x0.clone(), seed=seed + 30000,
                    problem=problem, gamma=gamma, args=args, schedule=schedule,
                )
                row = {
                    "seed": seed, "method": method, "status": "complete",
                    "wall_seconds": time.perf_counter() - run_started,
                    **summarize_diagnostics(diagnostics, args.deploy_particles),
                    **terminal_metrics(samples, target),
                }
                pd.DataFrame(diagnostics).to_csv(
                    args.output_dir / "step_diagnostics" / f"{method.lower().replace(' ', '_')}_seed_{seed}.csv",
                    index=False,
                )
                np.savez_compressed(
                    args.output_dir / "terminal_samples" / f"{method.lower().replace(' ', '_')}_seed_{seed}.npz",
                    samples=samples.numpy(),
                )
            except Exception as error:
                row = {
                    "seed": seed, "method": method, "status": "failed",
                    "error": repr(error), "wall_seconds": time.perf_counter() - run_started,
                }
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.output_dir / "per_seed_results.csv", index=False)
            print(
                f"seed={seed} method={method} status={row['status']} "
                f"lineages={row.get('final_unique_ancestors', 'NA')} "
                f"resamples={row.get('resampling_count', 'NA')} W2={row.get('W2', float('nan')):.3f}",
                flush=True,
            )

    frame = pd.DataFrame(rows)
    complete = frame[frame.status == "complete"].copy()
    analyze(complete, args.output_dir)
    config = vars(args).copy()
    config["output_dir"] = str(args.output_dir)
    config["schedule_combination"] = list(SCHEDULE)
    config["total_wall_seconds"] = time.perf_counter() - started
    config["zero_schedule_anchor_check"] = "passed"
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
