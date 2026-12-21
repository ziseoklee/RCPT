"""Live low-information Checker comparison across VCG, ECG, and SVGD.

Every non-Anchor arm refits its proposal candidate at each native step from the
same fixed live fitting positions.  Calibration-based rules use the same fixed,
disjoint live calibration positions.  Both sets evolve under the method being
evaluated; no terminal metric enters fitting or selection.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from ace_lib.ace_plus import simulate_ace_plus
from ace_lib.metrics.export import compute_sample_based_metrics
from ace_lib.sample_data import ground_truth_hcg
from ace_lib.utils import set_seed
from ace_plus_eval_script import load_models, make_gamma_fns, make_problem_fns


ALL_ARMS = (
    "anchor",
    "vcg:raw", "vcg:structured_rcpt", "vcg:direct_loo_scalar",
    "vcg:regularized_direct_scalar",
    "vcg:split_scalar", "vcg:jackknife_uniform",
    "vcg:jackknife_inverse_risk", "vcg:convex_stack",
    "vcg:convex_stack_regularized",
    "ecg:raw", "ecg:direct_loo_scalar", "ecg:split_scalar",
    "ecg:jackknife_uniform", "ecg:jackknife_inverse_risk",
    "ecg:convex_stack", "ecg:convex_stack_regularized",
    "svgd:raw", "svgd:direct_loo_scalar", "svgd:split_scalar",
    "svgd:jackknife_uniform", "svgd:jackknife_inverse_risk",
    "svgd:convex_stack", "svgd:convex_stack_regularized",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--fit-particles", type=int, required=True)
    parser.add_argument("--calibration-particles", type=int, default=32)
    parser.add_argument("--eval-particles", type=int, default=10_000)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--deployments", nargs="+", choices=["proposal", "smc"], default=["proposal", "smc"])
    parser.add_argument("--arms", nargs="+", default=list(ALL_ARMS))
    parser.add_argument("--condition-a", type=int, default=1)
    parser.add_argument("--condition-b", type=int, default=1)
    parser.add_argument("--bump", type=float, default=30.0)
    parser.add_argument("--ramp", type=float, default=2.0)
    parser.add_argument("--weight", type=float, default=1.0)
    parser.add_argument("--ess-threshold", type=float, default=0.7)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--stack-regularization", type=float, default=0.1)
    parser.add_argument("--regularized-direct-strength", type=float, default=1.0)
    parser.add_argument("--metric-particles", type=int, default=2_000)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def terminal_metrics(samples: torch.Tensor, target: torch.Tensor, count: int) -> dict[str, float]:
    if not torch.isfinite(samples).all():
        raise FloatingPointError("terminal samples are nonfinite")
    size = min(count, samples.shape[0], target.shape[0])
    w1, w2, mmd, tv = compute_sample_based_metrics(
        samples[:size].detach().cpu().to(torch.float32),
        target[:size].detach().cpu().to(torch.float32),
    )
    output = {"W1": float(w1), "W2": float(w2), "MMD": float(mmd), "TV": float(tv)}
    if not all(math.isfinite(value) for value in output.values()):
        raise FloatingPointError(f"terminal metric is nonfinite: {output}")
    return output


def systematic_readout(samples: torch.Tensor, log_weights: torch.Tensor, seed: int) -> torch.Tensor:
    weights = torch.softmax(log_weights.detach().cpu().reshape(-1).to(torch.float64), dim=0)
    count = weights.numel()
    generator = torch.Generator().manual_seed(seed)
    offset = torch.rand((), generator=generator, dtype=torch.float64) / count
    positions = offset + torch.arange(count, dtype=torch.float64) / count
    indices = torch.searchsorted(torch.cumsum(weights, dim=0), positions, right=False)
    return samples.detach().cpu()[indices.clamp_max(count - 1)]


def summarize_diagnostics(values: list[dict]) -> dict[str, float]:
    frame = pd.DataFrame(values)
    dt = frame.dt.to_numpy(dtype=float)
    return {
        "integrated_holdout_residual": float(np.sum(frame.holdout_var_selected * dt)),
        "integrated_anchor_holdout_residual": float(np.sum(frame.holdout_var_anchor * dt)),
        "risk_over_anchor": float(
            np.sum(frame.holdout_var_selected * dt)
            / max(np.sum(frame.holdout_var_anchor * dt), 1e-15)
        ),
        "integrated_fit_residual": float(np.sum(frame.fit_var_selected * dt)),
        "alpha_mean": float(frame.alpha.mean()),
        "min_ess": float(frame.ess_after_increment.min()),
        "min_ess_fraction": float(frame.ess_after_increment.min() / frame.fit_n.iloc[0])
        if False else float(frame.ess_after_increment.min() / frame.holdout_n.add(frame.fit_n).add(frame.calibration_n).iloc[0]),
        "resampling_count": int(frame.resampled.sum()),
        "terminal_unique_ancestors": int(frame.unique_ancestors.iloc[-1]),
        "velocity_update_rms": float(frame.velocity_update_rms.mean()),
        "candidate_anchor_weight": float(frame.candidate_anchor_weight.mean()),
        "candidate_full_weight": float(frame.candidate_full_weight.mean()),
    }


def parse_arm(arm: str) -> tuple[str, str | None]:
    if arm == "anchor":
        return "anchor", None
    optimizer, method = arm.split(":", maxsplit=1)
    if optimizer not in {"vcg", "ecg", "svgd"}:
        raise ValueError(f"unknown optimizer in arm {arm}")
    return optimizer, method


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.seeds = [args.seeds[0]]
        args.eval_particles = min(args.eval_particles, 512)
        args.metric_particles = min(args.metric_particles, 256)
        args.steps = min(args.steps, 20)
    invalid = sorted(set(args.arms) - set(ALL_ARMS))
    if invalid:
        raise ValueError(f"unknown arms: {invalid}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output_dir / "checkpoints"
    sample_dir = args.output_dir / "terminal_samples"
    diagnostic_dir = args.output_dir / "step_diagnostics"
    checkpoint_dir.mkdir(exist_ok=True)
    sample_dir.mkdir(exist_ok=True)
    diagnostic_dir.mkdir(exist_ok=True)

    device = torch.device(args.device)
    model_path = args.model_path or Path(__file__).resolve().parent / "PretrainedToyModels"
    models = load_models(device, str(model_path), ["cos_t", "ddpm_linear", "default_linear"])
    v_fn, s_fn, proj, emb, sigma, anchor = make_problem_fns(
        models, args.condition_a, args.condition_b
    )
    gamma, d_gamma = make_gamma_fns(args.bump, args.ramp, args.weight)
    rows: list[dict] = []
    failures: list[dict] = []
    started_all = time.perf_counter()

    for seed in args.seeds:
        target_path = sample_dir / f"target_seed_{seed}.npz"
        if target_path.exists():
            target = torch.from_numpy(np.load(target_path)["samples"])
        else:
            set_seed(800000 + seed)
            target = ground_truth_hcg(
                max(args.eval_particles, 10_000),
                cond_A=args.condition_a, cond_B=args.condition_b,
            )[: args.eval_particles]
            np.savez_compressed(target_path, samples=target.cpu().numpy())
        for deployment in args.deployments:
            for arm in args.arms:
                slug = arm.replace(":", "_")
                checkpoint = checkpoint_dir / f"{deployment}_{slug}_seed_{seed}.json"
                if args.resume and checkpoint.exists():
                    rows.append(json.loads(checkpoint.read_text()))
                    continue
                optimizer, method = parse_arm(arm)
                legacy_risk_controller = "none"
                simulator_candidate_method = method
                if arm == "vcg:raw":
                    simulator_candidate_method = None
                elif arm == "vcg:structured_rcpt":
                    simulator_candidate_method = None
                    legacy_risk_controller = "rcpt"
                set_seed(seed)
                x0 = torch.randn(args.eval_particles, 2, device=device)
                run_started = time.perf_counter()
                try:
                    samples, final_logw, _, _, _, diagnostics = simulate_ace_plus(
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
                        resample=deployment == "smc",
                        ess_threshold=args.ess_threshold,
                        use_ace_plus=arm != "anchor",
                        basis_degree=2,
                        ridge=args.ridge,
                        collect_diagnostics=True,
                        progress=False,
                        fit_fraction=args.fit_particles / args.eval_particles,
                        split_seed=1729,
                        correction_mode="resample" if deployment == "smc" else "none",
                        risk_controller=legacy_risk_controller,
                        calibration_particles=args.calibration_particles,
                        proposal_optimizer="vcg" if arm == "anchor" else optimizer,
                        candidate_method=simulator_candidate_method,
                        stack_regularization=args.stack_regularization,
                        regularized_direct_strength=args.regularized_direct_strength,
                    )
                    evaluated = (
                        systematic_readout(samples, final_logw, 900000 + seed)
                        if deployment == "smc" else samples.detach().cpu()
                    )
                    metrics = terminal_metrics(evaluated, target, args.metric_particles)
                    summary = summarize_diagnostics(diagnostics)
                    row = {
                        "seed": seed, "deployment": deployment, "arm": arm,
                        "optimizer": optimizer, "method": method or "anchor",
                        "fit_particles": args.fit_particles,
                        "calibration_particles": args.calibration_particles,
                        "run_status": "complete",
                        "wall_seconds": time.perf_counter() - run_started,
                        **summary, **metrics,
                    }
                    pd.DataFrame(diagnostics).to_csv(
                        diagnostic_dir / f"{deployment}_{slug}_seed_{seed}.csv", index=False
                    )
                    np.savez_compressed(
                        sample_dir / f"{deployment}_{slug}_seed_{seed}.npz",
                        samples=evaluated.numpy(),
                        final_log_weights=final_logw.detach().cpu().numpy(),
                    )
                except Exception as error:
                    row = {
                        "seed": seed, "deployment": deployment, "arm": arm,
                        "optimizer": optimizer, "method": method or "anchor",
                        "fit_particles": args.fit_particles,
                        "calibration_particles": args.calibration_particles,
                        "run_status": "failed", "error": repr(error),
                        "wall_seconds": time.perf_counter() - run_started,
                    }
                    failures.append(row.copy())
                    print(f"FAILED {deployment} {arm} seed {seed}: {error!r}", flush=True)
                checkpoint.write_text(json.dumps(row, indent=2, allow_nan=True) + "\n")
                rows.append(row)
                pd.DataFrame(rows).to_csv(args.output_dir / "per_seed_results.csv", index=False)
                (args.output_dir / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
                print(
                    f"seed={seed} deployment={deployment} arm={arm} "
                    f"status={row['run_status']} wall={row['wall_seconds']:.1f}s",
                    flush=True,
                )

    frame = pd.DataFrame(rows)
    complete = frame[frame.run_status == "complete"]
    numeric = complete.select_dtypes(include=[np.number]).columns.difference(["seed"])
    summary = complete.groupby(
        ["deployment", "fit_particles", "optimizer", "method", "arm"], dropna=False
    )[list(numeric)].agg(["mean", "std", "count"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.reset_index().to_csv(args.output_dir / "summary.csv", index=False)
    config = vars(args).copy()
    config["output_dir"] = str(args.output_dir)
    config["model_path"] = str(model_path)
    config["total_wall_seconds"] = time.perf_counter() - started_all
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()

