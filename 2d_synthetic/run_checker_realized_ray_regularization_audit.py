"""Checker realized-ray calibration and adaptive-regularization audit.

This runner deliberately separates three objects:

* a common online raw-VCG fitting trajectory (the pilot fit),
* a large independently corrected Anchor-SMC reference law used only for risk
  evaluation, and
* frozen proposal schedules replayed with paired randomness for endpoint
  evaluation.

The target path is represented by learned Checker expert scores, so its
normalized intermediate density is not available for deterministic
quadrature.  Consequently the large corrected population is explicitly a
reference-law approximation, not claimed to be exact target quadrature.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SYNTH = ROOT / "2d_synthetic"
if str(SYNTH) not in sys.path:
    sys.path.insert(0, str(SYNTH))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ace_lib.ace_plus import polynomial_delta_velocity, simulate_ace_plus
from ace_lib.metrics.export import compute_sample_based_metrics
from ace_lib.sample_data import ground_truth_hcg
from ace_lib.utils import set_seed
from ace_plus_eval_script import load_models, make_gamma_fns, make_problem_fns
from rcpt.controller import (
    DirectCVCalibration,
    RCPTRiskCalibration,
    fit_weighted_vcg,
)


METHOD_ORDER = (
    "anchor",
    "vcg",
    "direct_loo",
    "loo_ridge",
    "loo_pcr",
    "ray_oracle",
    "structured_rcpt",
)
DEPLOY_METHODS = tuple(m for m in METHOD_ORDER if m != "ray_oracle")
DISPLAY = {
    "anchor": "Anchor",
    "vcg": "VCG",
    "direct_loo": "Direct LOO (calibration ablation)",
    "loo_ridge": "LOO-selected ridge",
    "loo_pcr": "LOO-selected PCR",
    "ray_oracle": "Ray oracle (diagnostic)",
    "structured_rcpt": "Structured RCPT",
}
ETA_GRID = (0.0, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0)
FIT_SIZES = (8, 16, 32)
FIT_SEEDS = tuple(range(10))
REFERENCE_SEEDS = (910001, 910002)
AUDIT_INDICES = tuple(int(v) for v in np.rint(np.linspace(0, 199, 21)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reference", "fit", "deploy", "aggregate"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reference-shard", type=int, choices=(0, 1))
    parser.add_argument("--reference-particles", type=int, default=16384)
    parser.add_argument("--fit-n", type=int, choices=FIT_SIZES)
    parser.add_argument("--seed", type=int, choices=FIT_SEEDS)
    parser.add_argument("--deployment", choices=("proposal", "smc"))
    parser.add_argument("--deploy-particles", type=int, default=10000)
    parser.add_argument("--metric-particles", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--ess-threshold", type=float, default=0.7)
    parser.add_argument("--torch-threads", type=int, default=4)
    return parser.parse_args()


def setup_problem(device: torch.device):
    model_path = ROOT / "2d_synthetic" / "PretrainedToyModels"
    schedules = ["cos_t", "ddpm_linear", "default_linear"]
    models = load_models(device, str(model_path), schedules)
    v_fn, s_fn, proj, emb, sigma, anchor = make_problem_fns(models, 1, 1)
    gamma, d_gamma = make_gamma_fns(30.0, 2.0, 1.0)
    return (v_fn, s_fn, proj, emb, sigma, anchor, d_gamma), gamma, schedules


def normalized_weights(weights: torch.Tensor) -> torch.Tensor:
    w = weights.reshape(-1).to(torch.float64)
    return w / w.sum().clamp_min(1e-300)


def weighted_var(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    x = values.reshape(-1).to(torch.float64)
    w = normalized_weights(weights).to(x.device)
    centered = x - torch.sum(w * x)
    return torch.sum(w * centered.square())


def weighted_cov(x: torch.Tensor, y: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    x = x.reshape(-1).to(torch.float64)
    y = y.reshape(-1).to(torch.float64)
    w = normalized_weights(weights).to(x.device)
    return torch.sum(w * (x - torch.sum(w * x)) * (y - torch.sum(w * y)))


def audit_weights(steps: int) -> dict[int, float]:
    if steps != 200:
        raise ValueError("The predeclared 21-node audit grid is tied to 200 native steps")
    indices = np.asarray(AUDIT_INDICES)
    nearest = np.argmin(np.abs(np.arange(steps)[:, None] - indices[None, :]), axis=1)
    counts = np.bincount(nearest, minlength=len(indices))
    return {int(index): float(count / steps) for index, count in zip(indices, counts)}


def metadata(args: argparse.Namespace, schedules: list[str]) -> dict[str, object]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        commit = "unavailable"
    return {
        "git_commit": commit,
        "command": " ".join(sys.argv),
        "hostname": platform.node(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": args.device,
        "schedule_combination": schedules,
        "fit_sizes": FIT_SIZES,
        "fit_seeds": FIT_SEEDS,
        "reference_seeds": REFERENCE_SEEDS,
        "audit_indices": AUDIT_INDICES,
        "eta_grid": ETA_GRID,
        "basis_degree": 2,
        "ridge": args.ridge,
        "lambda_clip": None,
        "steps": args.steps,
        "ess_threshold": args.ess_threshold,
        "target_reference": (
            "two independent corrected Anchor-SMC shards; this is a finite "
            "reference-law approximation, not normalized target quadrature"
        ),
    }


def run_reference(args: argparse.Namespace) -> None:
    if args.reference_shard is None:
        raise ValueError("reference stage requires --reference-shard")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    problem, gamma, schedules = setup_problem(device)
    selected = set(AUDIT_INDICES)
    payload: dict[int, dict[str, torch.Tensor | float]] = {}

    def callback(step, time_value, features, response, weights):
        if step in selected:
            payload[int(step)] = {
                "time": float(time_value),
                "features": features.detach().cpu().to(torch.float32),
                "response": response.detach().cpu().reshape(-1).to(torch.float32),
                "weights": normalized_weights(weights.detach().cpu()).to(torch.float64),
            }

    seed = REFERENCE_SEEDS[args.reference_shard]
    set_seed(seed)
    x0 = torch.randn(args.reference_particles, 2, device=device)
    v_fn, s_fn, proj, emb, sigma, anchor, d_gamma = problem
    started = time.perf_counter()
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
        use_ace_plus=False,
        basis_degree=2,
        ridge=args.ridge,
        collect_diagnostics=True,
        progress=False,
        fit_fraction=1.0,
        correction_mode="resample",
        diagnostic_callback=callback,
    )
    if set(payload) != selected:
        raise RuntimeError(f"reference callback missing nodes: {sorted(selected-set(payload))}")
    output = args.output_dir / f"reference_shard_{args.reference_shard}.pt"
    torch.save(
        {
            "metadata": metadata(args, schedules),
            "seed": seed,
            "particles": args.reference_particles,
            "nodes": payload,
            "runtime_seconds": time.perf_counter() - started,
            "resampling_count": int(sum(row["resampled"] for row in diagnostics)),
            "min_ess": float(min(row["ess_after_increment"] for row in diagnostics)),
        },
        output,
    )
    print(output, flush=True)


def deletion_predictions_for_ridge(
    features: torch.Tensor,
    response: torch.Tensor,
    weights: torch.Tensor,
    *,
    eta: float,
    base_ridge: float,
) -> torch.Tensor:
    a = features.to(torch.float64)
    g = response.reshape(-1).to(torch.float64)
    w = normalized_weights(weights).to(a.device)
    residuals = []
    for held_out in range(a.shape[0]):
        keep = torch.arange(a.shape[0], device=a.device) != held_out
        wk = normalized_weights(w[keep]).to(a.device)
        ak = a[keep]
        gk = g[keep]
        ac = ak - torch.sum(wk[:, None] * ak, dim=0, keepdim=True)
        covariance = ac.T @ (wk[:, None] * ac)
        scale = torch.trace(covariance) / a.shape[1]
        physical_ridge = float(base_ridge + eta * max(float(scale), 0.0))
        fit = fit_weighted_vcg(ak, gk, wk, ridge=physical_ridge)
        train_residual = gk + ak @ fit.coefficients
        intercept = torch.sum(wk * train_residual)
        residuals.append(g[held_out] + a[held_out] @ fit.coefficients - intercept)
    return torch.stack(residuals)


def select_loo_ridge(features, response, weights, base_ridge):
    w = normalized_weights(weights).to(features.device)
    losses = []
    started = time.perf_counter()
    for eta in ETA_GRID:
        residual = deletion_predictions_for_ridge(
            features, response, weights, eta=eta, base_ridge=base_ridge
        )
        losses.append(float(torch.sum(w * residual.square()).item()))
    best_index = min(range(len(losses)), key=lambda i: (losses[i], i))
    eta = ETA_GRID[best_index]
    a = features.to(torch.float64)
    ac = a - torch.sum(w[:, None] * a, dim=0, keepdim=True)
    scale = float(torch.trace(ac.T @ (w[:, None] * ac)).item() / a.shape[1])
    physical_ridge = float(base_ridge + eta * max(scale, 0.0))
    fit = fit_weighted_vcg(features, response, weights, ridge=physical_ridge)
    return fit.coefficients, eta, physical_ridge, losses, time.perf_counter() - started


def pcr_deletion_residuals(features, response, weights, rank, ridge):
    a = features.to(torch.float64)
    g = response.reshape(-1).to(torch.float64)
    w = normalized_weights(weights).to(a.device)
    residuals = []
    for held_out in range(a.shape[0]):
        keep = torch.arange(a.shape[0], device=a.device) != held_out
        wk = normalized_weights(w[keep]).to(a.device)
        if rank == 0:
            coefficients = torch.zeros(a.shape[1], dtype=torch.float64, device=a.device)
        else:
            max_rank = None if rank == a.shape[1] else rank
            coefficients = fit_weighted_vcg(
                a[keep], g[keep], wk, ridge=ridge, max_rank=max_rank
            ).coefficients
        training = g[keep] + a[keep] @ coefficients
        intercept = torch.sum(wk * training)
        residuals.append(g[held_out] + a[held_out] @ coefficients - intercept)
    return torch.stack(residuals)


def select_loo_pcr(features, response, weights, ridge):
    w = normalized_weights(weights).to(features.device)
    # With one deletion and a fitted intercept, rank cannot exceed N-2.
    ranks = tuple(range(0, min(features.shape[1], features.shape[0] - 2) + 1))
    losses = []
    started = time.perf_counter()
    for rank in ranks:
        residual = pcr_deletion_residuals(features, response, weights, rank, ridge)
        losses.append(float(torch.sum(w * residual.square()).item()))
    best_index = min(range(len(losses)), key=lambda i: (losses[i], i))
    rank = ranks[best_index]
    if rank == 0:
        coefficients = torch.zeros(features.shape[1], dtype=torch.float64, device=features.device)
    else:
        coefficients = fit_weighted_vcg(
            features,
            response,
            weights,
            ridge=ridge,
            max_rank=None if rank == features.shape[1] else rank,
        ).coefficients
    return coefficients, rank, ranks, losses, time.perf_counter() - started


def load_reference(output_dir: Path):
    shards = [torch.load(output_dir / f"reference_shard_{i}.pt", map_location="cpu", weights_only=False) for i in (0, 1)]
    combined = {}
    for step in AUDIT_INDICES:
        features = torch.cat([shard["nodes"][step]["features"] for shard in shards], dim=0).to(torch.float64)
        response = torch.cat([shard["nodes"][step]["response"] for shard in shards], dim=0).to(torch.float64)
        pieces = []
        for shard in shards:
            pieces.append(shard["nodes"][step]["weights"].to(torch.float64) / len(shards))
        weights = torch.cat(pieces)
        combined[step] = {"features": features, "response": response, "weights": weights}
    return shards, combined


def risk_on_reference(reference, coefficients):
    prediction = reference["features"] @ coefficients.to(torch.float64)
    return float(weighted_var(reference["response"] + prediction, reference["weights"]).item())


def ray_stats(reference, coefficients):
    g0 = reference["response"]
    f = reference["features"] @ coefficients.to(torch.float64)
    w = reference["weights"]
    v0 = float(weighted_var(g0, w).item())
    q = float(weighted_var(f, w).item())
    kappa = float(weighted_cov(g0 + f, f, w).item())
    tolerance = max(1e-14, 1e-10 * max(v0, 1.0))
    if q <= tolerance:
        # Endpoints are sufficient for a numerically flat/affine ray.
        risk0 = v0
        risk1 = float(weighted_var(g0 + f, w).item())
        alpha = 1.0 if risk1 < risk0 else 0.0
        status = "near_zero_curvature_endpoint"
    else:
        alpha = float(np.clip(1.0 - kappa / q, 0.0, 1.0))
        status = "quadratic"
    return v0, q, kappa, alpha, tolerance, status


def run_fit(args: argparse.Namespace) -> None:
    if args.fit_n is None or args.seed is None:
        raise ValueError("fit stage requires --fit-n and --seed")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    problem, gamma, schedules = setup_problem(device)
    shards, reference = load_reference(args.output_dir)
    node_weights = audit_weights(args.steps)
    coefficients_by_method = {method: [None] * args.steps for method in DEPLOY_METHODS}
    rows = []
    selector_runtime = {method: 0.0 for method in DEPLOY_METHODS}
    direct = DirectCVCalibration(ridge=args.ridge)
    structured = RCPTRiskCalibration(ridge=args.ridge, loo_method="deletion")

    def callback(step, time_value, features, response, weights):
        # Foldwise ridge/PCR entails thousands of tiny linear solves. CPU is
        # much faster and deterministic for these matrices; the sampler raw-VCG
        # transition fit remains unchanged on its native device.
        features = features.detach().cpu()
        response = response.detach().cpu()
        weights = weights.detach().cpu()
        fit = fit_weighted_vcg(features, response, weights, ridge=args.ridge)
        started = time.perf_counter()
        structured_decision = structured.apply(fit)
        selector_runtime["structured_rcpt"] += time.perf_counter() - started
        started = time.perf_counter()
        direct_decision = direct.apply(fit)
        selector_runtime["direct_loo"] += time.perf_counter() - started
        ridge_coef, ridge_eta, ridge_value, ridge_losses, ridge_runtime = select_loo_ridge(
            features, response, weights, args.ridge
        )
        pcr_coef, pcr_rank, pcr_ranks, pcr_losses, pcr_runtime = select_loo_pcr(
            features, response, weights, args.ridge
        )
        selector_runtime["loo_ridge"] += ridge_runtime
        selector_runtime["loo_pcr"] += pcr_runtime
        zero = torch.zeros_like(fit.coefficients)
        step_coefficients = {
            "anchor": zero,
            "vcg": fit.coefficients,
            "direct_loo": direct_decision.coefficients,
            "loo_ridge": ridge_coef,
            "loo_pcr": pcr_coef,
            "structured_rcpt": structured_decision.coefficients,
        }
        for method, coefficient in step_coefficients.items():
            coefficients_by_method[method][step] = coefficient.detach().cpu()
        if step not in reference:
            return
        ref = reference[step]
        v0, q, kappa, alpha_oracle, q_tolerance, oracle_status = ray_stats(
            ref, fit.coefficients.detach().cpu()
        )
        oracle_coefficient = alpha_oracle * fit.coefficients.detach().cpu()
        risks = {method: risk_on_reference(ref, coefficient.detach().cpu()) for method, coefficient in step_coefficients.items()}
        risks["ray_oracle"] = risk_on_reference(ref, oracle_coefficient)
        # Verify sign and direct quadratic identity at predeclared amplitudes.
        max_quadratic_error = 0.0
        for alpha_check in (0.0, 0.25, 0.5, 0.75, 1.0):
            direct_risk = risk_on_reference(ref, alpha_check * fit.coefficients.detach().cpu())
            quadratic_risk = v0 + q * alpha_check**2 - 2.0 * (q - kappa) * alpha_check
            max_quadratic_error = max(max_quadratic_error, abs(direct_risk - quadratic_risk))
        # Reference numerical sensitivity is half the two-shard difference.
        shard_risks = []
        shard_q = []
        shard_kappa = []
        for shard in shards:
            shard_ref = shard["nodes"][step]
            shard_ref = {
                "features": shard_ref["features"].to(torch.float64),
                "response": shard_ref["response"].to(torch.float64),
                "weights": shard_ref["weights"].to(torch.float64),
            }
            shard_risks.append(risk_on_reference(shard_ref, fit.coefficients.detach().cpu()))
            _, sq, sk, _, _, _ = ray_stats(shard_ref, fit.coefficients.detach().cpu())
            shard_q.append(sq)
            shard_kappa.append(sk)
        S = float(fit.coefficients @ fit.covariance @ fit.coefficients)
        P_hat = float(structured_decision.P_hat)
        alphas = {
            "anchor": 0.0,
            "vcg": 1.0,
            "direct_loo": float(direct_decision.alpha),
            "loo_ridge": math.nan,
            "loo_pcr": math.nan,
            "ray_oracle": alpha_oracle,
            "structured_rcpt": float(structured_decision.alpha),
        }
        for method in METHOD_ORDER:
            alpha = alphas[method]
            row = {
                "fit_n": args.fit_n,
                "seed": args.seed,
                "step": step,
                "time": float(time_value),
                "time_weight": node_weights[step],
                "method": method,
                "method_label": DISPLAY[method],
                "reference_type": "two-shard corrected Anchor-SMC reference law",
                "reference_particles": sum(int(shard["particles"]) for shard in shards),
                "V0": v0,
                "q": q,
                "kappa": kappa,
                "S": S,
                "P_hat": P_hat,
                "S_minus_q": S - q,
                "P_hat_minus_kappa": P_hat - kappa,
                "S_over_q": S / q if q > q_tolerance else math.nan,
                "alpha": alpha,
                "alpha_oracle": alpha_oracle,
                "alpha_minus_oracle": alpha - alpha_oracle if math.isfinite(alpha) else math.nan,
                "risk": risks[method],
                "risk_over_anchor": risks[method] / max(v0, 1e-300),
                "ray_regret": risks[method] - risks["ray_oracle"] if method in {"anchor", "vcg", "direct_loo", "ray_oracle", "structured_rcpt"} else math.nan,
                "negative_transfer": int(risks[method] > v0),
                "kappa_negative": int(kappa < 0),
                "q_tolerance": q_tolerance,
                "oracle_status": oracle_status,
                "max_quadratic_identity_error": max_quadratic_error,
                "reference_vcg_risk_half_shard_difference": abs(shard_risks[0] - shard_risks[1]) / 2.0,
                "reference_q_half_shard_difference": abs(shard_q[0] - shard_q[1]) / 2.0,
                "reference_kappa_half_shard_difference": abs(shard_kappa[0] - shard_kappa[1]) / 2.0,
                "clip_event": int(structured_decision.clip_event) if method == "structured_rcpt" else 0,
                "fallback_event": int(structured_decision.fallback_event) if method == "structured_rcpt" else int(direct_decision.fallback_event) if method == "direct_loo" else 0,
                "solve_status": fit.solve_status,
                "ridge_eta_selected": ridge_eta if method == "loo_ridge" else math.nan,
                "ridge_value_selected": ridge_value if method == "loo_ridge" else math.nan,
                "pcr_rank_selected": pcr_rank if method == "loo_pcr" else math.nan,
                "ridge_grid": json.dumps(ETA_GRID),
                "ridge_loo_losses": json.dumps(ridge_losses) if method == "loo_ridge" else "",
                "pcr_rank_grid": json.dumps(pcr_ranks) if method == "loo_pcr" else "",
                "pcr_loo_losses": json.dumps(pcr_losses) if method == "loo_pcr" else "",
                "direct_loss_alpha_0": float(direct.last_quadratic["loss_alpha_0"]) if method == "direct_loo" else math.nan,
                "direct_loss_alpha_1": float(direct.last_quadratic["loss_alpha_1"]) if method == "direct_loo" else math.nan,
                "direct_loss_selected": float(direct.last_quadratic["loss_selected"]) if method == "direct_loo" else math.nan,
            }
            rows.append(row)

    v_fn, s_fn, proj, emb, sigma, anchor, d_gamma = problem
    fit_seed = 1_000_000 + 1000 * args.fit_n + args.seed
    set_seed(fit_seed)
    x0 = torch.randn(args.fit_n, 2, device=device)
    started = time.perf_counter()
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
        risk_controller="none",
        diagnostic_callback=callback,
    )
    if any(any(value is None for value in schedule) for schedule in coefficients_by_method.values()):
        raise RuntimeError("one or more fitted schedules are incomplete")
    schedule_path = args.output_dir / "schedules" / f"fit_n{args.fit_n}_seed{args.seed}.pt"
    schedule_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "metadata": metadata(args, schedules),
            "fit_seed": fit_seed,
            "fit_n": args.fit_n,
            "seed": args.seed,
            "coefficients": {
                method: torch.stack([value for value in values])
                for method, values in coefficients_by_method.items()
            },
            "selector_runtime_seconds": selector_runtime,
            "fit_runtime_seconds": time.perf_counter() - started,
            "raw_vcg_resampling_count": int(sum(row["resampled"] for row in diagnostics)),
            "raw_vcg_final_lineages": int(diagnostics[-1]["unique_ancestors"]),
        },
        schedule_path,
    )
    time_path = args.output_dir / "per_time" / f"fit_n{args.fit_n}_seed{args.seed}.csv"
    time_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(time_path, index=False)
    print(schedule_path, flush=True)


def frozen_anchor(base_anchor, schedule: torch.Tensor, steps: int):
    def controlled(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        index = int(torch.clamp(torch.floor(t.reshape(-1)[0] * steps), 0, steps - 1).item())
        coefficient = schedule[index].to(x)
        return base_anchor(x, t) + polynomial_delta_velocity(x, coefficient, degree=2)
    return controlled


def systematic_readout(samples, log_weights, seed):
    weights = torch.softmax(log_weights.detach().cpu().reshape(-1).to(torch.float64), dim=0)
    count = weights.numel()
    generator = torch.Generator().manual_seed(seed)
    offset = torch.rand((), generator=generator, dtype=torch.float64) / count
    positions = offset + torch.arange(count, dtype=torch.float64) / count
    indices = torch.searchsorted(torch.cumsum(weights, dim=0), positions, right=False)
    return samples.detach().cpu()[indices.clamp_max(count - 1)]


def run_deploy(args: argparse.Namespace) -> None:
    if args.fit_n is None or args.seed is None or args.deployment is None:
        raise ValueError("deploy stage requires --fit-n, --seed, and --deployment")
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    problem, gamma, schedules = setup_problem(device)
    schedule_path = args.output_dir / "schedules" / f"fit_n{args.fit_n}_seed{args.seed}.pt"
    saved = torch.load(schedule_path, map_location="cpu", weights_only=False)
    v_fn, s_fn, proj, emb, sigma, anchor, d_gamma = problem
    initial_seed = 2_000_000 + 1000 * args.fit_n + args.seed
    transition_seed = 3_000_000 + 1000 * args.fit_n + args.seed
    set_seed(initial_seed)
    common_x0 = torch.randn(args.deploy_particles, 2, device=device)
    target_seed = 4_000_000 + 1000 * args.fit_n + args.seed
    set_seed(target_seed)
    target = ground_truth_hcg(args.deploy_particles, cond_A=1, cond_B=1)
    generator = np.random.default_rng(5_000_000 + 1000 * args.fit_n + args.seed)
    metric_indices = np.sort(generator.choice(args.deploy_particles, size=args.metric_particles, replace=False))
    rows = []
    sample_dir = args.output_dir / "terminal_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for method in DEPLOY_METHODS:
        deployed_anchor = frozen_anchor(anchor, saved["coefficients"][method], args.steps)
        set_seed(transition_seed)
        started = time.perf_counter()
        try:
            terminal, logw, _, _, _, diagnostics = simulate_ace_plus(
                x0=common_x0.clone(),
                v_fn_list=v_fn,
                s_fn_list=s_fn,
                gamma_list=gamma,
                proj_list=proj,
                emb_list=emb,
                sigma_fn=sigma,
                v_anchor=deployed_anchor,
                d_gamma_list=d_gamma,
                n_steps=args.steps,
                device=device,
                resample=args.deployment == "smc",
                ess_threshold=args.ess_threshold,
                use_ace_plus=False,
                basis_degree=2,
                ridge=args.ridge,
                collect_diagnostics=True,
                progress=False,
                fit_fraction=1.0,
                correction_mode="resample" if args.deployment == "smc" else "none",
            )
        except Exception as exc:
            elapsed = time.perf_counter() - started
            rows.append({
                "fit_n": args.fit_n, "seed": args.seed, "deployment": args.deployment,
                "method": method, "method_label": DISPLAY[method],
                "deploy_particles": args.deploy_particles, "metric_particles": args.metric_particles,
                "W1": math.nan, "W2": math.nan, "MMD": math.nan, "TV": math.nan,
                "runtime_seconds": elapsed, "resampling_count": math.nan,
                "final_unique_ancestors": math.nan, "min_ess_fraction": math.nan,
                "integrated_active_path_risk": math.nan, "sample_path": "",
                "status": f"exception:{type(exc).__name__}", "failure_message": str(exc),
            })
            continue
        elapsed = time.perf_counter() - started
        if not torch.isfinite(terminal).all() or not torch.isfinite(logw).all():
            frame = pd.DataFrame(diagnostics)
            rows.append({
                "fit_n": args.fit_n, "seed": args.seed, "deployment": args.deployment,
                "method": method, "method_label": DISPLAY[method],
                "deploy_particles": args.deploy_particles, "metric_particles": args.metric_particles,
                "W1": math.nan, "W2": math.nan, "MMD": math.nan, "TV": math.nan,
                "runtime_seconds": elapsed,
                "resampling_count": int(frame.resampled.sum()),
                "final_unique_ancestors": int(frame.unique_ancestors.iloc[-1]),
                "min_ess_fraction": float(frame.ess_after_increment.min() / args.deploy_particles),
                "integrated_active_path_risk": float(np.sum(frame.var_selected * frame.dt)),
                "sample_path": "", "status": "nonfinite", "failure_message": "nonfinite terminal or log weight",
            })
            continue
        evaluated = systematic_readout(terminal, logw, transition_seed + 77) if args.deployment == "smc" else terminal.detach().cpu()
        metric_samples = evaluated[metric_indices]
        metric_target = target[metric_indices]
        w1, w2, mmd, tv = compute_sample_based_metrics(metric_target, metric_samples)
        sample_path = sample_dir / f"{args.deployment}_n{args.fit_n}_seed{args.seed}_{method}.npz"
        np.savez_compressed(sample_path, samples=evaluated.numpy(), metric_indices=metric_indices)
        frame = pd.DataFrame(diagnostics)
        rows.append({
            "fit_n": args.fit_n,
            "seed": args.seed,
            "deployment": args.deployment,
            "method": method,
            "method_label": DISPLAY[method],
            "deploy_particles": args.deploy_particles,
            "metric_particles": args.metric_particles,
            "W1": float(w1),
            "W2": float(w2),
            "MMD": float(mmd),
            "TV": float(tv),
            "runtime_seconds": elapsed,
            "resampling_count": int(frame.resampled.sum()),
            "final_unique_ancestors": int(frame.unique_ancestors.iloc[-1]),
            "min_ess_fraction": float(frame.ess_after_increment.min() / args.deploy_particles),
            "integrated_active_path_risk": float(np.sum(frame.var_selected * frame.dt)),
            "sample_path": str(sample_path),
            "status": "complete",
        })
    output = args.output_dir / "endpoint" / f"{args.deployment}_n{args.fit_n}_seed{args.seed}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(output, flush=True)


def bootstrap_ci(values: np.ndarray, seed: int = 260926, reps: int = 20000):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(reps, len(values)))
    means = values[indices].mean(axis=1)
    return tuple(float(v) for v in np.quantile(means, [0.025, 0.975]))


def aggregate(args: argparse.Namespace) -> None:
    per_time_files = sorted((args.output_dir / "per_time").glob("*.csv"))
    endpoint_files = sorted((args.output_dir / "endpoint").glob("*.csv"))
    expected_fits = len(FIT_SIZES) * len(FIT_SEEDS)
    if len(per_time_files) != expected_fits:
        raise RuntimeError(f"expected {expected_fits} fit files, found {len(per_time_files)}")
    if len(endpoint_files) != expected_fits * 2:
        raise RuntimeError(f"expected {expected_fits*2} endpoint files, found {len(endpoint_files)}")
    per_time = pd.concat([pd.read_csv(path) for path in per_time_files], ignore_index=True)
    endpoints = pd.concat([pd.read_csv(path) for path in endpoint_files], ignore_index=True)
    per_time.to_csv(args.output_dir / "per_time_results.csv", index=False)
    endpoints.to_csv(args.output_dir / "endpoint_results.csv", index=False)

    fit_rows = []
    for (fit_n, seed, method), frame in per_time.groupby(["fit_n", "seed", "method"], sort=True):
        weights = frame.time_weight.to_numpy(float)
        risk = float(np.sum(weights * frame.risk.to_numpy(float)))
        anchor = float(np.sum(weights * frame.V0.to_numpy(float)))
        oracle = float(np.sum(weights * (frame.risk - frame.ray_regret.fillna(0)).to_numpy(float))) if method in {"anchor", "vcg", "direct_loo", "ray_oracle", "structured_rcpt"} else math.nan
        fit_rows.append({
            "fit_n": int(fit_n), "seed": int(seed), "method": method,
            "method_label": DISPLAY[method], "integrated_reference_risk": risk,
            "integrated_anchor_risk": anchor, "risk_over_anchor": risk / anchor,
            "negative_transfer": int(risk > anchor),
            "integrated_ray_regret": risk - oracle if math.isfinite(oracle) else math.nan,
            "mean_alpha": float(np.sum(weights * frame.alpha.fillna(0).to_numpy(float))) if frame.alpha.notna().all() else math.nan,
            "mean_reference_half_shard_difference": float(np.sum(weights * frame.reference_vcg_risk_half_shard_difference.to_numpy(float))),
            "clip_events": int(frame.clip_event.sum()), "fallback_events": int(frame.fallback_event.sum()),
            "mean_selected_eta": float(frame.ridge_eta_selected.mean()) if method == "loo_ridge" else math.nan,
            "mean_selected_rank": float(frame.pcr_rank_selected.mean()) if method == "loo_pcr" else math.nan,
        })
    per_fit = pd.DataFrame(fit_rows)
    per_fit.to_csv(args.output_dir / "per_fit_results.csv", index=False)

    summary_rows = []
    for (fit_n, method), frame in per_fit.groupby(["fit_n", "method"], sort=True):
        ci = bootstrap_ci(frame.risk_over_anchor.to_numpy(), seed=260926 + int(fit_n))
        summary_rows.append({
            "fit_n": int(fit_n), "method": method, "method_label": DISPLAY[method],
            "fits": len(frame), "mean_risk_over_anchor": float(frame.risk_over_anchor.mean()),
            "median_risk_over_anchor": float(frame.risk_over_anchor.median()),
            "risk_ratio_bootstrap95_low": ci[0], "risk_ratio_bootstrap95_high": ci[1],
            "negative_transfer_frequency": float(frame.negative_transfer.mean()),
            "mean_ray_regret": float(frame.integrated_ray_regret.mean()) if frame.integrated_ray_regret.notna().any() else math.nan,
            "mean_alpha": float(frame.mean_alpha.mean()) if frame.mean_alpha.notna().any() else math.nan,
        })
    risk_summary = pd.DataFrame(summary_rows)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    risk_summary["order"] = risk_summary.method.map(order)
    risk_summary = risk_summary.sort_values(["fit_n", "order"]).drop(columns="order")
    risk_summary.to_csv(args.output_dir / "risk_summary.csv", index=False)

    endpoint_summary = (
        endpoints.groupby(["deployment", "fit_n", "method", "method_label"], sort=True)
        .agg(
            planned=("seed", "count"), complete=("status", lambda x: int((x == "complete").sum())), W2_mean=("W2", "mean"), W2_se=("W2", lambda x: x.std(ddof=1)/math.sqrt(x.notna().sum())),
            MMD_mean=("MMD", "mean"), TV_mean=("TV", "mean"),
            active_path_risk_mean=("integrated_active_path_risk", "mean"),
            runtime_seconds_mean=("runtime_seconds", "mean"),
            resampling_count_mean=("resampling_count", "mean"),
            final_lineages_mean=("final_unique_ancestors", "mean"),
        ).reset_index()
    )
    endpoint_summary["order"] = endpoint_summary.method.map(order)
    endpoint_summary = endpoint_summary.sort_values(["deployment", "fit_n", "order"]).drop(columns="order")
    endpoint_summary.to_csv(args.output_dir / "endpoint_summary.csv", index=False)

    # Calibration plots use all cells visually, while inference uses fitting seeds.
    scalar = per_time[per_time.method == "structured_rcpt"].copy()
    figures = args.output_dir / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    for fit_n, frame in scalar.groupby("fit_n"):
        axes[0].scatter(frame.q, frame.S, s=10, alpha=.45, label=f"N={fit_n}")
        axes[1].scatter(frame.kappa, frame.P_hat, s=10, alpha=.45, label=f"N={fit_n}")
    lo = min(float(scalar.q.min()), float(scalar.S.min())); hi = max(float(scalar.q.max()), float(scalar.S.max()))
    axes[0].plot([lo, hi], [lo, hi], "k--", lw=1); axes[0].set(xlabel="Reference q", ylabel="Structured S", title="Gain scale")
    axes[1].axvline(0, color="0.5", lw=1); axes[1].set(xlabel="Reference kappa", ylabel="Structured P-hat", title="Penalty vs realized cross-term")
    axes[0].legend(frameon=False); fig.tight_layout(); fig.savefig(figures / "calibration_scatter.pdf"); fig.savefig(figures / "calibration_scatter.png", dpi=220); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    for method, marker in (("direct_loo", "o"), ("structured_rcpt", "s")):
        frame = per_time[per_time.method == method]
        ax.scatter(frame.alpha_oracle, frame.alpha, s=11, alpha=.45, marker=marker, label=DISPLAY[method])
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set(xlabel="Ray-oracle amplitude", ylabel="Selected amplitude", xlim=(-.02,1.02), ylim=(-.02,1.02)); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(figures / "selected_vs_oracle_alpha.pdf"); fig.savefig(figures / "selected_vs_oracle_alpha.png", dpi=220); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
    for method in ("vcg", "direct_loo", "loo_ridge", "loo_pcr", "structured_rcpt"):
        frame = risk_summary[risk_summary.method == method]
        axes[0].plot(frame.fit_n, frame.mean_risk_over_anchor, marker="o", label=DISPLAY[method])
        axes[1].plot(frame.fit_n, frame.negative_transfer_frequency, marker="o", label=DISPLAY[method])
    axes[0].axhline(1, color="k", ls="--", lw=1); axes[0].set(xlabel="Fitting particles", ylabel="Reference risk / Anchor", yscale="log")
    axes[1].set(xlabel="Fitting particles", ylabel="Negative-transfer frequency", ylim=(-.03,1.03)); axes[1].legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(figures / "risk_and_negative_transfer.pdf"); fig.savefig(figures / "risk_and_negative_transfer.png", dpi=220); plt.close(fig)

    max_identity_error = float(per_time.max_quadratic_identity_error.max())
    negative_kappa = int(scalar.kappa_negative.sum())
    total_cells = len(scalar)
    near_zero = int((scalar.oracle_status != "quadratic").sum())
    reference_uncertainty = float(per_fit.mean_reference_half_shard_difference.median())
    guards = int(per_fit.clip_events.sum() + per_fit.fallback_events.sum())

    # The current manuscript theorem is expectation-level. Estimate its objects
    # across the ten independent fits, without presenting this as a certificate.
    theorem_rows = []
    _, combined_reference = load_reference(args.output_dir)
    for fit_n in FIT_SIZES:
        schedules = [torch.load(args.output_dir / "schedules" / f"fit_n{fit_n}_seed{seed}.pt", map_location="cpu", weights_only=False) for seed in FIT_SEEDS]
        for step in AUDIT_INDICES:
            ref = combined_reference[step]
            a = ref["features"].to(torch.float64); g = ref["response"].to(torch.float64); w = ref["weights"].to(torch.float64)
            ac = a - torch.sum(w[:, None] * a, dim=0, keepdim=True); gc = g - torch.sum(w * g)
            C = ac.T @ (w[:, None] * ac); d = ac.T @ (w * gc)
            lam_star = -(torch.linalg.pinv(C) @ d)
            fitted = torch.stack([item["coefficients"]["vcg"][step].to(torch.float64) for item in schedules])
            errors = fitted - lam_star
            H = float(lam_star @ C @ lam_star)
            P = float(torch.mean(torch.einsum("bi,ij,bj->b", errors, C, errors)))
            bias = errors.mean(dim=0); B = float(lam_star @ C @ bias)
            denominator = H + P + 2 * B
            alpha = float(np.clip((H + B) / denominator, 0, 1)) if denominator > 1e-14 else 0.0
            vstar = float(weighted_var(g + a @ lam_star, w))
            oracle_risk = vstar + (1-alpha)**2*H + alpha**2*P - 2*alpha*(1-alpha)*B
            risk0 = vstar + H; risk1 = vstar + P
            uncertainty = float(per_time[(per_time.fit_n == fit_n) & (per_time.step == step) & (per_time.method == "vcg")].reference_vcg_risk_half_shard_difference.mean())
            theorem_rows.append({"fit_n":fit_n,"step":step,"time":step/args.steps,"H":H,"P":P,"B":B,"denominator":denominator,"oracle_alpha":alpha,"oracle_expected_risk":oracle_risk,"anchor_expected_risk":risk0,"vcg_expected_risk":risk1,"oracle_gain_over_best_endpoint":min(risk0,risk1)-oracle_risk,"reference_uncertainty":uncertainty,"informative":int(min(risk0,risk1)-oracle_risk > uncertainty)})
    theorem = pd.DataFrame(theorem_rows)
    theorem.to_csv(args.output_dir / "theorem_expectation_audit.csv", index=False)

    def md_table(frame, columns):
        header = "| " + " | ".join(columns) + " |\n|" + "|".join(["---"]*len(columns)) + "|\n"
        lines=[]
        for _, row in frame.iterrows():
            vals=[]
            for col in columns:
                value=row[col]
                vals.append(f"{value:.4g}" if isinstance(value,(float,np.floating)) else str(value))
            lines.append("| " + " | ".join(vals) + " |")
        return header + "\n".join(lines)

    report = [
        "# Checker realized-ray calibration and adaptive-regularization audit",
        "",
        "## Protocol",
        "",
        "Thirty common raw-VCG pilot fits were run at N in {8,16,32} with seeds 0--9. Each fit produced one common 12-field direction at every native step. Structured RCPT, Direct LOO, LOO-selected ridge, and fold-recomputed LOO-PCR were derived from those identical fitting states. Frozen schedules were replayed with 10,000 paired trajectories in Proposal-Only and corrected-SMC modes; the established exact OT W2 estimator used a predeclared paired 2,000-sample metric subset.",
        "",
        "Intermediate target-law density quadrature is unavailable because Checker uses learned expert scores rather than evaluable normalized densities. Risk therefore uses two independent 16,384-particle corrected Anchor-SMC shards (32,768 total) and is explicitly a reference-law audit. Half the two-shard disagreement quantifies numerical/reference sensitivity.",
        "",
        "The 21 audit nodes are fixed rounded indices from linspace(0,199,21). Native steps are assigned to the nearest audit node; the resulting cell counts divided by 200 are the integration weights.",
        "",
        "## Independent reference risk",
        "",
        md_table(risk_summary, ["fit_n","method_label","mean_risk_over_anchor","median_risk_over_anchor","negative_transfer_frequency","mean_ray_regret","mean_alpha"]),
        "",
        "## Endpoint results",
        "",
        md_table(endpoint_summary, ["deployment","fit_n","method_label","planned","complete","W2_mean","W2_se","MMD_mean","TV_mean","resampling_count_mean","final_lineages_mean"]),
        "",
        "## Calibration diagnostics",
        "",
        f"- Maximum absolute error between direct residual variance and the stated ray quadratic over alpha in {{0,.25,.5,.75,1}}: {max_identity_error:.3e}. This verifies the sign convention.",
        f"- Negative kappa cells: {negative_kappa}/{total_cells}. They are retained in the plots and CSV.",
        f"- Near-zero-q endpoint-handled cells: {near_zero}/{total_cells}; tolerance is max(1e-14, 1e-10 max(V0,1)).",
        f"- Median integrated half-shard reference-risk difference: {reference_uncertainty:.4g}.",
        f"- Coefficient clipping/fallback events: {guards}. lambda_clip was None, so successful scalar rules stay on the fitted ray.",
        "",
        "## Theorem audit",
        "",
        f"The active manuscript's shrinkage theorem is an expectation-level oracle identity, not a finite-sample plug-in regret bound. Using the ten fitting seeds as the empirical distribution over D, the exact H/P/B formula was informative (oracle gain over the better endpoint larger than the two-shard reference sensitivity) in {int(theorem.informative.sum())}/{len(theorem)} fit-N/time cells. This validates only the reference-estimated oracle calculation; it does not turn the structured plug-in into a finite-sample certificate.",
        "",
        "## Scientific interpretation",
        "",
        "The decisive comparisons are in risk_summary.csv and endpoint_summary.csv. Structured P-hat estimates an expected coefficient-error scale, whereas the realized ray uses kappa. Agreement between P-hat and an expected penalty is therefore insufficient if it does not also yield low ray regret. LOO ridge and PCR test whether scalar shrinkage is losing useful directions versus adding selection noise; conclusions must be based on the tables above rather than chosen endpoint examples.",
        "",
        "## Reproduction",
        "",
        "See COMMANDS.md and config.json. All fit seeds were retained. No endpoint metric selected a ridge, rank, or amplitude.",
    ]
    (args.output_dir / "REPORT.md").write_text("\n".join(report) + "\n")

    claim = [
        "# Claim audit",
        "",
        "- **Established:** the ray identity/sign convention, reference-law realized calibration behavior, matched negative-transfer rates, and endpoint behavior of the predeclared alternatives.",
        "- **Not established:** exact target-law risk (the intermediate normalized density is unavailable), a finite-sample no-harm certificate, or universal downstream superiority.",
        f"- **Theorem informativeness:** {int(theorem.informative.sum())}/{len(theorem)} empirical fit-N/time cells under the stated sensitivity criterion. The theorem concerns an expectation oracle; structured RCPT remains a plug-in approximation.",
        "- **Scalar shrinkage:** defensible only to the extent its risk/tail behavior remains competitive with fold-correct ridge and PCR in the matched tables. Endpoint metrics are secondary and were not used for selection.",
        "- **Potential narrowing:** if P-hat poorly tracks realized kappa or structured regret is materially worse than Direct LOO/ridge/PCR, claims should emphasize negative-transfer repair rather than calibrated-oracle accuracy or optimality among low-cost regularizers.",
    ]
    (args.output_dir / "CLAIM_AUDIT.md").write_text("\n".join(claim) + "\n")
    print(args.output_dir / "REPORT.md")


def main() -> None:
    args = parse_args()
    if args.stage == "reference":
        run_reference(args)
    elif args.stage == "fit":
        run_fit(args)
    elif args.stage == "deploy":
        run_deploy(args)
    else:
        aggregate(args)


if __name__ == "__main__":
    main()
