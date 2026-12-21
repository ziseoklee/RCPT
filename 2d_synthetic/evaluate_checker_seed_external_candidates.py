"""Evaluate Checker proposal optimizers on a fixed illustrative seed.

The schedule combination is held fixed at default_linear / 1-t**2 / cos_t.
The external-comparator selection criterion excludes legacy structured RCPT:
Direct LOO is compared against Anchor, raw VCG, raw ECG, and raw SVGD. RCPT is
still reported for continuity with the archived figure.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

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
from ace_lib.utils import set_seed
from ace_plus_eval_script import load_models, make_gamma_fns, make_problem_fns
from rcpt.controller import DirectCVCalibration


SCHEDULE_NAMES = ("default_linear", "1-t**2", "cos_t")
METHODS = (
    "Anchor", "Frozen VCG", "Frozen RCPT", "Frozen Direct LOO",
    "Raw ECG", "Raw SVGD",
)
EXTERNAL_COMPARATORS = ("Anchor", "Frozen VCG", "Raw ECG", "Raw SVGD")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[260846])
    parser.add_argument("--fit-particles", type=int, default=16)
    parser.add_argument("--deploy-particles", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--ess-threshold", type=float, default=0.7)
    return parser.parse_args()


def exact_frozen_anchor(anchor, schedule, steps):
    def controlled(x, t):
        index = int(torch.clamp(torch.round(t.reshape(-1)[0] * steps), 0, steps - 1).item())
        item = schedule[index]
        update = (
            polynomial_delta_velocity(x, item.to(x), degree=2)
            if torch.is_tensor(item) else item.field(x).to(dtype=x.dtype)
        )
        return anchor(x, t) + update
    return controlled


def systematic_readout(samples, log_weights, seed):
    weights = torch.softmax(log_weights.detach().cpu().reshape(-1).to(torch.float64), dim=0)
    count = len(weights)
    generator = torch.Generator().manual_seed(seed)
    offset = torch.rand((), generator=generator, dtype=torch.float64) / count
    positions = offset + torch.arange(count, dtype=torch.float64) / count
    indices = torch.searchsorted(torch.cumsum(weights, 0), positions, right=False)
    return samples.detach().cpu()[indices.clamp_max(count - 1)]


def record_schedule(kind, seed, problem, gamma, args):
    saved = [None] * args.steps
    rcpt = RCPTRiskCalibration(ridge=args.ridge, loo_method="deletion")
    direct = DirectCVCalibration(ridge=args.ridge)

    def candidate_callback(step, time_value, candidate):
        del time_value
        saved[step] = candidate

    def callback(step, time_value, features, response, weights):
        fit = fit_weighted_vcg(features, response, weights, ridge=args.ridge)
        if kind == "vcg":
            decision = fit.coefficients
        elif kind == "rcpt":
            decision = rcpt.apply(fit).coefficients
        elif kind == "directloo":
            decision = direct.apply(fit).coefficients
        else:
            raise ValueError(kind)
        saved[step] = decision.detach().cpu()

    v_fn, s_fn, proj, emb, sigma, anchor, d_gamma = problem
    set_seed(seed + 10_000)
    x0 = torch.randn(args.fit_particles, 2, device=args.device)
    generic = kind in {"ecg", "svgd"}
    simulate_ace_plus(
        x0=x0, v_fn_list=v_fn, s_fn_list=s_fn, gamma_list=gamma,
        proj_list=proj, emb_list=emb, sigma_fn=sigma, v_anchor=anchor,
        d_gamma_list=d_gamma, n_steps=args.steps, device=args.device,
        resample=True, ess_threshold=args.ess_threshold, use_ace_plus=True,
        basis_degree=2, ridge=args.ridge, collect_diagnostics=False,
        progress=False, fit_fraction=1.0, correction_mode="resample",
        risk_controller="rcpt" if kind == "rcpt" else "none",
        proposal_optimizer=kind if generic else "vcg",
        candidate_method=("raw" if generic else
                          "direct_loo_scalar" if kind == "directloo" else None),
        diagnostic_callback=None if generic else callback,
        candidate_callback=candidate_callback if generic else None,
    )
    if any(value is None for value in saved):
        raise RuntimeError(f"incomplete {kind} schedule")
    return saved if generic else torch.stack(saved)


def deploy(method, schedule, deployment, seed, problem, gamma, target, args):
    v_fn, s_fn, proj, emb, sigma, anchor, d_gamma = problem
    controlled = anchor if schedule is None else exact_frozen_anchor(anchor, schedule, args.steps)
    set_seed(seed + 20_000)
    x0 = torch.randn(args.deploy_particles, 2, device=args.device)
    set_seed(seed + 30_000)
    terminal, log_weights, _, _, _, diagnostics = simulate_ace_plus(
        x0=x0, v_fn_list=v_fn, s_fn_list=s_fn, gamma_list=gamma,
        proj_list=proj, emb_list=emb, sigma_fn=sigma, v_anchor=controlled,
        d_gamma_list=d_gamma, n_steps=args.steps, device=args.device,
        resample=deployment == "smc", ess_threshold=args.ess_threshold,
        use_ace_plus=False, basis_degree=2, ridge=args.ridge,
        collect_diagnostics=True, progress=False,
        fit_fraction=args.fit_particles / args.deploy_particles,
        correction_mode="resample" if deployment == "smc" else "none",
        risk_controller="none",
    )
    evaluated = (
        systematic_readout(terminal, log_weights, seed + 30_771)
        if deployment == "smc" else terminal.detach().cpu()
    )
    w1, w2, mmd, tv = compute_sample_based_metrics(
        evaluated.to(torch.float32), target.to(torch.float32)
    )
    frame = pd.DataFrame(diagnostics)
    slug = method.lower().replace(" ", "_")
    np.savez_compressed(
        args.output_dir / "terminal_samples" / f"{deployment}_{slug}.npz",
        samples=evaluated.numpy(),
    )
    return {
        "seed": seed, "deployment": deployment, "method": method,
        "W1": float(w1), "W2": float(w2), "MMD": float(mmd), "TV": float(tv),
        "integrated_active_residual": float(np.sum(frame.var_selected * frame.dt)),
        "resampling_count": int(frame.resampled.sum()),
        "final_unique_ancestors": int(frame.unique_ancestors.iloc[-1]),
    }


def select_seed(frame):
    candidates = []
    for seed, group in frame.groupby("seed"):
        pivot = group.set_index(["deployment", "method"])
        strict_w2 = True
        margins = []
        for deployment in ("proposal", "smc"):
            direct = pivot.loc[(deployment, "Frozen Direct LOO"), "W2"]
            others = [pivot.loc[(deployment, method), "W2"] for method in EXTERNAL_COMPARATORS]
            strict_w2 = strict_w2 and direct < min(others)
            margins.append(direct / min(others))
        candidates.append({
            "seed": seed,
            "strict_w2_best_external": strict_w2,
            "mean_w2_ratio_to_best_external": np.mean(margins),
        })
    return pd.DataFrame(candidates).sort_values(
        ["strict_w2_best_external", "mean_w2_ratio_to_best_external"],
        ascending=[False, True],
    )


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "terminal_samples").mkdir(exist_ok=True)
    device = torch.device(args.device)
    models = load_models(device, str(ROOT / "2d_synthetic/PretrainedToyModels"), list(SCHEDULE_NAMES))
    base_problem = make_problem_fns(models, A_cond=1, B_cond=1)
    gamma, d_gamma = make_gamma_fns(30.0, 2.0, 1.0)
    problem = (*base_problem, d_gamma)
    target_array = np.load(
        ROOT / "results/checker_exact_schedule_frozen_n10000_best_20260922/terminal_samples/target.npz"
    )["samples"][: args.deploy_particles]
    target = torch.from_numpy(target_array)
    np.savez_compressed(args.output_dir / "terminal_samples" / "target.npz", samples=target_array)
    rows = []
    started = time.perf_counter()
    for seed in args.seeds:
        schedules = {
            "Frozen VCG": record_schedule("vcg", seed, problem, gamma, args),
            "Frozen RCPT": record_schedule("rcpt", seed, problem, gamma, args),
            "Frozen Direct LOO": record_schedule("directloo", seed, problem, gamma, args),
            "Raw ECG": record_schedule("ecg", seed, problem, gamma, args),
            "Raw SVGD": record_schedule("svgd", seed, problem, gamma, args),
        }
        for deployment in ("proposal", "smc"):
            for method in METHODS:
                row = deploy(method, schedules.get(method), deployment, seed, problem, gamma, target, args)
                rows.append(row)
                pd.DataFrame(rows).to_csv(args.output_dir / "per_seed_results.csv", index=False)
                print(seed, deployment, method, f"W2={row['W2']:.3f}", f"MMD={row['MMD']:.4f}", flush=True)
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["deployment", "method"])[["W2", "MMD", "TV", "integrated_active_residual"]].agg(["mean", "std"])
    summary.to_csv(args.output_dir / "aggregate_results.csv")
    ranking = select_seed(frame)
    ranking.to_csv(args.output_dir / "seed_ranking.csv", index=False)
    metadata = vars(args).copy()
    metadata.update({
        "output_dir": str(args.output_dir), "schedule_combination": SCHEDULE_NAMES,
        "selection_status": "post-hoc illustrative seed selected from a paired 10-seed screen",
        "selection_rule": "lowest W2 among Anchor/VCG/ECG/SVGD in both deployments",
        "selection_excludes": "Frozen RCPT",
        "selected_seed": int(ranking.iloc[0].seed),
        "selected_seed_strict_best": bool(ranking.iloc[0].strict_w2_best_external),
        "total_wall_seconds": time.perf_counter() - started,
    })
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(ranking.to_string(index=False))


if __name__ == "__main__":
    main()
