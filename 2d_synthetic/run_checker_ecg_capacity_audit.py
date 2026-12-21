"""Capacity audit for frozen ECG on the fixed best Checker schedule.

The protocol is frozen to the selected exact-endpoint schedule, N_fit=16,
N_deploy=10,000, 200 steps, and seed 260841.  ECG uses complete polynomial
scalar-potential bases through degrees 3 and 4 (9 and 14 gradient fields).
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

import ace_lib.ace_plus as ace_plus
from ace_lib.ace_plus import simulate_ace_plus
from ace_lib.metrics.export import compute_sample_based_metrics
from ace_lib.utils import set_seed
from ace_plus_eval_script import load_models, make_gamma_fns, make_problem_fns
from optimizer_agnostic_rcpt.checker_candidate_ensemble import CheckerCandidateDecision


SCHEDULE = ("default_linear", "1-t**2", "cos_t")
SEED = 260841
FIT_N = 16
DEPLOY_N = 10_000
STEPS = 200
RIDGE = 1e-4


def powers_2d(degree: int) -> tuple[tuple[int, int], ...]:
    return tuple(
        (p0, total - p0)
        for total in range(1, degree + 1)
        for p0 in range(total + 1)
    )


def potential_terms(x: torch.Tensor, powers: tuple[tuple[int, int], ...]):
    x = x.to(torch.float64)
    x0, x1 = x[:, 0], x[:, 1]
    values, gradients, laplacians = [], [], []
    for p0, p1 in powers:
        scale = float(math.factorial(p0) * math.factorial(p1))
        value = x0.pow(p0) * x1.pow(p1) / scale
        dx0 = torch.zeros_like(x0) if p0 == 0 else p0 * x0.pow(p0 - 1) * x1.pow(p1) / scale
        dx1 = torch.zeros_like(x1) if p1 == 0 else p1 * x0.pow(p0) * x1.pow(p1 - 1) / scale
        dxx = torch.zeros_like(x0) if p0 < 2 else p0 * (p0 - 1) * x0.pow(p0 - 2) * x1.pow(p1) / scale
        dyy = torch.zeros_like(x1) if p1 < 2 else p1 * (p1 - 1) * x0.pow(p0) * x1.pow(p1 - 2) / scale
        values.append(value)
        gradients.append(torch.stack([dx0, dx1], dim=1))
        laplacians.append(dxx + dyy)
    return torch.stack(values, dim=1), torch.stack(gradients, dim=1), torch.stack(laplacians, dim=1)


@dataclass(frozen=True)
class PolynomialECG:
    coefficients: torch.Tensor
    degree: int
    name: str = "ecg_polynomial"

    @property
    def powers(self):
        return powers_2d(self.degree)

    def field(self, x: torch.Tensor) -> torch.Tensor:
        _, gradients, _ = potential_terms(x, self.powers)
        return torch.einsum("nkd,k->nd", gradients, self.coefficients.to(x.device))

    def divergence(self, x: torch.Tensor) -> torch.Tensor:
        _, _, laplacians = potential_terms(x, self.powers)
        return laplacians @ self.coefficients.to(x.device)

    def contribution(self, x: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
        return self.divergence(x) + torch.sum(self.field(x) * score.to(torch.float64), dim=1)


def fit_polynomial_ecg(x: torch.Tensor, response: torch.Tensor, weights: torch.Tensor, degree: int) -> PolynomialECG:
    values, gradients, _ = potential_terms(x, powers_2d(degree))
    w = weights.reshape(-1).to(device=x.device, dtype=torch.float64)
    w = w / w.sum()
    g = response.reshape(-1).to(device=x.device, dtype=torch.float64)
    g = g - torch.sum(w * g)
    values = values - torch.sum(w[:, None] * values, dim=0, keepdim=True)
    gram = torch.einsum("n,nid,njd->ij", w, gradients, gradients)
    rhs = torch.sum(w[:, None] * g[:, None] * values, dim=0)
    matrix = gram + RIDGE * torch.eye(gram.shape[0], dtype=torch.float64, device=x.device)
    coefficients = torch.linalg.solve(matrix, rhs)
    if not torch.isfinite(coefficients).all():
        raise FloatingPointError("nonfinite ECG coefficients")
    return PolynomialECG(coefficients.detach(), degree)


def record_schedule(degree: int, problem: tuple, gamma, d_gamma, device: torch.device):
    recorded: list[PolynomialECG] = []
    original = ace_plus.select_checker_candidate

    def select(**kwargs):
        candidate = fit_polynomial_ecg(
            kwargs["fit_x"], kwargs["fit_response"], kwargs["fit_weights"], degree
        )
        recorded.append(PolynomialECG(candidate.coefficients.detach().cpu(), degree))
        return CheckerCandidateDecision(candidate, {
            "optimizer": f"ecg{len(candidate.powers)}", "method": "raw", "alpha": 1.0
        })

    ace_plus.select_checker_candidate = select
    try:
        set_seed(SEED + 10_000)
        x0 = torch.randn(FIT_N, 2, device=device)
        *base, = problem
        v_fn, s_fn, proj, emb, sigma, anchor = base
        _, _, _, _, _, diagnostics = simulate_ace_plus(
            x0=x0, v_fn_list=v_fn, s_fn_list=s_fn, gamma_list=gamma,
            proj_list=proj, emb_list=emb, sigma_fn=sigma, v_anchor=anchor,
            d_gamma_list=d_gamma, n_steps=STEPS, device=device, resample=True,
            ess_threshold=0.7, use_ace_plus=True, basis_degree=2, ridge=RIDGE,
            collect_diagnostics=True, progress=False, fit_fraction=1.0,
            correction_mode="resample", risk_controller="none",
            proposal_optimizer="ecg", candidate_method="raw",
        )
    finally:
        ace_plus.select_checker_candidate = original
    if len(recorded) != STEPS:
        raise RuntimeError(f"recorded {len(recorded)} candidates, expected {STEPS}")
    return recorded, diagnostics


def frozen_anchor(anchor, schedule: list[PolynomialECG]):
    def controlled(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        index = int(torch.clamp(torch.round(t.reshape(-1)[0] * STEPS), 0, STEPS - 1).item())
        return anchor(x, t) + schedule[index].field(x).to(x.dtype)
    return controlled


def systematic_readout(samples: torch.Tensor, logw: torch.Tensor) -> torch.Tensor:
    weights = torch.softmax(logw.detach().cpu().reshape(-1).to(torch.float64), dim=0)
    generator = torch.Generator().manual_seed(SEED + 40_000)
    offset = torch.rand((), generator=generator, dtype=torch.float64) / weights.numel()
    positions = offset + torch.arange(weights.numel(), dtype=torch.float64) / weights.numel()
    indices = torch.searchsorted(torch.cumsum(weights, 0), positions, right=False)
    return samples.detach().cpu()[indices.clamp_max(weights.numel() - 1)]


def main():
    out = ROOT / "results/checker_exact_schedule_ecg_capacity_n10000_20260922"
    (out / "terminal_samples").mkdir(parents=True, exist_ok=True)
    (out / "schedules").mkdir(exist_ok=True)
    (out / "step_diagnostics").mkdir(exist_ok=True)
    source = ROOT / "results/checker_exact_schedule_frozen_n10000_best_20260922"
    target = torch.from_numpy(np.load(source / "terminal_samples/target.npz")["samples"])
    metric_indices = np.load(source / "metric_indices.npy")
    device = torch.device("cuda:1")
    models = load_models(device, str(ROOT / "2d_synthetic/PretrainedToyModels"), list(SCHEDULE))
    problem = make_problem_fns(models, A_cond=1, B_cond=1)
    gamma, d_gamma = make_gamma_fns(30.0, 2.0, 1.0)
    v_fn, s_fn, proj, emb, sigma, anchor = problem
    rows = []
    for degree in (3, 4):
        started = time.perf_counter()
        schedule, fit_diagnostics = record_schedule(degree, problem, gamma, d_gamma, device)
        field_count = len(powers_2d(degree))
        torch.save({"degree": degree, "powers": powers_2d(degree),
                    "coefficients": torch.stack([v.coefficients for v in schedule])},
                   out / "schedules" / f"ecg_{field_count}_schedule.pt")
        set_seed(SEED + 20_000)
        x0 = torch.randn(DEPLOY_N, 2, device=device)
        set_seed(SEED + 30_000)
        terminal, logw, _, _, _, diagnostics = simulate_ace_plus(
            x0=x0, v_fn_list=v_fn, s_fn_list=s_fn, gamma_list=gamma,
            proj_list=proj, emb_list=emb, sigma_fn=sigma,
            v_anchor=frozen_anchor(anchor, schedule), d_gamma_list=d_gamma,
            n_steps=STEPS, device=device, resample=True, ess_threshold=0.7,
            use_ace_plus=False, basis_degree=2, ridge=RIDGE,
            collect_diagnostics=True, progress=False,
            fit_fraction=FIT_N / DEPLOY_N, correction_mode="resample",
            risk_controller="none",
        )
        samples = systematic_readout(terminal, logw)
        metric_samples = samples[metric_indices]
        metric_target = target[metric_indices]
        w1, w2, mmd, tv = compute_sample_based_metrics(
            metric_samples.to(torch.float32), metric_target.to(torch.float32)
        )
        frame = pd.DataFrame(diagnostics)
        row = {
            "seed": SEED, "method": f"Frozen ECG-{field_count}",
            "degree": degree, "field_count": field_count,
            "fit_particles": FIT_N, "deployment_particles": DEPLOY_N,
            "metric_particles": len(metric_indices), "steps": STEPS,
            "wall_seconds": time.perf_counter() - started,
            "resampling_count": int(frame.resampled.sum()),
            "final_unique_ancestors": int(frame.unique_ancestors.iloc[-1]),
            "min_ess_fraction": float(frame.ess_after_increment.min() / DEPLOY_N),
            "integrated_active_residual": float(np.sum(frame.var_selected * frame.dt)),
            "W1": float(w1), "W2": float(w2), "MMD": float(mmd), "TV": float(tv),
        }
        rows.append(row)
        np.savez_compressed(out / "terminal_samples" / f"frozen_ecg_{field_count}.npz",
                            samples=samples.numpy())
        frame.to_csv(out / "step_diagnostics" / f"frozen_ecg_{field_count}.csv", index=False)
        print(json.dumps(row), flush=True)
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    (out / "metadata.json").write_text(json.dumps({
        "schedule_combination": SCHEDULE, "seed": SEED, "fit_particles": FIT_N,
        "deployment_particles": DEPLOY_N, "metric_indices_source": str(source / "metric_indices.npy"),
        "basis": "all nonconstant 2D scalar monomials through degree d, factorial-normalized; fields are their gradients",
        "degrees": [3, 4], "field_counts": [9, 14], "ridge": RIDGE,
        "controller_refit_during_deployment": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
