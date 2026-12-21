"""ACE+ per-step instantaneous g_t variance minimization.

This module keeps the public surface close to ace_lib.ace.simulate_ace, but adds
an anchored linear-control class

    v_star(x,t) = v_anchor(x,t) + sum_k lambda_k phi_k(x)

and chooses lambda_k at each sampler step by the empirical weighted least-squares
lower-bound formula from the ACE+/FKC+ note. Includes optional Risk Calibration (PIVOT-RC).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rcpt.controller import (
    FixedShrinkage,
    HardSelector,
    NoCalibration,
    RCPTRiskCalibration,
    fit_weighted_vcg,
    weighted_deletion_loo_diagnostics,
)
from optimizer_agnostic_rcpt.checker_candidate_ensemble import select_checker_candidate

Tensor = torch.Tensor


@dataclass
class StepDiagnostics:
    step: int
    t: float
    ess_before: float
    ess_after_increment: float
    var_anchor: float
    var_selected: float
    floor: float
    removable: float
    r2: float
    lambda_norm: float
    max_abs_lambda: float
    resampled: int


def _as_column(x: Tensor, n: int, device: torch.device) -> Tensor:
    """Broadcast scalar/1D gamma outputs to [n, 1] on device."""
    if not torch.is_tensor(x):
        x = torch.tensor(float(x), device=device)
    x = x.to(device=device, dtype=torch.float32)
    if x.dim() == 0:
        return x.expand(n, 1)
    if x.dim() == 1:
        return x.view(-1, 1)
    return x


def _call_time_fn(fn_or_value, t: Tensor, n: int, device: torch.device) -> Tensor:
    if callable(fn_or_value):
        return _as_column(fn_or_value(t), n, device)
    return torch.full((n, 1), float(fn_or_value), device=device)


def divergence_exact(f: Callable[[Tensor, Tensor], Tensor], x: Tensor, t: Tensor) -> Tensor:
    """Exact divergence for low-dimensional 2D experiments."""
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        t_req = t.detach()
        y = f(x_req, t_req)
        if y.shape != x_req.shape:
            raise ValueError(f"divergence_exact expects f(x,t) shape {tuple(x_req.shape)}, got {tuple(y.shape)}")
        div = torch.zeros(x_req.shape[0], 1, device=x_req.device, dtype=x_req.dtype)
        for j in range(x_req.shape[1]):
            grad_j = torch.autograd.grad(
                y[:, j].sum(), x_req, create_graph=False, retain_graph=(j < x_req.shape[1] - 1)
            )[0][:, j:j+1]
            div = div + grad_j
        return div.detach()


def make_polynomial_powers(dim: int = 2, degree: int = 2, include_constant: bool = True) -> List[Tuple[int, ...]]:
    """All monomial powers for x in R^dim up to total degree."""
    if dim != 2:
        raise NotImplementedError("This helper currently targets the 2D synthetic experiment.")
    powers: List[Tuple[int, int]] = []
    start_deg = 0 if include_constant else 1
    for total in range(start_deg, degree + 1):
        for p0 in range(total + 1):
            p1 = total - p0
            powers.append((p0, p1))
    return powers


def polynomial_design_and_derivatives(x: Tensor, powers: Sequence[Tuple[int, int]]) -> Tuple[Tensor, Tensor, Tensor]:
    """Return P, dP/dx0, dP/dx1 for 2D monomials."""
    if x.shape[1] != 2:
        raise ValueError("Polynomial ACE+ basis expects x with shape [N, 2].")
    x0 = x[:, 0]
    x1 = x[:, 1]
    cols, dx0_cols, dx1_cols = [], [], []
    for p0, p1 in powers:
        # P
        col = (x0 ** p0) * (x1 ** p1)
        cols.append(col)
        # derivative wrt x0
        if p0 == 0:
            dx0_cols.append(torch.zeros_like(x0))
        else:
            dx0_cols.append(p0 * (x0 ** (p0 - 1)) * (x1 ** p1))
        # derivative wrt x1
        if p1 == 0:
            dx1_cols.append(torch.zeros_like(x1))
        else:
            dx1_cols.append(p1 * (x0 ** p0) * (x1 ** (p1 - 1)))
    return torch.stack(cols, dim=1), torch.stack(dx0_cols, dim=1), torch.stack(dx1_cols, dim=1)


def polynomial_features_for_gt(x: Tensor, s_star: Tensor, degree: int = 2) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Build A matrix for phi_{component,monomial} vector-field basis."""
    powers = make_polynomial_powers(dim=x.shape[1], degree=degree, include_constant=True)
    P, dPdx0, dPdx1 = polynomial_design_and_derivatives(x, powers)
    a0 = dPdx0 + P * s_star[:, 0:1]
    a1 = dPdx1 + P * s_star[:, 1:2]
    A = torch.cat([a0, a1], dim=1)
    aux = {"P": P, "dPdx0": dPdx0, "dPdx1": dPdx1, "powers": powers}
    return A, aux


def polynomial_delta_velocity(x: Tensor, lamb: Tensor, degree: int = 2, aux: Optional[Dict[str, Tensor]] = None) -> Tensor:
    powers = make_polynomial_powers(dim=x.shape[1], degree=degree, include_constant=True)
    n_mono = len(powers)
    if aux is None or "P" not in aux:
        P, _, _ = polynomial_design_and_derivatives(x, powers)
    else:
        P = aux["P"]
    lam0 = lamb[:n_mono].view(n_mono, 1)
    lam1 = lamb[n_mono:].view(n_mono, 1)
    v0 = P @ lam0
    v1 = P @ lam1
    return torch.cat([v0, v1], dim=1)


def weighted_mean(x: Tensor, w: Tensor) -> Tensor:
    w = w / torch.clamp(w.sum(), min=1e-12)
    return torch.sum(w * x, dim=0, keepdim=True)


def weighted_var(x: Tensor, w: Tensor, eps: float = 0.0) -> Tensor:
    w = w / torch.clamp(w.sum(), min=1e-12)
    xc = x - weighted_mean(x, w)
    return torch.sum(w * xc * xc) + eps


def normalized_subset_weights(
    log_weights: Tensor, indices: Tensor
) -> Tensor:
    """Normalize a particle subset stably from log weights.

    Slicing globally normalized float32 weights can produce an all-zero subset
    when essentially all global mass lies outside a small fitting split.  A
    subset softmax represents the same conditional relative weights without
    that underflow.
    """
    subset = log_weights.reshape(-1)[indices].to(torch.float64)
    if not torch.isfinite(subset).all():
        raise FloatingPointError("subset log weights must be finite")
    return torch.softmax(subset, dim=0).reshape(-1, 1)


def weighted_loo_noise_variance(
    features: Tensor,
    response: Tensor,
    weights: Tensor,
    ridge: float,
) -> Tensor:
    """Compatibility wrapper for the shared exact deletion-LOO estimator."""
    noise, _ = weighted_deletion_loo_diagnostics(
        features, response, weights, ridge=ridge
    )
    return noise


def incremental_condition_number(logw: Tensor, increment: Tensor) -> Tensor:
    """Empirical E[W^2] / E[W]^2 for one incremental correction."""
    return torch.exp(incremental_log_condition_number(logw, increment))


def incremental_log_condition_number(logw: Tensor, increment: Tensor) -> Tensor:
    """Log empirical condition number, retained for numerical diagnostics."""
    normalized = torch.log_softmax(logw.reshape(-1), dim=0)
    increment = increment.reshape(-1)
    log_kappa = torch.logsumexp(normalized + 2.0 * increment, dim=0)
    log_kappa = log_kappa - 2.0 * torch.logsumexp(normalized + increment, dim=0)
    return log_kappa


def solve_instantaneous_wls(A: Tensor, response: Tensor, w: Tensor, ridge: float = 1e-4) -> Dict[str, Tensor]:
    """Solve min_{lambda,c} sum_j w_j (A_j lambda + response_j - c)^2."""
    output_dtype = A.dtype
    if response.dim() == 1:
        response = response[:, None]
    A = A.to(torch.float64)
    response = response.to(torch.float64)
    w = w.to(torch.float64)
    w = w / torch.clamp(w.sum(), min=1e-12)
    A_bar = weighted_mean(A, w)
    r_bar = weighted_mean(response, w)
    Ac = A - A_bar
    rc = response - r_bar
    C = Ac.T @ (w * Ac)
    d = (Ac.T @ (w * rc)).squeeze(-1)
    e = torch.sum(w * rc * rc)
    eye = torch.eye(C.shape[0], device=C.device, dtype=C.dtype)
    C_reg = C + ridge * eye
    try:
        sol = torch.linalg.solve(C_reg, d)
    except RuntimeError:
        sol = torch.linalg.pinv(C_reg) @ d
    lamb = -sol
    removable = torch.dot(d, sol)
    floor = torch.clamp(e - removable, min=0.0)
    r2 = torch.clamp(removable / torch.clamp(e, min=1e-12), min=0.0, max=1.0)
    selected = response + A @ lamb.view(-1, 1)
    selected_var = weighted_var(selected, w)
    singular_values = torch.linalg.svdvals(torch.sqrt(w) * Ac)
    eigenvalues = singular_values.square()
    if ridge > 0:
        effective_rank = torch.sum(eigenvalues / (eigenvalues + ridge))
    else:
        effective_rank = torch.linalg.matrix_rank(torch.sqrt(w) * Ac).to(dtype=C.dtype)
    matrix_rank = torch.linalg.matrix_rank(torch.sqrt(w) * Ac)
    return {
        "lambda": lamb.to(output_dtype).detach(),
        "C": C.detach(),
        "d": d.detach(),
        "var_response": e.detach(),
        "floor": floor.detach(),
        "removable": removable.detach(),
        "r2": r2.detach(),
        "selected_var": selected_var.detach(),
        "effective_rank": effective_rank.detach(),
        "matrix_rank": matrix_rank.detach(),
    }


def _initial_log_q_list(x: Tensor, proj_list: Sequence[Callable[[Tensor], Tensor]]) -> List[Tensor]:
    log_q_i_list = []
    for proj in proj_list:
        xp = proj(x)
        d_i = xp.shape[-1]
        log_norm_const = -0.5 * d_i * math.log(2.0 * math.pi)
        log_exp = -0.5 * torch.sum(xp ** 2, dim=-1, keepdim=True)
        log_q_i_list.append(log_norm_const + log_exp)
    return log_q_i_list


def _compute_model_terms(
    x: Tensor,
    t: Tensor,
    v_fn_list: Sequence[Callable[[Tensor, Tensor], Tensor]],
    s_fn_list: Sequence[Callable[[Tensor, Tensor], Tensor]],
    proj_list: Sequence[Callable[[Tensor], Tensor]],
    emb_list: Sequence[Callable[[Tensor], Tensor]],
) -> Tuple[List[Tensor], List[Tensor], List[Tensor]]:
    v_tilde_list: List[Tensor] = []
    s_tilde_list: List[Tensor] = []
    div_v_tilde_list: List[Tensor] = []
    n_terms = len(v_fn_list)
    with torch.no_grad():
        for i in range(n_terms):
            v_tilde_list.append(emb_list[i](v_fn_list[i](proj_list[i](x), t)).detach())
            s_tilde_list.append(emb_list[i](s_fn_list[i](proj_list[i](x), t)).detach())
    for i in range(n_terms):
        def f_i(_x: Tensor, _t: Tensor, i=i) -> Tensor:
            return emb_list[i](v_fn_list[i](proj_list[i](_x), _t))
        div_v_tilde_list.append(divergence_exact(f_i, x, t))
    return v_tilde_list, s_tilde_list, div_v_tilde_list


def simulate_ace_plus(
    x0: Tensor,
    v_fn_list: Sequence[Callable[[Tensor, Tensor], Tensor]],
    s_fn_list: Sequence[Callable[[Tensor, Tensor], Tensor]],
    gamma_list: Sequence[Callable[[Tensor], Tensor]],
    proj_list: Sequence[Callable[[Tensor], Tensor]],
    emb_list: Sequence[Callable[[Tensor], Tensor]],
    sigma_fn: Callable[[Tensor], Tensor],
    v_anchor: Callable[[Tensor, Tensor], Tensor],
    d_gamma_list: Optional[Sequence[Callable[[Tensor], Tensor]]] = None,
    t0: float = 0.0,
    t1: float = 1.0,
    n_steps: int = 1000,
    device: str | torch.device = "cuda",
    resample: bool = True,
    ess_threshold: float = 0.7,
    use_ace_plus: bool = True,
    basis_degree: int = 2,
    ridge: float = 1e-4,
    lambda_clip: Optional[float] = None,
    t_max: float = 0.85,
    t_min: float = 0.00,
    t_list: Optional[Iterable[float]] = None,
    collect_diagnostics: bool = True,
    progress: bool = True,
    fit_fraction: float = 1.0,
    split_seed: int = 1729,
    diagnostic_callback: Optional[Callable[[int, float, Tensor, Tensor, Tensor], None]] = None,
    correction_mode: Optional[str] = None,
    time_grid: Optional[Sequence[float] | Tensor] = None,
    correction_stop_time: Optional[float] = None,
    risk_calibration: bool = False,
    risk_controller: Optional[str] = None,
    fixed_alpha: Optional[float] = None,
    rcpt_loo_method: str = "deletion",
    calibration_particles: int = 0,
    proposal_optimizer: str = "vcg",
    candidate_method: Optional[str] = None,
    stack_regularization: float = 0.1,
    regularized_direct_strength: float = 1.0,
    candidate_callback: Optional[Callable[[int, float, object], None]] = None,
) -> Tuple[Tensor, Tensor, List[Tensor], List[Tensor], List[int], List[Dict[str, float]]]:
    """Simulate ACE or ACE+ and return diagnostics."""
    device = torch.device(device)
    if correction_mode is None:
        correction_mode = "resample" if resample else "weights"
    correction_mode = correction_mode.lower()
    if correction_mode not in {"none", "weights", "resample"}:
        raise ValueError("correction_mode must be one of: none, weights, resample.")
    if correction_stop_time is not None:
        if correction_mode != "resample":
            raise ValueError("correction_stop_time currently requires correction_mode='resample'.")
        if not t0 <= correction_stop_time <= t1:
            raise ValueError("correction_stop_time must lie in [t0, t1].")
    apply_correction = correction_mode != "none"
    if risk_controller is None:
        risk_controller = "rcpt" if risk_calibration else "none"
    risk_controller = risk_controller.lower()
    if risk_controller not in {"none", "rcpt", "fixed", "hard_selector", "split_calibration"}:
        raise ValueError(
            "risk_controller must be one of: none, rcpt, fixed, "
            "hard_selector, split_calibration."
        )
    if risk_controller == "fixed" and fixed_alpha is None:
        raise ValueError("fixed risk controller requires fixed_alpha.")
    if rcpt_loo_method not in {"deletion", "leverage"}:
        raise ValueError("rcpt_loo_method must be 'deletion' or 'leverage'.")
    proposal_optimizer = proposal_optimizer.lower()
    if proposal_optimizer not in {"vcg", "ecg", "svgd"}:
        raise ValueError("proposal_optimizer must be vcg, ecg, or svgd")
    if candidate_method is not None:
        candidate_method = candidate_method.lower()
        valid_candidate_methods = {
            "raw", "structured_rcpt", "direct_loo_scalar",
            "regularized_direct_scalar", "split_scalar",
            "jackknife_uniform", "jackknife_inverse_risk", "convex_stack",
            "convex_stack_regularized",
        }
        if candidate_method not in valid_candidate_methods:
            raise ValueError(f"unknown candidate_method: {candidate_method}")
        if candidate_method == "structured_rcpt" and proposal_optimizer != "vcg":
            raise ValueError("structured RCPT is VCG-only")
    do_resampling = resample and correction_mode == "resample"
    x = x0.clone().to(device)
    bs, dim = x.shape

    if dim != 2:
        raise ValueError("simulate_ace_plus currently implements the 2D polynomial basis only.")
    if not 0.0 < fit_fraction <= 1.0:
        raise ValueError("fit_fraction must lie in (0, 1].")
    fit_n = bs if fit_fraction == 1.0 else max(2, min(bs - 2, int(round(bs * fit_fraction))))
    split_generator = torch.Generator(device="cpu").manual_seed(int(split_seed))
    permutation = torch.randperm(bs, generator=split_generator)
    fit_indices = permutation[:fit_n].to(device)
    calibration_particles = int(calibration_particles)
    if calibration_particles < 0:
        raise ValueError("calibration_particles must be nonnegative")
    calibration_candidate_methods = {
        "split_scalar", "jackknife_uniform", "jackknife_inverse_risk",
        "convex_stack", "convex_stack_regularized",
    }
    needs_calibration = (
        risk_controller == "split_calibration"
        or candidate_method in calibration_candidate_methods
    )
    if needs_calibration:
        if calibration_particles < 2:
            raise ValueError("split_calibration requires at least two calibration particles")
        if fit_n + calibration_particles > bs - 2:
            raise ValueError(
                "split_calibration requires at least two states beyond fit and calibration"
            )
        calibration_indices = permutation[
            fit_n : fit_n + calibration_particles
        ].to(device)
        holdout_indices = permutation[fit_n + calibration_particles :].to(device)
    else:
        calibration_indices = permutation.new_empty(0).to(device)
        holdout_indices = permutation[fit_n:].to(device)

    if time_grid is None:
        times = torch.linspace(t0, t1, n_steps + 1, device=device, dtype=x.dtype)
    else:
        times = torch.as_tensor(time_grid, device=device, dtype=x.dtype).reshape(-1)
        if times.numel() != n_steps + 1:
            raise ValueError(
                f"time_grid must contain n_steps + 1 = {n_steps + 1} entries, "
                f"got {times.numel()}."
            )
        if not torch.all(times[1:] > times[:-1]):
            raise ValueError("time_grid must be strictly increasing.")
        endpoint_tolerance = 10.0 * torch.finfo(times.dtype).eps
        if abs(float(times[0].item()) - t0) > endpoint_tolerance or abs(float(times[-1].item()) - t1) > endpoint_tolerance:
            raise ValueError(f"time_grid endpoints must equal t0={t0} and t1={t1}.")
    step_sizes = times[1:] - times[:-1]

    # Log weights are bookkeeping variables, not model inputs.  Keeping them
    # in float64 and recentering after every exact-correction update is
    # mathematically invariant but prevents avoidable float32 accumulation
    # overflow in difficult low-overlap paths.
    logw = torch.zeros(bs, 1, device=device, dtype=torch.float64)

    if d_gamma_list is None:
        d_gamma_list = [lambda t: torch.zeros_like(t) for _ in gamma_list]

    log_q_i_list = _initial_log_q_list(x, proj_list)

    logw_history: List[Tensor] = []
    sample_history: List[Tensor] = []
    resample_history: List[int] = []
    diagnostics: List[Dict[str, float]] = []
    gate_resampled = False
    ancestry = torch.arange(bs, device=device)

    iterator = range(n_steps)
    if progress:
        iterator = tqdm(iterator, desc="ACE+" if use_ace_plus else "ACE")

    if t_list is not None:
        t_set = set(float(v) for v in t_list)
    else:
        t_set = None

    for it in iterator:
        t = times[it].expand(bs, 1)
        dt = step_sizes[it]
        sqrt_dt = torch.sqrt(dt)
        current_time = float(times[it].item())
        next_time = float(times[it + 1].item())
        pre_gate_resampled = False
        if (
            correction_stop_time is not None
            and not gate_resampled
            and current_time >= correction_stop_time
            and correction_stop_time < t1
        ):
            gate_weights = F.softmax(logw.squeeze(-1), dim=0)
            gate_indices = torch.multinomial(gate_weights, bs, replacement=True)
            x = x[gate_indices].detach()
            ancestry = ancestry[gate_indices]
            log_q_i_list = [log_q[gate_indices].detach() for log_q in log_q_i_list]
            logw = torch.zeros_like(logw)
            resample_history.append(it)
            gate_resampled = True
            pre_gate_resampled = True
        correction_active = apply_correction and (
            correction_stop_time is None or current_time < correction_stop_time
        )
        correction_switch = bool(
            correction_active
            and correction_stop_time is not None
            and correction_stop_time < t1
            and next_time >= correction_stop_time
        )

        with torch.no_grad():
            fit_logw = logw if correction_active else torch.zeros_like(logw)
            w_before = F.softmax(fit_logw.squeeze(-1), dim=0).view(bs, 1)
            fit_weights = normalized_subset_weights(fit_logw, fit_indices)
            holdout_weights = (
                normalized_subset_weights(fit_logw, holdout_indices)
                if holdout_indices.numel()
                else None
            )
            calibration_weights = (
                normalized_subset_weights(fit_logw, calibration_indices)
                if calibration_indices.numel()
                else None
            )
            ess_before = (1.0 / torch.sum(w_before.squeeze(-1) ** 2)).item()

        gamma_t_vals = [_call_time_fn(g, t, bs, device) for g in gamma_list]
        d_gamma_t_vals = [_call_time_fn(dg, t, bs, device) for dg in d_gamma_list]

        v_tilde_list, s_tilde_list, div_v_tilde_list = _compute_model_terms(
            x, t, v_fn_list, s_fn_list, proj_list, emb_list
        )

        div_anchor = divergence_exact(v_anchor, x, t)

        sigma_t_for_check = sigma_fn(t)
        sigma_abs_max = float(torch.max(torch.abs(sigma_t_for_check.detach())).item())

        if sigma_abs_max > 0.0:
            div_s_tilde_list = []
            for i in range(len(gamma_t_vals)):
                def score_field(z: Tensor, tau: Tensor, i: int = i) -> Tensor:
                    return emb_list[i](s_fn_list[i](proj_list[i](z), tau))

                div_s_tilde_list.append(divergence_exact(score_field, x, t))
        else:
            div_s_tilde_list = [torch.zeros_like(div_v_tilde_list[i]) for i in range(len(gamma_t_vals))]

        with torch.no_grad():
            s_star = sum(
                gamma_t_vals[i] * s_tilde_list[i]
                for i in range(len(gamma_t_vals))
            )

            b_theory = sum(
                d_gamma_t_vals[i] * log_q_i_list[i]
                for i in range(len(gamma_t_vals))
            )

            for i in range(len(gamma_t_vals)):
                b_theory = b_theory - gamma_t_vals[i] * (
                    div_v_tilde_list[i]
                    + torch.sum(v_tilde_list[i] * s_tilde_list[i], dim=1, keepdim=True)
                )

            v_anchor_t = v_anchor(x, t).detach()

            g_anchor = (
                div_anchor
                + torch.sum(v_anchor_t * s_star, dim=1, keepdim=True)
                + b_theory
            )

            A, aux = polynomial_features_for_gt(x, s_star, degree=basis_degree)
            if diagnostic_callback is not None:
                diagnostic_callback(
                    it,
                    float(times[it].item()),
                    A.detach(),
                    g_anchor.detach(),
                    w_before.detach(),
                )
            fit = fit_weighted_vcg(
                A[fit_indices],
                g_anchor[fit_indices],
                fit_weights,
                ridge=ridge,
            )
            if risk_controller == "rcpt":
                controller = RCPTRiskCalibration(ridge=ridge, loo_method=rcpt_loo_method)
            elif risk_controller == "fixed":
                controller = FixedShrinkage(float(fixed_alpha))
            elif risk_controller == "hard_selector":
                controller = HardSelector(ridge=ridge)
            elif risk_controller == "split_calibration":
                assert calibration_weights is not None
                calibration_weights64 = calibration_weights.to(torch.float64)
                calibration_response = g_anchor[calibration_indices].to(torch.float64)
                calibration_direction = (
                    A[calibration_indices].to(torch.float64)
                    @ fit.coefficients.reshape(-1, 1)
                )
                response_centered = calibration_response - torch.sum(
                    calibration_weights64 * calibration_response
                )
                direction_centered = calibration_direction - torch.sum(
                    calibration_weights64 * calibration_direction
                )
                numerator = -torch.sum(
                    calibration_weights64 * response_centered * direction_centered
                )
                denominator = torch.sum(
                    calibration_weights64 * direction_centered.square()
                )
                raw_alpha = numerator / denominator.clamp_min(1e-18)
                if not torch.isfinite(raw_alpha):
                    raw_alpha = g_anchor.new_zeros(())
                controller = FixedShrinkage(
                    float(torch.clamp(raw_alpha, 0.0, 1.0).item())
                )
            else:
                controller = NoCalibration()
            decision = controller.apply(fit, coefficient_clip=lambda_clip)
            lamb = decision.coefficients.to(A.dtype)

            generic_diagnostics = None
            if candidate_method is not None:
                selection = select_checker_candidate(
                    optimizer=proposal_optimizer,
                    method=candidate_method,
                    fit_x=x[fit_indices],
                    fit_score=s_star[fit_indices],
                    fit_response=g_anchor[fit_indices].reshape(-1),
                    fit_weights=fit_weights.reshape(-1),
                    calibration_x=(x[calibration_indices] if calibration_indices.numel() else None),
                    calibration_score=(s_star[calibration_indices] if calibration_indices.numel() else None),
                    calibration_response=(g_anchor[calibration_indices].reshape(-1) if calibration_indices.numel() else None),
                    calibration_weights=(calibration_weights.reshape(-1) if calibration_weights is not None else None),
                    ridge=ridge,
                    stack_regularization=stack_regularization,
                    regularized_direct_strength=regularized_direct_strength,
                )
                if candidate_callback is not None:
                    candidate_callback(it, current_time, selection.candidate)
                generic_diagnostics = selection.diagnostics
                delta_v = selection.candidate.field(x).to(x.dtype)
                candidate_contribution = selection.candidate.contribution(x, s_star).reshape(-1, 1).to(g_anchor.dtype)
                if use_ace_plus:
                    v_selected = v_anchor_t + delta_v
                    g_selected = g_anchor + candidate_contribution
                else:
                    v_selected = v_anchor_t
                    g_selected = g_anchor
            else:
                delta_v = polynomial_delta_velocity(x, lamb, degree=basis_degree, aux=aux)
                if use_ace_plus:
                    v_selected = v_anchor_t + delta_v
                    g_selected = g_anchor + A @ lamb.view(-1, 1)
                else:
                    v_selected = v_anchor_t
                    g_selected = g_anchor

            var_selected = weighted_var(g_selected, w_before)
            fit_var_selected = weighted_var(
                g_selected[fit_indices],
                fit_weights,
            )
            if holdout_indices.numel():
                assert holdout_weights is not None
                holdout_var_anchor = weighted_var(
                    g_anchor[holdout_indices],
                    holdout_weights,
                )
                holdout_var_selected = weighted_var(
                    g_selected[holdout_indices],
                    holdout_weights,
                )
            else:
                holdout_var_anchor = g_anchor.new_tensor(float("nan"))
                holdout_var_selected = g_anchor.new_tensor(float("nan"))

            increment_anchor = g_anchor * dt
            increment_selected = g_selected * dt
            log_condition_anchor = incremental_log_condition_number(fit_logw, increment_anchor)
            log_condition_selected = incremental_log_condition_number(fit_logw, increment_selected)
            condition_anchor = torch.exp(log_condition_anchor)
            condition_selected = torch.exp(log_condition_selected)
            shadow_logw = (
                fit_logw + increment_selected.to(dtype=fit_logw.dtype)
            ).detach()
            if correction_active:
                if not torch.isfinite(shadow_logw).all():
                    raise FloatingPointError(
                        "incremental correction produced nonfinite log weights"
                    )
                shadow_logw = shadow_logw - torch.max(shadow_logw)
            shadow_w_after = F.softmax(shadow_logw.squeeze(-1), dim=0).view(bs, 1)
            shadow_ess_after = (1.0 / torch.sum(shadow_w_after.squeeze(-1) ** 2)).item()
            if correction_active:
                logw = shadow_logw
            else:
                logw = torch.zeros_like(logw)

            w_after = F.softmax(logw.squeeze(-1), dim=0).view(bs, 1)
            ess_after = (1.0 / torch.sum(w_after.squeeze(-1) ** 2)).item()

            sigma_t = sigma_fn(t)
            xi = torch.randn_like(x)
            dW = sqrt_dt * xi

            drift_t = v_selected + 0.5 * sigma_t ** 2 * s_star
            x_next = (x + drift_t * dt + sigma_t * dW).detach()

            for i in range(len(gamma_t_vals)):
                ode_part = (
                    -div_v_tilde_list[i]
                    + torch.sum(
                        (v_selected - v_tilde_list[i]) * s_tilde_list[i],
                        dim=1,
                        keepdim=True,
                    )
                )

                ito_drift = 0.5 * sigma_t ** 2 * (
                    torch.sum(s_star * s_tilde_list[i], dim=1, keepdim=True)
                    + div_s_tilde_list[i]
                )

                ito_noise = sigma_t * torch.sum(
                    s_tilde_list[i] * dW,
                    dim=1,
                    keepdim=True,
                )

                log_q_i_list[i] = (
                    log_q_i_list[i]
                    + (ode_part + ito_drift) * dt
                    + ito_noise
                ).detach()

            resampled = int(pre_gate_resampled)
            do_resample = False

            if do_resampling and correction_active:
                if t_set is None:
                    if current_time < t_max and current_time > t_min:
                        do_resample = ess_after < ess_threshold * bs or it == n_steps - 5
                else:
                    do_resample = (float(it) / float(n_steps)) in t_set
                do_resample = do_resample or correction_switch

                if do_resample:
                    resampled = 1
                    resample_history.append(it)

                    idx = torch.multinomial(
                        w_after.squeeze(-1),
                        bs,
                        replacement=True,
                    )

                    x = x_next[idx].detach()
                    ancestry = ancestry[idx]
                    logw = torch.zeros_like(logw)
                    log_q_i_list = [log_q[idx].detach() for log_q in log_q_i_list]
                    if correction_switch:
                        gate_resampled = True
                else:
                    x = x_next
            else:
                x = x_next

            if collect_diagnostics:
                diagnostics.append({
                    "step": it,
                    "t": float(times[it].item()),
                    "time": float(times[it].item()),
                    "dt": float(dt.item()),
                    "ess_before": ess_before,
                    "ess_after_increment": ess_after,
                    "particle_ess": ess_after,
                    "shadow_ess_after_increment": shadow_ess_after,
                    "condition_number_anchor": float(condition_anchor.item()),
                    "condition_number_selected": float(condition_selected.item()),
                    "condition_number_excess": float((condition_selected - 1.0).item()),
                    "log_condition_number_anchor": float(log_condition_anchor.item()),
                    "log_condition_number_selected": float(log_condition_selected.item()),
                    "population_ess_fraction_anchor": float(torch.reciprocal(condition_anchor).item()),
                    "population_ess_fraction_selected": float(torch.reciprocal(condition_selected).item()),
                    "correction_mode": correction_mode,
                    "correction_active": int(correction_active),
                    "correction_switch": int(correction_switch),
                    "correction_stop_time": (
                        float(correction_stop_time)
                        if correction_stop_time is not None
                        else float("nan")
                    ),
                    "anchor_residual": float(decision.anchor_residual.item()),
                    "selected_training_residual": float(fit_var_selected.item()),
                    "loo_residual": (float(generic_diagnostics.get("loss_selected", float("nan"))) if generic_diagnostics is not None else float(decision.loo_residual.item())),
                    "H_hat": (float(generic_diagnostics.get("H_hat", float("nan"))) if generic_diagnostics is not None else float(decision.H_hat.item())),
                    "P_hat": (float(generic_diagnostics.get("P_hat", float("nan"))) if generic_diagnostics is not None else float(decision.P_hat.item())),
                    "alpha": (float(generic_diagnostics.get("alpha", float("nan"))) if generic_diagnostics is not None else float(decision.alpha.item())),
                    "regression_effective_count": float(decision.regression_effective_count.item()),
                    "max_leverage": float(decision.max_leverage.item()),
                    "clip_event": int(decision.clip_event),
                    "fallback_event": int(decision.fallback_event),
                    "risk_controller": (candidate_method or risk_controller),
                    "proposal_optimizer": proposal_optimizer,
                    "candidate_method": (candidate_method or "legacy"),
                    "candidate_calibration_risk": (float(generic_diagnostics.get("calibration_risk", float("nan"))) if generic_diagnostics is not None else float("nan")),
                    "candidate_anchor_weight": (float(generic_diagnostics.get("anchor_weight", float("nan"))) if generic_diagnostics is not None else float("nan")),
                    "candidate_full_weight": (float(generic_diagnostics.get("full_weight", float("nan"))) if generic_diagnostics is not None else float("nan")),
                    "candidate_max_weight": (float(generic_diagnostics.get("max_weight", float("nan"))) if generic_diagnostics is not None else float("nan")),
                    "loo_method": decision.loo_method,
                    "var_anchor": float(decision.anchor_residual.item()),
                    "var_selected": float(var_selected.item()),
                    "fit_var_selected": float(fit_var_selected.item()),
                    "holdout_var_anchor": float(holdout_var_anchor.item()),
                    "holdout_var_selected": float(holdout_var_selected.item()),
                    "floor": float(fit_var_selected.item()),
                    "removable": float(torch.clamp(fit.anchor_residual - fit_var_selected, min=0).item()),
                    "r2": float((torch.clamp(fit.anchor_residual - fit_var_selected, min=0) / fit.anchor_residual.clamp_min(1e-12)).item()),
                    "lambda_norm": (float(torch.linalg.vector_norm(lamb).item()) if generic_diagnostics is None else float("nan")),
                    "coefficient_norm": (float(torch.linalg.vector_norm(lamb).item()) if generic_diagnostics is None else float("nan")),
                    "velocity_update_rms": float(torch.sqrt(torch.mean(delta_v.square())).item()),
                    "max_abs_lambda": (float(torch.max(torch.abs(lamb)).item()) if generic_diagnostics is None else float("nan")),
                    "effective_rank": (float(decision.effective_rank.item()) if proposal_optimizer == "vcg" else float("nan")),
                    "matrix_rank": (int(torch.linalg.matrix_rank(fit.centered_features).item()) if proposal_optimizer == "vcg" else -1),
                    "fit_n": int(fit_indices.numel()),
                    "calibration_n": int(calibration_indices.numel()),
                    "holdout_n": int(holdout_indices.numel()),
                    "resampled": resampled,
                    "resampling_event": resampled,
                    "unique_ancestors": int(torch.unique(ancestry).numel()),
                })

            logw_history.append(logw.detach().cpu())
            sample_history.append(x.detach().cpu())

    return x, logw, logw_history, sample_history, resample_history, diagnostics


# """ACE+ per-step instantaneous g_t variance minimization.

# This module keeps the public surface close to ace_lib.ace.simulate_ace, but adds
# an anchored linear-control class

#     v_star(x,t) = v_anchor(x,t) + sum_k lambda_k phi_k(x)

# and chooses lambda_k at each sampler step by the empirical weighted least-squares
# lower-bound formula from the ACE+/FKC+ note.

# For the anchored class, write

#     g_t(lambda) = g_anchor,t + a_t(x)^T lambda,
#     a_k,t(x) = div phi_k(x) + phi_k(x) dot s_star,t(x).

# The stepwise optimum is

#     lambda_hat = -(C_hat + ridge I)^(-1) d_hat,

# where C_hat = Cov_w(a,a), d_hat = Cov_w(a,g_anchor). The empirical within-class
# floor is Var_w(g_anchor) - d_hat^T (C_hat + ridge I)^(-1) d_hat.
# """

# from __future__ import annotations

# import math
# from dataclasses import dataclass
# from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# import numpy as np
# import torch
# import torch.nn.functional as F
# from tqdm import tqdm

# Tensor = torch.Tensor


# @dataclass
# class StepDiagnostics:
#     step: int
#     t: float
#     ess_before: float
#     ess_after_increment: float
#     var_anchor: float
#     var_selected: float
#     floor: float
#     removable: float
#     r2: float
#     lambda_norm: float
#     max_abs_lambda: float
#     resampled: int


# def _as_column(x: Tensor, n: int, device: torch.device) -> Tensor:
#     """Broadcast scalar/1D gamma outputs to [n, 1] on device."""
#     if not torch.is_tensor(x):
#         x = torch.tensor(float(x), device=device)
#     x = x.to(device=device, dtype=torch.float32)
#     if x.dim() == 0:
#         return x.expand(n, 1)
#     if x.dim() == 1:
#         return x.view(-1, 1)
#     return x


# def _call_time_fn(fn_or_value, t: Tensor, n: int, device: torch.device) -> Tensor:
#     if callable(fn_or_value):
#         return _as_column(fn_or_value(t), n, device)
#     return torch.full((n, 1), float(fn_or_value), device=device)


# def divergence_exact(f: Callable[[Tensor, Tensor], Tensor], x: Tensor, t: Tensor) -> Tensor:
#     """Exact divergence for low-dimensional 2D experiments.

#     Computes sum_j d f_j / d x_j. This is deterministic and usually preferable
#     to a Hutchinson estimate in the 2D synthetic experiment.
#     """
#     with torch.enable_grad():
#         x_req = x.detach().requires_grad_(True)
#         t_req = t.detach()
#         y = f(x_req, t_req)
#         if y.shape != x_req.shape:
#             raise ValueError(f"divergence_exact expects f(x,t) shape {tuple(x_req.shape)}, got {tuple(y.shape)}")
#         div = torch.zeros(x_req.shape[0], 1, device=x_req.device, dtype=x_req.dtype)
#         for j in range(x_req.shape[1]):
#             grad_j = torch.autograd.grad(
#                 y[:, j].sum(), x_req, create_graph=False, retain_graph=(j < x_req.shape[1] - 1)
#             )[0][:, j:j+1]
#             div = div + grad_j
#         return div.detach()


# def make_polynomial_powers(dim: int = 2, degree: int = 2, include_constant: bool = True) -> List[Tuple[int, ...]]:
#     """All monomial powers for x in R^dim up to total degree."""
#     if dim != 2:
#         raise NotImplementedError("This helper currently targets the 2D synthetic experiment.")
#     powers: List[Tuple[int, int]] = []
#     start_deg = 0 if include_constant else 1
#     for total in range(start_deg, degree + 1):
#         for p0 in range(total + 1):
#             p1 = total - p0
#             powers.append((p0, p1))
#     return powers


# def polynomial_design_and_derivatives(x: Tensor, powers: Sequence[Tuple[int, int]]) -> Tuple[Tensor, Tensor, Tensor]:
#     """Return P, dP/dx0, dP/dx1 for 2D monomials.

#     P[:, k] = x0^p0 x1^p1.
#     """
#     if x.shape[1] != 2:
#         raise ValueError("Polynomial ACE+ basis expects x with shape [N, 2].")
#     x0 = x[:, 0]
#     x1 = x[:, 1]
#     cols, dx0_cols, dx1_cols = [], [], []
#     for p0, p1 in powers:
#         # P
#         col = (x0 ** p0) * (x1 ** p1)
#         cols.append(col)
#         # derivative wrt x0
#         if p0 == 0:
#             dx0_cols.append(torch.zeros_like(x0))
#         else:
#             dx0_cols.append(p0 * (x0 ** (p0 - 1)) * (x1 ** p1))
#         # derivative wrt x1
#         if p1 == 0:
#             dx1_cols.append(torch.zeros_like(x1))
#         else:
#             dx1_cols.append(p1 * (x0 ** p0) * (x1 ** (p1 - 1)))
#     return torch.stack(cols, dim=1), torch.stack(dx0_cols, dim=1), torch.stack(dx1_cols, dim=1)


# def polynomial_features_for_gt(x: Tensor, s_star: Tensor, degree: int = 2) -> Tuple[Tensor, Dict[str, Tensor]]:
#     """Build A matrix for phi_{component,monomial} vector-field basis.

#     Basis ordering is component 0 monomials, then component 1 monomials.
#     For phi = monomial(x) e_j, a = div(phi) + phi dot s_star = d_j monomial + monomial * s_star_j.
#     """
#     powers = make_polynomial_powers(dim=x.shape[1], degree=degree, include_constant=True)
#     P, dPdx0, dPdx1 = polynomial_design_and_derivatives(x, powers)
#     a0 = dPdx0 + P * s_star[:, 0:1]
#     a1 = dPdx1 + P * s_star[:, 1:2]
#     A = torch.cat([a0, a1], dim=1)
#     aux = {"P": P, "dPdx0": dPdx0, "dPdx1": dPdx1, "powers": powers}
#     return A, aux


# def polynomial_delta_velocity(x: Tensor, lamb: Tensor, degree: int = 2, aux: Optional[Dict[str, Tensor]] = None) -> Tensor:
#     powers = make_polynomial_powers(dim=x.shape[1], degree=degree, include_constant=True)
#     n_mono = len(powers)
#     if aux is None or "P" not in aux:
#         P, _, _ = polynomial_design_and_derivatives(x, powers)
#     else:
#         P = aux["P"]
#     lam0 = lamb[:n_mono].view(n_mono, 1)
#     lam1 = lamb[n_mono:].view(n_mono, 1)
#     v0 = P @ lam0
#     v1 = P @ lam1
#     return torch.cat([v0, v1], dim=1)


# def weighted_mean(x: Tensor, w: Tensor) -> Tensor:
#     w = w / torch.clamp(w.sum(), min=1e-12)
#     return torch.sum(w * x, dim=0, keepdim=True)


# def weighted_var(x: Tensor, w: Tensor, eps: float = 0.0) -> Tensor:
#     w = w / torch.clamp(w.sum(), min=1e-12)
#     xc = x - weighted_mean(x, w)
#     return torch.sum(w * xc * xc) + eps


# def incremental_condition_number(logw: Tensor, increment: Tensor) -> Tensor:
#     """Empirical ``E[W^2] / E[W]^2`` for one incremental correction."""
#     return torch.exp(incremental_log_condition_number(logw, increment))


# def incremental_log_condition_number(logw: Tensor, increment: Tensor) -> Tensor:
#     """Log empirical condition number, retained for numerical diagnostics."""
#     normalized = torch.log_softmax(logw.reshape(-1), dim=0)
#     increment = increment.reshape(-1)
#     log_kappa = torch.logsumexp(normalized + 2.0 * increment, dim=0)
#     log_kappa = log_kappa - 2.0 * torch.logsumexp(normalized + increment, dim=0)
#     return log_kappa


# def solve_instantaneous_wls(A: Tensor, response: Tensor, w: Tensor, ridge: float = 1e-4) -> Dict[str, Tensor]:
#     """Solve min_{lambda,c} sum_j w_j (A_j lambda + response_j - c)^2.

#     Returns lambda and empirical lower-bound diagnostics. The response is
#     g_anchor in the anchored ACE+ class. For the unanchored theorem, response is b_t.
#     """
#     output_dtype = A.dtype
#     if response.dim() == 1:
#         response = response[:, None]
#     A = A.to(torch.float64)
#     response = response.to(torch.float64)
#     w = w.to(torch.float64)
#     w = w / torch.clamp(w.sum(), min=1e-12)
#     A_bar = weighted_mean(A, w)
#     r_bar = weighted_mean(response, w)
#     Ac = A - A_bar
#     rc = response - r_bar
#     C = Ac.T @ (w * Ac)
#     d = (Ac.T @ (w * rc)).squeeze(-1)
#     e = torch.sum(w * rc * rc)
#     eye = torch.eye(C.shape[0], device=C.device, dtype=C.dtype)
#     C_reg = C + ridge * eye
#     try:
#         sol = torch.linalg.solve(C_reg, d)
#     except RuntimeError:
#         sol = torch.linalg.pinv(C_reg) @ d
#     lamb = -sol
#     removable = torch.dot(d, sol)
#     floor = torch.clamp(e - removable, min=0.0)
#     r2 = torch.clamp(removable / torch.clamp(e, min=1e-12), min=0.0, max=1.0)
#     selected = response + A @ lamb.view(-1, 1)
#     selected_var = weighted_var(selected, w)
#     singular_values = torch.linalg.svdvals(torch.sqrt(w) * Ac)
#     eigenvalues = singular_values.square()
#     if ridge > 0:
#         effective_rank = torch.sum(eigenvalues / (eigenvalues + ridge))
#     else:
#         effective_rank = torch.linalg.matrix_rank(torch.sqrt(w) * Ac).to(dtype=C.dtype)
#     matrix_rank = torch.linalg.matrix_rank(torch.sqrt(w) * Ac)
#     return {
#         "lambda": lamb.to(output_dtype).detach(),
#         "C": C.detach(),
#         "d": d.detach(),
#         "var_response": e.detach(),
#         "floor": floor.detach(),
#         "removable": removable.detach(),
#         "r2": r2.detach(),
#         "selected_var": selected_var.detach(),
#         "effective_rank": effective_rank.detach(),
#         "matrix_rank": matrix_rank.detach(),
#     }


# def _initial_log_q_list(x: Tensor, proj_list: Sequence[Callable[[Tensor], Tensor]]) -> List[Tensor]:
#     log_q_i_list = []
#     for proj in proj_list:
#         xp = proj(x)
#         d_i = xp.shape[-1]
#         log_norm_const = -0.5 * d_i * math.log(2.0 * math.pi)
#         log_exp = -0.5 * torch.sum(xp ** 2, dim=-1, keepdim=True)
#         log_q_i_list.append(log_norm_const + log_exp)
#     return log_q_i_list


# def _compute_model_terms(
#     x: Tensor,
#     t: Tensor,
#     v_fn_list: Sequence[Callable[[Tensor, Tensor], Tensor]],
#     s_fn_list: Sequence[Callable[[Tensor, Tensor], Tensor]],
#     proj_list: Sequence[Callable[[Tensor], Tensor]],
#     emb_list: Sequence[Callable[[Tensor], Tensor]],
# ) -> Tuple[List[Tensor], List[Tensor], List[Tensor]]:
#     v_tilde_list: List[Tensor] = []
#     s_tilde_list: List[Tensor] = []
#     div_v_tilde_list: List[Tensor] = []
#     n_terms = len(v_fn_list)
#     with torch.no_grad():
#         for i in range(n_terms):
#             v_tilde_list.append(emb_list[i](v_fn_list[i](proj_list[i](x), t)).detach())
#             s_tilde_list.append(emb_list[i](s_fn_list[i](proj_list[i](x), t)).detach())
#     for i in range(n_terms):
#         # Full-space divergence of embedded/projected velocity.
#         def f_i(_x: Tensor, _t: Tensor, i=i) -> Tensor:
#             return emb_list[i](v_fn_list[i](proj_list[i](_x), _t))
#         div_v_tilde_list.append(divergence_exact(f_i, x, t))
#     return v_tilde_list, s_tilde_list, div_v_tilde_list

# def simulate_ace_plus(
#     x0: Tensor,
#     v_fn_list: Sequence[Callable[[Tensor, Tensor], Tensor]],
#     s_fn_list: Sequence[Callable[[Tensor, Tensor], Tensor]],
#     gamma_list: Sequence[Callable[[Tensor], Tensor]],
#     proj_list: Sequence[Callable[[Tensor], Tensor]],
#     emb_list: Sequence[Callable[[Tensor], Tensor]],
#     sigma_fn: Callable[[Tensor], Tensor],
#     v_anchor: Callable[[Tensor, Tensor], Tensor],
#     d_gamma_list: Optional[Sequence[Callable[[Tensor], Tensor]]] = None,
#     t0: float = 0.0,
#     t1: float = 1.0,
#     n_steps: int = 1000,
#     device: str | torch.device = "cuda",
#     resample: bool = True,
#     ess_threshold: float = 0.7,
#     use_ace_plus: bool = True,
#     basis_degree: int = 2,
#     ridge: float = 1e-4,
#     lambda_clip: Optional[float] = None,
#     t_max: float = 0.85,
#     t_min: float = 0.00,
#     t_list: Optional[Iterable[float]] = None,
#     collect_diagnostics: bool = True,
#     progress: bool = True,
#     fit_fraction: float = 1.0,
#     split_seed: int = 1729,
#     diagnostic_callback: Optional[Callable[[int, float, Tensor, Tensor, Tensor], None]] = None,
#     correction_mode: Optional[str] = None,
#     time_grid: Optional[Sequence[float] | Tensor] = None,
#     correction_stop_time: Optional[float] = None,
# ) -> Tuple[Tensor, Tensor, List[Tensor], List[Tensor], List[int], List[Dict[str, float]]]:
#     """Simulate ACE or ACE+ and return diagnostics.

#     When use_ace_plus=False, this is an ACE baseline that still computes the
#     counterfactual ACE+ lower-bound diagnostics along the baseline trajectory.

#     This version updates tracked log q_i values using the SDE Ito dynamics:

#         d log q_i(t, X_t)
#         =
#         [
#             - div v_i
#             + (v_star - v_i) dot s_i
#             + 0.5 sigma_t^2 (s_star dot s_i + div s_i)
#         ] dt
#         + sigma_t s_i dot dW_t

#     The same Brownian increment used for propagating X_t is used for the
#     stochastic log q_i update.

#     Returns:
#         x, logw, logw_history, sample_history, resample_history, diagnostics
#     """
#     device = torch.device(device)
#     if correction_mode is None:
#         correction_mode = "resample" if resample else "weights"
#     correction_mode = correction_mode.lower()
#     if correction_mode not in {"none", "weights", "resample"}:
#         raise ValueError("correction_mode must be one of: none, weights, resample.")
#     if correction_stop_time is not None:
#         if correction_mode != "resample":
#             raise ValueError("correction_stop_time currently requires correction_mode='resample'.")
#         if not t0 <= correction_stop_time <= t1:
#             raise ValueError("correction_stop_time must lie in [t0, t1].")
#     apply_correction = correction_mode != "none"
#     do_resampling = resample and correction_mode == "resample"
#     x = x0.clone().to(device)
#     bs, dim = x.shape

#     if dim != 2:
#         raise ValueError("simulate_ace_plus currently implements the 2D polynomial basis only.")
#     if not 0.0 < fit_fraction <= 1.0:
#         raise ValueError("fit_fraction must lie in (0, 1].")
#     fit_n = bs if fit_fraction == 1.0 else max(2, min(bs - 2, int(round(bs * fit_fraction))))
#     split_generator = torch.Generator(device="cpu").manual_seed(int(split_seed))
#     permutation = torch.randperm(bs, generator=split_generator)
#     fit_indices = permutation[:fit_n].to(device)
#     holdout_indices = permutation[fit_n:].to(device)

#     if time_grid is None:
#         times = torch.linspace(t0, t1, n_steps + 1, device=device, dtype=x.dtype)
#     else:
#         times = torch.as_tensor(time_grid, device=device, dtype=x.dtype).reshape(-1)
#         if times.numel() != n_steps + 1:
#             raise ValueError(
#                 f"time_grid must contain n_steps + 1 = {n_steps + 1} entries, "
#                 f"got {times.numel()}."
#             )
#         if not torch.all(times[1:] > times[:-1]):
#             raise ValueError("time_grid must be strictly increasing.")
#         endpoint_tolerance = 10.0 * torch.finfo(times.dtype).eps
#         if abs(float(times[0].item()) - t0) > endpoint_tolerance or abs(float(times[-1].item()) - t1) > endpoint_tolerance:
#             raise ValueError(f"time_grid endpoints must equal t0={t0} and t1={t1}.")
#     step_sizes = times[1:] - times[:-1]

#     logw = torch.zeros(bs, 1, device=device)

#     if d_gamma_list is None:
#         d_gamma_list = [lambda t: torch.zeros_like(t) for _ in gamma_list]

#     log_q_i_list = _initial_log_q_list(x, proj_list)

#     logw_history: List[Tensor] = []
#     sample_history: List[Tensor] = []
#     resample_history: List[int] = []
#     diagnostics: List[Dict[str, float]] = []

#     iterator = range(n_steps)
#     if progress:
#         iterator = tqdm(iterator, desc="ACE+" if use_ace_plus else "ACE")

#     if t_list is not None:
#         t_set = set(float(v) for v in t_list)
#     else:
#         t_set = None

#     for it in iterator:
#         t = times[it].expand(bs, 1)
#         dt = step_sizes[it]
#         sqrt_dt = torch.sqrt(dt)
#         current_time = float(times[it].item())
#         next_time = float(times[it + 1].item())
#         correction_active = apply_correction and (
#             correction_stop_time is None or current_time < correction_stop_time
#         )
#         correction_switch = bool(
#             correction_active
#             and correction_stop_time is not None
#             and correction_stop_time < t1
#             and next_time >= correction_stop_time
#         )

#         with torch.no_grad():
#             fit_logw = logw if correction_active else torch.zeros_like(logw)
#             w_before = F.softmax(fit_logw.squeeze(-1), dim=0).view(bs, 1)
#             ess_before = (1.0 / torch.sum(w_before.squeeze(-1) ** 2)).item()

#         gamma_t_vals = [_call_time_fn(g, t, bs, device) for g in gamma_list]
#         d_gamma_t_vals = [_call_time_fn(dg, t, bs, device) for dg in d_gamma_list]

#         # Component velocity, score, and velocity divergence.
#         v_tilde_list, s_tilde_list, div_v_tilde_list = _compute_model_terms(
#             x, t, v_fn_list, s_fn_list, proj_list, emb_list
#         )

#         # Anchor divergence must be computed outside torch.no_grad because
#         # divergence_exact typically uses autograd.
#         div_anchor = divergence_exact(v_anchor, x, t)

#         # Score divergences for the SDE Ito correction of log q_i.
#         # If sigma_t == 0, these terms are multiplied by zero, so we skip them.
#         sigma_t_for_check = sigma_fn(t)
#         sigma_abs_max = float(torch.max(torch.abs(sigma_t_for_check.detach())).item())

#         if sigma_abs_max > 0.0:
#             div_s_tilde_list = []
#             for i in range(len(gamma_t_vals)):
#                 def score_field(z: Tensor, tau: Tensor, i: int = i) -> Tensor:
#                     return emb_list[i](s_fn_list[i](proj_list[i](z), tau))

#                 div_s_tilde_list.append(divergence_exact(score_field, x, t))
#         else:
#             div_s_tilde_list = [torch.zeros_like(div_v_tilde_list[i]) for i in range(len(gamma_t_vals))]

#         with torch.no_grad():
#             # Mixture score for the corrected ACE path.
#             s_star = sum(
#                 gamma_t_vals[i] * s_tilde_list[i]
#                 for i in range(len(gamma_t_vals))
#             )

#             # ACE source term b_t, using current tracked log q_i(t, X_t).
#             b_theory = sum(
#                 d_gamma_t_vals[i] * log_q_i_list[i]
#                 for i in range(len(gamma_t_vals))
#             )

#             for i in range(len(gamma_t_vals)):
#                 b_theory = b_theory - gamma_t_vals[i] * (
#                     div_v_tilde_list[i]
#                     + torch.sum(v_tilde_list[i] * s_tilde_list[i], dim=1, keepdim=True)
#                 )

#             v_anchor_t = v_anchor(x, t).detach()

#             # Anchor log-weight rate.
#             g_anchor = (
#                 div_anchor
#                 + torch.sum(v_anchor_t * s_star, dim=1, keepdim=True)
#                 + b_theory
#             )

#             # ACE+ per-step WLS solve.
#             A, aux = polynomial_features_for_gt(x, s_star, degree=basis_degree)
#             if diagnostic_callback is not None:
#                 diagnostic_callback(
#                     it,
#                     float(times[it].item()),
#                     A.detach(),
#                     g_anchor.detach(),
#                     w_before.detach(),
#                 )
#             opt = solve_instantaneous_wls(
#                 A[fit_indices],
#                 g_anchor[fit_indices],
#                 w_before[fit_indices],
#                 ridge=ridge,
#             )

#             lamb = opt["lambda"]
#             if lambda_clip is not None:
#                 lamb = torch.clamp(lamb, min=-lambda_clip, max=lambda_clip)

#             delta_v = polynomial_delta_velocity(x, lamb, degree=basis_degree, aux=aux)

#             if use_ace_plus:
#                 v_selected = v_anchor_t + delta_v
#                 g_selected = g_anchor + A @ lamb.view(-1, 1)
#             else:
#                 v_selected = v_anchor_t
#                 g_selected = g_anchor

#             var_selected = weighted_var(g_selected, w_before)
#             fit_var_selected = weighted_var(
#                 g_selected[fit_indices],
#                 w_before[fit_indices],
#             )
#             if holdout_indices.numel():
#                 holdout_var_anchor = weighted_var(
#                     g_anchor[holdout_indices],
#                     w_before[holdout_indices],
#                 )
#                 holdout_var_selected = weighted_var(
#                     g_selected[holdout_indices],
#                     w_before[holdout_indices],
#                 )
#             else:
#                 holdout_var_anchor = g_anchor.new_tensor(float("nan"))
#                 holdout_var_selected = g_anchor.new_tensor(float("nan"))

#             # Current-step weight update uses log q_i(t, X_t), i.e. the
#             # pre-propagation tracked values. This is the frozen-time objective.
#             increment_anchor = g_anchor * dt
#             increment_selected = g_selected * dt
#             log_condition_anchor = incremental_log_condition_number(fit_logw, increment_anchor)
#             log_condition_selected = incremental_log_condition_number(fit_logw, increment_selected)
#             condition_anchor = torch.exp(log_condition_anchor)
#             condition_selected = torch.exp(log_condition_selected)
#             shadow_logw = (fit_logw + increment_selected).detach()
#             shadow_w_after = F.softmax(shadow_logw.squeeze(-1), dim=0).view(bs, 1)
#             shadow_ess_after = (1.0 / torch.sum(shadow_w_after.squeeze(-1) ** 2)).item()
#             if correction_active:
#                 logw = shadow_logw
#             else:
#                 logw = torch.zeros_like(logw)

#             w_after = F.softmax(logw.squeeze(-1), dim=0).view(bs, 1)
#             ess_after = (1.0 / torch.sum(w_after.squeeze(-1) ** 2)).item()

#             # Draw the Brownian increment once and use it both for x propagation
#             # and the stochastic Ito update of log q_i.
#             sigma_t = sigma_fn(t)
#             xi = torch.randn_like(x)
#             dW = sqrt_dt * xi

#             drift_t = v_selected + 0.5 * sigma_t ** 2 * s_star
#             x_next = (x + drift_t * dt + sigma_t * dW).detach()

#             # Update tracked log q_i values to t + dt using the selected v_star.
#             #
#             # d log q_i(t, X_t)
#             # =
#             # [
#             #   - div v_i
#             #   + (v_star - v_i) dot s_i
#             #   + 0.5 sigma^2 (s_star dot s_i + div s_i)
#             # ] dt
#             # + sigma s_i dot dW
#             for i in range(len(gamma_t_vals)):
#                 ode_part = (
#                     -div_v_tilde_list[i]
#                     + torch.sum(
#                         (v_selected - v_tilde_list[i]) * s_tilde_list[i],
#                         dim=1,
#                         keepdim=True,
#                     )
#                 )

#                 ito_drift = 0.5 * sigma_t ** 2 * (
#                     torch.sum(s_star * s_tilde_list[i], dim=1, keepdim=True)
#                     + div_s_tilde_list[i]
#                 )

#                 ito_noise = sigma_t * torch.sum(
#                     s_tilde_list[i] * dW,
#                     dim=1,
#                     keepdim=True,
#                 )

#                 log_q_i_list[i] = (
#                     log_q_i_list[i]
#                     + (ode_part + ito_drift) * dt
#                     + ito_noise
#                 ).detach()

#             resampled = 0
#             do_resample = False

#             if do_resampling and correction_active:
#                 if t_set is None:
#                     if current_time < t_max and current_time > t_min:
#                         do_resample = ess_after < ess_threshold * bs or it == n_steps - 5
#                 else:
#                     do_resample = (float(it) / float(n_steps)) in t_set
#                 # Before correction is omitted, convert the weighted particle
#                 # system into an unweighted approximation of p_t once.
#                 do_resample = do_resample or correction_switch

#                 if do_resample:
#                     resampled = 1
#                     resample_history.append(it)

#                     idx = torch.multinomial(
#                         w_after.squeeze(-1),
#                         bs,
#                         replacement=True,
#                     )

#                     x = x_next[idx].detach()
#                     logw = torch.zeros_like(logw)
#                     log_q_i_list = [log_q[idx].detach() for log_q in log_q_i_list]
#                 else:
#                     x = x_next
#             else:
#                 x = x_next

#             if collect_diagnostics:
#                 diagnostics.append({
#                     "step": it,
#                     "t": float(times[it].item()),
#                     "dt": float(dt.item()),
#                     "ess_before": ess_before,
#                     "ess_after_increment": ess_after,
#                     "shadow_ess_after_increment": shadow_ess_after,
#                     "condition_number_anchor": float(condition_anchor.item()),
#                     "condition_number_selected": float(condition_selected.item()),
#                     "log_condition_number_anchor": float(log_condition_anchor.item()),
#                     "log_condition_number_selected": float(log_condition_selected.item()),
#                     "population_ess_fraction_anchor": float(torch.reciprocal(condition_anchor).item()),
#                     "population_ess_fraction_selected": float(torch.reciprocal(condition_selected).item()),
#                     "correction_mode": correction_mode,
#                     "correction_active": int(correction_active),
#                     "correction_switch": int(correction_switch),
#                     "correction_stop_time": (
#                         float(correction_stop_time)
#                         if correction_stop_time is not None
#                         else float("nan")
#                     ),
#                     "var_anchor": float(opt["var_response"].item()),
#                     "var_selected": float(var_selected.item()),
#                     "fit_var_selected": float(fit_var_selected.item()),
#                     "holdout_var_anchor": float(holdout_var_anchor.item()),
#                     "holdout_var_selected": float(holdout_var_selected.item()),
#                     "floor": float(opt["floor"].item()),
#                     "removable": float(opt["removable"].item()),
#                     "r2": float(opt["r2"].item()),
#                     "lambda_norm": (float(torch.linalg.vector_norm(lamb).item()) if generic_diagnostics is None else float("nan")),
#                     "max_abs_lambda": (float(torch.max(torch.abs(lamb)).item()) if generic_diagnostics is None else float("nan")),
#                     "effective_rank": float(opt["effective_rank"].item()),
#                     "matrix_rank": int(opt["matrix_rank"].item()),
#                     "fit_n": int(fit_indices.numel()),
#                     "holdout_n": int(holdout_indices.numel()),
#                     "resampled": resampled,
#                 })

#             logw_history.append(logw.detach().cpu())
#             sample_history.append(x.detach().cpu())

#     return x, logw, logw_history, sample_history, resample_history, diagnostics
