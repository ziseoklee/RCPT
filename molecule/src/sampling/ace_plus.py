"""Variance-reduced ACE proposal selection for molecule sampling.

ACE+ keeps the ACE target path and exponent schedule fixed.  At each corrected
SDE step it selects a proposal PF velocity in an anchored linear class by
minimizing the empirical, current-particle variance of the ACE log-weight rate.
The optimization is local and conditional; its integrated variance is only a
diagnostic and is not a global closed-loop SMC objective.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

Tensor = torch.Tensor


@dataclass(frozen=True)
class ACEPlusBasis:
    """A batch of molecule-compatible vector fields and their divergences."""

    names: tuple[str, ...]
    velocities: Tensor  # [batch, basis, data]
    divergences: Tensor  # [batch, basis, 1]
    context: dict[str, list[float]] | None = None


def weighted_mean(x: Tensor, weights: Tensor) -> Tensor:
    """Weighted mean over particles, preserving the non-particle dimensions."""
    weights = _normalized_column_weights(weights, dtype=x.dtype, device=x.device)
    return torch.sum(weights * x, dim=0, keepdim=True)


def weighted_var(x: Tensor, weights: Tensor) -> Tensor:
    """Biased weighted variance used by the empirical ACE+ objective."""
    if x.ndim == 1:
        x = x[:, None]
    weights = _normalized_column_weights(weights, dtype=x.dtype, device=x.device)
    centered = x - weighted_mean(x, weights)
    return torch.sum(weights * centered.square())


def solve_instantaneous_wls(
    features: Tensor,
    response: Tensor,
    weights: Tensor,
    ridge: float = 1e-4,
) -> dict[str, Tensor | str]:
    """Solve the weighted ACE+ covariance problem.

    This minimizes ``sum_j w_j (response_j + features_j @ lambda - c)^2``.
    The small system is solved in float64 for stability and converted back to
    the molecule state dtype afterward.
    """
    if features.ndim != 2:
        raise ValueError(f"ACE+ features must have shape [batch, basis], got {tuple(features.shape)}.")
    if response.ndim == 1:
        response = response[:, None]
    if response.shape != (features.shape[0], 1):
        raise ValueError(
            f"ACE+ response must have shape [{features.shape[0]}, 1], got {tuple(response.shape)}."
        )
    if features.shape[1] == 0:
        raise ValueError("ACE+ requires at least one basis vector field.")
    if not math.isfinite(float(ridge)) or ridge < 0:
        raise ValueError(f"ACE+ ridge must be finite and non-negative, got {ridge!r}.")
    if not torch.isfinite(features).all() or not torch.isfinite(response).all():
        raise FloatingPointError("ACE+ WLS received non-finite features or response values.")

    output_dtype = features.dtype
    solve_dtype = torch.float64
    a = features.to(dtype=solve_dtype)
    r = response.to(dtype=solve_dtype)
    w = _normalized_column_weights(weights, dtype=solve_dtype, device=features.device)

    a_centered = a - weighted_mean(a, w)
    r_centered = r - weighted_mean(r, w)
    covariance = a_centered.T @ (w * a_centered)
    cross_covariance = (a_centered.T @ (w * r_centered)).squeeze(-1)
    var_response = torch.sum(w * r_centered.square())
    regularized = covariance + float(ridge) * torch.eye(
        covariance.shape[0], device=covariance.device, dtype=covariance.dtype
    )

    solve_status = "solve"
    try:
        covariance_solution = torch.linalg.solve(regularized, cross_covariance)
    except RuntimeError:
        solve_status = "pinv"
        covariance_solution = torch.linalg.pinv(regularized) @ cross_covariance

    lamb = -covariance_solution
    removable = torch.dot(cross_covariance, covariance_solution)
    floor = torch.clamp(var_response - removable, min=0.0)
    r2 = torch.clamp(removable / torch.clamp(var_response, min=1e-12), min=0.0, max=1.0)
    selected = r + a @ lamb[:, None]
    selected_var = weighted_var(selected, w)

    return {
        "lambda": lamb.to(dtype=output_dtype).detach(),
        "covariance": covariance.detach(),
        "cross_covariance": cross_covariance.detach(),
        "var_response": var_response.to(dtype=output_dtype).detach(),
        "floor": floor.to(dtype=output_dtype).detach(),
        "removable": removable.to(dtype=output_dtype).detach(),
        "r2": r2.to(dtype=output_dtype).detach(),
        "selected_var": selected_var.to(dtype=output_dtype).detach(),
        "solve_status": solve_status,
    }


def build_molecule_basis(
    basis_spec: str,
    *,
    x: Tensor,
    expert_velocities: Tensor,
    expert_velocity_divergences: Tensor,
    anchor_velocity: Tensor,
    anchor_divergence: Tensor,
    expert_scores: Tensor,
    expert_score_divergences: Tensor,
    expert_log_densities: Tensor | None = None,
    basis_context: dict[str, list[float]] | None = None,
    component_names: Sequence[str] | None = None,
) -> ACEPlusBasis:
    """Build a modular linear drift basis in the flattened molecule state.

    Supported ``+``-separated tokens are ``component_velocities`` (default),
    ``component_relative_logq_legendre3``, ``anchor``, ``coordinate``, and
    ``scores``.  Expert fields already include the molecule benchmark's
    padding, projections, and active-state masks.

    ``component_relative_logq_legendre3`` expands every component velocity by
    bounded Legendre gates of degrees zero through two.  The gate argument is
    the expert log density centered across experts and standardized across the
    pilot population before applying ``tanh``.  Centering removes common
    additive log-density offsets; the fitted center and scale can be frozen in
    a deployment schedule.  Its divergence uses the exact product rule with
    the already cached expert scores, so the twelve-field stress adds no expert
    evaluations and does not use an approximate divergence.
    """
    tokens = tuple(token.strip().lower() for token in basis_spec.replace(",", "+").split("+") if token.strip())
    if not tokens:
        raise ValueError("ACE+ basis specification cannot be empty.")

    num_experts = expert_velocities.shape[1]
    if component_names is None:
        component_names = [f"expert_{idx}" for idx in range(num_experts)]
    if len(component_names) != num_experts:
        raise ValueError("ACE+ component_names must match the number of expert fields.")

    velocities: list[Tensor] = []
    divergences: list[Tensor] = []
    names: list[str] = []
    output_context: dict[str, list[float]] | None = None
    for token in tokens:
        if token == "component_velocities":
            velocities.extend(expert_velocities.unbind(dim=1))
            divergences.extend(expert_velocity_divergences.unbind(dim=1))
            names.extend(f"velocity:{name}" for name in component_names)
        elif token == "component_relative_logq_legendre3":
            if expert_log_densities is None:
                raise ValueError(
                    "component_relative_logq_legendre3 requires expert log densities."
                )
            logq = expert_log_densities
            if logq.ndim == 3 and logq.shape[-1] == 1:
                logq = logq.squeeze(-1)
            if logq.shape != expert_velocities.shape[:2]:
                raise ValueError(
                    "Expert log densities must have shape [batch, experts] or "
                    "[batch, experts, 1]."
                )
            relative_logq = logq - logq.mean(dim=1, keepdim=True)
            centered_scores = expert_scores - expert_scores.mean(
                dim=1, keepdim=True
            )
            if basis_context is None:
                gate_center = relative_logq.mean(dim=0).detach()
                gate_scale = (
                    (relative_logq - gate_center[None, :])
                    .square()
                    .mean(dim=0)
                    .sqrt()
                    .clamp_min(1e-6)
                    .detach()
                )
            else:
                try:
                    gate_center = x.new_tensor(
                        basis_context["relative_logq_center"]
                    )
                    gate_scale = x.new_tensor(
                        basis_context["relative_logq_scale"]
                    )
                except (KeyError, TypeError) as error:
                    raise ValueError(
                        "Invalid relative-logq basis context."
                    ) from error
                if gate_center.shape != (num_experts,) or gate_scale.shape != (
                    num_experts,
                ):
                    raise ValueError(
                        "Relative-logq basis context must contain one center "
                        "and scale per expert."
                    )
                if not torch.isfinite(gate_center).all() or not torch.isfinite(
                    gate_scale
                ).all() or torch.any(gate_scale <= 0):
                    raise ValueError(
                        "Relative-logq basis centers/scales must be finite and "
                        "scales positive."
                    )
            standardized_logq = (
                relative_logq - gate_center[None, :]
            ) / gate_scale[None, :]
            gate_argument = torch.tanh(standardized_logq)
            gate_derivative = (
                1.0 - gate_argument.square()
            ) / gate_scale[None, :]
            score_velocity = torch.sum(
                centered_scores * expert_velocities, dim=2
            )
            gates = (
                torch.ones_like(gate_argument),
                gate_argument,
                0.5 * (3.0 * gate_argument.square() - 1.0),
            )
            gate_slopes = (
                torch.zeros_like(gate_argument),
                torch.ones_like(gate_argument),
                3.0 * gate_argument,
            )
            for degree, (gate, slope) in enumerate(
                zip(gates, gate_slopes, strict=True)
            ):
                gated_velocity = gate[:, :, None] * expert_velocities
                gated_divergence = (
                    gate[:, :, None] * expert_velocity_divergences
                    + (
                        slope
                        * gate_derivative
                        * score_velocity
                    )[:, :, None]
                )
                velocities.extend(gated_velocity.unbind(dim=1))
                divergences.extend(gated_divergence.unbind(dim=1))
                names.extend(
                    f"velocity:{name}:relative_logq_legendre{degree}"
                    for name in component_names
                )
            output_context = {
                "relative_logq_center": gate_center.detach().cpu().tolist(),
                "relative_logq_scale": gate_scale.detach().cpu().tolist(),
            }
        elif token == "anchor":
            velocities.append(anchor_velocity)
            divergences.append(anchor_divergence)
            names.append("anchor")
        elif token == "coordinate":
            velocities.append(x)
            divergences.append(x.new_full((x.shape[0], 1), float(x.shape[1])))
            names.append("coordinate")
        elif token == "scores":
            velocities.extend(expert_scores.unbind(dim=1))
            divergences.extend(expert_score_divergences.unbind(dim=1))
            names.extend(f"score:{name}" for name in component_names)
        else:
            raise ValueError(
                f"Unsupported ACE+ basis token {token!r}. Supported tokens: "
                "component_velocities, component_relative_logq_legendre3, "
                "anchor, coordinate, scores."
            )

    return ACEPlusBasis(
        names=tuple(names),
        velocities=torch.stack(velocities, dim=1),
        divergences=torch.stack(divergences, dim=1),
        context=output_context,
    )


def log_weight_rate_features(basis: ACEPlusBasis, score_star: Tensor) -> Tensor:
    """Return A[j,k] = div phi_k(x_j) + phi_k(x_j) dot score_star(x_j)."""
    return basis.divergences.squeeze(-1) + torch.einsum("bkd,bd->bk", basis.velocities, score_star)


def divergence_comparison_metrics(
    estimate: Tensor,
    reference: Tensor,
    *,
    relative_epsilon: float,
    valid: bool,
) -> dict[str, float | int]:
    """Summarize velocity-divergence disagreement for one particle population.

    The primary statistic is ``||estimate-reference||_2 / ||reference||_2``.
    Pointwise relative errors use ``max(abs(reference), relative_epsilon)``.
    The first velocity-trick step is retained but marked invalid because it is
    the deliberate zero-divergence warm start rather than a finite difference.
    """
    if estimate.shape != reference.shape or estimate.ndim != 3:
        raise ValueError(
            "Divergence estimates must have matching [batch, expert, 1] shapes; "
            f"got {tuple(estimate.shape)} and {tuple(reference.shape)}."
        )
    if not math.isfinite(float(relative_epsilon)) or relative_epsilon <= 0:
        raise ValueError("relative_epsilon must be positive and finite.")

    estimate = estimate.detach().to(dtype=torch.float64)
    reference = reference.detach().to(dtype=torch.float64)
    difference = estimate - reference
    epsilon = estimate.new_tensor(float(relative_epsilon))
    pointwise_relative = difference.abs() / reference.abs().clamp_min(epsilon)

    metrics: dict[str, float | int] = {
        "divergence_error_valid": int(valid),
        "divergence_relative_l2_error": float(
            (torch.linalg.vector_norm(difference) / torch.linalg.vector_norm(reference).clamp_min(epsilon)).item()
        ),
        "divergence_relative_abs_error_mean": float(pointwise_relative.mean().item()),
        "divergence_relative_abs_error_median": float(pointwise_relative.median().item()),
        "divergence_relative_abs_error_max": float(pointwise_relative.max().item()),
        "divergence_rmse": float(torch.sqrt(difference.square().mean()).item()),
        "velocitytrick_divergence_rms": float(torch.sqrt(estimate.square().mean()).item()),
        "hutchinson_divergence_rms": float(torch.sqrt(reference.square().mean()).item()),
    }
    for expert_idx in range(estimate.shape[1]):
        expert_difference = difference[:, expert_idx]
        expert_reference = reference[:, expert_idx]
        metrics[f"divergence_relative_l2_error_expert_{expert_idx}"] = float(
            (
                torch.linalg.vector_norm(expert_difference)
                / torch.linalg.vector_norm(expert_reference).clamp_min(epsilon)
            ).item()
        )
    return metrics


def conditional_ess(log_weights: Tensor, log_increment: Tensor) -> Tensor:
    """Conditional ESS of an incremental weight, on the absolute particle scale."""
    log_weights = log_weights.reshape(-1)
    log_increment = log_increment.reshape(-1)
    normalized_log_weights = torch.log_softmax(log_weights, dim=0)
    log_cess = (
        math.log(log_weights.numel())
        + 2.0 * torch.logsumexp(normalized_log_weights + log_increment, dim=0)
        - torch.logsumexp(normalized_log_weights + 2.0 * log_increment, dim=0)
    )
    return torch.clamp(torch.exp(log_cess), min=0.0, max=float(log_weights.numel()))


def effective_sample_size(log_weights: Tensor) -> Tensor:
    normalized_weights = torch.softmax(log_weights.reshape(-1), dim=0)
    return torch.reciprocal(torch.sum(normalized_weights.square()))


def resolve_diagnostics_paths(
    configured_path: str | None,
    diagnostics_dir: Path | None,
) -> tuple[Path, Path] | None:
    """Resolve per-step CSV and summary JSON paths for an ACE+ run."""
    if configured_path:
        path = Path(configured_path)
        if path.suffix.lower() == ".csv":
            csv_path = path
        else:
            csv_path = path / "ace_plus_diagnostics.csv"
    elif diagnostics_dir is not None:
        csv_path = Path(diagnostics_dir) / "ace_plus_diagnostics.csv"
    else:
        return None
    return csv_path, csv_path.with_name("ace_plus_summary.json")


def save_diagnostics(
    rows: Sequence[dict[str, float | int | str]],
    *,
    csv_path: Path,
    summary_path: Path,
    dt: float,
    batch_size: int,
    total_steps: int,
    final_ess: float,
) -> dict[str, float | int | str | list[float]]:
    """Save per-step diagnostics and an ACE-vs-ACE+ counterfactual summary."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    anchor_variances = [float(row["var_anchor"]) for row in rows]
    selected_variances = [float(row["var_selected"]) for row in rows]
    floors = [float(row["floor"]) for row in rows]
    r2_values = [float(row["r2"]) for row in rows]
    cess_anchor = [float(row["c_ess_anchor"]) for row in rows]
    cess_selected = [float(row["c_ess_selected"]) for row in rows]
    cess_improvements = [float(row["c_ess_selected"]) - float(row["c_ess_anchor"]) for row in rows]
    ess_curve = [float(row["ess_after_increment"]) for row in rows]
    condition_anchor = [float(row.get("condition_number_anchor", 1.0)) for row in rows]
    condition_selected = [float(row.get("condition_number_selected", 1.0)) for row in rows]
    divergence_methods = {str(row.get("divergence_method", "hutchinson")) for row in rows}
    divergence_method = next(iter(divergence_methods)) if len(divergence_methods) == 1 else "mixed"
    comparison_rows = [row for row in rows if "divergence_relative_l2_error" in row]
    valid_comparison_rows = [row for row in comparison_rows if int(row["divergence_error_valid"]) == 1]

    controller = str(rows[0].get("risk_controller", "none")) if rows else "none"
    correction = bool(int(rows[0].get("apply_feynman_kac_correction", 1))) if rows else True
    method_names = {
        "rcpt": "RCPT",
        "none": "VCG-SMC",
        "frozen_rcpt": "Frozen RCPT",
        "frozen_vcg": "Frozen VCG",
        "frozen_anchor": "Frozen Anchor",
    }
    method = method_names.get(controller, controller)
    if not correction:
        method = f"{method} Proposal"
    summary: dict[str, float | int | str | list[float]] = {
        "method": method,
        "anchor_method": "Anchor-SMC" if correction else "Anchor Proposal",
        "legacy_internal_method": "ACE_PLUS",
        "divergence_method": divergence_method,
        "velocity_trick_warm_start_steps": sum(
            int(row.get("velocity_trick_warm_start", 0)) for row in rows
        ),
        "ace_plus_divergence_interval": int(rows[0].get("ace_plus_divergence_interval", 1)) if rows else 1,
        "number_of_divergence_refresh_steps": sum(
            int(row.get("divergence_refreshed", 1)) for row in rows
        ),
        "objective_scope": "per-step conditional within-class variance",
        "num_particles": batch_size,
        "num_sampling_steps": total_steps,
        "num_corrected_sde_steps": len(rows),
        "number_of_resampling_steps": sum(int(row["resampled"]) for row in rows),
        "final_ess": final_ess,
        "ess_curve": ess_curve,
        "mean_cess_anchor": _mean(cess_anchor),
        "mean_cess_selected": _mean(cess_selected),
        "mean_cess_improvement": _mean(cess_improvements),
        "median_cess_improvement": _median(cess_improvements),
        "mean_condition_number_anchor": _mean(condition_anchor),
        "mean_condition_number_selected": _mean(condition_selected),
        "max_condition_number_selected": max(condition_selected, default=float("nan")),
        "apply_feynman_kac_correction": int(rows[0].get("apply_feynman_kac_correction", 1)) if rows else 1,
        "integrated_same_particle_var_anchor": sum(anchor_variances) * dt,
        "integrated_same_particle_var_selected": sum(selected_variances) * dt,
        "integrated_floor": sum(floors) * dt,
        "mean_r2": _mean(r2_values),
        "median_r2": _median(r2_values),
        "mean_alpha": _mean([float(row.get("alpha", 1.0)) for row in rows]),
        "mean_H_hat": _mean([float(row.get("H_hat", 0.0)) for row in rows]),
        "mean_P_hat": _mean([float(row.get("P_hat", 0.0)) for row in rows]),
        "mean_loo_residual": _mean([float(row.get("loo_residual", row["var_selected"])) for row in rows]),
        "mean_effective_rank": _mean([float(row.get("effective_rank", 0.0)) for row in rows]),
        "max_leverage": max((float(row.get("max_leverage", 0.0)) for row in rows), default=0.0),
        "fallback_count": sum(int(row.get("fallback_event", 0)) for row in rows),
        "diagnostics_csv": str(csv_path),
    }
    shadow_names = sorted(
        key.removeprefix("shadow_var_")
        for row in rows
        for key in row
        if key.startswith("shadow_var_")
    )
    for shadow_name in dict.fromkeys(shadow_names):
        shadow_variances = [
            float(row[f"shadow_var_{shadow_name}"])
            for row in rows
            if f"shadow_var_{shadow_name}" in row
        ]
        shadow_cess = [
            float(row[f"shadow_cess_{shadow_name}"])
            for row in rows
            if f"shadow_cess_{shadow_name}" in row
        ]
        integrated_shadow = sum(shadow_variances) * dt
        summary[f"integrated_shadow_var_{shadow_name}"] = integrated_shadow
        summary[f"shadow_risk_ratio_to_anchor_{shadow_name}"] = (
            integrated_shadow / max(sum(anchor_variances) * dt, 1e-12)
        )
        summary[f"mean_shadow_cess_{shadow_name}"] = _mean(shadow_cess)
    if comparison_rows:
        relative_l2 = [float(row["divergence_relative_l2_error"]) for row in valid_comparison_rows]
        summary.update(
            {
                "divergence_comparison_enabled": 1,
                "divergence_comparison_rows": len(comparison_rows),
                "divergence_comparison_valid_rows": len(valid_comparison_rows),
                "mean_divergence_relative_l2_error": _mean(relative_l2),
                "median_divergence_relative_l2_error": _median(relative_l2),
            }
        )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def update_summary_quality_metrics(summary_path: Path, metrics: dict[str, float | int]) -> None:
    """Attach immediately available molecule-quality metrics to a saved summary."""
    if not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text())
    summary["sample_quality_metrics"] = metrics
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def aggregate_run_summaries(summary_paths: Sequence[Path], output_path: Path) -> dict[str, object]:
    """Aggregate condition/trial ACE+ summaries into one benchmark-run summary."""
    summaries = [json.loads(path.read_text()) for path in summary_paths if path.exists()]
    if not summaries:
        return {}

    ess_curves = [summary.get("ess_curve", []) for summary in summaries]
    common_curve_length = min((len(curve) for curve in ess_curves), default=0)
    mean_ess_curve = [
        _mean([float(curve[step]) for curve in ess_curves]) for step in range(common_curve_length)
    ]
    quality = [summary.get("sample_quality_metrics", {}) for summary in summaries]
    num_generated = sum(int(metrics.get("num_generated", 0)) for metrics in quality)
    num_valid = sum(int(metrics.get("num_valid_molecules", 0)) for metrics in quality)
    num_particle_slots = sum(
        int(metrics.get("num_particle_slots", metrics.get("num_generated", 0)))
        for metrics in quality
    )
    decoding_skipped = [
        bool(metrics.get("terminal_molecule_decoding_skipped", False))
        for metrics in quality
    ]

    integrated_anchor = [float(summary["integrated_same_particle_var_anchor"]) for summary in summaries]
    integrated_selected = [float(summary["integrated_same_particle_var_selected"]) for summary in summaries]
    integrated_floor = [float(summary["integrated_floor"]) for summary in summaries]
    divergence_methods = {str(summary.get("divergence_method", "hutchinson")) for summary in summaries}
    divergence_method = next(iter(divergence_methods)) if len(divergence_methods) == 1 else "mixed"
    divergence_intervals = {
        int(summary.get("ace_plus_divergence_interval", 1)) for summary in summaries
    }
    divergence_interval: int | str = (
        next(iter(divergence_intervals)) if len(divergence_intervals) == 1 else "mixed"
    )
    divergence_refresh_steps = [
        float(summary.get("number_of_divergence_refresh_steps", 0)) for summary in summaries
    ]
    result: dict[str, object] = {
        "method": str(summaries[0].get("method", "VCG-SMC")),
        "anchor_method": str(summaries[0].get("anchor_method", "Anchor-SMC")),
        "legacy_internal_method": "ACE_PLUS",
        "divergence_method": divergence_method,
        "ace_plus_divergence_interval": divergence_interval,
        "number_of_divergence_refresh_steps": int(sum(divergence_refresh_steps)),
        "mean_divergence_refresh_steps_per_condition_trial": _mean(divergence_refresh_steps),
        "velocity_trick_warm_start_steps": sum(
            int(summary.get("velocity_trick_warm_start_steps", 0)) for summary in summaries
        ),
        "objective_scope": "per-step conditional within-class variance",
        "num_condition_trials": len(summaries),
        "number_of_resampling_steps": sum(int(summary["number_of_resampling_steps"]) for summary in summaries),
        "mean_resampling_steps_per_condition_trial": _mean(
            [float(summary["number_of_resampling_steps"]) for summary in summaries]
        ),
        "mean_final_ess": _mean([float(summary["final_ess"]) for summary in summaries]),
        "mean_ess_curve": mean_ess_curve,
        "mean_cess_improvement": _mean([float(summary["mean_cess_improvement"]) for summary in summaries]),
        "median_cess_improvement": _median(
            [float(summary["median_cess_improvement"]) for summary in summaries]
        ),
        "total_integrated_same_particle_var_anchor": sum(integrated_anchor),
        "total_integrated_same_particle_var_selected": sum(integrated_selected),
        "total_integrated_floor": sum(integrated_floor),
        "mean_integrated_same_particle_var_anchor": _mean(integrated_anchor),
        "mean_integrated_same_particle_var_selected": _mean(integrated_selected),
        "mean_integrated_floor": _mean(integrated_floor),
        "mean_r2": _mean([float(summary["mean_r2"]) for summary in summaries]),
        "sample_quality_metrics": (
            {
                "terminal_molecule_decoding_skipped": True,
                "num_particle_slots": num_particle_slots,
                "crossdocked_metrics": "Unavailable by design for this risk-only run.",
            }
            if decoding_skipped and all(decoding_skipped)
            else {
                "num_generated": num_generated,
                "num_valid_molecules": num_valid,
                "valid_molecule_fraction": num_valid / max(num_generated, 1),
                "crossdocked_metrics": "Run ace-evaluate crossdocked to attach druglikeness/docking metrics.",
            }
        ),
        "condition_trial_summaries": [str(path) for path in summary_paths if path.exists()],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def _normalized_column_weights(weights: Tensor, *, dtype: torch.dtype, device: torch.device) -> Tensor:
    weights = weights.to(device=device, dtype=dtype).reshape(-1, 1)
    return weights / torch.clamp(weights.sum(), min=torch.finfo(dtype).tiny)


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[midpoint])
    return float((ordered[midpoint - 1] + ordered[midpoint]) / 2.0)
