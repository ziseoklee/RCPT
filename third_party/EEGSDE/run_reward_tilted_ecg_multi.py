"""Matched 12-field ECG baseline for the alpha+gap Reward-SMC benchmark.

This runner intentionally reuses the established multi-reward sampling and
evaluation pipeline.  It changes only the coefficient fit: the same six
Legendre-gated fields for each of the two reward experts are fitted with
DriftLite's finite-basis ECG/Ritz objective rather than VCG residual
regression.  The experiment is fit/deploy only; the fitted ECG schedule is
frozen before the independent deployment population is generated.
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import torch

import run_reward_tilted_rcpt_multi as multi
import run_reward_tilted_rcpt_pilot as pilot
from rcpt.controller import weighted_residual_variance


ECG_METHOD = "ecg_proposal"
_ORIGINAL_BASIS_BUILDER = pilot.multi_reward_gated_basis_fields
_ORIGINAL_VCG_FIT = pilot.fit_weighted_vcg
_FIT_CONTEXT: dict[str, torch.Tensor | int | str | bool] = {}
_LATEST: dict[str, torch.Tensor] = {}


def _scalar_potentials(
    reverse_variance: torch.Tensor,
    reward_errors: torch.Tensor,
    order: int,
    family: str,
    quadrature_order: int = 32,
) -> torch.Tensor:
    """Return potentials matching ``gate(e) * grad[-e^2/2]``.

    With ``e=target-prediction``, the scalar derivative is
    ``d phi/de = -e * gate(e)``.  Fixed Gauss--Legendre quadrature evaluates
    its antiderivative with the convention ``phi(0)=0``.  Additive constants
    are immaterial because ECG centers scalar potentials.
    """
    nodes_np, weights_np = np.polynomial.legendre.leggauss(quadrature_order)
    nodes = reward_errors.new_tensor(nodes_np)
    weights = reward_errors.new_tensor(weights_np)
    u = 0.5 * reward_errors[..., None] * (nodes + 1.0)
    oriented_scale = 0.5 * reward_errors
    by_reward: list[torch.Tensor] = []
    for reward_index in range(reward_errors.shape[1]):
        gates = pilot.reward_error_gates(u[:, reward_index], order, family)
        by_reward.append(
            torch.stack(
                [
                    oriented_scale[:, reward_index]
                    * torch.sum(
                        weights * (-u[:, reward_index] * gate), dim=-1
                    )
                    for gate in gates
                ],
                dim=1,
            )
        )
    values = torch.stack(
        [
            by_reward[reward_index][:, degree]
            for degree in range(order)
            for reward_index in range(reward_errors.shape[1])
        ],
        dim=1,
    )
    variance = reverse_variance.reshape(reverse_variance.shape[0], -1)[:, 0]
    return variance[:, None] * values


def _capture_basis(
    reverse_variance: torch.Tensor,
    reward_gradients: torch.Tensor,
    reward_errors: torch.Tensor,
    order: int,
    family: str,
) -> torch.Tensor:
    fields = _ORIGINAL_BASIS_BUILDER(
        reverse_variance,
        reward_gradients,
        reward_errors,
        order,
        family,
    )
    if bool(_FIT_CONTEXT["normalize_basis_rms"]):
        batch = fields.shape[0]
        n_nodes = int(_FIT_CONTEXT["n_nodes"])
        active_scalars = float(batch * n_nodes * fields.shape[-1])
        scales = torch.sqrt(
            fields.detach().square().sum(dim=(0, 2, 3)) / active_scalars
        ).clamp_min(1e-6)
    else:
        scales = fields.new_ones((fields.shape[1],))
    _LATEST["fields"] = fields.detach() / scales[None, :, None, None]
    _LATEST["potentials"] = (
        _scalar_potentials(
            reverse_variance,
            reward_errors,
            order,
            family,
        ).detach()
        / scales[None]
    )
    return fields


def _fit_ecg_as_proposal_fit(features, response, weights, *, ridge=1e-4, max_rank=None):
    """Return a ProposalFit carrying ECG coefficients for existing plumbing."""
    if max_rank is not None:
        raise ValueError("the matched ECG baseline does not use VCG rank truncation")
    base = _ORIGINAL_VCG_FIT(features, response, weights, ridge=ridge)
    fields = _LATEST.pop("fields")
    potentials = _LATEST.pop("potentials")
    n, basis_size = potentials.shape
    if fields.shape[:2] != (n, basis_size):
        raise RuntimeError("captured ECG potentials and fields do not align")
    normalized = weights.reshape(-1).to(torch.float64)
    normalized = normalized / normalized.sum()
    response64 = response.reshape(-1).to(torch.float64)
    values = potentials.to(torch.float64)
    gradients = fields.reshape(n, basis_size, -1).to(torch.float64)
    centered_response = response64 - torch.sum(normalized * response64)
    centered_values = values - torch.sum(
        normalized[:, None] * values, dim=0, keepdim=True
    )
    gram = torch.einsum("n,nid,njd->ij", normalized, gradients, gradients)
    rhs = torch.sum(
        normalized[:, None] * centered_response[:, None] * centered_values,
        dim=0,
    )
    system = gram + float(ridge) * torch.eye(
        basis_size, dtype=gram.dtype, device=gram.device
    )
    try:
        coefficient = torch.linalg.solve(system, rhs)
        status = "ecg_ritz_solve"
    except RuntimeError:
        coefficient = torch.linalg.pinv(system) @ rhs
        status = "ecg_ritz_pinv"
    if not torch.isfinite(coefficient).all():
        raise FloatingPointError("ECG fit produced nonfinite coefficients")
    selected = weighted_residual_variance(
        base.centered_response,
        base.centered_features,
        coefficient,
        base.normalized_weights,
    )
    return replace(
        base,
        coefficients=coefficient,
        selected_training_residual=selected,
        solve_status=status,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = multi.build_parser()
    for action in parser._actions:
        if action.dest == "methods":
            action.choices = (ECG_METHOD,)
            action.default = [ECG_METHOD]
    parser.description = __doc__
    return parser


def run(args: argparse.Namespace):
    if args.online_fit_output:
        raise ValueError("ECG baseline is predeclared as frozen fit/deploy")
    if args.include_base_drift_basis:
        raise ValueError("matched ECG-12 excludes the non-potential base-drift field")
    if args.methods != [ECG_METHOD]:
        raise ValueError("this runner only executes ecg_proposal")
    _FIT_CONTEXT.clear()
    _FIT_CONTEXT.update(
        n_nodes=args.n_nodes,
        normalize_basis_rms=args.normalize_basis_rms,
    )
    multi.DISPLAY_NAMES[ECG_METHOD] = "ECG Proposal"
    # Patch only within this dedicated process.  The established sampler still
    # constructs/deploys exactly the same reward fields and diagnostics.
    pilot.multi_reward_gated_basis_fields = _capture_basis
    pilot.fit_weighted_vcg = _fit_ecg_as_proposal_fit
    multi.sample_multi_reward_arm.__globals__["multi_reward_gated_basis_fields"] = (
        _capture_basis
    )
    multi.sample_multi_reward_arm.__globals__["fit_weighted_vcg"] = (
        _fit_ecg_as_proposal_fit
    )
    return multi.run(args)


if __name__ == "__main__":
    run(build_parser().parse_args())
