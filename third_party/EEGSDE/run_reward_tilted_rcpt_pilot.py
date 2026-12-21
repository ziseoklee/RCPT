"""Proposal-only reward-tilted RCPT pilot for EEGSDE/QM9.

This runner adapts the reward-tilted construction in
``../RCPT/notes/active_operations/reward_tilted_rcpt.md``
to EEGSDE's discrete reverse Gaussian transitions.  It intentionally implements
the three proposal-only arms first:

* ``anchor_proposal``: the Feynman--Kac half-reward drift;
* ``vcg_proposal``: an uncalibrated weighted VCG correction;
* ``rcpt_proposal``: the same VCG correction with deletion-LOO RCPT shrinkage.

The Stein divergence is estimated with one or more Rademacher Hutchinson probes.
The runner supports proposal-only sampling, sequential Feynman--Kac importance
weights, and adaptive resampling.  For EEGSDE's explicitly time-dependent reward
predictor it uses a same-state finite difference of the log tilt, including the
term that becomes ``beta_t * partial_t R_t`` in continuous time.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import torch

from configs.datasets_config import get_dataset_info
from energys_prediction.sampling import get_model
from qm9 import dataset
from qm9.analyze import analyze_stability_for_molecules
from qm9.property_prediction import main_qm9_prop, prop_utils
from qm9.utils import compute_mean_mad
from tool.reproducibility import set_seed
from util import utils as diffusion_utils


EEGSDE_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = EEGSDE_ROOT.parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from rcpt.controller import (  # noqa: E402
    DirectCVCalibration,
    NoCalibration,
    RCPTRiskCalibration,
    RegularizedDirectCalibration,
    fit_weighted_vcg,
    weighted_residual_variance,
)


PRIMARY_METHODS = ("anchor_proposal", "vcg_proposal", "rcpt_proposal")
DIRECT_LOO_METHODS = ("directloo_proposal", "regularized_direct_proposal")
SIMPLE_BASELINE_METHODS = (
    "fixed_alpha_025",
    "fixed_alpha_050",
    "fixed_alpha_075",
    "ridge_1e4",
    "ridge_1e3",
    "ridge_1e2",
    "ridge_1e1",
    "norm_clip_025",
    "ema_09",
)
METHODS = PRIMARY_METHODS + DIRECT_LOO_METHODS + SIMPLE_BASELINE_METHODS
DISPLAY_NAMES = {
    "anchor_proposal": "Anchor Proposal",
    "vcg_proposal": "VCG Proposal",
    "rcpt_proposal": "RCPT Proposal",
    "directloo_proposal": "Direct LOO Proposal",
    "regularized_direct_proposal": "Regularized Direct Proposal",
    "fixed_alpha_025": "Fixed alpha 0.25",
    "fixed_alpha_050": "Fixed alpha 0.50",
    "fixed_alpha_075": "Fixed alpha 0.75",
    "ridge_1e4": "Ridge 1e-4",
    "ridge_1e3": "Ridge 1e-3",
    "ridge_1e2": "Ridge 1e-2",
    "ridge_1e1": "Ridge 1e-1",
    "norm_clip_025": "Coefficient norm cap 0.25",
    "ema_09": "Causal EMA 0.9",
}


def load_pickle(path: str):
    import pickle

    with open(path, "rb") as handle:
        return pickle.load(handle)


def load_classifier(model_path: str, args_path: str, device: torch.device):
    classifier_args = load_pickle(args_path)
    classifier_args.device = device
    classifier_args.model_name = "egnn"
    classifier = main_qm9_prop.get_model(classifier_args)
    classifier.load_state_dict(torch.load(model_path, map_location="cpu"))
    classifier = classifier.to(device).eval()
    classifier.requires_grad_(False)
    return classifier


def load_models(args: argparse.Namespace, device: torch.device):
    generator_args = load_pickle(args.args_generators_path)
    reward_args = load_pickle(args.args_reward_path)
    if not hasattr(generator_args, "normalization_factor"):
        generator_args.normalization_factor = 1
    if not hasattr(generator_args, "aggregation_method"):
        generator_args.aggregation_method = "sum"
    generator_args.load_charges = False
    generator_args.batch_size = args.particles
    generator_args.num_workers = 0

    dataloaders, _ = dataset.retrieve_dataloaders(generator_args)
    generator_norms = compute_mean_mad(
        dataloaders, generator_args.conditioning, generator_args.dataset
    )
    reward_norms = compute_mean_mad(
        dataloaders, [args.reward_property], generator_args.dataset
    )
    dataset_info = get_dataset_info(generator_args.dataset, generator_args.remove_h)
    generator, reward_model, _, generator_prop_dist = get_model(
        generator_args,
        reward_args,
        device,
        dataset_info,
        dataloaders["train"],
    )
    generator.load_state_dict(torch.load(args.generators_path, map_location="cpu"))
    reward_model.load_state_dict(torch.load(args.reward_path, map_location="cpu"))
    generator = generator.to(device).eval()
    reward_model = reward_model.to(device).eval()
    generator.requires_grad_(False)
    reward_model.requires_grad_(False)
    if generator_prop_dist is not None:
        generator_prop_dist.set_normalizer(generator_norms)

    classifier = load_classifier(
        args.classifier_path, args.args_classifier_path, device
    )
    return {
        "generator_args": generator_args,
        "dataloaders": dataloaders,
        "generator_norms": generator_norms,
        "reward_norms": reward_norms,
        "dataset_info": dataset_info,
        "generator": generator,
        "reward_model": reward_model,
        "classifier": classifier,
    }


def quantile_target(
    dataloaders,
    property_name: str,
    n_nodes: int,
    quantile: float,
) -> float:
    data = dataloaders["valid"].dataset.data
    values = data[property_name][data["num_atoms"] == n_nodes].float()
    if values.numel() == 0:
        raise ValueError(f"validation split has no molecules with {n_nodes} atoms")
    return float(torch.quantile(values, quantile).item())


def masks(batch_size: int, n_nodes: int, max_nodes: int, device: torch.device):
    node_mask = torch.zeros(batch_size, max_nodes, 1, device=device)
    node_mask[:, :n_nodes] = 1
    edge_mask = node_mask.squeeze(2).unsqueeze(1) * node_mask.squeeze(2).unsqueeze(2)
    diagonal = ~torch.eye(max_nodes, dtype=torch.bool, device=device).unsqueeze(0)
    edge_mask = (edge_mask * diagonal).reshape(batch_size * max_nodes * max_nodes, 1)
    return node_mask, edge_mask


def project_state_field(field: torch.Tensor, node_mask: torch.Tensor, n_dims: int):
    return torch.cat(
        [
            diffusion_utils.remove_mean_with_mask(field[:, :, :n_dims], node_mask),
            field[:, :, n_dims:] * node_mask,
        ],
        dim=2,
    )


def project_basis_fields(
    fields: torch.Tensor, node_mask: torch.Tensor, n_dims: int
) -> torch.Tensor:
    batch_size, basis_size, n_nodes, channels = fields.shape
    expanded_mask = node_mask[:, None].expand(
        batch_size, basis_size, n_nodes, node_mask.shape[-1]
    )
    projected = project_state_field(
        fields.reshape(batch_size * basis_size, n_nodes, channels),
        expanded_mask.reshape(batch_size * basis_size, n_nodes, node_mask.shape[-1]),
        n_dims,
    )
    return projected.reshape(batch_size, basis_size, n_nodes, channels)


def reward_error_gates(
    error: torch.Tensor,
    order: int,
    family: str,
) -> list[torch.Tensor]:
    """Return differentiable scalar gates for the reward-gradient dictionary."""
    if order < 1:
        raise ValueError("basis order must be positive")
    if family == "monomial":
        clipped = error.clamp(min=-3.0, max=3.0)
        return [clipped.pow(index) for index in range(order)]
    if family != "legendre":
        raise ValueError(f"unsupported basis family: {family!r}")
    bounded = torch.tanh(error)
    gates = [torch.ones_like(bounded)]
    if order == 1:
        return gates
    gates.append(bounded)
    for degree in range(2, order):
        gates.append(
            (
                (2 * degree - 1) * bounded * gates[-1]
                - (degree - 1) * gates[-2]
            )
            / degree
        )
    return gates


def multi_reward_gated_basis_fields(
    reverse_variance: torch.Tensor,
    reward_gradients: torch.Tensor,
    reward_errors: torch.Tensor,
    order: int,
    family: str,
) -> torch.Tensor:
    """Expand each reward-gradient field by the same scalar gate family.

    Fields are degree-major: all ungated reward fields come first, followed by
    all degree-one fields, and so on.  Keeping degree zero first preserves the
    canonical Anchor construction, which uses one raw field per reward.
    """
    if reward_gradients.ndim != 4:
        raise ValueError(
            "reward gradients must have shape [batch, rewards, nodes, channels]"
        )
    batch_size, reward_count = reward_gradients.shape[:2]
    if reward_errors.shape != (batch_size, reward_count):
        raise ValueError(
            "reward errors must have shape [batch, rewards] matching gradients"
        )
    gates_by_reward = [
        reward_error_gates(reward_errors[:, reward_index], order, family)
        for reward_index in range(reward_count)
    ]
    return torch.stack(
        [
            reverse_variance
            * reward_gradients[:, reward_index]
            * gates_by_reward[reward_index][degree][:, None, None]
            for degree in range(order)
            for reward_index in range(reward_count)
        ],
        dim=1,
    )


def hutchinson_divergence_fields(
    fields: torch.Tensor,
    state: torch.Tensor,
    node_mask: torch.Tensor,
    n_dims: int,
    samples: int,
    generator: torch.Generator,
):
    if fields.ndim != state.ndim + 1:
        raise ValueError("fields must have shape [particles, basis, nodes, channels]")
    divergences = []
    total_calls = fields.shape[1] * samples
    call_index = 0
    for basis_index in range(fields.shape[1]):
        estimates = []
        for _ in range(samples):
            probe = (
                torch.empty_like(state)
                .bernoulli_(0.5, generator=generator)
                .mul_(2)
                .sub_(1)
            )
            probe = project_state_field(probe * node_mask, node_mask, n_dims)
            call_index += 1
            vector_jacobian = torch.autograd.grad(
                (fields[:, basis_index] * probe).sum(),
                state,
                retain_graph=call_index < total_calls,
                create_graph=False,
            )[0]
            estimates.append((vector_jacobian * probe).flatten(1).sum(dim=1))
        divergences.append(torch.stack(estimates).mean(dim=0))
    return torch.stack(divergences, dim=1)


def scalar_diagnostics(method: str, fit, decision, coefficient: torch.Tensor):
    coefficient = coefficient.reshape(-1)
    if decision is None:
        n_eff = 1.0 / torch.sum(fit.normalized_weights.square())
        return {
            "coefficient": 0.0,
            "coefficients": [0.0] * fit.centered_features.shape[1],
            "coefficient_norm": 0.0,
            "alpha": 0.0,
            "anchor_residual": float(fit.anchor_residual.item()),
            "selected_residual": float(fit.anchor_residual.item()),
            "effective_rank": float(fit.effective_rank.item()),
            "n_eff": float(n_eff.item()),
            "fallback": False,
            "solve_status": "anchor",
            "method": method,
        }
    return {
        "coefficient": float(coefficient[0].item()),
        "coefficients": coefficient.detach().cpu().tolist(),
        "coefficient_norm": float(torch.linalg.vector_norm(coefficient).item()),
        "alpha": float(decision.alpha.item()),
        "anchor_residual": float(fit.anchor_residual.item()),
        "selected_residual": float(decision.selected_training_residual.item()),
        "effective_rank": float(decision.effective_rank.item()),
        "n_eff": float(decision.regression_effective_count.item()),
        "fallback": bool(decision.fallback_event),
        "solve_status": decision.solve_status,
        "method": method,
    }


def frozen_diagnostics(method: str, fit, coefficient: torch.Tensor, alpha: float):
    coefficient = coefficient.reshape(-1)
    selected = weighted_residual_variance(
        fit.centered_response,
        fit.centered_features,
        coefficient.to(torch.float64),
        fit.normalized_weights,
    )
    n_eff = 1.0 / torch.sum(fit.normalized_weights.square())
    return {
        "coefficient": float(coefficient[0].item()),
        "coefficients": coefficient.detach().cpu().tolist(),
        "coefficient_norm": float(torch.linalg.vector_norm(coefficient).item()),
        "alpha": float(alpha),
        "anchor_residual": float(fit.anchor_residual.item()),
        "selected_residual": float(selected.item()),
        "effective_rank": float(fit.effective_rank.item()),
        "n_eff": float(n_eff.item()),
        "fallback": False,
        "solve_status": "frozen_fit8_schedule",
        "method": method,
    }


def sample_arm(
    *,
    method: str,
    generator,
    reward_model,
    context: torch.Tensor,
    reward_target_normalized: float,
    node_mask: torch.Tensor,
    edge_mask: torch.Tensor,
    reward_beta: float,
    ridge: float,
    coefficient_clip: float,
    hutchinson_samples: int,
    loo_method: str,
    anchor_scale: float,
    weight_mode: str,
    resample_ess_fraction: float,
    time_reward_correction: bool,
    basis_order: int,
    hutchinson_seed: int,
    frozen_schedule: list[dict[str, float]] | None = None,
    basis_family: str = "monomial",
    normalize_basis_rms: bool = False,
    regularized_direct_strength: float = 1.0,
):
    batch_size, n_nodes = node_mask.shape[:2]
    if frozen_schedule is not None and len(frozen_schedule) != generator.T:
        raise ValueError(
            f"frozen schedule has {len(frozen_schedule)} steps; expected {generator.T}"
        )
    z = generator.sample_combined_position_feature_noise(batch_size, n_nodes, node_mask)
    weights = torch.full(
        (batch_size,), 1.0 / batch_size, dtype=torch.float64, device=z.device
    )
    log_weights = torch.full(
        (batch_size,), -math.log(batch_size), dtype=torch.float64, device=z.device
    )
    lineages = torch.arange(batch_size, device=z.device)
    hutchinson_generator = torch.Generator(device=z.device)
    hutchinson_generator.manual_seed(hutchinson_seed)
    cumulative_log_normalizer = 0.0
    minimum_ess = float(batch_size)
    resampling_events = 0
    diagnostics = []
    reward_target = z.new_full((batch_size,), reward_target_normalized)
    vcg_controller = NoCalibration(residual_tolerance=1e-6)
    rcpt_controller = RCPTRiskCalibration(
        ridge=ridge,
        residual_tolerance=1e-6,
        loo_method=loo_method,
    )
    directloo_controller = DirectCVCalibration(
        ridge=ridge, residual_tolerance=1e-6
    )
    regularized_direct_controller = RegularizedDirectCalibration(
        regularization_strength=regularized_direct_strength,
        ridge=ridge,
        residual_tolerance=1e-6,
        loo_method=loo_method,
    )

    for step_index, s_int in enumerate(reversed(range(generator.T))):
        s = z.new_full((batch_size, 1), float(s_int) / generator.T)
        t = z.new_full((batch_size, 1), float(s_int + 1) / generator.T)
        gamma_s = generator.gamma(s)
        gamma_t = generator.gamma(t)
        sigma2_t_given_s, sigma_t_given_s, alpha_t_given_s = (
            generator.sigma_and_alpha_t_given_s(gamma_t, gamma_s, z)
        )
        sigma_s = generator.sigma(gamma_s, target_tensor=z)
        sigma_t = generator.sigma(gamma_t, target_tensor=z)
        reverse_sigma = sigma_t_given_s * sigma_s / sigma_t

        with torch.no_grad():
            eps_t = generator.phi(z, t, node_mask, edge_mask, context)
            base_mean = z / alpha_t_given_s - (
                sigma2_t_given_s / alpha_t_given_s / sigma_t
            ) * eps_t

        state = z.detach().requires_grad_(True)
        prediction = reward_model.phi(state, t, node_mask, edge_mask)
        reward = -0.5 * (prediction.reshape(batch_size) - reward_target).square()
        reward_gradient = torch.autograd.grad(
            reward.sum(), state, create_graph=True
        )[0]
        reward_gradient = project_state_field(
            reward_gradient, node_mask, generator.n_dims
        )

        reverse_variance = reverse_sigma.square()
        reward_error = reward_target - prediction.reshape(batch_size)
        gates = reward_error_gates(reward_error, basis_order, basis_family)
        basis_fields = torch.stack(
            [
                reverse_variance
                * reward_gradient
                * gate[:, None, None]
                for gate in gates
            ],
            dim=1,
        )
        basis_fields = project_basis_fields(
            basis_fields, node_mask, generator.n_dims
        )
        raw_divergences = hutchinson_divergence_fields(
            basis_fields,
            state,
            node_mask,
            generator.n_dims,
            hutchinson_samples,
            hutchinson_generator,
        )
        if (
            frozen_schedule is not None
            and "basis_scales" in frozen_schedule[step_index]
        ):
            basis_scales = z.new_tensor(
                frozen_schedule[step_index]["basis_scales"]
            )
        elif normalize_basis_rms:
            active_scalar_count = (
                node_mask.sum() * basis_fields.shape[-1]
            ).clamp_min(1.0)
            basis_scales = torch.sqrt(
                basis_fields.detach().square().sum(dim=(0, 2, 3))
                / active_scalar_count
            ).clamp_min(1e-6)
        else:
            basis_scales = z.new_ones((basis_order,))

        denoise_t = 1.0 - float(t[0].item())
        denoise_s = 1.0 - float(s[0].item())
        beta_t = reward_beta * denoise_t
        beta_s = reward_beta * denoise_s
        score_q = project_state_field(
            -eps_t / sigma_t.clamp_min(1e-8), node_mask, generator.n_dims
        )
        reward_gradient_detached = reward_gradient.detach()
        raw_basis_detached = basis_fields.detach()
        basis_detached = raw_basis_detached / basis_scales[None, :, None, None]
        divergences = raw_divergences / basis_scales[None]
        base_displacement = base_mean - z
        target_score = score_q + beta_t * reward_gradient_detached
        if time_reward_correction:
            with torch.no_grad():
                prediction_at_s = reward_model.phi(
                    state.detach(), s, node_mask, edge_mask
                )
                reward_at_s = -0.5 * (
                    prediction_at_s.reshape(batch_size) - reward_target
                ).square()
            log_tilt_time_increment = beta_s * reward_at_s - beta_t * reward.detach()
        else:
            log_tilt_time_increment = (beta_s - beta_t) * reward.detach()
        canonical_response = log_tilt_time_increment + beta_t * (
            reward_gradient_detached
            * (base_displacement - 0.5 * reverse_variance * score_q)
        ).flatten(1).sum(dim=1)
        raw_feature = raw_divergences.detach() + (
            raw_basis_detached * target_score[:, None]
        ).flatten(2).sum(dim=2)
        feature = divergences.detach() + (
            basis_detached * target_score[:, None]
        ).flatten(2).sum(dim=2)

        # Moving the anchor from 1/2 to ``anchor_scale`` adds the Stein term
        # for (anchor_scale - 1/2) * beta_t * basis_field to its raw FKC rate.
        anchor_response = canonical_response + (
            anchor_scale - 0.5
        ) * beta_t * raw_feature[:, 0]
        fit_weights = (
            torch.full_like(weights, 1.0 / batch_size)
            if weight_mode == "importance" else weights
        )
        fit = fit_weighted_vcg(feature, anchor_response, fit_weights, ridge=ridge)
        decision = None
        coefficient = z.new_zeros((basis_order,))
        if frozen_schedule is not None:
            coefficient = z.new_tensor(frozen_schedule[step_index]["coefficients"])
        elif method != "anchor_proposal":
            if method == "vcg_proposal":
                controller = vcg_controller
            elif method == "directloo_proposal":
                controller = directloo_controller
            elif method == "regularized_direct_proposal":
                controller = regularized_direct_controller
            else:
                controller = rcpt_controller
            decision = controller.apply(
                fit,
                coefficient_clip=(
                    None
                    if method == "regularized_direct_proposal"
                    else coefficient_clip
                ),
            )
            coefficient = decision.coefficients.to(z.dtype)

        anchor_displacement = anchor_scale * beta_t * raw_basis_detached[:, 0]
        selected_correction = torch.sum(
            coefficient[None, :, None, None] * basis_detached, dim=1
        )
        selected_mean = base_mean + anchor_displacement + selected_correction
        with torch.no_grad():
            z = generator.sample_normal(selected_mean, reverse_sigma, node_mask)
            z = project_state_field(z, node_mask, generator.n_dims)

        weight_increment = anchor_response.detach() + torch.sum(
            coefficient.detach()[None] * feature.detach(), dim=1
        )
        resampled = False
        if weight_mode != "none":
            unnormalized = log_weights + weight_increment.to(torch.float64)
            log_normalizer_increment = torch.logsumexp(unnormalized, dim=0)
            cumulative_log_normalizer += float(log_normalizer_increment.item())
            log_weights = unnormalized - log_normalizer_increment
            weights = torch.exp(log_weights)
            ess = float((1.0 / torch.sum(weights.square())).item())
            minimum_ess = min(minimum_ess, ess)
            if (
                weight_mode == "smc"
                and step_index + 1 < generator.T
                and ess < resample_ess_fraction * batch_size
            ):
                indices = torch.multinomial(weights, batch_size, replacement=True)
                z = z.index_select(0, indices)
                lineages = lineages.index_select(0, indices)
                weights.fill_(1.0 / batch_size)
                log_weights.fill_(-math.log(batch_size))
                resampling_events += 1
                resampled = True
        else:
            ess = float(batch_size)

        if frozen_schedule is None:
            record = scalar_diagnostics(method, fit, decision, coefficient)
        else:
            record = frozen_diagnostics(
                method,
                fit,
                coefficient,
                frozen_schedule[step_index].get("alpha", 0.0),
            )
        record.update(
            {
                "step": step_index,
                "diffusion_t": float(t[0].item()),
                "beta": beta_t,
                "basis_family": basis_family,
                "basis_scales": basis_scales.detach().cpu().tolist(),
                "mean_reward": float(reward.detach().mean().item()),
                "mean_feature": float(feature.mean().item()),
                "mean_response": float(anchor_response.mean().item()),
                "mean_weight_increment": float(weight_increment.mean().item()),
                "std_weight_increment": float(
                    weight_increment.to(torch.float64).std(unbiased=False).item()
                ),
                "ess": ess,
                "resampled": resampled,
                "lineage_count": int(torch.unique(lineages).numel()),
                "cumulative_log_normalizer": cumulative_log_normalizer,
            }
        )
        diagnostics.append(record)

    z0 = z.detach()
    with torch.no_grad():
        terminal_reward_prediction = reward_model.phi(
            z0,
            z0.new_zeros((batch_size, 1)),
            node_mask,
            edge_mask,
        )
        x, h = generator.sample_p_xh_given_z0(
            z0, node_mask, edge_mask, context
        )
    smc_summary = {
        "terminal_ess": float((1.0 / torch.sum(weights.square())).item()),
        "minimum_ess": minimum_ess,
        "resampling_events": resampling_events,
        "terminal_lineages": int(torch.unique(lineages).numel()),
        "log_normalizer": cumulative_log_normalizer,
    }
    return x, h, z0, terminal_reward_prediction, weights.detach(), diagnostics, smc_summary


def sample_multi_reward_arm(
    *, method, generator, reward_models, context, reward_targets_normalized,
    node_mask, edge_mask, reward_betas, ridge, coefficient_clip,
    hutchinson_samples, loo_method, anchor_scale, weight_mode,
    resample_ess_fraction, time_reward_correction, hutchinson_seed,
    frozen_schedule=None,
    include_base_drift_basis=False,
    normalize_basis_rms=False,
    reward_basis_order=1,
    reward_basis_family="legendre",
    diagnostic_callback=None,
    regularized_direct_strength=1.0,
):
    """Sample with reward experts and an optional differentiable base-drift expert."""
    batch_size, n_nodes = node_mask.shape[:2]
    reward_count = len(reward_models)
    if reward_basis_order < 1:
        raise ValueError("reward basis order must be positive")
    basis_size = reward_count * reward_basis_order + int(include_base_drift_basis)
    if reward_count < 1:
        raise ValueError("at least one reward model is required")
    if frozen_schedule is not None and len(frozen_schedule) != generator.T:
        raise ValueError("frozen schedule length does not match diffusion steps")
    targets_vector = torch.as_tensor(
        reward_targets_normalized, device=node_mask.device, dtype=node_mask.dtype
    ).reshape(reward_count)
    reward_betas = torch.as_tensor(
        reward_betas, device=node_mask.device, dtype=node_mask.dtype
    ).reshape(reward_count)
    targets = targets_vector[None].expand(batch_size, -1)

    z = generator.sample_combined_position_feature_noise(batch_size, n_nodes, node_mask)
    weights = torch.full(
        (batch_size,), 1.0 / batch_size, dtype=torch.float64, device=z.device
    )
    log_weights = torch.full(
        (batch_size,), -math.log(batch_size), dtype=torch.float64, device=z.device
    )
    lineages = torch.arange(batch_size, device=z.device)
    probe_generator = torch.Generator(device=z.device)
    probe_generator.manual_seed(hutchinson_seed)
    cumulative_log_normalizer = 0.0
    minimum_ess = float(batch_size)
    resampling_events = 0
    diagnostics = []
    vcg_controller = NoCalibration(residual_tolerance=1e-6)
    rcpt_controller = RCPTRiskCalibration(
        ridge=ridge, residual_tolerance=1e-6, loo_method=loo_method
    )
    directloo_controller = DirectCVCalibration(
        ridge=ridge, residual_tolerance=1e-6
    )
    regularized_direct_controller = RegularizedDirectCalibration(
        regularization_strength=regularized_direct_strength,
        ridge=ridge,
        residual_tolerance=1e-6,
        loo_method=loo_method,
    )

    for step_index, s_int in enumerate(reversed(range(generator.T))):
        s = z.new_full((batch_size, 1), float(s_int) / generator.T)
        t = z.new_full((batch_size, 1), float(s_int + 1) / generator.T)
        gamma_s, gamma_t = generator.gamma(s), generator.gamma(t)
        sigma2_t_given_s, sigma_t_given_s, alpha_t_given_s = (
            generator.sigma_and_alpha_t_given_s(gamma_t, gamma_s, z)
        )
        sigma_s = generator.sigma(gamma_s, target_tensor=z)
        sigma_t = generator.sigma(gamma_t, target_tensor=z)
        reverse_sigma = sigma_t_given_s * sigma_s / sigma_t
        reverse_variance = reverse_sigma.square()

        with torch.no_grad():
            eps_t = generator.phi(z, t, node_mask, edge_mask, context)
            base_mean = z / alpha_t_given_s - (
                sigma2_t_given_s / alpha_t_given_s / sigma_t
            ) * eps_t

        state = z.detach().requires_grad_(True)
        predictions = torch.stack(
            [model.phi(state, t, node_mask, edge_mask).reshape(batch_size)
             for model in reward_models], dim=1
        )
        rewards = -0.5 * (predictions - targets).square()
        reward_gradients = []
        for property_index in range(reward_count):
            gradient = torch.autograd.grad(
                rewards[:, property_index].sum(), state,
                create_graph=True, retain_graph=True,
            )[0]
            reward_gradients.append(
                project_state_field(gradient, node_mask, generator.n_dims)
            )
        reward_gradients = torch.stack(reward_gradients, dim=1)
        reward_errors = targets - predictions
        reward_basis_fields = multi_reward_gated_basis_fields(
            reverse_variance,
            reward_gradients,
            reward_errors,
            reward_basis_order,
            reward_basis_family,
        )
        if include_base_drift_basis:
            eps_t_differentiable = generator.phi(
                state, t, node_mask, edge_mask, context
            )
            base_mean_differentiable = state / alpha_t_given_s - (
                sigma2_t_given_s / alpha_t_given_s / sigma_t
            ) * eps_t_differentiable
            base_drift_field = project_state_field(
                base_mean_differentiable - state, node_mask, generator.n_dims
            )
            basis_fields = torch.cat(
                [reward_basis_fields, base_drift_field[:, None]], dim=1
            )
        else:
            basis_fields = reward_basis_fields
        basis_fields = project_basis_fields(basis_fields, node_mask, generator.n_dims)
        raw_divergences = hutchinson_divergence_fields(
            basis_fields, state, node_mask, generator.n_dims,
            hutchinson_samples, probe_generator,
        )
        if (
            frozen_schedule is not None
            and "basis_scales" in frozen_schedule[step_index]
        ):
            basis_scales = z.new_tensor(
                frozen_schedule[step_index]["basis_scales"]
            )
        elif normalize_basis_rms:
            active_scalar_count = (
                node_mask.sum() * basis_fields.shape[-1]
            ).clamp_min(1.0)
            basis_scales = torch.sqrt(
                basis_fields.detach().square().sum(dim=(0, 2, 3))
                / active_scalar_count
            ).clamp_min(1e-6)
        else:
            basis_scales = z.new_ones((basis_size,))

        denoise_t = 1.0 - float(t[0].item())
        denoise_s = 1.0 - float(s[0].item())
        beta_t, beta_s = reward_betas * denoise_t, reward_betas * denoise_s
        score_q = project_state_field(
            -eps_t / sigma_t.clamp_min(1e-8), node_mask, generator.n_dims
        )
        raw_basis_detached = basis_fields.detach()
        basis_detached = (
            raw_basis_detached / basis_scales[None, :, None, None]
        )
        divergences = raw_divergences / basis_scales[None]
        grad_log_tilt = torch.sum(
            beta_t[None, :, None, None] * reward_gradients.detach(), dim=1
        )
        target_score = score_q + grad_log_tilt
        if time_reward_correction:
            with torch.no_grad():
                predictions_at_s = torch.stack(
                    [model.phi(state.detach(), s, node_mask, edge_mask).reshape(batch_size)
                     for model in reward_models], dim=1
                )
                rewards_at_s = -0.5 * (predictions_at_s - targets).square()
            time_increment = torch.sum(
                beta_s[None] * rewards_at_s - beta_t[None] * rewards.detach(), dim=1
            )
        else:
            time_increment = torch.sum(
                (beta_s - beta_t)[None] * rewards.detach(), dim=1
            )
        canonical_response = time_increment + (
            grad_log_tilt * (
                base_mean - z - 0.5 * reverse_variance * score_q
            )
        ).flatten(1).sum(dim=1)
        raw_feature = raw_divergences.detach() + (
            raw_basis_detached * target_score[:, None]
        ).flatten(2).sum(dim=2)
        feature = divergences.detach() + (
            basis_detached * target_score[:, None]
        ).flatten(2).sum(dim=2)
        anchor_response = canonical_response + (anchor_scale - 0.5) * torch.sum(
            beta_t[None] * raw_feature[:, :reward_count], dim=1
        )
        if diagnostic_callback is not None:
            diagnostic_callback(
                step_index=step_index,
                diffusion_t=float(t[0].item()),
                raw_features=raw_feature.detach(),
                response=anchor_response.detach(),
                weights=weights.detach(),
                basis_energy=raw_basis_detached.square().sum(dim=(2, 3)),
                active_scalars=(
                    node_mask.squeeze(2).sum(dim=1) * raw_basis_detached.shape[-1]
                ).detach(),
            )
        fit_weights = (
            torch.full_like(weights, 1.0 / batch_size)
            if weight_mode == "importance" else weights
        )
        fit = fit_weighted_vcg(feature, anchor_response, fit_weights, ridge=ridge)
        decision = None
        coefficient = z.new_zeros((basis_size,))
        if frozen_schedule is not None:
            coefficient = z.new_tensor(frozen_schedule[step_index]["coefficients"])
        elif method != "anchor_proposal":
            if method == "vcg_proposal":
                controller = vcg_controller
            elif method == "directloo_proposal":
                controller = directloo_controller
            elif method == "regularized_direct_proposal":
                controller = regularized_direct_controller
            else:
                controller = rcpt_controller
            decision = controller.apply(
                fit,
                coefficient_clip=(
                    None
                    if method == "regularized_direct_proposal"
                    else coefficient_clip
                ),
            )
            coefficient = decision.coefficients.to(z.dtype)

        anchor_displacement = anchor_scale * torch.sum(
            beta_t[None, :, None, None]
            * raw_basis_detached[:, :reward_count], dim=1
        )
        selected_correction = torch.sum(
            coefficient[None, :, None, None] * basis_detached, dim=1
        )
        with torch.no_grad():
            z = generator.sample_normal(
                base_mean + anchor_displacement + selected_correction,
                reverse_sigma, node_mask,
            )
            z = project_state_field(z, node_mask, generator.n_dims)

        weight_increment = anchor_response.detach() + torch.sum(
            coefficient.detach()[None] * feature.detach(), dim=1
        )
        resampled = False
        if weight_mode != "none":
            unnormalized = log_weights + weight_increment.to(torch.float64)
            log_normalizer_increment = torch.logsumexp(unnormalized, dim=0)
            cumulative_log_normalizer += float(log_normalizer_increment.item())
            log_weights = unnormalized - log_normalizer_increment
            weights = torch.exp(log_weights)
            ess = float((1.0 / torch.sum(weights.square())).item())
            minimum_ess = min(minimum_ess, ess)
            if (weight_mode == "smc" and step_index + 1 < generator.T
                    and ess < resample_ess_fraction * batch_size):
                indices = torch.multinomial(weights, batch_size, replacement=True)
                z = z.index_select(0, indices)
                lineages = lineages.index_select(0, indices)
                weights.fill_(1.0 / batch_size)
                log_weights.fill_(-math.log(batch_size))
                resampling_events += 1
                resampled = True
        else:
            ess = float(batch_size)

        if frozen_schedule is None:
            record = scalar_diagnostics(method, fit, decision, coefficient)
        else:
            record = frozen_diagnostics(
                method, fit, coefficient,
                frozen_schedule[step_index].get("alpha", 0.0),
            )
        record.update({
            "step": step_index,
            "diffusion_t": float(t[0].item()),
            "basis_scales": basis_scales.detach().cpu().tolist(),
            "betas": beta_t.detach().cpu().tolist(),
            "mean_rewards": rewards.detach().mean(dim=0).cpu().tolist(),
            "mean_total_reward": float(
                torch.sum(beta_t[None] * rewards.detach(), dim=1).mean().item()
            ),
            "mean_feature": float(feature.mean().item()),
            "mean_response": float(anchor_response.mean().item()),
            "mean_weight_increment": float(weight_increment.mean().item()),
            "std_weight_increment": float(
                weight_increment.to(torch.float64).std(unbiased=False).item()
            ),
            "ess": ess,
            "resampled": resampled,
            "lineage_count": int(torch.unique(lineages).numel()),
            "cumulative_log_normalizer": cumulative_log_normalizer,
        })
        diagnostics.append(record)

    z0 = z.detach()
    with torch.no_grad():
        terminal_predictions = torch.stack(
            [model.phi(z0, z0.new_zeros((batch_size, 1)), node_mask, edge_mask)
             .reshape(batch_size) for model in reward_models], dim=1
        )
        x, h = generator.sample_p_xh_given_z0(z0, node_mask, edge_mask, context)
    smc_summary = {
        "terminal_ess": float((1.0 / torch.sum(weights.square())).item()),
        "minimum_ess": minimum_ess,
        "resampling_events": resampling_events,
        "terminal_lineages": int(torch.unique(lineages).numel()),
        "log_normalizer": cumulative_log_normalizer,
    }
    return x, h, z0, terminal_predictions, weights.detach(), diagnostics, smc_summary


def evaluate_classifier(classifier, x, one_hot, node_mask, edge_mask):
    batch_size, n_nodes = x.shape[:2]
    atom_positions = x.reshape(batch_size * n_nodes, -1).float()
    atom_features = one_hot.reshape(batch_size * n_nodes, -1).float()
    atom_mask = node_mask.reshape(batch_size * n_nodes, -1).float()
    edges = prop_utils.get_adj_matrix(n_nodes, batch_size, x.device)
    return classifier(
        h0=atom_features,
        x=atom_positions,
        edges=edges,
        edge_attr=None,
        node_mask=atom_mask,
        edge_mask=edge_mask.float(),
        n_nodes=n_nodes,
    )


def aggregate_diagnostics(records):
    finite = lambda key: [
        float(row[key]) for row in records if math.isfinite(float(row[key]))
    ]

    def mean(key):
        values = finite(key)
        return sum(values) / len(values) if values else math.nan

    anchor = finite("anchor_residual")
    selected = finite("selected_residual")
    ratios = [s / a for s, a in zip(selected, anchor) if a > 1e-16]
    return {
        "mean_coefficient": mean("coefficient"),
        "mean_alpha": mean("alpha"),
        "mean_anchor_residual": mean("anchor_residual"),
        "mean_selected_residual": mean("selected_residual"),
        "mean_selected_to_anchor_ratio": (
            sum(ratios) / len(ratios) if ratios else math.nan
        ),
        "mean_effective_rank": mean("effective_rank"),
        "mean_regression_n_eff": mean("n_eff"),
        "fallback_fraction": sum(bool(row["fallback"]) for row in records)
        / len(records),
    }


def run(args: argparse.Namespace):
    if args.particles < 2:
        raise ValueError("the finite-particle pilot requires at least two particles")
    if args.batches < 1 or args.hutchinson_samples < 1:
        raise ValueError("batches and hutchinson-samples must be positive")
    if args.deploy_particles < 2 or args.deploy_batches < 1:
        raise ValueError("deploy-particles must be at least two and deploy-batches positive")
    if args.basis_order < 1:
        raise ValueError("basis-order must be positive")
    if args.basis_family == "legendre" and not args.normalize_basis_rms:
        raise ValueError("the Legendre stress basis requires --normalize-basis-rms")
    if args.protocol == "fit_deploy" and args.particles <= args.basis_order:
        raise ValueError(
            "fit particles must exceed basis order for the fit/deploy stress test"
        )
    if not math.isfinite(args.anchor_scale):
        raise ValueError("anchor-scale must be finite")
    if not 0.0 < args.resample_ess_fraction <= 1.0:
        raise ValueError("resample-ess-fraction must lie in (0, 1]")
    if not 0.0 <= args.conditioning_quantile <= 1.0:
        raise ValueError("conditioning-quantile must lie in [0, 1]")
    if not 0.0 <= args.reward_quantile <= 1.0:
        raise ValueError("reward-quantile must lie in [0, 1]")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_models(args, device)
    generator_args = loaded["generator_args"]
    dataloaders = loaded["dataloaders"]
    generator_norms = loaded["generator_norms"]
    reward_norms = loaded["reward_norms"]
    dataset_info = loaded["dataset_info"]
    generator = loaded["generator"]
    reward_model = loaded["reward_model"]
    classifier = loaded["classifier"]

    conditioning_property = generator_args.conditioning[0]
    conditioning_target = quantile_target(
        dataloaders,
        conditioning_property,
        args.n_nodes,
        args.conditioning_quantile,
    )
    reward_target = quantile_target(
        dataloaders,
        args.reward_property,
        args.n_nodes,
        args.reward_quantile,
    )
    conditioning_normalized = (
        conditioning_target - float(generator_norms[conditioning_property]["mean"])
    ) / float(generator_norms[conditioning_property]["mad"])
    reward_normalized = (
        reward_target - float(reward_norms[args.reward_property]["mean"])
    ) / float(reward_norms[args.reward_property]["mad"])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.info(
        "Pilot target: %s=%.6f (q=%.2f), reward %s=%.6f (q=%.2f)",
        conditioning_property,
        conditioning_target,
        args.conditioning_quantile,
        args.reward_property,
        reward_target,
        args.reward_quantile,
    )

    summary = {
        "pilot_kind": "reward_tilted_discrete_hutchinson",
        "exact_smc": False,
        "feynman_kac_weighting": args.weight_mode != "none",
        "adaptive_resampling": args.weight_mode == "smc",
        "time_dependent_reward_correction": args.time_reward_correction,
        "protocol": args.protocol,
        "config": vars(args),
        "device": str(device),
        "conditioning_property": conditioning_property,
        "conditioning_target": conditioning_target,
        "reward_target": reward_target,
        "methods": {},
    }
    max_nodes = dataset_info["max_n_nodes"]

    for method in args.methods:
        method_start = time.monotonic()
        all_x = []
        all_one_hot = []
        all_masks = []
        all_eval_predictions = []
        all_reward_predictions = []
        all_weights = []
        all_smc_summaries = []
        all_batch_indices = []
        all_diagnostics = []
        fit_diagnostics = []
        frozen_schedule = None
        if args.protocol == "fit_deploy":
            if method == "anchor_proposal":
                frozen_schedule = [
                    {
                        "coefficients": [0.0] * args.basis_order,
                        "alpha": 0.0,
                    }
                    for _ in range(generator.T)
                ]
            else:
                set_seed(args.fit_seed)
                fit_node_mask, fit_edge_mask = masks(
                    args.particles, args.n_nodes, max_nodes, device
                )
                fit_context = fit_node_mask * conditioning_normalized
                _, _, _, _, _, fit_diagnostics, _ = sample_arm(
                    method=method,
                    generator=generator,
                    reward_model=reward_model,
                    context=fit_context,
                    reward_target_normalized=reward_normalized,
                    node_mask=fit_node_mask,
                    edge_mask=fit_edge_mask,
                    reward_beta=args.reward_beta,
                    ridge=args.ridge,
                    coefficient_clip=args.coefficient_clip,
                    hutchinson_samples=args.hutchinson_samples,
                    loo_method=args.loo_method,
                    anchor_scale=args.anchor_scale,
                    weight_mode=args.weight_mode,
                    resample_ess_fraction=args.resample_ess_fraction,
                    time_reward_correction=args.time_reward_correction,
                    basis_order=args.basis_order,
                    hutchinson_seed=args.fit_seed + args.hutchinson_seed_offset,
                    basis_family=args.basis_family,
                    normalize_basis_rms=args.normalize_basis_rms,
                )
                frozen_schedule = [
                    {
                        "coefficients": row["coefficients"],
                        "alpha": row["alpha"],
                        "basis_scales": row["basis_scales"],
                    }
                    for row in fit_diagnostics
                ]
                with open(output_dir / f"{method}_fit_diagnostics.json", "w") as handle:
                    json.dump(fit_diagnostics, handle, indent=2)

        run_batches = args.deploy_batches if args.protocol == "fit_deploy" else args.batches
        run_particles = args.deploy_particles if args.protocol == "fit_deploy" else args.particles
        run_seed = args.deploy_seed if args.protocol == "fit_deploy" else args.seed
        for batch_index in range(run_batches):
            set_seed(run_seed + batch_index)
            node_mask, edge_mask = masks(
                run_particles, args.n_nodes, max_nodes, device
            )
            context = node_mask * conditioning_normalized
            (
                x,
                h,
                _,
                reward_prediction,
                terminal_weights,
                diagnostics,
                smc_summary,
            ) = sample_arm(
                method=method,
                generator=generator,
                reward_model=reward_model,
                context=context,
                reward_target_normalized=reward_normalized,
                node_mask=node_mask,
                edge_mask=edge_mask,
                reward_beta=args.reward_beta,
                ridge=args.ridge,
                coefficient_clip=args.coefficient_clip,
                hutchinson_samples=args.hutchinson_samples,
                loo_method=args.loo_method,
                anchor_scale=args.anchor_scale,
                weight_mode=args.weight_mode,
                resample_ess_fraction=args.resample_ess_fraction,
                time_reward_correction=args.time_reward_correction,
                basis_order=args.basis_order,
                hutchinson_seed=(
                    run_seed + batch_index + args.hutchinson_seed_offset
                ),
                frozen_schedule=frozen_schedule,
                basis_family=args.basis_family,
                normalize_basis_rms=args.normalize_basis_rms,
            )
            with torch.no_grad():
                evaluator_prediction = evaluate_classifier(
                    classifier, x, h["categorical"], node_mask, edge_mask
                )
            all_x.append(x.cpu())
            all_one_hot.append(h["categorical"].cpu())
            all_masks.append(node_mask.squeeze(2).cpu())
            all_eval_predictions.append(evaluator_prediction.cpu())
            all_reward_predictions.append(reward_prediction.cpu())
            all_weights.append(terminal_weights.cpu())
            all_smc_summaries.append(smc_summary)
            all_batch_indices.append(
                torch.full((run_particles,), batch_index, dtype=torch.long)
            )
            for row in diagnostics:
                row["batch"] = batch_index
            all_diagnostics.extend(diagnostics)

        x_cpu = torch.cat(all_x)
        one_hot_cpu = torch.cat(all_one_hot)
        masks_cpu = torch.cat(all_masks)
        evaluator_normalized = torch.cat(all_eval_predictions)
        reward_model_normalized = torch.cat(all_reward_predictions).reshape(-1)
        sample_weights = torch.cat(all_weights).to(torch.float64) / run_batches
        batch_indices = torch.cat(all_batch_indices)
        reward_mean = float(reward_norms[args.reward_property]["mean"])
        reward_mad = float(reward_norms[args.reward_property]["mad"])
        evaluator_physical = reward_mad * evaluator_normalized + reward_mean
        reward_model_physical = reward_mad * reward_model_normalized + reward_mean
        evaluator_mae = float(
            torch.mean(torch.abs(evaluator_physical - reward_target)).item()
        )
        reward_model_mae = float(
            torch.mean(torch.abs(reward_model_physical - reward_target)).item()
        )
        weighted_evaluator_mae = float(
            torch.sum(
                sample_weights
                * torch.abs(evaluator_physical.to(torch.float64) - reward_target)
            ).item()
        )
        weighted_reward_model_mae = float(
            torch.sum(
                sample_weights
                * torch.abs(reward_model_physical.to(torch.float64) - reward_target)
            ).item()
        )
        stability, _ = analyze_stability_for_molecules(
            {
                "one_hot": one_hot_cpu,
                "x": x_cpu,
                "node_mask": masks_cpu,
            },
            dataset_info,
            rdkit=False,
        )
        method_summary = {
            "display_name": DISPLAY_NAMES[method],
            "samples": int(x_cpu.shape[0]),
            "evaluator_mae": evaluator_mae,
            "reward_model_mae": reward_model_mae,
            "weighted_evaluator_mae": weighted_evaluator_mae,
            "weighted_reward_model_mae": weighted_reward_model_mae,
            "evaluator_prediction_mean": float(evaluator_physical.mean().item()),
            "evaluator_prediction_std": float(evaluator_physical.std().item()),
            "mol_stable": float(stability["mol_stable"]),
            "atom_stable": float(stability["atm_stable"]),
            "runtime_seconds": time.monotonic() - method_start,
            "feynman_kac": {
                "weight_mode": args.weight_mode,
                "mean_terminal_ess": float(
                    sum(row["terminal_ess"] for row in all_smc_summaries)
                    / len(all_smc_summaries)
                ),
                "mean_minimum_ess": float(
                    sum(row["minimum_ess"] for row in all_smc_summaries)
                    / len(all_smc_summaries)
                ),
                "total_resampling_events": int(
                    sum(row["resampling_events"] for row in all_smc_summaries)
                ),
                "mean_terminal_lineages": float(
                    sum(row["terminal_lineages"] for row in all_smc_summaries)
                    / len(all_smc_summaries)
                ),
                "mean_log_normalizer": float(
                    sum(row["log_normalizer"] for row in all_smc_summaries)
                    / len(all_smc_summaries)
                ),
                "batches": all_smc_summaries,
            },
            "controller": aggregate_diagnostics(all_diagnostics),
        }
        if fit_diagnostics:
            method_summary["fit_controller"] = aggregate_diagnostics(fit_diagnostics)
        summary["methods"][method] = method_summary
        torch.save(
            {
                "positions": x_cpu,
                "one_hot": one_hot_cpu,
                "node_mask": masks_cpu,
                "evaluator_prediction": evaluator_physical,
                "reward_model_prediction": reward_model_physical,
                "sample_weight": sample_weights,
                "batch": batch_indices,
            },
            output_dir / f"{method}_samples.pt",
        )
        with open(output_dir / f"{method}_diagnostics.json", "w") as handle:
            json.dump(all_diagnostics, handle, indent=2)
        logging.info("%s: %s", DISPLAY_NAMES[method], method_summary)

    with open(output_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generators-path", default="pretrained_models/cEDM_mu/generative_model_ema_2020.npy")
    parser.add_argument("--args-generators-path", default="pretrained_models/cEDM_mu/args_2020.pickle")
    parser.add_argument("--reward-path", default="pretrained_models/predict_alpha/model_ema_2000.npy")
    parser.add_argument("--args-reward-path", default="pretrained_models/predict_alpha/args_2000.pickle")
    parser.add_argument("--classifier-path", default="pretrained_models/evaluate_alpha/best_checkpoint.npy")
    parser.add_argument("--args-classifier-path", default="pretrained_models/evaluate_alpha/args.pickle")
    parser.add_argument("--reward-property", default="alpha")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--protocol", choices=("online", "fit_deploy"), default="online")
    parser.add_argument("--fit-seed", type=int, default=271828)
    parser.add_argument("--deploy-particles", type=int, default=32)
    parser.add_argument("--deploy-batches", type=int, default=1)
    parser.add_argument("--deploy-seed", type=int, default=314159)
    parser.add_argument("--n-nodes", type=int, default=19)
    parser.add_argument("--conditioning-quantile", type=float, default=0.5)
    parser.add_argument("--reward-quantile", type=float, default=0.8)
    parser.add_argument("--reward-beta", type=float, default=1.0)
    parser.add_argument("--anchor-scale", type=float, default=0.5)
    parser.add_argument(
        "--weight-mode",
        choices=("none", "importance", "smc"),
        default="none",
        help="sequential Feynman--Kac weighting; smc additionally resamples",
    )
    parser.add_argument("--resample-ess-fraction", type=float, default=0.5)
    parser.add_argument(
        "--no-time-reward-correction",
        action="store_false",
        dest="time_reward_correction",
        help="omit the explicit time dependence of EEGSDE's reward predictor",
    )
    parser.set_defaults(time_reward_correction=True)
    parser.add_argument("--ridge", type=float, default=1e-8)
    parser.add_argument("--coefficient-clip", type=float, default=2.0)
    parser.add_argument("--hutchinson-samples", type=int, default=1)
    parser.add_argument("--hutchinson-seed-offset", type=int, default=1000003)
    parser.add_argument(
        "--basis-order",
        type=int,
        default=1,
        help="number of polynomially gated reward-gradient expert fields",
    )
    parser.add_argument(
        "--basis-family",
        choices=("monomial", "legendre"),
        default="monomial",
        help="reward-error gate family; legendre uses tanh-bounded orthogonal polynomials",
    )
    parser.add_argument(
        "--normalize-basis-rms",
        action="store_true",
        help="fit per-step field RMS scales and freeze them for deployment",
    )
    parser.add_argument("--loo-method", choices=("deletion", "leverage"), default="deletion")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--output-dir",
        default="outputs/reward_tilted_rcpt_pilot/mu_to_alpha_n8_b1_seed1234",
    )
    return parser


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
    run(build_parser().parse_args())
