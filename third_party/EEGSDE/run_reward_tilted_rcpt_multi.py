"""Practical alpha+gap RCPT benchmark on the mu-conditioned EEGSDE model.

Only Anchor, VCG, and RCPT are compared.  The target is one actual validation
molecule, so its (mu, alpha, gap) combination is jointly feasible.  Alpha and
gap are absent from the base generator conditioning and provide two distinct
reward-gradient experts.  Run once with ``--weight-mode none`` for proposal-only
sampling and once with ``--weight-mode smc`` for Feynman--Kac SMC.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import torch

from configs.datasets_config import get_dataset_info
from energys_prediction.sampling import get_model
from qm9 import dataset
from qm9.analyze import analyze_stability_for_molecules
from qm9.utils import compute_mean_mad
from tool.reproducibility import set_seed

from run_reward_tilted_rcpt_pilot import (
    DISPLAY_NAMES,
    METHODS,
    PRIMARY_METHODS,
    aggregate_diagnostics,
    evaluate_classifier,
    load_classifier,
    load_pickle,
    masks,
    sample_multi_reward_arm,
)


PROPERTIES = ("alpha", "gap")

SIMPLE_BASELINE_SPECS = {
    "fixed_alpha_025": {"scale": 0.25},
    "fixed_alpha_050": {"scale": 0.50},
    "fixed_alpha_075": {"scale": 0.75},
    "ridge_1e4": {"ridge": 1e-4},
    "ridge_1e3": {"ridge": 1e-3},
    "ridge_1e2": {"ridge": 1e-2},
    "ridge_1e1": {"ridge": 1e-1},
    "norm_clip_025": {"norm_clip": 0.25},
    "ema_09": {"ema_beta": 0.9},
}


def transform_vcg_schedule(records, method):
    """Apply a predeclared deterministic post-fit rule to a VCG schedule."""
    spec = SIMPLE_BASELINE_SPECS.get(method, {})
    scale = float(spec.get("scale", 1.0))
    ema_beta = float(spec.get("ema_beta", 0.0))
    norm_clip = spec.get("norm_clip")
    previous = None
    schedule = []
    for row in records:
        coefficient = torch.as_tensor(row["coefficients"], dtype=torch.float64)
        coefficient = coefficient * scale
        if previous is not None and ema_beta > 0.0:
            coefficient = ema_beta * previous + (1.0 - ema_beta) * coefficient
        if norm_clip is not None:
            norm = float(torch.linalg.vector_norm(coefficient))
            if norm > float(norm_clip):
                coefficient = coefficient * (float(norm_clip) / norm)
        previous = coefficient
        schedule.append(
            {
                "coefficients": coefficient.tolist(),
                "alpha": scale if "scale" in spec else 1.0,
                "basis_scales": row["basis_scales"],
            }
        )
    return schedule


def _checkpoint_paths(property_name: str):
    return {
        "reward": f"pretrained_models/predict_{property_name}/model_ema_2000.npy",
        "reward_args": f"pretrained_models/predict_{property_name}/args_2000.pickle",
        "evaluator": f"pretrained_models/evaluate_{property_name}/best_checkpoint.npy",
        "evaluator_args": f"pretrained_models/evaluate_{property_name}/args.pickle",
    }


def load_models(args, device):
    generator_args = load_pickle(args.args_generators_path)
    if not hasattr(generator_args, "normalization_factor"):
        generator_args.normalization_factor = 1
    if not hasattr(generator_args, "aggregation_method"):
        generator_args.aggregation_method = "sum"
    generator_args.load_charges = False
    generator_args.batch_size = max(args.fit_particles, args.deploy_particles)
    generator_args.num_workers = 0
    dataloaders, _ = dataset.retrieve_dataloaders(generator_args)
    property_names = list(generator_args.conditioning) + list(PROPERTIES)
    property_norms = compute_mean_mad(
        dataloaders, property_names, generator_args.dataset
    )
    dataset_info = get_dataset_info(generator_args.dataset, generator_args.remove_h)

    reward_models = []
    generator = None
    generator_prop_dist = None
    for property_index, property_name in enumerate(PROPERTIES):
        paths = _checkpoint_paths(property_name)
        reward_args = load_pickle(paths["reward_args"])
        candidate_generator, reward_model, _, candidate_prop_dist = get_model(
            generator_args,
            reward_args,
            device,
            dataset_info,
            dataloaders["train"],
        )
        if property_index == 0:
            generator = candidate_generator
            generator_prop_dist = candidate_prop_dist
            generator.load_state_dict(
                torch.load(args.generators_path, map_location="cpu")
            )
        reward_model.load_state_dict(torch.load(paths["reward"], map_location="cpu"))
        reward_models.append(reward_model.to(device).eval().requires_grad_(False))
        if property_index > 0:
            del candidate_generator, candidate_prop_dist

    generator = generator.to(device).eval().requires_grad_(False)
    if args.diffusion_steps is not None:
        generator.T = args.diffusion_steps
    if generator_prop_dist is not None:
        generator_prop_dist.set_normalizer(property_norms)
    evaluators = []
    for property_name in PROPERTIES:
        paths = _checkpoint_paths(property_name)
        evaluators.append(
            load_classifier(paths["evaluator"], paths["evaluator_args"], device)
        )
    conditioning_evaluator = load_classifier(
        "pretrained_models/evaluate_mu/best_checkpoint.npy",
        "pretrained_models/evaluate_mu/args.pickle",
        device,
    )
    return {
        "generator_args": generator_args,
        "dataloaders": dataloaders,
        "property_norms": property_norms,
        "dataset_info": dataset_info,
        "generator": generator,
        "reward_models": reward_models,
        "evaluators": evaluators,
        "conditioning_evaluator": conditioning_evaluator,
    }


def select_feasible_target(dataloaders, property_norms, n_nodes, quantile):
    data = dataloaders["valid"].dataset.data
    candidates = torch.where(data["num_atoms"] == n_nodes)[0]
    if candidates.numel() == 0:
        raise ValueError(f"validation split has no molecules with {n_nodes} atoms")
    standardized = []
    for property_name in PROPERTIES:
        mean = float(property_norms[property_name]["mean"])
        mad = float(property_norms[property_name]["mad"])
        standardized.append((data[property_name][candidates].float() - mean) / mad)
    standardized = torch.stack(standardized, dim=1)
    # The minimum component makes both properties hard in the requested high
    # direction; selecting an observed row preserves joint feasibility.
    score = standardized.min(dim=1).values
    order = torch.argsort(score)
    rank = int(round(quantile * (order.numel() - 1)))
    candidate_offset = int(order[rank].item())
    row = int(candidates[candidate_offset].item())
    target = {
        "validation_row": row,
        "qm9_index": int(data["index"][row].item()),
        "selection_quantile": quantile,
        "selection_score": float(score[candidate_offset].item()),
        "n_nodes": n_nodes,
        "mu": float(data["mu"][row].item()),
        "alpha": float(data["alpha"][row].item()),
        "gap": float(data["gap"][row].item()),
    }
    return target


def physical_predictions(normalized, properties, property_norms):
    columns = []
    for index, property_name in enumerate(properties):
        mean = float(property_norms[property_name]["mean"])
        mad = float(property_norms[property_name]["mad"])
        columns.append(normalized[:, index].reshape(-1) * mad + mean)
    return torch.stack(columns, dim=1)


def weighted_mean(values, weights):
    return float(torch.sum(values.to(torch.float64) * weights).item())


def metric_summary(
    evaluator_physical,
    reward_physical,
    conditioning_physical,
    sample_weights,
    target,
    property_norms,
    success_tolerance,
):
    target_vector = evaluator_physical.new_tensor([target[p] for p in PROPERTIES])
    mads = evaluator_physical.new_tensor(
        [float(property_norms[p]["mad"]) for p in PROPERTIES]
    )
    evaluator_error = torch.abs(evaluator_physical - target_vector) / mads
    reward_error = torch.abs(reward_physical - target_vector) / mads
    evaluator_l1 = evaluator_error.mean(dim=1)
    reward_l1 = reward_error.mean(dim=1)
    evaluator_l2 = evaluator_error.square().mean(dim=1).sqrt()
    evaluator_success = (evaluator_error <= success_tolerance).all(dim=1).float()
    reward_success = (reward_error <= success_tolerance).all(dim=1).float()
    disagreement = torch.abs(evaluator_physical - reward_physical).div(mads).mean(dim=1)
    optimism = evaluator_l1 - reward_l1
    mu_mad = float(property_norms["mu"]["mad"])
    conditioning_error = torch.abs(conditioning_physical - target["mu"]) / mu_mad

    result = {
        "evaluator_joint_standardized_mae": weighted_mean(
            evaluator_l1, sample_weights
        ),
        "evaluator_joint_standardized_rmse": weighted_mean(
            evaluator_l2, sample_weights
        ),
        "guidance_joint_standardized_mae": weighted_mean(reward_l1, sample_weights),
        "evaluator_joint_success_rate": weighted_mean(
            evaluator_success, sample_weights
        ),
        "guidance_joint_success_rate": weighted_mean(reward_success, sample_weights),
        "reward_evaluator_disagreement": weighted_mean(disagreement, sample_weights),
        "reward_optimism_gap": weighted_mean(optimism, sample_weights),
        "conditioning_mu_standardized_mae": weighted_mean(
            conditioning_error, sample_weights
        ),
        "success_tolerance_mad": success_tolerance,
        "per_property": {},
    }
    for index, property_name in enumerate(PROPERTIES):
        result["per_property"][property_name] = {
            "evaluator_standardized_mae": weighted_mean(
                evaluator_error[:, index], sample_weights
            ),
            "guidance_standardized_mae": weighted_mean(
                reward_error[:, index], sample_weights
            ),
            "evaluator_physical_mae": weighted_mean(
                torch.abs(evaluator_physical[:, index] - target_vector[index]),
                sample_weights,
            ),
            "guidance_physical_mae": weighted_mean(
                torch.abs(reward_physical[:, index] - target_vector[index]),
                sample_weights,
            ),
        }
    return result


def run(args):
    if args.reward_basis_order < 1:
        raise ValueError("reward-basis-order must be positive")
    if args.reward_basis_order == 1:
        basis_names = ["alpha_reward_gradient", "gap_reward_gradient"]
    else:
        basis_names = [
            f"{property_name}_reward_gradient:{args.reward_basis_family}{degree}"
            for degree in range(args.reward_basis_order)
            for property_name in PROPERTIES
        ]
    if args.include_base_drift_basis:
        basis_names.append("base_reverse_drift")
    basis_size = len(basis_names)
    if args.fit_particles <= basis_size:
        raise ValueError(
            f"fit-particles ({args.fit_particles}) must exceed basis size ({basis_size})"
        )
    if args.deploy_particles < 2 or args.deploy_batches < 1:
        raise ValueError("deployment size must be positive")
    if not 0 <= args.target_quantile <= 1:
        raise ValueError("target-quantile must lie in [0, 1]")
    if len(args.reward_betas) != len(PROPERTIES):
        raise ValueError("provide one reward beta for alpha and one for gap")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_models(args, device)
    generator_args = loaded["generator_args"]
    generator = loaded["generator"]
    property_norms = loaded["property_norms"]
    target = select_feasible_target(
        loaded["dataloaders"], property_norms, args.n_nodes, args.target_quantile
    )
    conditioning_property = generator_args.conditioning[0]
    if conditioning_property != "mu":
        raise ValueError("this benchmark expects the mu-conditioned checkpoint")
    conditioning_normalized = (
        target["mu"] - float(property_norms["mu"]["mean"])
    ) / float(property_norms["mu"]["mad"])
    reward_targets_normalized = torch.tensor(
        [
            (target[p] - float(property_norms[p]["mean"]))
            / float(property_norms[p]["mad"])
            for p in PROPERTIES
        ],
        device=device,
    )
    reward_betas = torch.tensor(args.reward_betas, device=device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    max_nodes = loaded["dataset_info"]["max_n_nodes"]
    summary = {
        "benchmark": "mu_conditioned_alpha_gap_reward_tilt",
        "properties": list(PROPERTIES),
        "basis": basis_names,
        "basis_size": basis_size,
        "target": target,
        "weight_mode": args.weight_mode,
        "proposal_only": args.weight_mode == "none",
        "feynman_kac_weighting": args.weight_mode in {"importance", "smc"},
        "exact_smc": False,
        "time_dependent_rewards": True,
        "online_fit_output": bool(args.online_fit_output),
        "trajectory_budget": (
            args.deploy_particles * args.deploy_batches
            if args.online_fit_output
            else args.fit_particles + args.deploy_particles * args.deploy_batches
        ),
        "device": str(device),
        "config": vars(args),
        "metric_directions": {
            "target_errors": "lower_is_better",
            "joint_success_rate": "higher_is_better",
            "reward_evaluator_disagreement": "lower_is_better",
            "reward_optimism_gap": "zero_is_best; positive_means_guidance_is_optimistic",
            "stability_validity_uniqueness": "higher_is_better",
            "ess_and_lineages": "higher_is_better",
        },
        "methods": {},
    }

    if device.type == "cuda":
        summary["hardware"] = {
            "gpu_name": torch.cuda.get_device_name(device),
            "gpu_total_memory_gb": float(
                torch.cuda.get_device_properties(device).total_memory / 2**30
            ),
        }

    for method in args.methods:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        method_start = time.monotonic()
        method_base_basis = (
            args.include_base_drift_basis and method != "anchor_proposal"
        )
        method_basis_size = (
            len(PROPERTIES) * args.reward_basis_order + int(method_base_basis)
        )
        method_normalize_basis = args.normalize_basis_rms and method != "anchor_proposal"
        frozen_schedule = None
        fit_diagnostics = []
        method_spec = SIMPLE_BASELINE_SPECS.get(method, {})
        method_ridge = float(method_spec.get("ridge", args.ridge))
        fit_method = (
            "rcpt_proposal"
            if method == "rcpt_proposal"
            else "regularized_direct_proposal"
            if method == "regularized_direct_proposal"
            else "directloo_proposal"
            if method == "directloo_proposal"
            else "vcg_proposal"
        )
        if method == "anchor_proposal":
            frozen_schedule = [
                {"coefficients": [0.0] * method_basis_size, "alpha": 0.0}
                for _ in range(generator.T)
            ]
        elif not args.online_fit_output:
            set_seed(args.fit_seed)
            fit_mask, fit_edges = masks(
                args.fit_particles, args.n_nodes, max_nodes, device
            )
            fit_context = fit_mask * conditioning_normalized
            _, _, _, _, _, fit_diagnostics, _ = sample_multi_reward_arm(
                method=fit_method,
                generator=generator,
                reward_models=loaded["reward_models"],
                context=fit_context,
                reward_targets_normalized=reward_targets_normalized,
                node_mask=fit_mask,
                edge_mask=fit_edges,
                reward_betas=reward_betas,
                ridge=method_ridge,
                coefficient_clip=args.coefficient_clip,
                hutchinson_samples=args.hutchinson_samples,
                loo_method=args.loo_method,
                anchor_scale=args.anchor_scale,
                weight_mode=args.weight_mode,
                resample_ess_fraction=args.resample_ess_fraction,
                time_reward_correction=True,
                hutchinson_seed=args.fit_seed + args.hutchinson_seed_offset,
                include_base_drift_basis=method_base_basis,
                normalize_basis_rms=method_normalize_basis,
                reward_basis_order=args.reward_basis_order,
                reward_basis_family=args.reward_basis_family,
                regularized_direct_strength=args.regularized_direct_strength,
            )
            if method in SIMPLE_BASELINE_SPECS:
                frozen_schedule = transform_vcg_schedule(fit_diagnostics, method)
            else:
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

        positions, one_hots, node_masks = [], [], []
        reward_predictions, evaluator_predictions, mu_predictions = [], [], []
        weights, batch_indices, diagnostics, smc_batches = [], [], [], []
        for batch_index in range(args.deploy_batches):
            set_seed(args.deploy_seed + batch_index)
            node_mask, edge_mask = masks(
                args.deploy_particles, args.n_nodes, max_nodes, device
            )
            context = node_mask * conditioning_normalized
            x, h, _, reward_prediction, terminal_weights, records, smc = (
                sample_multi_reward_arm(
                    method=method,
                    generator=generator,
                    reward_models=loaded["reward_models"],
                    context=context,
                    reward_targets_normalized=reward_targets_normalized,
                    node_mask=node_mask,
                    edge_mask=edge_mask,
                    reward_betas=reward_betas,
                    ridge=method_ridge,
                    coefficient_clip=args.coefficient_clip,
                    hutchinson_samples=args.hutchinson_samples,
                    loo_method=args.loo_method,
                    anchor_scale=args.anchor_scale,
                    weight_mode=args.weight_mode,
                    resample_ess_fraction=args.resample_ess_fraction,
                    time_reward_correction=True,
                    hutchinson_seed=(args.deploy_seed + batch_index
                                      + args.hutchinson_seed_offset),
                    frozen_schedule=frozen_schedule,
                    include_base_drift_basis=method_base_basis,
                    normalize_basis_rms=method_normalize_basis,
                    reward_basis_order=args.reward_basis_order,
                    reward_basis_family=args.reward_basis_family,
                    regularized_direct_strength=args.regularized_direct_strength,
                )
            )
            with torch.no_grad():
                evaluator_prediction = torch.stack(
                    [evaluate_classifier(model, x, h["categorical"], node_mask, edge_mask)
                     .reshape(-1) for model in loaded["evaluators"]], dim=1
                )
                mu_prediction = evaluate_classifier(
                    loaded["conditioning_evaluator"], x, h["categorical"],
                    node_mask, edge_mask,
                ).reshape(-1)
            positions.append(x.cpu())
            one_hots.append(h["categorical"].cpu())
            node_masks.append(node_mask.squeeze(2).cpu())
            reward_predictions.append(reward_prediction.cpu())
            evaluator_predictions.append(evaluator_prediction.cpu())
            mu_predictions.append(mu_prediction.cpu())
            weights.append(terminal_weights.cpu())
            batch_indices.append(torch.full(
                (args.deploy_particles,), batch_index, dtype=torch.long
            ))
            for row in records:
                row["batch"] = batch_index
            diagnostics.extend(records)
            smc_batches.append(smc)

        positions = torch.cat(positions)
        one_hots = torch.cat(one_hots)
        node_masks = torch.cat(node_masks)
        reward_normalized = torch.cat(reward_predictions)
        evaluator_normalized = torch.cat(evaluator_predictions)
        mu_normalized = torch.cat(mu_predictions)
        sample_weights = torch.cat(weights).to(torch.float64) / args.deploy_batches
        batch_indices = torch.cat(batch_indices)
        reward_physical = physical_predictions(
            reward_normalized, PROPERTIES, property_norms
        )
        evaluator_physical = physical_predictions(
            evaluator_normalized, PROPERTIES, property_norms
        )
        mu_physical = (
            mu_normalized * float(property_norms["mu"]["mad"])
            + float(property_norms["mu"]["mean"])
        )
        metrics = metric_summary(
            evaluator_physical, reward_physical, mu_physical, sample_weights,
            target, property_norms, args.success_tolerance,
        )
        try:
            stability, rdkit_result = analyze_stability_for_molecules(
                {"one_hot": one_hots, "x": positions, "node_mask": node_masks},
                loaded["dataset_info"], rdkit=args.rdkit,
            )
            chemistry = {
                "molecule_stability": float(stability["mol_stable"]),
                "atom_stability": float(stability["atm_stable"]),
            }
            if rdkit_result is not None:
                rdkit_metrics = rdkit_result[0]
                chemistry.update({
                    "validity": float(rdkit_metrics[0]),
                    "uniqueness": float(rdkit_metrics[1]),
                    "novelty": float(rdkit_metrics[2]),
                })
        except Exception as error:
            chemistry = {"error": repr(error)}
            logging.exception("chemistry metrics failed for %s", method)
        feynman_kac = {
            "mean_terminal_ess": sum(x["terminal_ess"] for x in smc_batches)
            / len(smc_batches),
            "mean_minimum_ess": sum(x["minimum_ess"] for x in smc_batches)
            / len(smc_batches),
            "total_resampling_events": sum(x["resampling_events"] for x in smc_batches),
            "mean_terminal_lineages": sum(x["terminal_lineages"] for x in smc_batches)
            / len(smc_batches),
            "batches": smc_batches,
        }
        method_summary = {
            "display_name": DISPLAY_NAMES[method],
            "samples": int(positions.shape[0]),
            "target_metrics": metrics,
            "chemistry": chemistry,
            "feynman_kac": feynman_kac,
            "controller": aggregate_diagnostics(diagnostics),
            "runtime_seconds": time.monotonic() - method_start,
        }
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            method_summary["peak_allocated_gb"] = float(
                torch.cuda.max_memory_allocated(device) / 2**30
            )
            method_summary["peak_reserved_gb"] = float(
                torch.cuda.max_memory_reserved(device) / 2**30
            )
        if fit_diagnostics:
            method_summary["fit_controller"] = aggregate_diagnostics(fit_diagnostics)
        summary["methods"][method] = method_summary
        torch.save({
            "positions": positions,
            "one_hot": one_hots,
            "node_mask": node_masks,
            "reward_prediction": reward_physical,
            "evaluator_prediction": evaluator_physical,
            "conditioning_prediction": mu_physical,
            "sample_weight": sample_weights,
            "batch": batch_indices,
            "target": target,
            "properties": list(PROPERTIES),
        }, output_dir / f"{method}_samples.pt")
        with open(output_dir / f"{method}_diagnostics.json", "w") as handle:
            json.dump(diagnostics, handle, indent=2)
        logging.info("%s metrics: %s", method, metrics)

    with open(output_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generators-path", default="pretrained_models/cEDM_mu/generative_model_ema_2020.npy")
    parser.add_argument("--args-generators-path", default="pretrained_models/cEDM_mu/args_2020.pickle")
    parser.add_argument(
        "--methods", nargs="+", choices=METHODS, default=list(PRIMARY_METHODS)
    )
    parser.add_argument("--fit-particles", type=int, default=8)
    parser.add_argument("--deploy-particles", type=int, default=16)
    parser.add_argument("--deploy-batches", type=int, default=1)
    parser.add_argument(
        "--online-fit-output",
        action="store_true",
        help=(
            "fit VCG/RCPT on each live deployment population and retain those "
            "same particles, instead of fitting one independent frozen schedule"
        ),
    )
    parser.add_argument("--n-nodes", type=int, default=19)
    parser.add_argument("--target-quantile", type=float, default=0.8)
    parser.add_argument("--reward-betas", type=float, nargs=2, default=[1.0, 1.0], metavar=("ALPHA", "GAP"))
    parser.add_argument("--anchor-scale", type=float, default=0.25)
    parser.add_argument(
        "--weight-mode",
        choices=("none", "importance", "smc"),
        default="none",
        help=(
            "none: no FK weights; importance: cumulative canonical weights "
            "without resampling; smc: canonical weights with ESS resampling"
        ),
    )
    parser.add_argument("--resample-ess-fraction", type=float, default=0.5)
    parser.add_argument(
        "--include-base-drift-basis",
        action="store_true",
        help="prepend the differentiable reverse base-drift displacement as a basis",
    )
    parser.add_argument(
        "--normalize-basis-rms",
        action="store_true",
        help="fit per-time field RMS scales and freeze them for deployment",
    )
    parser.add_argument(
        "--reward-basis-order",
        type=int,
        default=1,
        help=(
            "number of scalar gates per reward field; order 1 is the original "
            "two-field paper dictionary"
        ),
    )
    parser.add_argument(
        "--reward-basis-family",
        choices=("legendre", "monomial"),
        default="legendre",
        help="bounded scalar gate family applied to each normalized reward error",
    )
    parser.add_argument("--success-tolerance", type=float, default=1.0)
    parser.add_argument("--ridge", type=float, default=1e-8)
    parser.add_argument("--coefficient-clip", type=float, default=2.0)
    parser.add_argument("--hutchinson-samples", type=int, default=1)
    parser.add_argument("--hutchinson-seed-offset", type=int, default=1000003)
    parser.add_argument("--loo-method", choices=("deletion", "leverage"), default="deletion")
    parser.add_argument(
        "--regularized-direct-strength",
        type=float,
        default=1.0,
        help="dimensionless gamma in rho = gamma times deletion-LOO curvature",
    )
    parser.add_argument("--fit-seed", type=int, default=271828)
    parser.add_argument("--deploy-seed", type=int, default=314159)
    parser.add_argument("--diffusion-steps", type=int)
    parser.add_argument("--no-rdkit", action="store_false", dest="rdkit")
    parser.set_defaults(rdkit=True)
    parser.add_argument("--output-dir", default="outputs/reward_tilted_rcpt_multi/proposal_only")
    return parser


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
    run(build_parser().parse_args())
