"""Matched probability-flow CIFAR scale-correction experiment.

The fitted FK response, controller fields, and deployed deterministic generator
all use the same stable log-softmax potential.  This runner intentionally does
not transfer a probability-flow fit into a predictor--corrector sampler.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from rcpt.controller import DirectCVCalibration, RCPTRiskCalibration, fit_weighted_vcg, weighted_residual_variance

from .deployment import evaluator_outputs, independent_evaluator, polynomial_kid
from .experiment import (
    ParquetCIFAR10,
    class_images,
    generate,
    marginal_states,
    stable_seed,
    terminal_accuracy,
)
from .geometry import VESchedule
from .models import load_dlsm_models
from .pc_schedule_deployment import write_csv
from .weakened_anchor_pc import scaled_geometry


RISK_METHODS = (
    "anchor",
    "ideal_target",
    "full_vcg",
    "full_rcpt",
    "full_rcpt_guarded",
    "target_vcg",
    "target_rcpt",
    "target_rcpt_guarded",
    "aligned_vcg_guarded",
    "aligned_rank4_vcg_guarded",
    "aligned_fixed_025",
    "aligned_fixed_050",
    "aligned_fixed_075",
    "aligned_ridge1e3_guarded",
    "aligned_direct_loo_guarded",
    "aligned_rcpt_guarded",
)
DEFAULT_DEPLOY_METHODS = (
    "anchor",
    "ideal_target",
    "full_rcpt_guarded",
    "target_rcpt_guarded",
)


def l2_guard(coefficient: torch.Tensor, cap: float) -> tuple[torch.Tensor, float]:
    """Radially project a coefficient vector onto a predeclared L2 ball."""
    norm = float(torch.linalg.vector_norm(coefficient))
    if not math.isfinite(norm):
        return torch.zeros_like(coefficient), 0.0
    if norm <= cap or norm == 0.0:
        return coefficient.clone(), 1.0
    scale = float(cap) / norm
    return coefficient * scale, scale


def expand_target(value: torch.Tensor, target_class: int) -> torch.Tensor:
    output = torch.zeros(10, dtype=value.dtype, device=value.device)
    output[target_class] = value.reshape(())
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=572907)
    parser.add_argument("--classes", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--n-fit", type=int, default=16)
    parser.add_argument("--n-eval", type=int, default=128)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--target-count", type=int, default=256)
    parser.add_argument("--num-times", type=int, default=16)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--anchor-scale", type=float, default=1.5)
    parser.add_argument("--target-power", type=float, default=1.0)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--coefficient-l2-cap", type=float, default=1.0)
    parser.add_argument(
        "--deploy-methods",
        nargs="+",
        choices=RISK_METHODS,
        default=list(DEFAULT_DEPLOY_METHODS),
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.n_fit < 2 or args.n_eval < 2 or args.coefficient_l2_cap <= 0 or args.target_power < 0:
        raise ValueError("invalid fitting/evaluation budget or coefficient cap")
    args.output.mkdir(parents=True)
    (args.output / "samples").mkdir()

    device = torch.device(args.device)
    models = load_dlsm_models(
        dlsm_root=Path("image/dlsm_rcpt/vendor/dlsm_official"),
        score_checkpoint=Path("image/dlsm_rcpt/checkpoints/cifar10_score_checkpoint.pth"),
        classifier_checkpoint=Path("image/dlsm_rcpt/checkpoints/cifar10_classifier_checkpoint.pth"),
        device=device,
    )
    schedule = VESchedule.from_config(models.config)
    train = ParquetCIFAR10(Path("image/dlsm_rcpt/data/cifar10_train.parquet"))
    test = ParquetCIFAR10(Path("image/dlsm_rcpt/data/cifar10_test.parquet"))
    evaluator = independent_evaluator(device)
    times = ((np.arange(args.num_times) + 0.5) / args.num_times).tolist()

    fit_rows: list[dict] = []
    risk_rows: list[dict] = []
    deployment_rows: list[dict] = []
    schedules: dict[int, dict[str, torch.Tensor]] = {}

    for target_class in args.classes:
        clean = class_images(
            train,
            target_class,
            args.n_fit,
            stable_seed("scale-fit", args.seed, target_class),
        )
        cells = {method: [] for method in RISK_METHODS}
        for time_index, time_value in enumerate(times):
            states = marginal_states(
                clean,
                t=time_value,
                schedule=schedule,
                seed=stable_seed("scale-fit-noise", args.seed, target_class, time_index),
                device=device,
            )
            response, features = scaled_geometry(
                models=models,
                states=states,
                time_value=time_value,
                target_class=target_class,
                schedule=schedule,
                anchor_scale=args.anchor_scale,
                target_power=args.target_power,
                probe_seed=stable_seed("scale-fit-probe", args.seed, target_class, time_index),
            )
            weights = torch.ones(args.n_fit, dtype=torch.float64) / args.n_fit
            full_fit = fit_weighted_vcg(features, response, weights, ridge=args.ridge)
            full_rcpt = RCPTRiskCalibration(
                ridge=args.ridge,
                loo_method="deletion",
                penalty_method="effective_rank",
            ).apply(full_fit)
            target_fit = fit_weighted_vcg(
                features[:, target_class : target_class + 1],
                response,
                weights,
                ridge=args.ridge,
            )
            target_rcpt = RCPTRiskCalibration(
                ridge=args.ridge,
                loo_method="deletion",
                penalty_method="effective_rank",
            ).apply(target_fit)

            # Recenter the unchanged VCG/RCPT objective at the known
            # target-matched proposal and fit only non-target class fields.
            auxiliary_indices = [
                index for index in range(features.shape[1])
                if index != target_class
            ]
            reference_response = response + (
                float(args.target_power) - float(args.anchor_scale)
            ) * features[:, target_class]
            auxiliary_fit = fit_weighted_vcg(
                features[:, auxiliary_indices], reference_response, weights,
                ridge=args.ridge,
            )
            auxiliary_rcpt = RCPTRiskCalibration(
                ridge=args.ridge,
                loo_method="deletion",
                penalty_method="effective_rank",
            ).apply(auxiliary_fit)
            auxiliary_direct = DirectCVCalibration(ridge=args.ridge).apply(
                auxiliary_fit
            )
            auxiliary_rank4 = fit_weighted_vcg(
                features[:, auxiliary_indices], reference_response, weights,
                ridge=args.ridge, max_rank=4,
            )
            auxiliary_ridge1e3 = fit_weighted_vcg(
                features[:, auxiliary_indices], reference_response, weights,
                ridge=1e-3,
            )

            zero = torch.zeros(10, dtype=torch.float64)
            ideal = zero.clone()
            ideal[target_class] = float(args.target_power) - float(args.anchor_scale)
            target_vcg = expand_target(target_fit.coefficients[0], target_class)
            target_rcpt_vector = expand_target(target_rcpt.coefficients[0], target_class)
            full_guarded, full_guard_scale = l2_guard(
                full_rcpt.coefficients.cpu(), args.coefficient_l2_cap
            )
            target_guarded, target_guard_scale = l2_guard(
                target_rcpt_vector.cpu(), args.coefficient_l2_cap
            )
            auxiliary_vcg_guarded, auxiliary_vcg_guard_scale = l2_guard(
                auxiliary_fit.coefficients.cpu(), args.coefficient_l2_cap
            )
            auxiliary_rcpt_guarded, auxiliary_rcpt_guard_scale = l2_guard(
                auxiliary_rcpt.coefficients.cpu(), args.coefficient_l2_cap
            )
            aligned_vcg = ideal.clone()
            aligned_vcg[auxiliary_indices] = auxiliary_vcg_guarded
            auxiliary_choices = {
                "aligned_rank4_vcg_guarded": auxiliary_rank4.coefficients,
                "aligned_fixed_025": 0.25 * auxiliary_fit.coefficients,
                "aligned_fixed_050": 0.50 * auxiliary_fit.coefficients,
                "aligned_fixed_075": 0.75 * auxiliary_fit.coefficients,
                "aligned_ridge1e3_guarded": auxiliary_ridge1e3.coefficients,
                "aligned_direct_loo_guarded": auxiliary_direct.coefficients,
            }
            aligned_choices = {}
            aligned_guard_scales = {}
            for name, correction in auxiliary_choices.items():
                guarded, guard_scale = l2_guard(
                    correction.cpu(), args.coefficient_l2_cap
                )
                schedule_value = ideal.clone()
                schedule_value[auxiliary_indices] = guarded
                aligned_choices[name] = schedule_value
                aligned_guard_scales[name] = guard_scale
            aligned_rcpt = ideal.clone()
            aligned_rcpt[auxiliary_indices] = auxiliary_rcpt_guarded
            decisions = {
                "anchor": zero,
                "ideal_target": ideal,
                "full_vcg": full_fit.coefficients.cpu(),
                "full_rcpt": full_rcpt.coefficients.cpu(),
                "full_rcpt_guarded": full_guarded,
                "target_vcg": target_vcg.cpu(),
                "target_rcpt": target_rcpt_vector.cpu(),
                "target_rcpt_guarded": target_guarded,
                "aligned_vcg_guarded": aligned_vcg,
                **aligned_choices,
                "aligned_rcpt_guarded": aligned_rcpt,
            }
            for method, coefficient in decisions.items():
                cells[method].append(coefficient)
            fit_rows.append(
                {
                    "class": target_class,
                    "time_index": time_index,
                    "time": time_value,
                    "alpha_full": float(full_rcpt.alpha),
                    "alpha_target": float(target_rcpt.alpha),
                    "full_coefficient_l2": float(torch.linalg.vector_norm(full_rcpt.coefficients)),
                    "target_coefficient": float(target_rcpt.coefficients[0]),
                    "full_guard_scale": full_guard_scale,
                    "target_guard_scale": target_guard_scale,
                    "full_P_hat": float(full_rcpt.P_hat),
                    "full_H_hat": float(full_rcpt.H_hat),
                    "target_P_hat": float(target_rcpt.P_hat),
                    "target_H_hat": float(target_rcpt.H_hat),
                    "full_r_eff": float(full_rcpt.effective_rank),
                    "target_r_eff": float(target_rcpt.effective_rank),
                    "aligned_alpha": float(auxiliary_rcpt.alpha),
                    "aligned_direct_alpha": float(auxiliary_direct.alpha),
                    "aligned_vcg_correction_l2": float(
                        torch.linalg.vector_norm(auxiliary_fit.coefficients)
                    ),
                    "aligned_rcpt_correction_l2": float(
                        torch.linalg.vector_norm(auxiliary_rcpt.coefficients)
                    ),
                    "aligned_vcg_guard_scale": auxiliary_vcg_guard_scale,
                    "aligned_rcpt_guard_scale": auxiliary_rcpt_guard_scale,
                    "aligned_P_hat": float(auxiliary_rcpt.P_hat),
                    "aligned_H_hat": float(auxiliary_rcpt.H_hat),
                    "aligned_r_eff": float(auxiliary_rcpt.effective_rank),
                    "aligned_rank4_guard_scale": aligned_guard_scales[
                        "aligned_rank4_vcg_guarded"
                    ],
                    "aligned_direct_guard_scale": aligned_guard_scales[
                        "aligned_direct_loo_guarded"
                    ],
                    "aligned_ridge1e3_guard_scale": aligned_guard_scales[
                        "aligned_ridge1e3_guarded"
                    ],
                }
            )
            del states
            torch.cuda.empty_cache()
        schedules[target_class] = {
            method: torch.stack(values) for method, values in cells.items()
        }
        write_csv(args.output / "fit_diagnostics.csv", fit_rows)
        torch.save(schedules, args.output / "schedules.pt")

    for target_class in args.classes:
        clean = class_images(
            test,
            target_class,
            args.n_eval,
            stable_seed("scale-eval", args.seed, target_class),
        )
        accumulated = {method: 0.0 for method in RISK_METHODS}
        for time_index, time_value in enumerate(times):
            states = marginal_states(
                clean,
                t=time_value,
                schedule=schedule,
                seed=stable_seed("scale-eval-noise", args.seed, target_class, time_index),
                device=device,
            )
            response, features = scaled_geometry(
                models=models,
                states=states,
                time_value=time_value,
                target_class=target_class,
                schedule=schedule,
                anchor_scale=args.anchor_scale,
                target_power=args.target_power,
                probe_seed=stable_seed("scale-eval-probe", args.seed, target_class, time_index),
            )
            weights = torch.ones(args.n_eval, dtype=torch.float64) / args.n_eval
            for method in RISK_METHODS:
                accumulated[method] += float(
                    weighted_residual_variance(
                        response,
                        features,
                        schedules[target_class][method][time_index],
                        weights,
                    )
                ) / len(times)
            del states
            torch.cuda.empty_cache()
        anchor_risk = accumulated["anchor"]
        for method in RISK_METHODS:
            risk_rows.append(
                {
                    "class": target_class,
                    "method": method,
                    "integrated_surrogate_risk": accumulated[method],
                    "risk_over_anchor": accumulated[method] / anchor_risk,
                }
            )
        write_csv(args.output / "risk.csv", risk_rows)

    anchor_offset = torch.zeros(args.num_times, 10, dtype=torch.float64)
    for target_class in args.classes:
        anchor_offset.zero_()
        anchor_offset[:, target_class] = float(args.anchor_scale) - 1.0
        real = class_images(
            test,
            target_class,
            args.target_count,
            stable_seed("matched-pflow-target", args.seed, target_class),
        )
        _, real_features = evaluator_outputs(evaluator, real, device=device)
        common_seed = stable_seed("matched-pflow-deploy", args.seed, target_class)
        for method in args.deploy_methods:
            total_schedule = anchor_offset + schedules[target_class][method]
            images, seconds, peak_mb = generate(
                models=models,
                target_class=target_class,
                coefficients=total_schedule,
                node_times=times,
                schedule=schedule,
                count=args.count,
                steps=args.steps,
                seed=common_seed,
                batch_size=args.batch_size,
            )
            logits, features = evaluator_outputs(evaluator, images, device=device)
            row = {
                "class": target_class,
                "method": method,
                "seed": args.seed,
                "count": args.count,
                "independent_accuracy": float((logits.argmax(-1) == target_class).float().mean()),
                "dlsm_classifier_accuracy": terminal_accuracy(models, images, target_class),
                "evaluator_kid": polynomial_kid(features, real_features),
                "seconds": seconds,
                "peak_memory_mb": peak_mb,
            }
            deployment_rows.append(row)
            destination = args.output / "samples" / f"class_{target_class}"
            destination.mkdir(exist_ok=True)
            torch.save(images, destination / f"{method}.pt")
            save_image(
                images,
                destination / f"{method}.png",
                nrow=max(1, int(math.sqrt(args.count))),
            )
            write_csv(args.output / "deployment.csv", deployment_rows)
            print(json.dumps(row), flush=True)

    summary = []
    for method in args.deploy_methods:
        group = [row for row in deployment_rows if row["method"] == method]
        corresponding_risk = [row for row in risk_rows if row["method"] == method]
        summary.append(
            {
                "method": method,
                "classes": len(group),
                "images": sum(int(row["count"]) for row in group),
                "risk_over_anchor": float(np.mean([row["risk_over_anchor"] for row in corresponding_risk])),
                "independent_accuracy": float(np.mean([row["independent_accuracy"] for row in group])),
                "dlsm_accuracy": float(np.mean([row["dlsm_classifier_accuracy"] for row in group])),
                "evaluator_kid": float(np.mean([row["evaluator_kid"] for row in group])),
                "seconds_per_class": float(np.mean([row["seconds"] for row in group])),
            }
        )
    write_csv(args.output / "summary.csv", summary)
    manifest = {
        "protocol": "dlsm-matched-probability-flow-scale-audit-v1",
        "created_unix": time.time(),
        "seed": args.seed,
        "classes": args.classes,
        "n_fit": args.n_fit,
        "n_eval": args.n_eval,
        "count": args.count,
        "num_times": args.num_times,
        "steps": args.steps,
        "anchor_scale": args.anchor_scale,
        "target_power": args.target_power,
        "ridge": args.ridge,
        "coefficient_l2_cap": args.coefficient_l2_cap,
        "deploy_methods": args.deploy_methods,
        "potential": "torch.log_softmax in fitting and deployment",
        "generator": "deterministic VE probability-flow Euler",
        "terminal_metrics_used_for_selection": False,
        "common_initial_states": True,
        "summary": summary,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
