"""Matched CIFAR-10 Anchor/VCG/RCPT/Direct-LOO guidance-scale study.

This is an exploratory high-headroom sensitivity experiment.  The target path
remains fixed while the Anchor proposal classifier scale is supplied explicitly.
All proposal variants share fitting states and deployment noise.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from rcpt.controller import (
    DirectCVCalibration,
    RCPTRiskCalibration,
    fit_weighted_vcg,
    weighted_residual_variance,
)

from .deployment import evaluator_outputs, independent_evaluator, polynomial_kid
from .experiment import ParquetCIFAR10, class_images, marginal_states, stable_seed, terminal_accuracy
from .geometry import VESchedule
from .models import load_dlsm_models
from .pc_schedule_deployment import write_csv
from .weakened_anchor_matched_pc import generate_pc
from .weakened_anchor_pc import scaled_geometry


METHODS = ("anchor", "vcg", "rcpt", "direct_loo")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anchor-scale", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--classes", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--n-fit", type=int, default=16)
    parser.add_argument("--n-eval", type=int, default=128)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--target-count", type=int, default=256)
    parser.add_argument("--num-times", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--snr", type=float, default=0.16)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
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
    zero = torch.zeros(args.num_times, 10, dtype=torch.float64)
    deployments: list[dict] = []
    risks: list[dict] = []
    alpha_rows: list[dict] = []

    for target_class in args.classes:
        fit_clean = class_images(
            train, target_class, args.n_fit,
            stable_seed("scale-fit", args.seed, target_class),
        )
        selected_methods = tuple(args.methods)
        schedule_rows = {method: [] for method in selected_methods if method != "anchor"}
        for time_index, time_value in enumerate(times):
            states = marginal_states(
                fit_clean, t=time_value, schedule=schedule,
                seed=stable_seed("scale-fit-noise", args.seed, target_class, time_index),
                device=device,
            )
            response, features = scaled_geometry(
                models=models, states=states, time_value=time_value,
                target_class=target_class, schedule=schedule,
                anchor_scale=args.anchor_scale,
                probe_seed=stable_seed("scale-fit-probe", args.seed, target_class, time_index),
            )
            weights = torch.ones(args.n_fit, dtype=torch.float64) / args.n_fit
            fit = fit_weighted_vcg(features, response, weights, ridge=args.ridge)
            rcpt = RCPTRiskCalibration(
                ridge=args.ridge, loo_method="deletion", penalty_method="effective_rank"
            ).apply(fit)
            if "vcg" in schedule_rows:
                schedule_rows["vcg"].append(fit.coefficients.cpu())
            if "rcpt" in schedule_rows:
                schedule_rows["rcpt"].append(rcpt.coefficients.cpu())
            direct_alpha = float("nan")
            if "direct_loo" in schedule_rows:
                direct = DirectCVCalibration(ridge=args.ridge).apply(fit)
                direct_alpha = float(direct.alpha)
                schedule_rows["direct_loo"].append(direct.coefficients.cpu())
            alpha_rows.append({
                "class": target_class, "time_index": time_index, "time": time_value,
                "alpha_rcpt": float(rcpt.alpha),
                "alpha_direct_loo": direct_alpha,
                "P_hat": float(rcpt.P_hat), "H_hat": float(rcpt.H_hat),
                "r_eff": float(rcpt.effective_rank),
            })
            del states
            torch.cuda.empty_cache()
        schedules = {"anchor": zero}
        schedules.update({method: torch.stack(rows) for method, rows in schedule_rows.items()})

        eval_clean = class_images(
            test, target_class, args.n_eval,
            stable_seed("scale-eval", args.seed, target_class),
        )
        accumulated = {method: 0.0 for method in selected_methods}
        for time_index, time_value in enumerate(times):
            states = marginal_states(
                eval_clean, t=time_value, schedule=schedule,
                seed=stable_seed("scale-eval-noise", args.seed, target_class, time_index),
                device=device,
            )
            response, features = scaled_geometry(
                models=models, states=states, time_value=time_value,
                target_class=target_class, schedule=schedule,
                anchor_scale=args.anchor_scale,
                probe_seed=stable_seed("scale-eval-probe", args.seed, target_class, time_index),
            )
            weights = torch.ones(args.n_eval, dtype=torch.float64) / args.n_eval
            for method in selected_methods:
                accumulated[method] += float(weighted_residual_variance(
                    response, features, schedules[method][time_index], weights
                )) / len(times)
            del states
            torch.cuda.empty_cache()
        for method in selected_methods:
            risks.append({
                "class": target_class, "method": method,
                "integrated_risk": accumulated[method],
                "risk_ratio": accumulated[method] / accumulated["anchor"],
            })

        real = class_images(
            test, target_class, args.target_count,
            stable_seed("scale-target", args.seed, target_class),
        )
        _, real_features = evaluator_outputs(evaluator, real, device=device)
        common_seed = stable_seed("scale-deploy", args.seed, target_class)
        for method in selected_methods:
            images, seconds, peak_mb, finite = generate_pc(
                models=models, target_class=target_class, coefficients=schedules[method],
                node_times=times, anchor_scale=args.anchor_scale,
                count=args.count, seed=common_seed, steps=args.steps, snr=args.snr,
            )
            logits, features = evaluator_outputs(evaluator, images, device=device)
            row = {
                "class": target_class, "method": method, "seed": args.seed,
                "anchor_scale": args.anchor_scale, "count": args.count,
                "independent_accuracy": float((logits.argmax(-1) == target_class).float().mean()),
                "dlsm_classifier_accuracy": terminal_accuracy(models, images, target_class),
                "evaluator_kid": polynomial_kid(features, real_features),
                "finite": finite, "seconds": seconds, "peak_memory_mb": peak_mb,
            }
            deployments.append(row)
            destination = args.output / "samples" / f"class_{target_class}"
            destination.mkdir(exist_ok=True)
            torch.save(images, destination / f"{method}.pt")
            save_image(images, destination / f"{method}.png", nrow=max(1, int(math.sqrt(args.count))))
            write_csv(args.output / "deployment.csv", deployments)
            print(json.dumps(row), flush=True)

    write_csv(args.output / "risk.csv", risks)
    write_csv(args.output / "alpha.csv", alpha_rows)
    summary = []
    for method in args.methods:
        group = [row for row in deployments if row["method"] == method]
        summary.append({
            "method": method, "classes": len(group),
            "independent_accuracy": float(np.mean([r["independent_accuracy"] for r in group])),
            "dlsm_accuracy": float(np.mean([r["dlsm_classifier_accuracy"] for r in group])),
            "evaluator_kid": float(np.mean([r["evaluator_kid"] for r in group])),
            "seconds_per_class": float(np.mean([r["seconds"] for r in group])),
        })
    write_csv(args.output / "summary.csv", summary)
    (args.output / "manifest.json").write_text(json.dumps({
        "protocol": "dlsm-anchor-scale-directloo-pc-v1",
        "status": "exploratory high-headroom guidance-strength sensitivity",
        "target_path_power": 1.0,
        "anchor_proposal_classifier_scale": args.anchor_scale,
        "seed": args.seed, "classes": args.classes, "n_fit": args.n_fit,
        "n_eval": args.n_eval, "count": args.count, "steps": args.steps,
        "snr": args.snr, "methods": list(args.methods),
        "corrector": "same scaled Anchor for all methods",
        "predictor_schedule_score_scale": 0.5,
        "terminal_metrics_used_for_selection": False,
        "common_initial_states_and_brownian_streams": True,
        "aggregate": summary,
    }, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
