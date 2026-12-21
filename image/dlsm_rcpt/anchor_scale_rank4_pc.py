"""Fit and deploy rank-4 VCG in the matched scale-strength CIFAR protocol.

This runner uses the exact fitting, holdout, target-reference, and deployment
seeds of ``anchor_scale_directloo_pc``.  The only scientific change is the
prespecified covariance-supported rank-four VCG solve.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from rcpt.controller import fit_weighted_vcg, weighted_residual_variance

from .deployment import evaluator_outputs, independent_evaluator, polynomial_kid
from .experiment import (
    ParquetCIFAR10,
    class_images,
    marginal_states,
    stable_seed,
    terminal_accuracy,
)
from .geometry import VESchedule
from .models import load_dlsm_models
from .pc_schedule_deployment import write_csv
from .weakened_anchor_matched_pc import generate_pc
from .weakened_anchor_pc import scaled_geometry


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
    parser.add_argument("--max-rank", type=int, default=4)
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

    schedules_by_class: dict[int, torch.Tensor] = {}
    deployments: list[dict] = []
    risks: list[dict] = []
    diagnostics: list[dict] = []

    for target_class in args.classes:
        fit_clean = class_images(
            train,
            target_class,
            args.n_fit,
            stable_seed("scale-fit", args.seed, target_class),
        )
        rows = []
        for time_index, time_value in enumerate(times):
            states = marginal_states(
                fit_clean,
                t=time_value,
                schedule=schedule,
                seed=stable_seed(
                    "scale-fit-noise", args.seed, target_class, time_index
                ),
                device=device,
            )
            response, features = scaled_geometry(
                models=models,
                states=states,
                time_value=time_value,
                target_class=target_class,
                schedule=schedule,
                anchor_scale=args.anchor_scale,
                probe_seed=stable_seed(
                    "scale-fit-probe", args.seed, target_class, time_index
                ),
            )
            weights = torch.ones(args.n_fit, dtype=torch.float64) / args.n_fit
            full = fit_weighted_vcg(features, response, weights, ridge=args.ridge)
            reduced = fit_weighted_vcg(
                features,
                response,
                weights,
                ridge=args.ridge,
                max_rank=args.max_rank,
            )
            eigenvalues = torch.linalg.eigvalsh(full.covariance).clamp_min(0)
            retained = float(
                eigenvalues[-args.max_rank :].sum()
                / eigenvalues.sum().clamp_min(1e-30)
            )
            rows.append(reduced.coefficients.cpu())
            diagnostics.append(
                {
                    "seed": args.seed,
                    "class": target_class,
                    "time_index": time_index,
                    "time": time_value,
                    "max_rank": args.max_rank,
                    "retained_covariance_energy": retained,
                    "anchor_training_risk": float(full.anchor_residual),
                    "full_vcg_training_risk": float(full.selected_training_residual),
                    "rank4_training_risk": float(reduced.selected_training_residual),
                    "full_vcg_coefficient_norm": float(full.coefficients.norm()),
                    "rank4_coefficient_norm": float(reduced.coefficients.norm()),
                    "effective_rank": float(reduced.effective_rank),
                }
            )
            del states
            torch.cuda.empty_cache()
        rank4_schedule = torch.stack(rows)
        schedules_by_class[target_class] = rank4_schedule
        torch.save(schedules_by_class, args.output / "schedules.pt")
        write_csv(args.output / "fit_diagnostics.csv", diagnostics)

        eval_clean = class_images(
            test,
            target_class,
            args.n_eval,
            stable_seed("scale-eval", args.seed, target_class),
        )
        anchor_risk = 0.0
        rank4_risk = 0.0
        for time_index, time_value in enumerate(times):
            states = marginal_states(
                eval_clean,
                t=time_value,
                schedule=schedule,
                seed=stable_seed(
                    "scale-eval-noise", args.seed, target_class, time_index
                ),
                device=device,
            )
            response, features = scaled_geometry(
                models=models,
                states=states,
                time_value=time_value,
                target_class=target_class,
                schedule=schedule,
                anchor_scale=args.anchor_scale,
                probe_seed=stable_seed(
                    "scale-eval-probe", args.seed, target_class, time_index
                ),
            )
            weights = torch.ones(args.n_eval, dtype=torch.float64) / args.n_eval
            anchor_risk += float(
                weighted_residual_variance(response, features, zero[time_index], weights)
            ) / len(times)
            rank4_risk += float(
                weighted_residual_variance(
                    response, features, rank4_schedule[time_index], weights
                )
            ) / len(times)
            del states
            torch.cuda.empty_cache()
        risks.extend(
            [
                {
                    "class": target_class,
                    "method": "anchor",
                    "integrated_risk": anchor_risk,
                    "risk_ratio": 1.0,
                },
                {
                    "class": target_class,
                    "method": "vcg_rank4",
                    "integrated_risk": rank4_risk,
                    "risk_ratio": rank4_risk / anchor_risk,
                },
            ]
        )
        write_csv(args.output / "risk.csv", risks)

        real = class_images(
            test,
            target_class,
            args.target_count,
            stable_seed("scale-target", args.seed, target_class),
        )
        _, real_features = evaluator_outputs(evaluator, real, device=device)
        images, seconds, peak_mb, finite = generate_pc(
            models=models,
            target_class=target_class,
            coefficients=rank4_schedule,
            node_times=times,
            anchor_scale=args.anchor_scale,
            count=args.count,
            seed=stable_seed("scale-deploy", args.seed, target_class),
            steps=args.steps,
            snr=args.snr,
        )
        logits, features = evaluator_outputs(evaluator, images, device=device)
        row = {
            "class": target_class,
            "method": "vcg_rank4",
            "seed": args.seed,
            "anchor_scale": args.anchor_scale,
            "max_rank": args.max_rank,
            "count": args.count,
            "independent_accuracy": float(
                (logits.argmax(-1) == target_class).float().mean()
            ),
            "dlsm_classifier_accuracy": terminal_accuracy(
                models, images, target_class
            ),
            "evaluator_kid": polynomial_kid(features, real_features),
            "finite": finite,
            "seconds": seconds,
            "peak_memory_mb": peak_mb,
        }
        deployments.append(row)
        destination = args.output / "samples" / f"class_{target_class}"
        destination.mkdir(exist_ok=True)
        torch.save(images, destination / "vcg_rank4.pt")
        save_image(
            images,
            destination / "vcg_rank4.png",
            nrow=max(1, int(math.sqrt(args.count))),
        )
        write_csv(args.output / "deployment.csv", deployments)
        print(json.dumps(row), flush=True)

    summary = [
        {
            "method": "vcg_rank4",
            "classes": len(deployments),
            "independent_accuracy": float(
                np.mean([row["independent_accuracy"] for row in deployments])
            ),
            "dlsm_accuracy": float(
                np.mean([row["dlsm_classifier_accuracy"] for row in deployments])
            ),
            "evaluator_kid": float(
                np.mean([row["evaluator_kid"] for row in deployments])
            ),
            "seconds_per_class": float(
                np.mean([row["seconds"] for row in deployments])
            ),
        }
    ]
    write_csv(args.output / "summary.csv", summary)
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "protocol": "dlsm-anchor-scale-rank4-pc-v1",
                "source_protocol": "dlsm-anchor-scale-directloo-pc-v1",
                "anchor_proposal_classifier_scale": args.anchor_scale,
                "seed": args.seed,
                "classes": args.classes,
                "n_fit": args.n_fit,
                "n_eval": args.n_eval,
                "count": args.count,
                "steps": args.steps,
                "snr": args.snr,
                "max_rank": args.max_rank,
                "ridge": args.ridge,
                "method": "vcg_rank4",
                "corrector": "same scaled Anchor as matched scale-1.5 study",
                "common_deployment_seed_matches_completed_run": True,
                "terminal_metrics_used_for_selection": False,
                "restriction": "Leading four covariance eigenvectors at each class/time fit.",
                "aggregate": summary,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
