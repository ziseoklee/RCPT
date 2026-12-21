"""Mechanism-first CIFAR-10 pilot for ECG and frozen SVGD candidates."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from rcpt.controller import RCPTRiskCalibration, fit_weighted_vcg

from .ecg_svgd_candidates import (
    ImageSVGDCandidate,
    direct_loo_ecg_alpha,
    fit_image_ecg,
    split_scalar_alpha,
    weighted_variance,
)
from .experiment import ParquetCIFAR10, class_images, marginal_states, stable_seed
from .geometry import VESchedule, classifier_residual_geometry
from .models import load_dlsm_models, score_fn


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    columns = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def balanced_images(dataset: ParquetCIFAR10, count: int, seed: int) -> torch.Tensor:
    parts = []
    remaining = count
    for label in range(10):
        take = count // 10 + (1 if label < count % 10 else 0)
        if take:
            parts.append(class_images(dataset, label, take, stable_seed(seed, label)))
            remaining -= take
    if remaining:
        raise AssertionError("balanced image accounting failed")
    output = torch.cat(parts)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return output[torch.randperm(output.shape[0], generator=generator)]


def detailed_geometry(
    *,
    models,
    states: torch.Tensor,
    time_value: float,
    target_class: int,
    schedule: VESchedule,
    probe_seed: int,
    chunk_size: int,
    retain_ecg: bool,
) -> dict[str, torch.Tensor | float]:
    response, features, target_scores = [], [], []
    log_probabilities, class_gradients = [], []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(states.device)
    for start in range(0, states.shape[0], chunk_size):
        x = states[start : start + chunk_size]
        t = torch.full((x.shape[0],), time_value, device=x.device, dtype=x.dtype)
        base_score = score_fn(models, x, t)
        geometry = classifier_residual_geometry(
            classifier=models.classifier,
            base_score=base_score,
            x=x,
            t=t,
            target_class=target_class,
            schedule=schedule,
            hutchinson_seed=probe_seed + start,
        )
        response.append(geometry.anchor_response.cpu())
        features.append(geometry.stein_features.cpu())
        target_scores.append((geometry.base_score + geometry.target_gradient).cpu())
        if retain_ecg:
            log_probabilities.append(geometry.log_probabilities.cpu())
            class_gradients.append(geometry.class_gradients.cpu())
    torch.cuda.synchronize(states.device)
    result: dict[str, torch.Tensor | float] = {
        "response": torch.cat(response),
        "features": torch.cat(features),
        "target_score": torch.cat(target_scores),
        "seconds": time.perf_counter() - started,
        "peak_memory_mb": torch.cuda.max_memory_allocated(states.device) / 2**20,
    }
    if retain_ecg:
        result["log_probabilities"] = torch.cat(log_probabilities)
        result["class_gradients"] = torch.cat(class_gradients)
    return result


def method_risk(response: torch.Tensor, contribution: torch.Tensor) -> float:
    weights = torch.full(
        (response.numel(),), 1.0 / response.numel(), dtype=torch.float64
    )
    return float(weighted_variance(response.to(torch.float64) + contribution, weights))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=Path("results/dlsm_cifar10_rcpt_20260915_seed260829/manifest.json"),
    )
    parser.add_argument("--classes", type=int, nargs="+", default=[0])
    parser.add_argument("--node-indices", type=int, nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=260920)
    parser.add_argument("--total-budget", type=int, default=16)
    parser.add_argument("--eval-particles", type=int, default=32)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.total_budget < 4 or args.total_budget % 2:
        raise ValueError("total budget must be an even integer >=4")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)

    device = torch.device(args.device)
    models = load_dlsm_models(
        dlsm_root=Path("image/dlsm_rcpt/vendor/dlsm_official"),
        score_checkpoint=Path("image/dlsm_rcpt/checkpoints/cifar10_score_checkpoint.pth"),
        classifier_checkpoint=Path("image/dlsm_rcpt/checkpoints/cifar10_classifier_checkpoint.pth"),
        device=device,
    )
    schedule = VESchedule.from_config(models.config)
    train = ParquetCIFAR10(Path("image/dlsm_rcpt/data/cifar10_train.parquet"))
    source = json.loads(args.source_manifest.read_text())
    all_times = [float(value) for value in source["times"]]
    indices = args.node_indices if args.node_indices is not None else list(range(len(all_times)))
    times = [all_times[index] for index in indices]
    split_fit = args.total_budget // 2
    per_time: list[dict] = []
    schedules: dict = {}

    methods = [
        "anchor", "vcg_raw", "vcg_structured_rcpt",
        "ecg_raw", "ecg_direct_loo", "ecg_split",
        "svgd_raw", "svgd_split",
    ]
    for target_class in args.classes:
        target_fit_clean = class_images(
            train, target_class, args.total_budget,
            stable_seed("ecg-svgd-target-fit", args.seed, target_class),
        )
        target_eval_clean = class_images(
            train, target_class, args.eval_particles,
            stable_seed("ecg-svgd-target-eval", args.seed, target_class),
        )
        base_fit_clean = balanced_images(
            train, args.total_budget,
            stable_seed("ecg-svgd-base-fit", args.seed, target_class),
        )
        class_schedules = {method: [] for method in methods if method != "anchor"}
        for local_node, (source_node, time_value) in enumerate(zip(indices, times)):
            target_fit_states = marginal_states(
                target_fit_clean, t=time_value, schedule=schedule,
                seed=stable_seed("target-fit-noise", args.seed, target_class, source_node),
                device=device,
            )
            target_eval_states = marginal_states(
                target_eval_clean, t=time_value, schedule=schedule,
                seed=stable_seed("target-eval-noise", args.seed, target_class, source_node),
                device=device,
            )
            base_fit_states = marginal_states(
                base_fit_clean, t=time_value, schedule=schedule,
                seed=stable_seed("base-fit-noise", args.seed, target_class, source_node),
                device=device,
            )
            fit = detailed_geometry(
                models=models, states=target_fit_states, time_value=time_value,
                target_class=target_class, schedule=schedule,
                probe_seed=stable_seed("target-fit-probe", args.seed, target_class, source_node),
                chunk_size=args.chunk_size, retain_ecg=True,
            )
            evaluation = detailed_geometry(
                models=models, states=target_eval_states, time_value=time_value,
                target_class=target_class, schedule=schedule,
                probe_seed=stable_seed("target-eval-probe", args.seed, target_class, source_node),
                chunk_size=args.chunk_size, retain_ecg=False,
            )
            base_fit = detailed_geometry(
                models=models, states=base_fit_states, time_value=time_value,
                target_class=target_class, schedule=schedule,
                probe_seed=stable_seed("base-fit-probe", args.seed, target_class, source_node),
                chunk_size=args.chunk_size, retain_ecg=False,
            )
            response = fit["response"]
            features = fit["features"]
            eval_response = evaluation["response"]
            eval_features = evaluation["features"]
            weights = torch.full(
                (args.total_budget,), 1.0 / args.total_budget, dtype=torch.float64
            )
            half_weights = torch.full(
                (split_fit,), 1.0 / split_fit, dtype=torch.float64
            )
            scale = float(schedule.probability_flow_scale(
                torch.tensor([time_value])
            )[0])

            vcg_fit = fit_weighted_vcg(features, response, weights, ridge=args.ridge)
            vcg_rcpt = RCPTRiskCalibration(
                ridge=args.ridge, loo_method="deletion",
                penalty_method="effective_rank",
            ).apply(vcg_fit)
            vcg_coefficients = {
                "vcg_raw": vcg_fit.coefficients,
                "vcg_structured_rcpt": vcg_rcpt.coefficients,
            }

            ecg_full = fit_image_ecg(
                anchor_response=response,
                log_probabilities=fit["log_probabilities"],
                class_gradients=fit["class_gradients"],
                probability_flow_scale=scale,
                weights=weights,
                ridge=args.ridge,
            )
            ecg_direct_alpha, ecg_direct_diagnostics = direct_loo_ecg_alpha(
                anchor_response=response,
                stein_features=features,
                log_probabilities=fit["log_probabilities"],
                class_gradients=fit["class_gradients"],
                probability_flow_scale=scale,
                weights=weights,
                ridge=args.ridge,
            )
            ecg_split_fit = fit_image_ecg(
                anchor_response=response[:split_fit],
                log_probabilities=fit["log_probabilities"][:split_fit],
                class_gradients=fit["class_gradients"][:split_fit],
                probability_flow_scale=scale,
                weights=half_weights,
                ridge=args.ridge,
            )
            ecg_split_alpha = split_scalar_alpha(
                response[split_fit:],
                features[split_fit:].to(torch.float64) @ ecg_split_fit,
                half_weights,
            )
            ecg_coefficients = {
                "ecg_raw": ecg_full,
                "ecg_direct_loo": ecg_direct_alpha * ecg_full,
                "ecg_split": ecg_split_alpha * ecg_split_fit,
            }

            svgd_full = ImageSVGDCandidate.fit(
                base_fit_states.cpu(), base_fit["target_score"]
            )
            svgd_split = ImageSVGDCandidate.fit(
                base_fit_states[:split_fit].cpu(),
                base_fit["target_score"][:split_fit],
            )
            svgd_calibration_contribution = svgd_split.physical_contribution(
                target_fit_states[split_fit:].cpu(),
                fit["target_score"][split_fit:],
                scale,
            )
            svgd_split_alpha = split_scalar_alpha(
                response[split_fit:], svgd_calibration_contribution, half_weights
            )

            anchor_risk = method_risk(
                eval_response, torch.zeros_like(eval_response, dtype=torch.float64)
            )
            contributions = {
                "anchor": torch.zeros_like(eval_response, dtype=torch.float64),
                **{
                    name: eval_features.to(torch.float64) @ coefficient.to(torch.float64)
                    for name, coefficient in {**vcg_coefficients, **ecg_coefficients}.items()
                },
                "svgd_raw": svgd_full.physical_contribution(
                    target_eval_states.cpu(), evaluation["target_score"], scale
                ),
                "svgd_split": svgd_split_alpha * svgd_split.physical_contribution(
                    target_eval_states.cpu(), evaluation["target_score"], scale
                ),
            }
            alphas = {
                "anchor": 0.0,
                "vcg_raw": 1.0,
                "vcg_structured_rcpt": float(vcg_rcpt.alpha),
                "ecg_raw": 1.0,
                "ecg_direct_loo": ecg_direct_alpha,
                "ecg_split": ecg_split_alpha,
                "svgd_raw": 1.0,
                "svgd_split": svgd_split_alpha,
            }
            for method, contribution in contributions.items():
                risk = method_risk(eval_response, contribution)
                per_time.append({
                    "seed": args.seed,
                    "class": target_class,
                    "source_node": source_node,
                    "time": time_value,
                    "method": method,
                    "total_budget": args.total_budget,
                    "fit_particles": split_fit if method.endswith("_split") else args.total_budget,
                    "calibration_particles": split_fit if method.endswith("_split") else 0,
                    "eval_particles": args.eval_particles,
                    "alpha": alphas[method],
                    "holdout_risk": risk,
                    "anchor_holdout_risk": anchor_risk,
                    "risk_over_anchor": risk / anchor_risk,
                    "harmful": risk > anchor_risk,
                    "fit_geometry_seconds": fit["seconds"],
                    "eval_geometry_seconds": evaluation["seconds"],
                    "base_geometry_seconds": base_fit["seconds"],
                    **(ecg_direct_diagnostics if method == "ecg_direct_loo" else {}),
                })
            for name, coefficient in {**vcg_coefficients, **ecg_coefficients}.items():
                class_schedules[name].append(coefficient.cpu())
            for name, candidate, alpha in [
                ("svgd_raw", svgd_full, 1.0),
                ("svgd_split", svgd_split, svgd_split_alpha),
            ]:
                class_schedules[name].append({
                    "centers": candidate.centers,
                    "center_scores": candidate.center_scores,
                    "bandwidth": candidate.bandwidth,
                    "alpha": alpha,
                    "scale": scale,
                })
            del target_fit_states, target_eval_states, base_fit_states
            torch.cuda.empty_cache()
            print(json.dumps({
                "class": target_class, "node": source_node, "time": time_value,
                "ratios": {name: contributions[name].numel() and next(
                    row["risk_over_anchor"] for row in reversed(per_time)
                    if row["method"] == name and row["class"] == target_class
                    and row["source_node"] == source_node
                ) for name in methods},
            }), flush=True)
        schedules[(args.seed, target_class)] = {
            name: torch.stack(values) if values and torch.is_tensor(values[0]) else values
            for name, values in class_schedules.items()
        }
        torch.save(schedules, args.output / "candidate_schedules.pt")
        write_csv(args.output / "per_time_results.csv", per_time)

    frame: dict[tuple[str, int], list[float]] = {}
    for row in per_time:
        frame.setdefault((row["method"], row["class"]), []).append(row["risk_over_anchor"])
    summary = []
    for (method, target_class), values in sorted(frame.items()):
        summary.append({
            "method": method,
            "class": target_class,
            "nodes": len(values),
            "integrated_risk_over_anchor": float(np.mean(values)),
            "median_time_risk_over_anchor": float(np.median(values)),
            "harmful_node_fraction": float(np.mean(np.asarray(values) > 1)),
            "mean_alpha": float(np.mean([
                row["alpha"] for row in per_time
                if row["method"] == method and row["class"] == target_class
            ])),
        })
    write_csv(args.output / "summary.csv", summary)
    (args.output / "manifest.json").write_text(json.dumps({
        "protocol": "dlsm-cifar10-ecg-svgd-mechanism-v1",
        "seed": args.seed,
        "classes": args.classes,
        "source_manifest": str(args.source_manifest),
        "source_node_indices": indices,
        "times": times,
        "total_budget": args.total_budget,
        "split_allocation": [split_fit, split_fit],
        "eval_particles": args.eval_particles,
        "ridge": args.ridge,
        "methods": methods,
        "ecg_basis": "scale(t) times ten classifier log-probability potentials",
        "svgd_pilot": "balanced unconditional CIFAR marginal",
        "svgd_field": "standard pilot-only median-bandwidth RBF Stein direction",
        "svgd_drift_scaling": "probability-flow scale(t)",
        "authorization_law": "independent conditional-target marginal",
        "downstream_metrics_used_for_selection": False,
        "hardware": torch.cuda.get_device_name(device),
    }, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
