"""Run the DLSM CIFAR-10 finite-particle VCG/RCPT benchmark.

The expensive score/classifier geometry is cached once per class, seed, split,
and time.  All methods are then compared on identical states and identical
Hutchinson probes.  No terminal metric enters controller fitting or RCPT.
"""

from __future__ import annotations

import argparse
import io
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.datasets import CIFAR10
from torchvision.utils import save_image

from rcpt.controller import (
    NoCalibration,
    RCPTRiskCalibration,
    fit_weighted_vcg,
    weighted_residual_variance,
)

from .geometry import VESchedule, classifier_residual_geometry
from .models import (
    CLASSIFIER_SHA256,
    OFFICIAL_COMMIT,
    SCORE_SHA256,
    load_dlsm_models,
    score_fn,
)


METHODS = ("anchor", "vcg", "rcpt")


def stable_seed(*parts: object) -> int:
    encoded = "|".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little") % (
        2**31 - 1
    )


class ParquetCIFAR10:
    """Minimal in-memory index over the Hugging Face CIFAR-10 mirror."""

    def __init__(self, path: Path):
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=["img", "label"])
        self.image_bytes = [item["bytes"] for item in table["img"].to_pylist()]
        self.targets = np.asarray(table["label"].to_numpy(), dtype=np.int64)


def class_images(
    dataset: CIFAR10 | ParquetCIFAR10,
    target_class: int,
    count: int,
    seed: int,
) -> torch.Tensor:
    labels = np.asarray(dataset.targets)
    available = np.flatnonzero(labels == target_class)
    rng = np.random.default_rng(seed)
    selected = rng.choice(available, size=count, replace=count > len(available))
    if hasattr(dataset, "data"):
        numpy_images = dataset.data[selected]
    else:
        numpy_images = np.stack(
            [
                np.asarray(
                    Image.open(io.BytesIO(dataset.image_bytes[index])).convert("RGB")
                )
                for index in selected
            ]
        )
    array = torch.from_numpy(numpy_images).permute(0, 3, 1, 2)
    return array.to(torch.float32).div_(255.0)


def marginal_states(
    clean: torch.Tensor,
    *,
    t: float,
    schedule: VESchedule,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    clean = clean.to(device)
    noise = torch.randn(
        clean.shape, generator=generator, device=device, dtype=clean.dtype
    )
    time_tensor = torch.full((clean.shape[0],), t, device=device)
    return clean + schedule.sigma(time_tensor)[:, None, None, None] * noise


def geometry_for_states(
    *,
    models,
    states: torch.Tensor,
    time_value: float,
    target_class: int,
    schedule: VESchedule,
    probe_seed: int,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    responses = []
    features = []
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(states.device)
    for start_index in range(0, states.shape[0], chunk_size):
        x = states[start_index : start_index + chunk_size]
        t = torch.full(
            (x.shape[0],), time_value, device=x.device, dtype=x.dtype
        )
        base_score = score_fn(models, x, t)
        geometry = classifier_residual_geometry(
            classifier=models.classifier,
            base_score=base_score,
            x=x,
            t=t,
            target_class=target_class,
            schedule=schedule,
            hutchinson_seed=probe_seed + start_index,
        )
        responses.append(geometry.anchor_response.cpu())
        features.append(geometry.stein_features.cpu())
    if states.is_cuda:
        torch.cuda.synchronize(states.device)
        peak_mb = torch.cuda.max_memory_allocated(states.device) / 2**20
    else:
        peak_mb = 0.0
    return (
        torch.cat(responses),
        torch.cat(features),
        time.perf_counter() - start,
        peak_mb,
    )


def fit_schedules(
    *,
    models,
    train_dataset: CIFAR10,
    classes: list[int],
    fit_sizes: list[int],
    seeds: list[int],
    times: list[float],
    schedule: VESchedule,
    ridge: float,
    chunk_size: int,
) -> tuple[dict, list[dict]]:
    all_schedules: dict = {}
    diagnostics: list[dict] = []
    max_fit = max(fit_sizes)
    for seed in seeds:
        for target_class in classes:
            clean = class_images(
                train_dataset,
                target_class,
                max_fit,
                stable_seed("fit-images", seed, target_class),
            )
            cell_geometry = []
            for time_index, time_value in enumerate(times):
                states = marginal_states(
                    clean,
                    t=time_value,
                    schedule=schedule,
                    seed=stable_seed(
                        "fit-noise", seed, target_class, time_index
                    ),
                    device=next(models.score.parameters()).device,
                )
                response, features, seconds, peak_mb = geometry_for_states(
                    models=models,
                    states=states,
                    time_value=time_value,
                    target_class=target_class,
                    schedule=schedule,
                    probe_seed=stable_seed(
                        "fit-probe", seed, target_class, time_index
                    ),
                    chunk_size=chunk_size,
                )
                cell_geometry.append((response, features))
                diagnostics.append(
                    {
                        "stage": "fit_geometry",
                        "seed": seed,
                        "class": target_class,
                        "n": max_fit,
                        "time_index": time_index,
                        "time": time_value,
                        "seconds": seconds,
                        "peak_memory_mb": peak_mb,
                    }
                )
                del states
                torch.cuda.empty_cache()
            for n_fit in fit_sizes:
                method_coefficients = {method: [] for method in METHODS}
                method_alphas = {method: [] for method in METHODS}
                for time_index, (response, features) in enumerate(cell_geometry):
                    weights = torch.ones(n_fit, dtype=torch.float64) / n_fit
                    fit = fit_weighted_vcg(
                        features[:n_fit],
                        response[:n_fit],
                        weights,
                        ridge=ridge,
                    )
                    vcg = NoCalibration().apply(fit)
                    rcpt = RCPTRiskCalibration(
                        ridge=ridge,
                        loo_method="deletion",
                        penalty_method="effective_rank",
                    ).apply(fit)
                    decisions = {
                        "anchor": (
                            torch.zeros_like(fit.coefficients),
                            torch.zeros((), dtype=torch.float64),
                        ),
                        "vcg": (vcg.coefficients, vcg.alpha),
                        "rcpt": (rcpt.coefficients, rcpt.alpha),
                    }
                    for method, (coefficient, alpha) in decisions.items():
                        method_coefficients[method].append(coefficient.cpu())
                        method_alphas[method].append(float(alpha))
                    diagnostics.append(
                        {
                            "stage": "fit_decision",
                            "seed": seed,
                            "class": target_class,
                            "n": n_fit,
                            "time_index": time_index,
                            "time": times[time_index],
                            "anchor_risk_fit": float(fit.anchor_residual),
                            "vcg_risk_fit": float(vcg.selected_training_residual),
                            "rcpt_risk_fit": float(rcpt.selected_training_residual),
                            "alpha_rcpt": float(rcpt.alpha),
                            "P_hat": float(rcpt.P_hat),
                            "H_hat": float(rcpt.H_hat),
                            "r_eff": float(rcpt.effective_rank),
                            "N_eff": float(rcpt.regression_effective_count),
                            "fallback_rcpt": rcpt.fallback_event,
                        }
                    )
                all_schedules[(seed, target_class, n_fit)] = {
                    method: torch.stack(method_coefficients[method])
                    for method in METHODS
                }
                all_schedules[(seed, target_class, n_fit)]["alpha_rcpt"] = (
                    torch.tensor(method_alphas["rcpt"])
                )
    return all_schedules, diagnostics


def evaluate_risk(
    *,
    models,
    test_dataset: CIFAR10,
    schedules: dict,
    classes: list[int],
    fit_sizes: list[int],
    seeds: list[int],
    times: list[float],
    schedule: VESchedule,
    n_eval: int,
    chunk_size: int,
) -> tuple[list[dict], list[dict]]:
    per_time: list[dict] = []
    integrated: list[dict] = []
    for seed in seeds:
        for target_class in classes:
            clean = class_images(
                test_dataset,
                target_class,
                n_eval,
                stable_seed("eval-images", seed, target_class),
            )
            risk_accumulator = {
                (n_fit, method): 0.0
                for n_fit in fit_sizes
                for method in METHODS
            }
            for time_index, time_value in enumerate(times):
                states = marginal_states(
                    clean,
                    t=time_value,
                    schedule=schedule,
                    seed=stable_seed(
                        "eval-noise", seed, target_class, time_index
                    ),
                    device=next(models.score.parameters()).device,
                )
                response, features, seconds, peak_mb = geometry_for_states(
                    models=models,
                    states=states,
                    time_value=time_value,
                    target_class=target_class,
                    schedule=schedule,
                    probe_seed=stable_seed(
                        "eval-probe", seed, target_class, time_index
                    ),
                    chunk_size=chunk_size,
                )
                weights = torch.ones(n_eval, dtype=torch.float64) / n_eval
                for n_fit in fit_sizes:
                    cell = schedules[(seed, target_class, n_fit)]
                    anchor_risk = None
                    for method in METHODS:
                        coefficient = cell[method][time_index]
                        risk = float(
                            weighted_residual_variance(
                                response, features, coefficient, weights
                            )
                        )
                        if method == "anchor":
                            anchor_risk = risk
                        risk_accumulator[(n_fit, method)] += risk / len(times)
                        per_time.append(
                            {
                                "seed": seed,
                                "class": target_class,
                                "n_fit": n_fit,
                                "time_index": time_index,
                                "time": time_value,
                                "method": method,
                                "risk": risk,
                                "risk_anchor": anchor_risk,
                                "risk_ratio": risk / anchor_risk
                                if anchor_risk and anchor_risk > 0
                                else math.nan,
                                "geometry_seconds": seconds,
                                "peak_memory_mb": peak_mb,
                            }
                        )
                del states
                torch.cuda.empty_cache()
            for n_fit in fit_sizes:
                anchor = risk_accumulator[(n_fit, "anchor")]
                for method in METHODS:
                    risk = risk_accumulator[(n_fit, method)]
                    integrated.append(
                        {
                            "seed": seed,
                            "class": target_class,
                            "n_fit": n_fit,
                            "method": method,
                            "integrated_risk": risk,
                            "risk_anchor": anchor,
                            "risk_ratio": risk / anchor,
                            "harmful": risk > anchor,
                            "catastrophic_2x": risk > 2 * anchor,
                            "catastrophic_10x": risk > 10 * anchor,
                            "mean_alpha": 0.0
                            if method == "anchor"
                            else (
                                1.0
                                if method == "vcg"
                                else float(
                                    schedules[(seed, target_class, n_fit)][
                                        "alpha_rcpt"
                                    ].mean()
                                )
                            ),
                        }
                    )
    return per_time, integrated


def interpolate_coefficients(
    node_times: torch.Tensor,
    node_coefficients: torch.Tensor,
    time_value: float,
) -> torch.Tensor:
    t = float(time_value)
    if t <= float(node_times[0]):
        return node_coefficients[0]
    if t >= float(node_times[-1]):
        return node_coefficients[-1]
    upper = int(torch.searchsorted(node_times, torch.tensor(t)).item())
    lower = upper - 1
    weight = (t - float(node_times[lower])) / float(
        node_times[upper] - node_times[lower]
    )
    return (1.0 - weight) * node_coefficients[lower] + weight * node_coefficients[upper]


def generation_velocity(
    *,
    models,
    x: torch.Tensor,
    t_value: float,
    target_class: int,
    coefficients: torch.Tensor,
    schedule: VESchedule,
) -> torch.Tensor:
    t = torch.full((x.shape[0],), t_value, device=x.device, dtype=x.dtype)
    x_var = x.detach().requires_grad_(True)
    sigma = schedule.sigma(t)
    log_probs = torch.log_softmax(models.classifier(x_var, sigma), dim=-1)
    coefficient = coefficients.to(device=x.device, dtype=x.dtype)
    potential = log_probs[:, target_class] + log_probs @ coefficient
    classifier_gradient = torch.autograd.grad(potential.sum(), x_var)[0]
    base_score = score_fn(models, x_var.detach(), t)
    scale = schedule.probability_flow_scale(t)[:, None, None, None]
    return scale * (base_score + classifier_gradient.detach())


def generate(
    *,
    models,
    target_class: int,
    coefficients: torch.Tensor,
    node_times: list[float],
    schedule: VESchedule,
    count: int,
    steps: int,
    seed: int,
    batch_size: int,
) -> tuple[torch.Tensor, float, float]:
    device = next(models.score.parameters()).device
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    initial = torch.randn(
        count, 3, 32, 32, device=device, generator=generator
    ) * schedule.sigma_max
    outputs = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    time_grid = torch.linspace(1.0, 1e-3, steps + 1)
    node_times_tensor = torch.tensor(node_times)
    for batch_start in range(0, count, batch_size):
        x = initial[batch_start : batch_start + batch_size].clone()
        for step in range(steps):
            current = float(time_grid[step])
            following = float(time_grid[step + 1])
            coefficient = interpolate_coefficients(
                node_times_tensor, coefficients, current
            )
            velocity = generation_velocity(
                models=models,
                x=x,
                t_value=current,
                target_class=target_class,
                coefficients=coefficient,
                schedule=schedule,
            )
            x = x + (current - following) * velocity
        outputs.append(x.detach().cpu().clamp(0.0, 1.0))
    torch.cuda.synchronize(device)
    return (
        torch.cat(outputs),
        time.perf_counter() - started,
        torch.cuda.max_memory_allocated(device) / 2**20,
    )


def terminal_accuracy(models, samples: torch.Tensor, target_class: int) -> float:
    device = next(models.classifier.parameters()).device
    predictions = []
    with torch.no_grad():
        for start in range(0, samples.shape[0], 128):
            x = samples[start : start + 128].to(device)
            sigma = torch.full(
                (x.shape[0],), 0.01, device=device, dtype=x.dtype
            )
            predictions.append(models.classifier(x, sigma).argmax(dim=-1).cpu())
    prediction = torch.cat(predictions)
    return float((prediction == target_class).to(torch.float32).mean())


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["n_fit"], row["method"])].append(row)
    output = []
    for (n_fit, method), values in sorted(groups.items()):
        ratios = np.asarray([row["risk_ratio"] for row in values])
        output.append(
            {
                "n_fit": n_fit,
                "method": method,
                "cells": len(values),
                "mean_risk_ratio": float(ratios.mean()),
                "median_risk_ratio": float(np.median(ratios)),
                "harm_rate": float(np.mean(ratios > 1)),
                "catastrophic_2x_rate": float(np.mean(ratios > 2)),
                "catastrophic_10x_rate": float(np.mean(ratios > 10)),
                "p90_risk_ratio": float(np.quantile(ratios, 0.9)),
                "mean_alpha": float(
                    np.mean([row["mean_alpha"] for row in values])
                ),
            }
        )
    return output


def git_commit() -> str:
    override = os.environ.get("DLSM_SOURCE_COMMIT")
    if override:
        return override
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable-non-git-copy"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--fit-sizes", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--seeds", type=int, nargs="+", default=[260825])
    parser.add_argument("--num-times", type=int, default=16)
    parser.add_argument("--n-eval", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--download-data", action="store_true")
    parser.add_argument("--deploy-count", type=int, default=0)
    parser.add_argument("--deploy-steps", type=int, default=50)
    parser.add_argument("--deploy-batch-size", type=int, default=32)
    parser.add_argument(
        "--dlsm-root",
        type=Path,
        default=Path("image/dlsm_rcpt/vendor/dlsm_official"),
    )
    parser.add_argument(
        "--score-checkpoint",
        type=Path,
        default=Path("image/dlsm_rcpt/checkpoints/cifar10_score_checkpoint.pth"),
    )
    parser.add_argument(
        "--classifier-checkpoint",
        type=Path,
        default=Path("image/dlsm_rcpt/checkpoints/cifar10_classifier_checkpoint.pth"),
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    device = torch.device(args.device)
    models = load_dlsm_models(
        dlsm_root=args.dlsm_root,
        score_checkpoint=args.score_checkpoint,
        classifier_checkpoint=args.classifier_checkpoint,
        device=device,
    )
    schedule = VESchedule.from_config(models.config)
    data_root = Path("image/dlsm_rcpt/data")
    parquet_train = data_root / "cifar10_train.parquet"
    parquet_test = data_root / "cifar10_test.parquet"
    if parquet_train.exists() and parquet_test.exists():
        train = ParquetCIFAR10(parquet_train)
        test = ParquetCIFAR10(parquet_test)
        dataset_source = "uoft-cs/cifar10 Hugging Face Parquet mirror"
    else:
        train = CIFAR10(data_root, train=True, download=args.download_data)
        test = CIFAR10(data_root, train=False, download=args.download_data)
        dataset_source = "torchvision CIFAR10 archive"
    times = ((np.arange(args.num_times) + 0.5) / args.num_times).tolist()

    manifest = {
        "protocol": "dlsm-cifar10-pflow-rcpt-v1",
        "created_unix": time.time(),
        "git_commit": git_commit(),
        "official_dlsm_commit": OFFICIAL_COMMIT,
        "score_sha256": SCORE_SHA256,
        "classifier_sha256": CLASSIFIER_SHA256,
        "classes": args.classes,
        "fit_sizes": args.fit_sizes,
        "seeds": args.seeds,
        "times": times,
        "n_eval": args.n_eval,
        "ridge": args.ridge,
        "chunk_size": args.chunk_size,
        "device": str(device),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "python": platform.python_version(),
        "methods": list(METHODS),
        "dataset_source": dataset_source,
        "target_path": "q_t(x) p_classifier(class|x,t)",
        "anchor": "classifier-guided VE probability-flow ODE",
        "basis": "ten scaled class-posterior score fields",
        "rcpt": "weighted deletion-LOO structured effective-rank penalty",
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    schedules, fit_diagnostics = fit_schedules(
        models=models,
        train_dataset=train,
        classes=args.classes,
        fit_sizes=args.fit_sizes,
        seeds=args.seeds,
        times=times,
        schedule=schedule,
        ridge=args.ridge,
        chunk_size=args.chunk_size,
    )
    torch.save(schedules, args.output / "schedules.pt")
    per_time, integrated = evaluate_risk(
        models=models,
        test_dataset=test,
        schedules=schedules,
        classes=args.classes,
        fit_sizes=args.fit_sizes,
        seeds=args.seeds,
        times=times,
        schedule=schedule,
        n_eval=args.n_eval,
        chunk_size=args.chunk_size,
    )
    write_csv(args.output / "fit_diagnostics.csv", fit_diagnostics)
    write_csv(args.output / "per_time_risk.csv", per_time)
    write_csv(args.output / "per_cell_risk.csv", integrated)
    summary = summarize(integrated)
    write_csv(args.output / "summary.csv", summary)
    print(json.dumps(summary, indent=2))

    if args.deploy_count > 0:
        deployment = []
        # The smoke deploys the largest fit size; all terminal arms use common
        # initial noise and differ only by the frozen coefficient schedule.
        n_fit = max(args.fit_sizes)
        for seed in args.seeds:
            for target_class in args.classes:
                cell = schedules[(seed, target_class, n_fit)]
                for method in METHODS:
                    samples, seconds, peak_mb = generate(
                        models=models,
                        target_class=target_class,
                        coefficients=cell[method],
                        node_times=times,
                        schedule=schedule,
                        count=args.deploy_count,
                        steps=args.deploy_steps,
                        seed=stable_seed(
                            "deployment", seed, target_class
                        ),
                        batch_size=args.deploy_batch_size,
                    )
                    destination = (
                        args.output
                        / "samples"
                        / f"seed_{seed}"
                        / f"class_{target_class}"
                    )
                    destination.mkdir(parents=True, exist_ok=True)
                    torch.save(samples, destination / f"{method}.pt")
                    save_image(
                        samples,
                        destination / f"{method}.png",
                        nrow=max(1, int(math.sqrt(args.deploy_count))),
                    )
                    deployment.append(
                        {
                            "seed": seed,
                            "class": target_class,
                            "n_fit": n_fit,
                            "method": method,
                            "count": args.deploy_count,
                            "classifier_accuracy": terminal_accuracy(
                                models, samples, target_class
                            ),
                            "seconds": seconds,
                            "peak_memory_mb": peak_mb,
                        }
                    )
        write_csv(args.output / "deployment.csv", deployment)
        print(json.dumps(deployment, indent=2))


if __name__ == "__main__":
    main()
