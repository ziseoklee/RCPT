"""Deploy cached DLSM schedules and evaluate independent CIFAR metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from .experiment import (
    METHODS,
    ParquetCIFAR10,
    class_images,
    generate,
    stable_seed,
    terminal_accuracy,
)
from .geometry import VESchedule
from .models import load_dlsm_models


EVALUATOR_COMMIT = "786c16252c0fc58ee9adac063f8337cc4a7a497a"
EVALUATOR_WEIGHT_SHA256 = (
    "4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8"
)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def independent_evaluator(device: torch.device) -> torch.nn.Module:
    return torch.hub.load(
        f"chenyaofo/pytorch-cifar-models:{EVALUATOR_COMMIT}",
        "cifar10_resnet20",
        pretrained=True,
        trust_repo=True,
    ).to(device).eval()


@torch.no_grad()
def evaluator_outputs(
    evaluator: torch.nn.Module,
    images: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = []
    features = []
    captured: list[torch.Tensor] = []

    def capture(_module, inputs):
        captured.append(inputs[0].detach().cpu())

    handle = evaluator.fc.register_forward_pre_hook(capture)
    mean = torch.tensor(CIFAR_MEAN, device=device)[None, :, None, None]
    std = torch.tensor(CIFAR_STD, device=device)[None, :, None, None]
    try:
        for start in range(0, images.shape[0], batch_size):
            x = images[start : start + batch_size].to(device)
            logits.append(evaluator((x - mean) / std).cpu())
    finally:
        handle.remove()
    return torch.cat(logits), torch.cat(captured)


def polynomial_kid(x: torch.Tensor, y: torch.Tensor) -> float:
    """Unbiased cubic polynomial MMD on independent evaluator features."""
    x = x.to(torch.float64)
    y = y.to(torch.float64)
    dimension = x.shape[1]
    k_xx = (x @ x.T / dimension + 1.0).pow(3)
    k_yy = (y @ y.T / dimension + 1.0).pow(3)
    k_xy = (x @ y.T / dimension + 1.0).pow(3)
    n = x.shape[0]
    m = y.shape[0]
    within_x = (k_xx.sum() - k_xx.diag().sum()) / (n * (n - 1))
    within_y = (k_yy.sum() - k_yy.diag().sum()) / (m * (m - 1))
    return float(within_x + within_y - 2.0 * k_xy.mean())


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mechanism-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--target-count", type=int, default=256)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-fit", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dlsm-root",
        type=Path,
        default=Path("image/dlsm_rcpt/vendor/dlsm_official"),
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(
        (args.mechanism_result / "manifest.json").read_text()
    )
    classes = [int(value) for value in manifest["classes"]]
    seeds = [int(value) for value in manifest["seeds"]]
    times = [float(value) for value in manifest["times"]]
    if args.n_fit not in manifest["fit_sizes"]:
        raise ValueError("requested n_fit is absent from mechanism schedules")

    device = torch.device(args.device)
    models = load_dlsm_models(
        dlsm_root=args.dlsm_root,
        score_checkpoint=Path(
            "image/dlsm_rcpt/checkpoints/cifar10_score_checkpoint.pth"
        ),
        classifier_checkpoint=Path(
            "image/dlsm_rcpt/checkpoints/cifar10_classifier_checkpoint.pth"
        ),
        device=device,
    )
    evaluator = independent_evaluator(device)
    schedules = torch.load(
        args.mechanism_result / "schedules.pt",
        map_location="cpu",
        weights_only=True,
    )
    schedule = VESchedule.from_config(models.config)
    test = ParquetCIFAR10(
        Path("image/dlsm_rcpt/data/cifar10_test.parquet")
    )
    rows = []
    for seed in seeds:
        for target_class in classes:
            real = class_images(
                test,
                target_class,
                args.target_count,
                stable_seed("terminal-target", seed, target_class),
            )
            _, real_features = evaluator_outputs(
                evaluator, real, device=device
            )
            for method in METHODS:
                coefficients = schedules[
                    (seed, target_class, args.n_fit)
                ][method]
                images, seconds, peak_mb = generate(
                    models=models,
                    target_class=target_class,
                    coefficients=coefficients,
                    node_times=times,
                    schedule=schedule,
                    count=args.count,
                    steps=args.steps,
                    seed=stable_seed("deployment", seed, target_class),
                    batch_size=args.batch_size,
                )
                logits, features = evaluator_outputs(
                    evaluator, images, device=device
                )
                independent_accuracy = float(
                    (logits.argmax(dim=-1) == target_class)
                    .to(torch.float32)
                    .mean()
                )
                destination = (
                    args.output
                    / "samples"
                    / f"seed_{seed}"
                    / f"class_{target_class}"
                )
                destination.mkdir(parents=True, exist_ok=True)
                torch.save(images, destination / f"{method}.pt")
                save_image(
                    images,
                    destination / f"{method}.png",
                    nrow=max(1, int(math.sqrt(args.count))),
                )
                rows.append(
                    {
                        "seed": seed,
                        "class": target_class,
                        "n_fit": args.n_fit,
                        "method": method,
                        "count": args.count,
                        "independent_accuracy": independent_accuracy,
                        "dlsm_classifier_accuracy": terminal_accuracy(
                            models, images, target_class
                        ),
                        "evaluator_kid": polynomial_kid(
                            features, real_features
                        ),
                        "pixel_mean": float(images.mean()),
                        "pixel_std": float(images.std()),
                        "finite_fraction": float(
                            torch.isfinite(images).to(torch.float32).mean()
                        ),
                        "seconds": seconds,
                        "peak_memory_mb": peak_mb,
                    }
                )
                print(json.dumps(rows[-1], indent=2))
    write_csv(args.output / "deployment.csv", rows)
    output_manifest = {
        "protocol": "dlsm-cifar10-pflow-terminal-v1",
        "mechanism_result": str(args.mechanism_result),
        "classes": classes,
        "seeds": seeds,
        "n_fit": args.n_fit,
        "count": args.count,
        "target_count": args.target_count,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "common_initial_noise": True,
        "evaluator": "chenyaofo/pytorch-cifar-models cifar10_resnet20",
        "evaluator_commit": EVALUATOR_COMMIT,
        "evaluator_weight_sha256": EVALUATOR_WEIGHT_SHA256,
        "evaluator_role": "independent terminal evaluation only",
    }
    (args.output / "manifest.json").write_text(
        json.dumps(output_manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
