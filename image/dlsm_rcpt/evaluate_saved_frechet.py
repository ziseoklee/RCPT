"""Compute descriptive Fréchet metrics for saved DLSM terminal samples.

These are explicitly ResNet-20 feature Fréchet distances, not standard
Inception-v3 FID.  The pooled statistic is better conditioned than the mean of
classwise estimates because each generated class has only 32 observations.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import sqrtm

from .deployment import evaluator_outputs, independent_evaluator
from .experiment import ParquetCIFAR10, class_images, stable_seed


def frechet(x: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> float:
    mx, my = x.mean(0), y.mean(0)
    cx, cy = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    eye = np.eye(cx.shape[0])
    root = sqrtm((cx + eps * eye) @ (cy + eps * eye))
    if np.iscomplexobj(root):
        root = root.real
    return float(np.sum((mx - my) ** 2) + np.trace(cx + cy - 2 * root))


def energy(x: np.ndarray, y: np.ndarray) -> float:
    xy = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=-1).mean()
    xx = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    yy = np.linalg.norm(y[:, None, :] - y[None, :, :], axis=-1)
    # V-statistic form is nonnegative up to floating-point error.
    return float(max(0.0, 2 * xy - xx.mean() - yy.mean()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=260829)
    parser.add_argument("--target-seed-tag", required=True)
    parser.add_argument("--target-count", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    evaluator = independent_evaluator(device)
    test = ParquetCIFAR10(Path("image/dlsm_rcpt/data/cifar10_test.parquet"))

    target_features: dict[int, np.ndarray] = {}
    generated_features: dict[tuple[int, str], np.ndarray] = {}
    for target_class in range(10):
        target = class_images(
            test, target_class, args.target_count,
            stable_seed(args.target_seed_tag, args.seed, target_class),
        )
        _, feature = evaluator_outputs(evaluator, target, device=device)
        target_features[target_class] = feature.numpy().astype(np.float64)
        for method in args.methods:
            samples = torch.load(
                args.run / "samples" / f"class_{target_class}" / f"{method}.pt",
                map_location="cpu", weights_only=True,
            )
            _, feature = evaluator_outputs(evaluator, samples, device=device)
            generated_features[(target_class, method)] = feature.numpy().astype(np.float64)

    per_class = []
    for target_class in range(10):
        for method in args.methods:
            x = generated_features[(target_class, method)]
            y = target_features[target_class]
            per_class.append({
                "class": target_class, "method": method,
                "resnet_frechet": frechet(x, y),
                "resnet_energy": energy(x, y),
                "generated_count": len(x), "target_count": len(y),
            })
    with (args.output / "per_class.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_class[0]))
        writer.writeheader()
        writer.writerows(per_class)

    summary = []
    pooled_target = np.concatenate([target_features[c] for c in range(10)])
    for method in args.methods:
        group = [r for r in per_class if r["method"] == method]
        pooled_generated = np.concatenate([generated_features[(c, method)] for c in range(10)])
        summary.append({
            "method": method,
            "pooled_resnet_frechet": frechet(pooled_generated, pooled_target),
            "mean_classwise_resnet_frechet": float(np.mean([r["resnet_frechet"] for r in group])),
            "pooled_resnet_energy": energy(pooled_generated, pooled_target),
            "mean_classwise_resnet_energy": float(np.mean([r["resnet_energy"] for r in group])),
            "generated_count": len(pooled_generated), "target_count": len(pooled_target),
        })
    with (args.output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    sm = {r["method"]: r for r in summary}
    report = f"""# Additional feature-distribution metrics

These diagnostics reuse the saved terminal samples; no generator calls were made.

They use the independent CIFAR-10 ResNet-20 penultimate representation. Accordingly, `ResNet-FD` is a Fréchet distance in that 64-dimensional feature space and **is not standard Inception-v3 FID**.

| Method | Pooled ResNet-FD ↓ | Mean classwise ResNet-FD ↓ | Pooled feature energy ↓ | Mean classwise feature energy ↓ |
|---|---:|---:|---:|---:|
"""
    for method in args.methods:
        row = sm[method]
        report += f"| {method.upper()} | {row['pooled_resnet_frechet']:.4f} | {row['mean_classwise_resnet_frechet']:.4f} | {row['pooled_resnet_energy']:.4f} | {row['mean_classwise_resnet_energy']:.4f} |\n"
    report += """

The pooled statistic uses 320 generated and 2,560 target images per method. The classwise Fréchet estimates use only 32 generated images against 256 targets and are therefore singular-covariance, small-sample descriptive diagnostics. KID remains preferable as the primary small-sample feature-distribution metric because its polynomial MMD estimator does not incur the same plug-in Gaussian bias.
"""
    (args.output / "REPORT.md").write_text(report)
    (args.output / "manifest.json").write_text(json.dumps({
        "run": str(args.run), "methods": args.methods,
        "feature_extractor": "independent CIFAR-10 ResNet-20 penultimate 64D",
        "standard_inception_fid": False, "generated_total_per_method": 320,
        "target_total": 2560, "target_seed_tag": args.target_seed_tag,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
