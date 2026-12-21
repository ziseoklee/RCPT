from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer, CLIPModel

from image.dlsm_rcpt.compute_dinov2_clip_metrics import CLIP_ID, DINO_ID, summarize
from image.dlsm_rcpt.experiment import ParquetCIFAR10, class_images, stable_seed
from image.dlsm_rcpt.run_dinov2_clip_metrics import class_text_features, encode_images


METHODS = ("anchor", "vcg", "rcpt", "direct_loo")


def generated(seed_root: Path, method: str) -> tuple[torch.Tensor, torch.Tensor]:
    images, labels = [], []
    for target_class in range(10):
        shard = "classes0_4" if target_class < 5 else "classes5_9"
        path = seed_root / shard / "samples" / f"class_{target_class}" / f"{method}.pt"
        if not path.exists():
            path = seed_root / "samples" / f"class_{target_class}" / f"{method}.pt"
        value = torch.load(path, map_location="cpu", weights_only=True).float().clamp(0, 1)
        images.append(value)
        labels.append(torch.full((len(value),), target_class, dtype=torch.long))
    return torch.cat(images), torch.cat(labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-root", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    args = parser.parse_args()

    device = torch.device("cuda:0")
    dino = AutoModel.from_pretrained(DINO_ID).to(device).eval()
    clip = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(CLIP_ID)
    text = class_text_features(clip, tokenizer, device)

    dataset = ParquetCIFAR10(Path("image/dlsm_rcpt/data/cifar10_test.parquet"))
    real_images, real_labels = [], []
    for target_class in range(10):
        value = class_images(dataset, target_class, 1000, stable_seed("external-real", target_class))
        real_images.append(value)
        real_labels.append(torch.full((1000,), target_class, dtype=torch.long))
    real_images, real_labels = torch.cat(real_images), torch.cat(real_labels)
    real_dino, _ = encode_images(real_images, dino, clip, device, 128)
    real_by_class = [real_dino[real_labels == target_class] for target_class in range(10)]
    generator = torch.Generator().manual_seed(260916)
    indices = torch.cat([
        torch.nonzero(real_labels == target_class).flatten()[
            torch.randperm(1000, generator=generator)[:100]
        ]
        for target_class in range(10)
    ])
    bandwidth = float(torch.median(torch.pdist(real_dino[indices]).square()))

    rows = []
    for method in args.methods:
        images, labels = generated(args.seed_root, method)
        dino_features, clip_features = encode_images(images, dino, clip, device, 128)
        rows.append({
            "method": method,
            "generated_images": len(images),
            **summarize(
                dino_features, clip_features, labels, real_dino, real_by_class, text, bandwidth
            ),
        })
    with (args.seed_root / "dinoclip.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
