"""Evaluate a class-organized DLSM sample directory with frozen external metrics."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import torch
from cleanfid import fid
from transformers import AutoModel, AutoTokenizer, CLIPModel

from .compute_all_cleanfid import save_tensor
from .compute_dinov2_clip_metrics import (
    CLIP_ID,
    DINO_ID,
    summarize,
)
from .run_dinov2_clip_metrics import (
    class_text_features,
    encode_images,
)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_method(root: Path, method: str) -> tuple[torch.Tensor, torch.Tensor]:
    images, labels = [], []
    for target_class in range(10):
        path = root / f"class_{target_class}" / f"{method}.pt"
        if not path.exists():
            raise FileNotFoundError(path)
        part = torch.load(path, map_location="cpu", weights_only=True)
        images.append(part)
        labels.append(torch.full((len(part),), target_class, dtype=torch.long))
    return torch.cat(images), torch.cat(labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--reference", type=Path, default=Path(
        "results/dlsm_cifar10_all_experiments_20260916/external_dinov2_clip_v2"
    ))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)

    reference = torch.load(
        args.reference / "real_dino_features.pt", map_location="cpu", weights_only=True
    )
    real_dino, real_labels = reference["features"], reference["labels"]
    real_by_class = [real_dino[real_labels == c] for c in range(10)]
    bandwidth = json.loads((args.reference / "sanity.json").read_text())[
        "dino_rbf_denominator_target_median_squared_distance"
    ]

    dino = AutoModel.from_pretrained(DINO_ID).to(device).eval()
    clip = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(CLIP_ID)
    text = class_text_features(clip, tokenizer, device)

    external_rows, fid_rows = [], []
    loaded: dict[str, torch.Tensor] = {}
    for method in args.methods:
        images, labels = load_method(args.samples, method)
        loaded[method] = images
        dino_features, clip_features = encode_images(
            images, dino, clip, device, args.batch_size
        )
        external_rows.append({
            "method": method,
            "generated_images": len(images),
            **summarize(
                dino_features, clip_features, labels, real_dino,
                real_by_class, text, bandwidth,
            ),
        })
        write_csv(args.output / "dinov2_clip_metrics.csv", external_rows)
        print(json.dumps(external_rows[-1], indent=2), flush=True)

    del dino, clip
    torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(prefix="dlsm_pc_baseline_fid_") as temporary:
        temporary = Path(temporary)
        for method, images in loaded.items():
            folder = temporary / method
            save_tensor(images, folder, method)
            score = fid.compute_fid(
                str(folder), dataset_name="cifar10", dataset_res=32,
                dataset_split="test", mode="clean", device=args.device,
                num_workers=4, batch_size=64, verbose=True,
            )
            fid_rows.append({
                "method": method, "generated_images": len(images),
                "reference": "cifar10-test-10000", "clean_fid": float(score),
                "mode": "clean",
            })
            write_csv(args.output / "clean_fid.csv", fid_rows)
            print(json.dumps(fid_rows[-1], indent=2), flush=True)

    (args.output / "manifest.json").write_text(json.dumps({
        "samples": str(args.samples), "methods": args.methods,
        "dino_model": DINO_ID, "clip_model": CLIP_ID,
        "reference_features": str(args.reference),
        "clean_fid_reference": "CIFAR-10 test, 10,000 images",
        "warning": "All 320-image metrics are descriptive and small-sample biased.",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
