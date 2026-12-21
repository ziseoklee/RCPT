"""Compute pooled Clean-FID for all complete CIFAR-10 deployment families."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from cleanfid import fid


def save_tensor(images: torch.Tensor, folder: Path, prefix: str) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    images = images.detach().cpu().clamp(0, 1)
    for index, image in enumerate(images):
        array = image.mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
        Image.fromarray(array).save(folder / f"{prefix}_{index:05d}.png")
    return len(images)


def extract_grid(path: Path, folder: Path, prefix: str, count: int = 32, nrow: int = 5) -> int:
    """Invert torchvision.save_image's default padding-2 grid."""
    grid = np.asarray(Image.open(path).convert("RGB"))
    folder.mkdir(parents=True, exist_ok=True)
    padding, height, width = 2, 32, 32
    for index in range(count):
        row, column = divmod(index, nrow)
        top = padding + row * (height + padding)
        left = padding + column * (width + padding)
        tile = grid[top : top + height, left : left + width]
        if tile.shape != (height, width, 3):
            raise RuntimeError(f"Cannot extract tile {index} from {path}: {tile.shape}")
        Image.fromarray(tile).save(folder / f"{prefix}_{index:05d}.png")
    return count


def add_tensor_group(groups: dict, name: str, method_paths: dict[str, list[Path]]) -> None:
    groups[name] = {method: paths for method, paths in method_paths.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    root = Path("results")
    groups: dict[str, dict[str, list[Path]]] = {}

    # Five-seed, 100-step probability-flow Euler deployment: 3,200/method.
    pflow: dict[str, list[Path]] = {m: [] for m in ("anchor", "vcg", "rcpt")}
    for seed in (260825, 260826, 260827, 260828, 260829):
        base = root / f"dlsm_cifar10_rcpt_20260915_seed{seed}_deployment" / "samples" / f"seed_{seed}"
        for target_class in range(10):
            for method in pflow:
                pflow[method].append(base / f"class_{target_class}" / f"{method}.pt")
    add_tensor_group(groups, "pflow100_five_seeds", pflow)

    # Original full-coefficient insertion into predictor and corrector.
    both: dict[str, list[Path]] = {m: [] for m in ("anchor", "vcg", "rcpt")}
    shard_for_class = {
        **{c: root / "dlsm_pc_schedule_seed260829_n16_shard0_20260915" for c in range(5)},
        5: root / "dlsm_pc_schedule_seed260829_n16_shard1_remote_20260915",
        **{c: root / "dlsm_pc_schedule_seed260829_n16_shard2_20260915" for c in range(6, 10)},
    }
    for target_class in range(10):
        for method in both:
            both[method].append(shard_for_class[target_class] / "samples" / f"class_{target_class}" / f"{method}.pt")
    add_tensor_group(groups, "pc1000_both_stages_full_coefficient", both)

    # Correct physical mapping, standard Anchor.
    matched: dict[str, list[Path]] = {m: [] for m in ("anchor", "vcg", "rcpt")}
    anchor_rcpt = root / "dlsm_pc_predictor_only_half_rcpt_seed260829_n16_20260915" / "samples"
    vcg = root / "dlsm_pc_predictor_only_half_vcg_seed260829_n16_20260915" / "samples"
    for target_class in range(10):
        matched["anchor"].append(anchor_rcpt / f"class_{target_class}" / "anchor.pt")
        matched["rcpt"].append(anchor_rcpt / f"class_{target_class}" / "rcpt.pt")
        matched["vcg"].append(vcg / f"class_{target_class}" / "vcg.pt")
    add_tensor_group(groups, "pc1000_predictor_only_half_standard_anchor", matched)

    # Correct mapping, strengthened scale-1.5 Anchor.
    strong: dict[str, list[Path]] = {m: [] for m in ("anchor", "rcpt")}
    strong_base = root / "dlsm_pc_strengthened_anchor_g1p5_matched_rcpt_seed260829_n16_20260915" / "samples"
    for target_class in range(10):
        for method in strong:
            strong[method].append(strong_base / f"class_{target_class}" / f"{method}.pt")
    add_tensor_group(groups, "pc1000_predictor_only_half_anchor_scale1p5", strong)

    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="dlsm_cleanfid_") as temporary:
        temporary = Path(temporary)
        for experiment, methods in groups.items():
            for method, paths in methods.items():
                missing = [str(path) for path in paths if not path.exists()]
                if missing:
                    raise FileNotFoundError(f"{experiment}/{method} missing {missing[:3]}")
                folder = temporary / experiment / method
                count = 0
                for file_index, path in enumerate(paths):
                    images = torch.load(path, map_location="cpu", weights_only=True)
                    count += save_tensor(images, folder, f"part{file_index:03d}")
                score = fid.compute_fid(
                    str(folder), dataset_name="cifar10", dataset_res=32,
                    dataset_split="test", mode="clean", device=args.device,
                    num_workers=4, batch_size=64, verbose=True,
                )
                rows.append({
                    "experiment": experiment, "method": method,
                    "generated_images": count, "reference": "cifar10-test-10000",
                    "clean_fid": float(score), "mode": "clean",
                })
                print(json.dumps(rows[-1], indent=2), flush=True)

        # Anchor-only diagnostic was saved as lossless grids rather than tensors.
        diagnostic = root / "dlsm_anchor_diagnostic_20260915" / "samples"
        conditions = sorted(path.name for path in (diagnostic / "class_0").glob("*.png"))
        for condition_file in conditions:
            folder = temporary / "anchor_diagnostic" / Path(condition_file).stem
            count = 0
            for target_class in range(10):
                count += extract_grid(
                    diagnostic / f"class_{target_class}" / condition_file,
                    folder, f"class{target_class}", count=32, nrow=5,
                )
            score = fid.compute_fid(
                str(folder), dataset_name="cifar10", dataset_res=32,
                dataset_split="test", mode="clean", device=args.device,
                num_workers=4, batch_size=64, verbose=True,
            )
            rows.append({
                "experiment": "anchor_discretization_guidance_diagnostic",
                "method": Path(condition_file).stem,
                "generated_images": count, "reference": "cifar10-test-10000",
                "clean_fid": float(score), "mode": "clean",
            })
            print(json.dumps(rows[-1], indent=2), flush=True)

    with (args.output / "clean_fid.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "manifest.json").write_text(json.dumps({
        "implementation": "clean-fid 0.1.35",
        "reference": "CIFAR-10 test, 10,000 images",
        "dataset_res": 32, "dataset_split": "test", "mode": "clean",
        "device": args.device,
        "warning": "320-image one-seed FIDs are strongly small-sample biased; five-seed PFO uses 3,200/method.",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
