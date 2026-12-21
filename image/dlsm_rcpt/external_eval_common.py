"""Saved CIFAR-10 cohorts shared by external-evaluator metric passes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def _tensor_entry(path: Path, target_class: int) -> tuple[str, Path, int]:
    return ("tensor", path, target_class)


def _grid_entry(path: Path, target_class: int) -> tuple[str, Path, int]:
    return ("grid", path, target_class)


def complete_groups(root: Path = Path("results"), include_anchor_diagnostic: bool = True):
    """Return complete balanced ten-class cohorts without loading the images."""
    groups: dict[str, dict[str, list[tuple[str, Path, int]]]] = {}

    pflow = {method: [] for method in ("anchor", "vcg", "rcpt")}
    for seed in (260825, 260826, 260827, 260828, 260829):
        base = root / f"dlsm_cifar10_rcpt_20260915_seed{seed}_deployment" / "samples" / f"seed_{seed}"
        for target_class in range(10):
            for method in pflow:
                pflow[method].append(_tensor_entry(base / f"class_{target_class}" / f"{method}.pt", target_class))
    groups["pflow100_five_seeds"] = pflow

    both = {method: [] for method in ("anchor", "vcg", "rcpt")}
    shard_for_class = {
        **{c: root / "dlsm_pc_schedule_seed260829_n16_shard0_20260915" for c in range(5)},
        5: root / "dlsm_pc_schedule_seed260829_n16_shard1_remote_20260915",
        **{c: root / "dlsm_pc_schedule_seed260829_n16_shard2_20260915" for c in range(6, 10)},
    }
    for target_class in range(10):
        for method in both:
            path = shard_for_class[target_class] / "samples" / f"class_{target_class}" / f"{method}.pt"
            both[method].append(_tensor_entry(path, target_class))
    groups["pc1000_both_stages_full_coefficient"] = both

    matched = {method: [] for method in ("anchor", "vcg", "rcpt")}
    anchor_rcpt = root / "dlsm_pc_predictor_only_half_rcpt_seed260829_n16_20260915" / "samples"
    vcg = root / "dlsm_pc_predictor_only_half_vcg_seed260829_n16_20260915" / "samples"
    for target_class in range(10):
        matched["anchor"].append(_tensor_entry(anchor_rcpt / f"class_{target_class}" / "anchor.pt", target_class))
        matched["rcpt"].append(_tensor_entry(anchor_rcpt / f"class_{target_class}" / "rcpt.pt", target_class))
        matched["vcg"].append(_tensor_entry(vcg / f"class_{target_class}" / "vcg.pt", target_class))
    groups["pc1000_predictor_only_half_standard_anchor"] = matched

    strong = {method: [] for method in ("anchor", "rcpt")}
    strong_base = root / "dlsm_pc_strengthened_anchor_g1p5_matched_rcpt_seed260829_n16_20260915" / "samples"
    for target_class in range(10):
        for method in strong:
            strong[method].append(_tensor_entry(strong_base / f"class_{target_class}" / f"{method}.pt", target_class))
    groups["pc1000_predictor_only_half_anchor_scale1p5"] = strong

    if include_anchor_diagnostic:
        diagnostic = root / "dlsm_anchor_diagnostic_20260915" / "samples"
        conditions = sorted(path.name for path in (diagnostic / "class_0").glob("*.png"))
        methods = {}
        for filename in conditions:
            condition = Path(filename).stem
            methods[condition] = [
                _grid_entry(diagnostic / f"class_{target_class}" / filename, target_class)
                for target_class in range(10)
            ]
        groups["anchor_discretization_guidance_diagnostic"] = methods

    return groups


def extract_grid_tensor(path: Path, count: int = 32, nrow: int = 5) -> torch.Tensor:
    """Invert torchvision.save_image's default 32x32, padding-2 grid."""
    grid = np.asarray(Image.open(path).convert("RGB"), copy=True)
    images = []
    padding, height, width = 2, 32, 32
    for index in range(count):
        row, column = divmod(index, nrow)
        top = padding + row * (height + padding)
        left = padding + column * (width + padding)
        tile = grid[top : top + height, left : left + width]
        if tile.shape != (height, width, 3):
            raise RuntimeError(f"Cannot extract tile {index} from {path}: {tile.shape}")
        images.append(torch.from_numpy(tile.copy()).permute(2, 0, 1).float().div(255))
    return torch.stack(images)


def load_method(entries: list[tuple[str, Path, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    image_parts, label_parts = [], []
    for kind, path, target_class in entries:
        if not path.exists():
            raise FileNotFoundError(path)
        if kind == "tensor":
            images = torch.load(path, map_location="cpu", weights_only=True).float().clamp(0, 1)
        elif kind == "grid":
            images = extract_grid_tensor(path)
        else:
            raise ValueError(kind)
        image_parts.append(images)
        label_parts.append(torch.full((len(images),), target_class, dtype=torch.long))
    return torch.cat(image_parts), torch.cat(label_parts)

