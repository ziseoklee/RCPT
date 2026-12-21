"""Compute DINOv2 and CLIP metrics on every complete saved CIFAR-10 cohort."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import eigh
from transformers import AutoModel, AutoTokenizer, CLIPModel

from .experiment import ParquetCIFAR10, class_images, stable_seed
from .external_eval_common import CLASS_NAMES, complete_groups, load_method


PROMPT_TEMPLATES = (
    "a photo of a {}.",
    "a blurry photo of a {}.",
    "a low resolution photo of a {}.",
    "a small photo of a {}.",
)
DINO_ID = "facebook/dinov2-small"
CLIP_ID = "openai/clip-vit-base-patch32"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resize_normalize(images: torch.Tensor, size: int, mean, std, device) -> torch.Tensor:
    x = images.to(device, non_blocking=True)
    x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=True)
    mean = torch.tensor(mean, device=device, dtype=x.dtype)[None, :, None, None]
    std = torch.tensor(std, device=device, dtype=x.dtype)[None, :, None, None]
    return (x - mean) / std


@torch.inference_mode()
def encode_images(images, dino, clip_model, device, batch_size=128):
    dino_features, clip_features = [], []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        dino_x = resize_normalize(
            batch, 224,
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), device,
        )
        clip_x = resize_normalize(
            batch, 224,
            (0.48145466, 0.4578275, 0.40821073),
            (0.26862954, 0.26130258, 0.27577711), device,
        )
        dino_features.append(dino(pixel_values=dino_x).last_hidden_state[:, 0].float().cpu())
        clip_features.append(clip_model.get_image_features(pixel_values=clip_x).float().cpu())
    dino_features = F.normalize(torch.cat(dino_features), dim=-1)
    clip_features = F.normalize(torch.cat(clip_features), dim=-1)
    return dino_features, clip_features


@torch.inference_mode()
def class_text_features(clip_model, tokenizer, device):
    per_class = []
    for name in CLASS_NAMES:
        prompts = [template.format(name) for template in PROMPT_TEMPLATES]
        tokens = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        features = clip_model.get_text_features(**tokens).float()
        per_class.append(F.normalize(features, dim=-1).mean(0))
    return F.normalize(torch.stack(per_class), dim=-1).cpu()


def frechet(features_a: torch.Tensor, features_b: torch.Tensor) -> float:
    a = features_a.double().numpy()
    b = features_b.double().numpy()
    ma, mb = a.mean(0), b.mean(0)
    ca = np.cov(a, rowvar=False)
    cb = np.cov(b, rowvar=False)
    ea, ua = eigh(ca, check_finite=False)
    sqrt_ca = (ua * np.sqrt(np.clip(ea, 0, None))) @ ua.T
    middle = sqrt_ca @ cb @ sqrt_ca
    em = np.linalg.eigvalsh((middle + middle.T) * 0.5)
    value = np.sum((ma - mb) ** 2) + np.trace(ca) + np.trace(cb) - 2 * np.sqrt(np.clip(em, 0, None)).sum()
    return float(max(value, 0.0))


def unbiased_rbf_mmd(a: torch.Tensor, b: torch.Tensor, denominator: float) -> float:
    a, b = a.double(), b.double()
    kaa = torch.exp(-torch.cdist(a, a).square() / denominator)
    kbb = torch.exp(-torch.cdist(b, b).square() / denominator)
    kab = torch.exp(-torch.cdist(a, b).square() / denominator)
    na, nb = len(a), len(b)
    within_a = (kaa.sum() - kaa.diag().sum()) / (na * (na - 1))
    within_b = (kbb.sum() - kbb.diag().sum()) / (nb * (nb - 1))
    return float(within_a + within_b - 2 * kab.mean())


def summarize(features, clip_features, labels, real_features, real_by_class, text_features, bandwidth):
    logits = clip_features @ text_features.T
    rows = {
        "clip_zero_shot_accuracy": float((logits.argmax(1) == labels).float().mean()),
        "clip_target_similarity": float(logits[torch.arange(len(labels)), labels].mean()),
        "clip_target_margin": float(
            (logits[torch.arange(len(labels)), labels]
             - logits.masked_fill(F.one_hot(labels, 10).bool(), -torch.inf).max(1).values).mean()
        ),
        "dino_pooled_frechet": frechet(features, real_features),
        "dino_pooled_mean_distance": float(torch.linalg.vector_norm(features.mean(0) - real_features.mean(0))),
    }
    class_mean, class_mmd = [], []
    for target_class in range(10):
        generated = features[labels == target_class]
        target = real_by_class[target_class]
        class_mean.append(float(torch.linalg.vector_norm(generated.mean(0) - target.mean(0))))
        class_mmd.append(unbiased_rbf_mmd(generated, target, bandwidth))
    rows["dino_mean_class_mean_distance"] = float(np.mean(class_mean))
    rows["dino_mean_class_rbf_mmd"] = float(np.mean(class_mmd))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)

    started = time.time()
    dino = AutoModel.from_pretrained(DINO_ID).to(device).eval()
    clip_model = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(CLIP_ID)
    text_features = class_text_features(clip_model, tokenizer, device)

    dataset = ParquetCIFAR10(Path("image/dlsm_rcpt/data/cifar10_test.parquet"))
    real_images, real_labels = [], []
    for target_class in range(10):
        images = class_images(dataset, target_class, 1000, stable_seed("external-real", target_class))
        real_images.append(images)
        real_labels.append(torch.full((len(images),), target_class, dtype=torch.long))
    real_images, real_labels = torch.cat(real_images), torch.cat(real_labels)
    real_dino, real_clip = encode_images(real_images, dino, clip_model, device, args.batch_size)
    real_by_class = [real_dino[real_labels == target_class] for target_class in range(10)]

    generator = torch.Generator().manual_seed(260916)
    sample_index = torch.cat([
        torch.nonzero(real_labels == c).flatten()[torch.randperm(1000, generator=generator)[:100]]
        for c in range(10)
    ])
    distances = torch.pdist(real_dino[sample_index]).square()
    bandwidth = float(torch.median(distances))

    # Sanity controls: real split, wrong-label prompt, and Gaussian noise.
    split_a, split_b = [], []
    for c in range(10):
        idx = torch.nonzero(real_labels == c).flatten()
        split_a.append(idx[:500]); split_b.append(idx[500:])
    split_a, split_b = torch.cat(split_a), torch.cat(split_b)
    real_logits = real_clip @ text_features.T
    wrong_labels = (real_labels + 1) % 10
    noise = torch.rand((1000, 3, 32, 32), generator=torch.Generator().manual_seed(260917))
    noise_labels = torch.arange(1000) % 10
    noise_dino, noise_clip = encode_images(noise, dino, clip_model, device, args.batch_size)
    noise_logits = noise_clip @ text_features.T
    sanity = {
        "real_clip_zero_shot_accuracy": float((real_logits.argmax(1) == real_labels).float().mean()),
        "real_correct_prompt_similarity": float(real_logits[torch.arange(len(real_labels)), real_labels].mean()),
        "real_wrong_prompt_similarity": float(real_logits[torch.arange(len(real_labels)), wrong_labels].mean()),
        "noise_clip_zero_shot_accuracy": float((noise_logits.argmax(1) == noise_labels).float().mean()),
        "real_split_dino_frechet": frechet(real_dino[split_a], real_dino[split_b]),
        "noise_to_real_dino_frechet": frechet(noise_dino, real_dino),
        "dino_rbf_denominator_target_median_squared_distance": bandwidth,
    }
    (args.output / "sanity.json").write_text(json.dumps(sanity, indent=2) + "\n")
    torch.save({"features": real_dino, "labels": real_labels}, args.output / "real_dino_features.pt")

    rows = []
    for experiment, methods in complete_groups().items():
        for method, entries in methods.items():
            images, labels = load_method(entries)
            dino_features, clip_features = encode_images(images, dino, clip_model, device, args.batch_size)
            result = {
                "experiment": experiment,
                "method": method,
                "generated_images": len(images),
                **summarize(
                    dino_features, clip_features, labels, real_dino,
                    real_by_class, text_features, bandwidth,
                ),
            }
            rows.append(result)
            write_csv(args.output / "dinov2_clip_metrics.csv", rows)
            print(json.dumps(result, indent=2), flush=True)

    manifest = {
        "dino_model": DINO_ID,
        "clip_model": CLIP_ID,
        "clip_prompt_templates": PROMPT_TEMPLATES,
        "cifar_class_names": CLASS_NAMES,
        "real_reference": "full CIFAR-10 test split, 1000 per class",
        "dino_features": "L2-normalized CLS tokens",
        "dino_rbf_bandwidth": "median squared distance on fixed target-only stratified subset",
        "device": args.device,
        "batch_size": args.batch_size,
        "seconds": time.time() - started,
        "warning": "All 320-image feature distances are descriptive and small-sample biased.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
