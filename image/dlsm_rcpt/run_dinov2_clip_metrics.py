"""Transformers-5-compatible entry point for the frozen DINOv2/CLIP pass."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import compute_dinov2_clip_metrics as implementation


def feature_tensor(output):
    if isinstance(output, torch.Tensor):
        return output
    for name in ("pooler_output", "image_embeds", "text_embeds"):
        value = getattr(output, name, None)
        if isinstance(value, torch.Tensor):
            return value
    if isinstance(output, (tuple, list)) and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported feature output: {type(output)}")


@torch.inference_mode()
def class_text_features(clip_model, tokenizer, device):
    per_class = []
    for name in implementation.CLASS_NAMES:
        prompts = [template.format(name) for template in implementation.PROMPT_TEMPLATES]
        tokens = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        features = feature_tensor(clip_model.get_text_features(**tokens)).float()
        per_class.append(F.normalize(features, dim=-1).mean(0))
    return F.normalize(torch.stack(per_class), dim=-1).cpu()


@torch.inference_mode()
def encode_images(images, dino, clip_model, device, batch_size=128):
    dino_features, clip_features = [], []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        dino_x = implementation.resize_normalize(
            batch, 224,
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), device,
        )
        clip_x = implementation.resize_normalize(
            batch, 224,
            (0.48145466, 0.4578275, 0.40821073),
            (0.26862954, 0.26130258, 0.27577711), device,
        )
        dino_features.append(dino(pixel_values=dino_x).last_hidden_state[:, 0].float().cpu())
        clip_output = clip_model.get_image_features(pixel_values=clip_x)
        clip_features.append(feature_tensor(clip_output).float().cpu())
    return F.normalize(torch.cat(dino_features), dim=-1), F.normalize(torch.cat(clip_features), dim=-1)


if __name__ == "__main__":
    implementation.class_text_features = class_text_features
    implementation.encode_images = encode_images
    implementation.main()
