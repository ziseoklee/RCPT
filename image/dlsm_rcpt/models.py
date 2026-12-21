"""Pinned loader for the official pretrained DLSM CIFAR-10 models."""

from __future__ import annotations

import hashlib
import importlib
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F


OFFICIAL_COMMIT = "259c7673999e6d8ee982c8b34aa77f44bcf4240a"
SCORE_SHA256 = "0fdea93c62f33e1c134a519db1c711be594d472707042489881fef1da2d5e1df"
CLASSIFIER_SHA256 = "623906283cfbebcd14826a92dfb583fbb03f8e8e66d5c27a7feedd30bb81d8ba"
CLASSIFIER_BASE_SHA256 = "5ea27809bfe06595da1250c191173be3975adb8b677aa0cae640fc18ad6b7ac3"
OFFICIAL_CLASSIFIER_SHA256S = {
    "ours": CLASSIFIER_SHA256,
    "base": CLASSIFIER_BASE_SHA256,
}


@dataclass
class DLSMModels:
    score: torch.nn.Module
    classifier: torch.nn.Module
    config: object
    official_commit: str


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prepare_imports(dlsm_root: Path) -> None:
    compat = Path(__file__).resolve().parent / "compat_op"
    root = str(dlsm_root.resolve())
    compat_path = str(compat.resolve())
    for path in (root, compat_path):
        if path in sys.path:
            sys.path.remove(path)
    sys.path.insert(0, root)
    sys.path.insert(0, compat_path)


def _strip_prefix(
    state: dict[str, torch.Tensor], prefix: str
) -> dict[str, torch.Tensor]:
    return {
        key[len(prefix) :]: value
        for key, value in state.items()
        if key.startswith(prefix)
    }


def _second_order_safe_basic_block(self, x: torch.Tensor) -> torch.Tensor:
    out = F.relu(self.bn1(self.conv1(x)))
    out = self.bn2(self.conv2(out))
    out = out + self.shortcut(x)
    return F.relu(out)


def _second_order_safe_resnet(
    self, x: torch.Tensor, temb: torch.Tensor
) -> torch.Tensor:
    out = F.relu(self.bn1(self.conv1(x)))
    out = self.layer1(out)
    out = out + self.dense_1(self.act(temb))[:, :, None, None]
    out = self.layer2(out)
    out = out + self.dense_2(self.act(temb))[:, :, None, None]
    out = self.layer3(out)
    out = out + self.dense_3(self.act(temb))[:, :, None, None]
    out = self.layer4(out)
    out = out + self.dense_4(self.act(temb))[:, :, None, None]
    out = F.avg_pool2d(out, 4).reshape(out.shape[0], -1)
    return self.linear(out)


def _make_classifier_second_order_safe(classifier: torch.nn.Module) -> None:
    """Replace only in-place additions that invalidate Hessian-vector products."""
    resnet = classifier.classifier
    resnet.forward = types.MethodType(_second_order_safe_resnet, resnet)
    for module in resnet.modules():
        if module.__class__.__name__ == "BasicBlock":
            module.forward = types.MethodType(
                _second_order_safe_basic_block, module
            )


def load_dlsm_models(
    *,
    dlsm_root: Path,
    score_checkpoint: Path,
    classifier_checkpoint: Path,
    device: torch.device,
    verify_hashes: bool = True,
) -> DLSMModels:
    """Load the exact official score EMA and conditional classifier weights."""
    if verify_hashes:
        observed = sha256(score_checkpoint)
        if observed != SCORE_SHA256:
            raise RuntimeError(
                f"score checkpoint SHA256 mismatch: {observed} != {SCORE_SHA256}"
            )
        observed = sha256(classifier_checkpoint)
        if observed not in OFFICIAL_CLASSIFIER_SHA256S.values():
            raise RuntimeError(
                "classifier checkpoint SHA256 is not one of the pinned official "
                f"DLSM CIFAR-10 checkpoints: {observed}"
            )

    _prepare_imports(dlsm_root)
    config_module = importlib.import_module(
        "configs.classifier.cifar10_classifier_resnet18_cond_configs"
    )
    ncsnpp = importlib.import_module("models.ncsnpp")
    resnet_cond = importlib.import_module("models.resnet_cond")
    ema_module = importlib.import_module("models.ema")
    config = config_module.get_config()
    config.device = device

    score = ncsnpp.NCSNpp(config).to(device).eval()
    score_state = torch.load(
        score_checkpoint, map_location="cpu", weights_only=False
    )
    incompatibility = score.load_state_dict(
        _strip_prefix(score_state["model"], "module."), strict=False
    )
    if incompatibility.unexpected_keys or incompatibility.missing_keys != ["sigmas"]:
        raise RuntimeError(
            "unexpected score checkpoint incompatibility: "
            f"{incompatibility}"
        )
    ema = ema_module.ExponentialMovingAverage(
        score.parameters(), decay=config.model.ema_rate
    )
    ema.load_state_dict(score_state["ema"])
    ema.copy_to(score.parameters())
    del score_state, ema

    classifier = resnet_cond.resnet_cond(
        config, model_type=config.classifier.model
    ).to(device).eval()
    classifier_state = torch.load(
        classifier_checkpoint, map_location="cpu", weights_only=False
    )
    nested = _strip_prefix(
        classifier_state["model"], "module.classifier."
    )
    classifier.load_state_dict(nested, strict=True)
    _make_classifier_second_order_safe(classifier)
    del classifier_state
    for model in (score, classifier):
        model.requires_grad_(False)
        model.eval()
    return DLSMModels(
        score=score,
        classifier=classifier,
        config=config,
        official_commit=OFFICIAL_COMMIT,
    )


def score_fn(
    models: DLSMModels, x: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    from .geometry import VESchedule

    sigma = VESchedule.from_config(models.config).sigma(t)
    with torch.no_grad():
        return models.score(x, sigma)
