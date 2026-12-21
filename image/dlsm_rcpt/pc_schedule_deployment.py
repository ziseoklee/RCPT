"""Exploratory predictor-corrector deployment of frozen DLSM schedules.

The mechanism benchmark fits schedules in continuous probability-flow residual
geometry.  This script asks a separate Proposal-Only question: what happens if
the same time-varying score fields are inserted into both stages of the pinned
DLSM reverse-diffusion predictor-corrector sampler?

It does not implement or claim a discrete FK correction for the PC kernel.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from .deployment import evaluator_outputs, independent_evaluator, polynomial_kid
from .experiment import (
    ParquetCIFAR10,
    class_images,
    interpolate_coefficients,
    stable_seed,
    terminal_accuracy,
)
from .geometry import VESchedule
from .models import load_dlsm_models, score_fn


METHODS = ("anchor", "vcg", "rcpt")


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def controlled_score(
    *,
    models,
    x: torch.Tensor,
    t: torch.Tensor,
    target_class: int,
    coefficients: torch.Tensor,
    schedule: VESchedule,
) -> torch.Tensor:
    with torch.enable_grad():
        x_var = x.detach().requires_grad_(True)
        sigma = schedule.sigma_min * (schedule.sigma_max / schedule.sigma_min) ** t
        # Match the stable log-probability potential used by the fitted
        # residual geometry. The upstream probability floor defines a
        # different field when a class probability is very small.
        log_probabilities = torch.log_softmax(
            models.classifier(x_var, sigma), dim=-1
        )
        coefficient = coefficients.to(device=x.device, dtype=x.dtype)
        if bool(torch.count_nonzero(coefficient) == 0):
            potential = log_probabilities[:, target_class]
        else:
            potential = (
                log_probabilities[:, target_class]
                + log_probabilities @ coefficient
            )
        classifier_gradient = torch.autograd.grad(potential.sum(), x_var)[0]
    with torch.no_grad():
        base_score = models.score(x.detach(), sigma)
    return base_score + classifier_gradient.detach()


def generate_pc_schedule(
    *,
    models,
    target_class: int,
    coefficients: torch.Tensor,
    node_times: list[float],
    count: int,
    seed: int,
    steps: int = 1000,
    snr: float = 0.16,
) -> tuple[torch.Tensor, float, float, bool]:
    """Pinned VE PC sampler with a frozen time-varying posterior-score field."""
    device = next(models.score.parameters()).device
    schedule = VESchedule.from_config(models.config)
    discrete_sigmas = torch.exp(
        torch.linspace(
            math.log(schedule.sigma_min),
            math.log(schedule.sigma_max),
            steps,
            device=device,
        )
    )
    node_times_tensor = torch.as_tensor(node_times)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Match upstream VESDE.prior_sampling: draw on CPU, then transfer.
    x = (torch.randn(count, 3, 32, 32) * schedule.sigma_max).to(device)
    timesteps = torch.linspace(1.0, 1e-5, steps, device=device)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    final_mean = x
    finite = True
    for index, time_value in enumerate(timesteps):
        t = torch.full((count,), time_value, device=device, dtype=x.dtype)
        coefficient = interpolate_coefficients(
            node_times_tensor, coefficients, float(time_value)
        )

        # One pinned Langevin corrector step.
        posterior = controlled_score(
            models=models,
            x=x,
            t=t,
            target_class=target_class,
            coefficients=coefficient,
            schedule=schedule,
        )
        noise = torch.randn_like(x)
        grad_norm = torch.norm(posterior.reshape(count, -1), dim=-1).mean()
        noise_norm = torch.norm(noise.reshape(count, -1), dim=-1).mean()
        step_size = (float(snr) * noise_norm / grad_norm) ** 2 * 2.0
        corrector_mean = x + step_size * posterior
        x = corrector_mean + torch.sqrt(2.0 * step_size) * noise

        # Pinned VE reverse-diffusion predictor.
        posterior = controlled_score(
            models=models,
            x=x,
            t=t,
            target_class=target_class,
            coefficients=coefficient,
            schedule=schedule,
        )
        native_index = int((time_value * (steps - 1)).long().item())
        sigma = discrete_sigmas[native_index]
        adjacent = (
            torch.zeros((), device=device, dtype=x.dtype)
            if native_index == 0
            else discrete_sigmas[native_index - 1]
        )
        diffusion = torch.sqrt(torch.clamp(sigma.square() - adjacent.square(), min=0))
        final_mean = x + diffusion.square() * posterior
        x = final_mean + diffusion * torch.randn_like(x)
        if not torch.isfinite(x).all():
            finite = False
            break

    torch.cuda.synchronize(device)
    return (
        final_mean.detach().cpu().clamp(0.0, 1.0),
        time.perf_counter() - started,
        torch.cuda.max_memory_allocated(device) / 2**20,
        finite,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mechanism-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=260829)
    parser.add_argument("--classes", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--n-fit", type=int, default=16)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--target-count", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--snr", type=float, default=0.16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dlsm-root",
        type=Path,
        default=Path("image/dlsm_rcpt/vendor/dlsm_official"),
    )
    args = parser.parse_args()
    unknown = set(args.methods) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    args.output.mkdir(parents=True, exist_ok=False)
    sample_dir = args.output / "samples"
    sample_dir.mkdir()

    device = torch.device(args.device)
    models = load_dlsm_models(
        dlsm_root=args.dlsm_root,
        score_checkpoint=Path("image/dlsm_rcpt/checkpoints/cifar10_score_checkpoint.pth"),
        classifier_checkpoint=Path(
            "image/dlsm_rcpt/checkpoints/cifar10_classifier_checkpoint.pth"
        ),
        device=device,
    )
    evaluator = independent_evaluator(device)
    test = ParquetCIFAR10(Path("image/dlsm_rcpt/data/cifar10_test.parquet"))
    manifest = json.loads((args.mechanism_result / "manifest.json").read_text())
    node_times = [float(value) for value in manifest["times"]]
    schedules = torch.load(
        args.mechanism_result / "schedules.pt",
        map_location="cpu",
        weights_only=True,
    )

    rows: list[dict] = []
    for target_class in args.classes:
        real = class_images(
            test,
            target_class,
            args.target_count,
            stable_seed("pc-schedule-target", args.seed, target_class),
        )
        _, real_features = evaluator_outputs(evaluator, real, device=device)
        generation_seed = stable_seed("pc-schedule-deploy", args.seed, target_class)
        schedule_set = schedules[(args.seed, target_class, args.n_fit)]
        for method in args.methods:
            images, seconds, peak_mb, finite = generate_pc_schedule(
                models=models,
                target_class=target_class,
                coefficients=schedule_set[method],
                node_times=node_times,
                count=args.count,
                seed=generation_seed,
                steps=args.steps,
                snr=args.snr,
            )
            logits, features = evaluator_outputs(evaluator, images, device=device)
            row = {
                "seed": args.seed,
                "class": target_class,
                "n_fit": args.n_fit,
                "method": method,
                "count": args.count,
                "steps": args.steps,
                "snr": args.snr,
                "independent_accuracy": float(
                    (logits.argmax(dim=-1) == target_class).float().mean()
                ),
                "dlsm_classifier_accuracy": terminal_accuracy(
                    models, images, target_class
                ),
                "evaluator_kid": polynomial_kid(features, real_features),
                "pixel_mean": float(images.mean()),
                "pixel_std": float(images.std()),
                "finite_fraction": float(torch.isfinite(images).float().mean()),
                "completed_without_nonfinite_state": finite,
                "seconds": seconds,
                "peak_memory_mb": peak_mb,
            }
            rows.append(row)
            destination = sample_dir / f"class_{target_class}"
            destination.mkdir(exist_ok=True)
            torch.save(images, destination / f"{method}.pt")
            save_image(
                images,
                destination / f"{method}.png",
                nrow=max(1, int(math.sqrt(args.count))),
            )
            write_csv(args.output / "deployment.csv", rows)
            print(json.dumps(row, indent=2), flush=True)

    run_manifest = {
        "protocol": "dlsm-frozen-schedule-official-pc-proposal-only-v1",
        "scientific_role": "exploratory Proposal-Only PC deployment",
        "mechanism_result": str(args.mechanism_result),
        "seed": args.seed,
        "classes": args.classes,
        "methods": args.methods,
        "n_fit": args.n_fit,
        "count_per_class": args.count,
        "target_count_per_class": args.target_count,
        "steps": args.steps,
        "snr": args.snr,
        "predictor": "pinned VE reverse_diffusion",
        "corrector": "one pinned Langevin step",
        "noise_removal": True,
        "common_rng_seed_across_methods": True,
        "fk_correction": False,
        "important_limitation": (
            "schedules were fitted in continuous probability-flow residual geometry; "
            "no exact discrete PC-kernel FK claim is made"
        ),
        "official_dlsm_commit": models.official_commit,
        "torch": torch.__version__,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
