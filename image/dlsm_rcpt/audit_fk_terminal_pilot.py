"""Small paired terminal pilot after correcting the CIFAR FK response."""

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

from .anchor_scale_directloo_pc import METHODS as HISTORICAL_METHODS
from .audit_fk_response import decisions, geometry_pair
from .deployment import evaluator_outputs, independent_evaluator, polynomial_kid
from .experiment import (
    ParquetCIFAR10,
    class_images,
    marginal_states,
    stable_seed,
    terminal_accuracy,
)
from .geometry import VESchedule
from .models import (
    CLASSIFIER_SHA256,
    OFFICIAL_COMMIT,
    SCORE_SHA256,
    load_dlsm_models,
)
from .weakened_anchor_matched_pc import generate_pc


METHODS = (
    "anchor",
    "old_vcg",
    "new_vcg",
    "old_structured_rcpt",
    "new_structured_rcpt",
    "old_direct_loo",
    "new_direct_loo",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=260930)
    parser.add_argument("--target-class", type=int, default=0)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--target-count", type=int, default=64)
    parser.add_argument("--n-fit", type=int, default=16)
    parser.add_argument("--num-times", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--snr", type=float, default=0.16)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--anchor-scale", type=float, default=1.5)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    (args.output / "samples").mkdir()

    device = torch.device(args.device)
    models = load_dlsm_models(
        dlsm_root=Path("image/dlsm_rcpt/vendor/dlsm_official"),
        score_checkpoint=Path(
            "image/dlsm_rcpt/checkpoints/cifar10_score_checkpoint.pth"
        ),
        classifier_checkpoint=Path(
            "image/dlsm_rcpt/checkpoints/cifar10_classifier_checkpoint.pth"
        ),
        device=device,
    )
    schedule = VESchedule.from_config(models.config)
    train = ParquetCIFAR10(
        Path("image/dlsm_rcpt/data/cifar10_train.parquet")
    )
    test = ParquetCIFAR10(
        Path("image/dlsm_rcpt/data/cifar10_test.parquet")
    )
    evaluator = independent_evaluator(device)
    times = ((np.arange(args.num_times) + 0.5) / args.num_times).tolist()
    fit_clean = class_images(
        train,
        args.target_class,
        args.n_fit,
        stable_seed("scale-fit", args.seed, args.target_class),
    )
    schedule_rows = {method: [] for method in METHODS if method != "anchor"}
    alpha_rows = []
    started = time.perf_counter()
    for time_index, time_value in enumerate(times):
        states = marginal_states(
            fit_clean,
            t=time_value,
            schedule=schedule,
            seed=stable_seed(
                "scale-fit-noise", args.seed, args.target_class, time_index
            ),
            device=device,
        )
        old_response, new_response, features = geometry_pair(
            models=models,
            states=states,
            time_value=time_value,
            target_class=args.target_class,
            schedule=schedule,
            probe_seed=stable_seed(
                "scale-fit-probe", args.seed, args.target_class, time_index
            ),
            chunk_size=16,
            anchor_scale=args.anchor_scale,
        )
        weights = torch.full(
            (args.n_fit,), 1.0 / args.n_fit, dtype=torch.float64
        )
        old = decisions(old_response, features, weights, args.ridge)
        new = decisions(new_response, features, weights, args.ridge)
        schedule_rows["old_vcg"].append(old["vcg"].coefficients)
        schedule_rows["new_vcg"].append(new["vcg"].coefficients)
        schedule_rows["old_structured_rcpt"].append(
            old["rcpt"].coefficients
        )
        schedule_rows["new_structured_rcpt"].append(
            new["rcpt"].coefficients
        )
        schedule_rows["old_direct_loo"].append(
            old["direct"].coefficients
        )
        schedule_rows["new_direct_loo"].append(
            new["direct"].coefficients
        )
        alpha_rows.append(
            {
                "time_index": time_index,
                "time": time_value,
                "old_rcpt_alpha": float(old["rcpt"].alpha),
                "new_rcpt_alpha": float(new["rcpt"].alpha),
                "old_direct_alpha": float(old["direct"].alpha),
                "new_direct_alpha": float(new["direct"].alpha),
                "vcg_coefficient_change_norm": float(
                    torch.linalg.vector_norm(
                        new["vcg"].coefficients - old["vcg"].coefficients
                    )
                ),
            }
        )
        del states
        torch.cuda.empty_cache()

    schedules = {
        "anchor": torch.zeros(args.num_times, 10, dtype=torch.float64)
    }
    schedules.update(
        {method: torch.stack(rows) for method, rows in schedule_rows.items()}
    )
    torch.save(schedules, args.output / "schedules.pt")
    with (args.output / "alpha.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(alpha_rows[0]))
        writer.writeheader()
        writer.writerows(alpha_rows)

    real = class_images(
        test,
        args.target_class,
        args.target_count,
        stable_seed("scale-target", args.seed, args.target_class),
    )
    _, real_features = evaluator_outputs(evaluator, real, device=device)
    common_seed = stable_seed(
        "scale-deploy", args.seed, args.target_class
    )
    rows = []
    generated = {}
    for method in METHODS:
        images, seconds, peak_mb, finite = generate_pc(
            models=models,
            target_class=args.target_class,
            coefficients=schedules[method],
            node_times=times,
            anchor_scale=args.anchor_scale,
            count=args.count,
            seed=common_seed,
            steps=args.steps,
            snr=args.snr,
        )
        generated[method] = images
        logits, features = evaluator_outputs(evaluator, images, device=device)
        row = {
            "method": method,
            "seed": args.seed,
            "class": args.target_class,
            "count": args.count,
            "independent_accuracy": float(
                (logits.argmax(-1) == args.target_class).float().mean()
            ),
            "dlsm_accuracy": terminal_accuracy(
                models, images, args.target_class
            ),
            "evaluator_kid": polynomial_kid(features, real_features),
            "seconds": seconds,
            "peak_memory_mb": peak_mb,
            "finite": finite,
        }
        rows.append(row)
        torch.save(images, args.output / "samples" / f"{method}.pt")
        save_image(
            images,
            args.output / "samples" / f"{method}.png",
            nrow=max(1, int(math.sqrt(args.count))),
        )
        print(json.dumps(row), flush=True)

    for prefix in ("vcg", "structured_rcpt", "direct_loo"):
        old = generated[f"old_{prefix}"]
        new = generated[f"new_{prefix}"]
        difference = new - old
        for row in rows:
            if row["method"] == f"new_{prefix}":
                row["paired_old_new_pixel_rms"] = float(
                    torch.sqrt(difference.square().mean())
                )
                row["paired_old_new_pixel_max_abs"] = float(
                    difference.abs().max()
                )
    with (args.output / "deployment.csv").open("w", newline="") as handle:
        columns = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "protocol": "cifar-fk-response-corrected-terminal-paired-pilot-v1",
        "predeclared_scope": {
            "seed": args.seed,
            "class": args.target_class,
            "count": args.count,
            "methods": list(METHODS),
        },
        "anchor_scale": args.anchor_scale,
        "target_power": 1.0,
        "n_fit": args.n_fit,
        "times": times,
        "steps": args.steps,
        "snr": args.snr,
        "ridge": args.ridge,
        "common_initial_and_transition_randomness": True,
        "terminal_metrics_used_for_selection": False,
        "terminal_generation_scope": "paired pilot only; not a replacement table",
        "historical_methods": list(HISTORICAL_METHODS),
        "official_dlsm_commit": OFFICIAL_COMMIT,
        "score_sha256": SCORE_SHA256,
        "classifier_sha256": CLASSIFIER_SHA256,
        "runtime_seconds": time.perf_counter() - started,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
