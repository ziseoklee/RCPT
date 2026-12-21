"""Paired audit of the historical and corrected CIFAR FK responses.

This script regenerates only deterministic marginal fitting/evaluation states.  It
does not generate terminal images.  Full-data VCG and all deletion-based
calibrations are refit separately under each response.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from rcpt.controller import (
    DirectCVCalibration,
    NoCalibration,
    RCPTRiskCalibration,
    fit_weighted_vcg,
    weighted_residual_variance,
)

from .experiment import (
    ParquetCIFAR10,
    class_images,
    marginal_states,
    stable_seed,
)
from .geometry import VESchedule, classifier_residual_geometry
from .models import (
    CLASSIFIER_SHA256,
    OFFICIAL_COMMIT,
    SCORE_SHA256,
    load_dlsm_models,
    score_fn,
)


METHODS = (
    "anchor",
    "old_vcg",
    "new_vcg",
    "old_direct_loo",
    "new_direct_loo",
    "old_structured_rcpt",
    "new_structured_rcpt",
)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    columns = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def geometry_pair(
    *,
    models,
    states: torch.Tensor,
    time_value: float,
    target_class: int,
    schedule: VESchedule,
    probe_seed: int,
    chunk_size: int,
    anchor_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    historical = []
    corrected = []
    features = []
    for start in range(0, states.shape[0], chunk_size):
        x = states[start : start + chunk_size]
        t = torch.full(
            (x.shape[0],), time_value, device=x.device, dtype=x.dtype
        )
        base = score_fn(models, x, t)
        geometry = classifier_residual_geometry(
            classifier=models.classifier,
            base_score=base,
            x=x,
            t=t,
            target_class=target_class,
            schedule=schedule,
            class_power=1.0,
            hutchinson_seed=probe_seed + start,
        )
        if anchor_scale == 1.0:
            base_cross = schedule.diffusion_squared(t) * torch.sum(
                geometry.base_score * geometry.target_gradient,
                dim=tuple(range(1, x.ndim)),
            )
            old_response = geometry.anchor_response - base_cross
            new_response = geometry.anchor_response
        else:
            pf_scale = schedule.probability_flow_scale(t)
            target_gradient_sq = (
                geometry.class_gradients[:, target_class]
                .square()
                .flatten(1)
                .sum(1)
            )
            # Exact historical formula from weakened_anchor_pc.scaled_geometry.
            old_response = (
                -geometry.time_derivative
                + pf_scale
                * float(anchor_scale)
                * (
                    geometry.laplacian_estimates[:, target_class]
                    + target_gradient_sq
                )
            )
            # Correct PFO response for a fixed unit-power target.
            new_response = geometry.anchor_response + (
                float(anchor_scale) - 1.0
            ) * geometry.stein_features[:, target_class]
        historical.append(old_response.detach().cpu())
        corrected.append(new_response.detach().cpu())
        features.append(geometry.stein_features.detach().cpu())
    return (
        torch.cat(historical),
        torch.cat(corrected),
        torch.cat(features),
    )


def decisions(
    response: torch.Tensor,
    features: torch.Tensor,
    weights: torch.Tensor,
    ridge: float,
) -> dict:
    fit = fit_weighted_vcg(features, response, weights, ridge=ridge)
    vcg = NoCalibration().apply(fit)
    rcpt = RCPTRiskCalibration(
        ridge=ridge,
        loo_method="deletion",
        penalty_method="effective_rank",
    ).apply(fit)
    direct = DirectCVCalibration(ridge=ridge).apply(fit)
    return {"fit": fit, "vcg": vcg, "rcpt": rcpt, "direct": direct}


def covariance_vector(fit) -> torch.Tensor:
    return (
        fit.centered_features.T
        @ (fit.normalized_weights[:, None] * fit.centered_response)
    ).squeeze(1)


def coefficient_cosine(x: torch.Tensor, y: torch.Tensor) -> float:
    denominator = float(torch.linalg.vector_norm(x) * torch.linalg.vector_norm(y))
    if denominator == 0:
        return math.nan
    return float(torch.dot(x, y) / denominator)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--protocol", choices=("mechanism_scale1", "terminal_fit_scale1p5"),
        required=True,
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--classes", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--n-fit", type=int, default=16)
    parser.add_argument("--n-eval", type=int, default=128)
    parser.add_argument("--num-times", type=int, default=16)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)

    if args.protocol == "mechanism_scale1":
        seed = 260825 if args.seed is None else args.seed
        anchor_scale = 1.0
        fit_count = max(32, args.n_fit)
        fit_label = "fit-images"
        fit_noise_label = "fit-noise"
        fit_probe_label = "fit-probe"
        eval_label = "eval-images"
        eval_noise_label = "eval-noise"
        eval_probe_label = "eval-probe"
        archived_schedules_path = Path(
            f"results/dlsm_cifar10_rcpt_20260915_seed{seed}/schedules.pt"
        )
        archived_alpha_path = None
    else:
        seed = 260930 if args.seed is None else args.seed
        anchor_scale = 1.5
        fit_count = args.n_fit
        fit_label = "scale-fit"
        fit_noise_label = "scale-fit-noise"
        fit_probe_label = "scale-fit-probe"
        eval_label = "scale-eval"
        eval_noise_label = "scale-eval-noise"
        eval_probe_label = "scale-eval-probe"
        archived_schedules_path = None
        archived_alpha_path = Path(
            f"results/dlsm_pc_anchor_scale1p5_directloo_seed{seed}_20260924/alpha.csv"
        )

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
    times = ((np.arange(args.num_times) + 0.5) / args.num_times).tolist()
    archived_schedules = (
        torch.load(archived_schedules_path, map_location="cpu", weights_only=False)
        if archived_schedules_path is not None and archived_schedules_path.exists()
        else None
    )
    archived_alphas = {}
    if archived_alpha_path is not None and archived_alpha_path.exists():
        with archived_alpha_path.open() as handle:
            for row in csv.DictReader(handle):
                archived_alphas[(int(row["class"]), int(row["time_index"]))] = row

    per_time: list[dict] = []
    started = time.perf_counter()
    for target_class in args.classes:
        fit_clean = class_images(
            train,
            target_class,
            fit_count,
            stable_seed(fit_label, seed, target_class),
        )
        eval_clean = class_images(
            test,
            target_class,
            args.n_eval,
            stable_seed(eval_label, seed, target_class),
        )
        for time_index, time_value in enumerate(times):
            fit_states = marginal_states(
                fit_clean,
                t=time_value,
                schedule=schedule,
                seed=stable_seed(
                    fit_noise_label, seed, target_class, time_index
                ),
                device=device,
            )
            old_fit_response, new_fit_response, fit_features = geometry_pair(
                models=models,
                states=fit_states,
                time_value=time_value,
                target_class=target_class,
                schedule=schedule,
                probe_seed=stable_seed(
                    fit_probe_label, seed, target_class, time_index
                ),
                chunk_size=args.chunk_size,
                anchor_scale=anchor_scale,
            )
            old_fit_response = old_fit_response[: args.n_fit]
            new_fit_response = new_fit_response[: args.n_fit]
            fit_features = fit_features[: args.n_fit]
            fit_weights = torch.full(
                (args.n_fit,), 1.0 / args.n_fit, dtype=torch.float64
            )
            old = decisions(
                old_fit_response, fit_features, fit_weights, args.ridge
            )
            new = decisions(
                new_fit_response, fit_features, fit_weights, args.ridge
            )

            eval_states = marginal_states(
                eval_clean,
                t=time_value,
                schedule=schedule,
                seed=stable_seed(
                    eval_noise_label, seed, target_class, time_index
                ),
                device=device,
            )
            old_eval_response, new_eval_response, eval_features = geometry_pair(
                models=models,
                states=eval_states,
                time_value=time_value,
                target_class=target_class,
                schedule=schedule,
                probe_seed=stable_seed(
                    eval_probe_label, seed, target_class, time_index
                ),
                chunk_size=args.chunk_size,
                anchor_scale=anchor_scale,
            )
            eval_weights = torch.full(
                (args.n_eval,), 1.0 / args.n_eval, dtype=torch.float64
            )
            coefficient_map = {
                "anchor": torch.zeros_like(new["fit"].coefficients),
                "old_vcg": old["vcg"].coefficients,
                "new_vcg": new["vcg"].coefficients,
                "old_direct_loo": old["direct"].coefficients,
                "new_direct_loo": new["direct"].coefficients,
                "old_structured_rcpt": old["rcpt"].coefficients,
                "new_structured_rcpt": new["rcpt"].coefficients,
            }
            corrected_risks = {
                method: float(
                    weighted_residual_variance(
                        new_eval_response,
                        eval_features,
                        coefficient,
                        eval_weights,
                    )
                )
                for method, coefficient in coefficient_map.items()
            }
            historical_risks = {
                method: float(
                    weighted_residual_variance(
                        old_eval_response,
                        eval_features,
                        coefficient,
                        eval_weights,
                    )
                )
                for method, coefficient in coefficient_map.items()
            }

            delta_fit = new_fit_response - old_fit_response
            delta_centered = delta_fit - delta_fit.mean()
            d_old = covariance_vector(old["fit"])
            d_new = covariance_vector(new["fit"])
            row = {
                "protocol": args.protocol,
                "seed": seed,
                "class": target_class,
                "time_index": time_index,
                "time": time_value,
                "anchor_scale": anchor_scale,
                "n_fit": args.n_fit,
                "n_eval": args.n_eval,
                "delta_g_mean_fit": float(delta_fit.mean()),
                "delta_g_std_fit": float(delta_fit.std(unbiased=False)),
                "delta_g_centered_rms_fit": float(
                    torch.sqrt(delta_centered.square().mean())
                ),
                "old_anchor_variance_fit": float(old["fit"].anchor_residual),
                "new_anchor_variance_fit": float(new["fit"].anchor_residual),
                "old_d_norm": float(torch.linalg.vector_norm(d_old)),
                "new_d_norm": float(torch.linalg.vector_norm(d_new)),
                "d_change_norm": float(torch.linalg.vector_norm(d_new - d_old)),
                "old_lambda_norm": float(
                    torch.linalg.vector_norm(old["fit"].coefficients)
                ),
                "new_lambda_norm": float(
                    torch.linalg.vector_norm(new["fit"].coefficients)
                ),
                "lambda_change_norm": float(
                    torch.linalg.vector_norm(
                        new["fit"].coefficients - old["fit"].coefficients
                    )
                ),
                "lambda_old_new_cosine": coefficient_cosine(
                    old["fit"].coefficients, new["fit"].coefficients
                ),
                "old_rcpt_alpha": float(old["rcpt"].alpha),
                "new_rcpt_alpha": float(new["rcpt"].alpha),
                "old_rcpt_P_hat": float(old["rcpt"].P_hat),
                "new_rcpt_P_hat": float(new["rcpt"].P_hat),
                "old_rcpt_H_hat": float(old["rcpt"].H_hat),
                "new_rcpt_H_hat": float(new["rcpt"].H_hat),
                "old_rcpt_loo_residual": float(old["rcpt"].loo_residual),
                "new_rcpt_loo_residual": float(new["rcpt"].loo_residual),
                "old_direct_alpha": float(old["direct"].alpha),
                "new_direct_alpha": float(new["direct"].alpha),
                "old_vcg_fallback": bool(old["vcg"].fallback_event),
                "new_vcg_fallback": bool(new["vcg"].fallback_event),
                "old_rcpt_fallback": bool(old["rcpt"].fallback_event),
                "new_rcpt_fallback": bool(new["rcpt"].fallback_event),
                "old_direct_fallback": bool(old["direct"].fallback_event),
                "new_direct_fallback": bool(new["direct"].fallback_event),
                "old_vcg_clip": bool(old["vcg"].clip_event),
                "new_vcg_clip": bool(new["vcg"].clip_event),
                "old_rcpt_clip": bool(old["rcpt"].clip_event),
                "new_rcpt_clip": bool(new["rcpt"].clip_event),
            }
            for method in METHODS:
                row[f"corrected_risk_{method}"] = corrected_risks[method]
                row[f"historical_risk_{method}"] = historical_risks[method]
                row[f"corrected_harmful_{method}"] = (
                    corrected_risks[method] > corrected_risks["anchor"]
                )
            if archived_schedules is not None:
                archived = archived_schedules[
                    (seed, target_class, args.n_fit)
                ]
                row["archived_old_vcg_max_abs_diff"] = float(
                    (
                        old["vcg"].coefficients
                        - archived["vcg"][time_index]
                    )
                    .abs()
                    .max()
                )
                row["archived_old_rcpt_max_abs_diff"] = float(
                    (
                        old["rcpt"].coefficients
                        - archived["rcpt"][time_index]
                    )
                    .abs()
                    .max()
                )
                row["archived_old_rcpt_alpha_abs_diff"] = abs(
                    float(old["rcpt"].alpha)
                    - float(archived["alpha_rcpt"][time_index])
                )
            archived_alpha = archived_alphas.get((target_class, time_index))
            if archived_alpha is not None:
                row["archived_old_rcpt_alpha_abs_diff"] = abs(
                    float(old["rcpt"].alpha)
                    - float(archived_alpha["alpha_rcpt"])
                )
                row["archived_old_direct_alpha_abs_diff"] = abs(
                    float(old["direct"].alpha)
                    - float(archived_alpha["alpha_direct_loo"])
                )
            per_time.append(row)
            del fit_states, eval_states
            torch.cuda.empty_cache()
            print(
                json.dumps(
                    {
                        "protocol": args.protocol,
                        "class": target_class,
                        "time": time_value,
                        "delta_rms": row["delta_g_centered_rms_fit"],
                        "lambda_change": row["lambda_change_norm"],
                        "alpha_old": row["old_rcpt_alpha"],
                        "alpha_new": row["new_rcpt_alpha"],
                    }
                ),
                flush=True,
            )

    integrated: list[dict] = []
    for target_class in args.classes:
        rows = [r for r in per_time if r["class"] == target_class]
        anchor = float(
            np.mean([r["corrected_risk_anchor"] for r in rows])
        )
        for method in METHODS:
            risk = float(
                np.mean([r[f"corrected_risk_{method}"] for r in rows])
            )
            integrated.append(
                {
                    "protocol": args.protocol,
                    "seed": seed,
                    "class": target_class,
                    "method": method,
                    "corrected_integrated_risk": risk,
                    "corrected_risk_ratio": risk / anchor,
                    "corrected_harmful": risk > anchor,
                }
            )
    summary: list[dict] = []
    for method in METHODS:
        rows = [r for r in integrated if r["method"] == method]
        summary.append(
            {
                "protocol": args.protocol,
                "method": method,
                "classes": len(rows),
                "mean_corrected_integrated_risk": float(
                    np.mean([r["corrected_integrated_risk"] for r in rows])
                ),
                "mean_corrected_risk_ratio": float(
                    np.mean([r["corrected_risk_ratio"] for r in rows])
                ),
                "harmful_classes": int(
                    sum(bool(r["corrected_harmful"]) for r in rows)
                ),
            }
        )

    write_csv(args.output / "per_time.csv", per_time)
    write_csv(args.output / "integrated.csv", integrated)
    write_csv(args.output / "summary.csv", summary)
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    manifest = {
        "protocol": args.protocol,
        "purpose": "paired old/new response audit; no terminal generation",
        "seed": seed,
        "classes": args.classes,
        "n_fit": args.n_fit,
        "fit_count_selected_before_prefix": fit_count,
        "n_eval": args.n_eval,
        "times": times,
        "ridge": args.ridge,
        "chunk_size": args.chunk_size,
        "anchor_scale": anchor_scale,
        "device": args.device,
        "git_commit": commit,
        "official_dlsm_commit": OFFICIAL_COMMIT,
        "score_sha256": SCORE_SHA256,
        "classifier_sha256": CLASSIFIER_SHA256,
        "archived_schedules": (
            str(archived_schedules_path)
            if archived_schedules_path is not None
            else None
        ),
        "archived_alpha": (
            str(archived_alpha_path)
            if archived_alpha_path is not None
            else None
        ),
        "runtime_seconds": time.perf_counter() - started,
        "terminal_generation_performed": False,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps({"summary": summary, "manifest": manifest}, indent=2))


if __name__ == "__main__":
    main()
