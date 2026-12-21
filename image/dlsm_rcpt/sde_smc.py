"""Online and frozen-schedule FK/SMC for the pinned DLSM CIFAR-10 model.

This module deliberately implements the stochastic reverse VE predictor only.
The continuous FK rate is evaluated on the pre-transition population, its
Euler potential is applied, optional resampling occurs, and only then is the
next stochastic transition drawn.  Online controller fitting therefore never
uses future noise or states.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torchvision.utils import save_image

from rcpt.controller import NoCalibration, RCPTRiskCalibration, fit_weighted_vcg

from .geometry import VESchedule, classifier_reverse_sde_residual_geometry
from .models import load_dlsm_models, score_fn
from .pc_schedule_deployment import controlled_score


Tensor = torch.Tensor
ONLINE_METHODS = ("anchor", "vcg", "rcpt")


def stable_seed(*parts: object) -> int:
    encoded = "|".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little") % (
        2**31 - 1
    )


def normalized_weights(log_weights: Tensor) -> Tensor:
    return torch.softmax(log_weights.to(torch.float64), dim=0)


def weight_diagnostics(log_weights: Tensor) -> dict[str, float]:
    weights = normalized_weights(log_weights)
    positive = weights > 0
    return {
        "ess": float(1.0 / weights.square().sum()),
        "max_weight": float(weights.max()),
        "entropy": float(-(weights[positive] * weights[positive].log()).sum()),
    }


def systematic_resample(weights: Tensor, *, seed: int) -> Tensor:
    """Deterministic-under-seed systematic resampling indices."""
    weights = weights.to(torch.float64)
    generator = torch.Generator(device=weights.device)
    generator.manual_seed(int(seed))
    start = torch.rand((), generator=generator, device=weights.device) / len(weights)
    positions = start + torch.arange(
        len(weights), device=weights.device, dtype=torch.float64
    ) / len(weights)
    cdf = torch.cumsum(weights, dim=0)
    cdf[-1] = 1.0
    return torch.searchsorted(cdf, positions).to(torch.long)


def reverse_ve_transition(
    *,
    models,
    x: Tensor,
    t_current: float,
    t_next: float,
    target_class: int,
    coefficients: Tensor,
    schedule: VESchedule,
    noise: Tensor,
) -> Tensor:
    """One reverse-VE Euler transition with a PFO-sized additive field.

    ``coefficients`` multiply physical fields ``0.5*a*grad log p(j|x,t)``.
    Hence the reverse-SDE score passed to the transition contains
    ``0.5*coefficients``.
    """
    if not t_current > t_next >= 0:
        raise ValueError("reverse transition requires t_current > t_next >= 0")
    t = torch.full((x.shape[0],), t_current, device=x.device, dtype=x.dtype)
    posterior_score = controlled_score(
        models=models,
        x=x,
        t=t,
        target_class=target_class,
        coefficients=0.5 * coefficients,
        schedule=schedule,
    )
    sigma_now = schedule.sigma(t[:1]).square()
    following = torch.full((1,), t_next, device=x.device, dtype=x.dtype)
    sigma_next = schedule.sigma(following).square()
    variance = torch.clamp(sigma_now - sigma_next, min=0.0)
    return x + variance * posterior_score + torch.sqrt(variance) * noise


def residual_geometry_for_population(
    *,
    models,
    x: Tensor,
    t_value: float,
    target_class: int,
    schedule: VESchedule,
    probe_seed: int,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    responses: list[Tensor] = []
    features: list[Tensor] = []
    for start in range(0, len(x), chunk_size):
        state = x[start : start + chunk_size]
        t = torch.full(
            (len(state),), t_value, device=state.device, dtype=state.dtype
        )
        geometry = classifier_reverse_sde_residual_geometry(
            classifier=models.classifier,
            base_score=score_fn(models, state, t),
            x=state,
            t=t,
            target_class=target_class,
            schedule=schedule,
            hutchinson_seed=probe_seed + start,
        )
        responses.append(geometry.anchor_response)
        features.append(geometry.stein_features)
    return torch.cat(responses), torch.cat(features)


@dataclass
class ControllerSelection:
    coefficients: Tensor
    alpha: float
    anchor_fit_risk: float
    selected_fit_risk: float
    p_hat: float
    h_hat: float


def select_online_controller(
    *,
    method: str,
    response: Tensor,
    features: Tensor,
    weights: Tensor,
    ridge: float,
    coefficient_clip: float | None,
) -> ControllerSelection:
    if method not in ONLINE_METHODS:
        raise ValueError(f"unknown online method: {method}")
    fit = fit_weighted_vcg(features, response, weights, ridge=ridge)
    if method == "anchor":
        coefficients = torch.zeros_like(fit.coefficients)
        return ControllerSelection(
            coefficients, 0.0, float(fit.anchor_residual),
            float(fit.anchor_residual), 0.0, 0.0,
        )
    if method == "vcg":
        decision = NoCalibration().apply(
            fit, coefficient_clip=coefficient_clip
        )
    else:
        decision = RCPTRiskCalibration(
            ridge=ridge,
            loo_method="deletion",
            penalty_method="effective_rank",
        ).apply(fit, coefficient_clip=coefficient_clip)
    return ControllerSelection(
        decision.coefficients,
        float(decision.alpha),
        float(fit.anchor_residual),
        float(decision.selected_training_residual),
        float(decision.P_hat),
        float(decision.H_hat),
    )


def initial_target_log_weights(
    *, models, x: Tensor, target_class: int, schedule: VESchedule
) -> Tensor:
    """Initial p_T/q_T correction; nearly constant for a well-noised model."""
    with torch.no_grad():
        t = torch.ones(len(x), device=x.device, dtype=x.dtype)
        sigma = schedule.sigma(t)
        return torch.log_softmax(models.classifier(x, sigma), dim=-1)[
            :, target_class
        ].to(torch.float64)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    columns = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_online_smc(
    *,
    models,
    method: str,
    target_class: int,
    particle_count: int,
    seed: int,
    native_steps: int,
    controller_nodes: int,
    ess_fraction: float,
    ridge: float,
    coefficient_clip: float | None,
    geometry_chunk_size: int,
) -> tuple[Tensor, list[dict], Tensor, dict]:
    """Run one adaptive online arm with pre-transition FK potentials."""
    if native_steps % controller_nodes:
        raise ValueError("native_steps must be divisible by controller_nodes")
    if not 0 < ess_fraction <= 1:
        raise ValueError("ess_fraction must be in (0,1]")
    device = next(models.score.parameters()).device
    schedule = VESchedule.from_config(models.config)
    init_generator = torch.Generator(device=device)
    init_generator.manual_seed(stable_seed("initial", seed, target_class))
    x = torch.randn(
        particle_count, 3, 32, 32, device=device, generator=init_generator
    ) * schedule.sigma_max
    log_weights = initial_target_log_weights(
        models=models, x=x, target_class=target_class, schedule=schedule
    )
    ancestors = torch.arange(particle_count, device=device)
    rows: list[dict] = []
    schedule_rows: list[Tensor] = []
    log_normalizer = float(
        torch.logsumexp(log_weights, 0) - math.log(particle_count)
    )
    time_grid = torch.linspace(1.0, 1e-3, native_steps + 1).tolist()
    steps_per_node = native_steps // controller_nodes
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)

    for node in range(controller_nodes):
        first_step = node * steps_per_node
        last_step = (node + 1) * steps_per_node
        t_value = float(time_grid[first_step])
        next_node_time = float(time_grid[last_step])
        weights_before = normalized_weights(log_weights)
        response, features = residual_geometry_for_population(
            models=models,
            x=x,
            t_value=t_value,
            target_class=target_class,
            schedule=schedule,
            probe_seed=stable_seed("hutchinson", seed, target_class, node),
            chunk_size=geometry_chunk_size,
        )
        selection = select_online_controller(
            method=method,
            response=response,
            features=features,
            weights=weights_before,
            ridge=ridge,
            coefficient_clip=coefficient_clip,
        )
        coefficient = selection.coefficients.to(device=x.device, dtype=x.dtype)
        schedule_rows.append(selection.coefficients.detach().cpu())
        rate = response.to(torch.float64) + features.to(torch.float64) @ (
            selection.coefficients.to(torch.float64)
        )
        interval = t_value - next_node_time
        previous_log_norm = torch.logsumexp(log_weights, 0)
        log_weights = log_weights + interval * rate
        current_log_norm = torch.logsumexp(log_weights, 0)
        log_normalizer += float(current_log_norm - previous_log_norm)
        after = weight_diagnostics(log_weights)
        resampled = after["ess"] < ess_fraction * particle_count
        if resampled:
            indices = systematic_resample(
                normalized_weights(log_weights),
                seed=stable_seed("resample", seed, target_class, node),
            )
            x = x[indices]
            ancestors = ancestors[indices]
            log_weights = torch.zeros_like(log_weights)
        rows.append(
            {
                "method": method,
                "node": node,
                "t": t_value,
                "interval": interval,
                "ess_before": float(1.0 / weights_before.square().sum()),
                "ess_after": after["ess"],
                "ess_fraction_after": after["ess"] / particle_count,
                "max_weight": after["max_weight"],
                "entropy": after["entropy"],
                "log_normalizer": log_normalizer,
                "resampled": resampled,
                "unique_lineages": int(torch.unique(ancestors).numel()),
                "alpha": selection.alpha,
                "anchor_fit_risk": selection.anchor_fit_risk,
                "selected_fit_risk": selection.selected_fit_risk,
                "P_hat": selection.p_hat,
                "H_hat": selection.h_hat,
                "coefficient_norm": float(selection.coefficients.norm()),
                "rate_mean": float(torch.sum(weights_before * rate)),
                "rate_variance": float(
                    torch.sum(
                        weights_before
                        * (rate - torch.sum(weights_before * rate)).square()
                    )
                ),
            }
        )

        for step in range(first_step, last_step):
            noise_generator = torch.Generator(device=device)
            noise_generator.manual_seed(
                stable_seed("brownian", seed, target_class, step)
            )
            noise = torch.randn(
                x.shape, device=device, dtype=x.dtype, generator=noise_generator
            )
            x = reverse_ve_transition(
                models=models,
                x=x,
                t_current=float(time_grid[step]),
                t_next=float(time_grid[step + 1]),
                target_class=target_class,
                coefficients=coefficient,
                schedule=schedule,
                noise=noise,
            )
            if not torch.isfinite(x).all():
                raise FloatingPointError(
                    f"nonfinite state in {method} at native step {step}"
                )

    terminal_weights = normalized_weights(log_weights)
    pre_output_lineages = int(torch.unique(ancestors).numel())
    output_indices = systematic_resample(
        terminal_weights,
        seed=stable_seed("terminal-output-resample", seed, target_class),
    )
    x = x[output_indices]
    ancestors = ancestors[output_indices]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    metadata = {
        "seconds": time.perf_counter() - started,
        "peak_memory_mb": (
            torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda" else 0.0
        ),
        "resampling_count": sum(bool(row["resampled"]) for row in rows),
        "terminal_unique_lineages": int(torch.unique(ancestors).numel()),
        "terminal_ess": weight_diagnostics(log_weights)["ess"],
        "pre_output_unique_lineages": pre_output_lineages,
        "output_unique_lineages": int(torch.unique(ancestors).numel()),
        "terminal_output_resampled": True,
        "non_anticipating": True,
        "chronology": "fit(X_k,W_k); potential(X_k); resample; transition(noise_k)",
    }
    return (
        x.detach().cpu().clamp(0, 1), rows,
        torch.stack(schedule_rows), metadata,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scientific-run", action="store_true")
    parser.add_argument("--methods", nargs="+", default=list(ONLINE_METHODS))
    parser.add_argument("--classes", type=int, nargs="+", default=[0])
    parser.add_argument("--particle-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=260916)
    parser.add_argument("--native-steps", type=int, default=8)
    parser.add_argument("--controller-nodes", type=int, default=2)
    parser.add_argument("--ess-fraction", type=float, default=0.5)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--coefficient-clip", type=float)
    parser.add_argument("--geometry-chunk-size", type=int, default=4)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument(
        "--dlsm-root", type=Path,
        default=Path("image/dlsm_rcpt/vendor/dlsm_official"),
    )
    parser.add_argument(
        "--score-checkpoint", type=Path,
        default=Path("image/dlsm_rcpt/checkpoints/cifar10_score_checkpoint.pth"),
    )
    parser.add_argument(
        "--classifier-checkpoint", type=Path,
        default=Path("image/dlsm_rcpt/checkpoints/cifar10_classifier_checkpoint.pth"),
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    (args.output / "samples").mkdir()
    models = load_dlsm_models(
        dlsm_root=args.dlsm_root,
        score_checkpoint=args.score_checkpoint,
        classifier_checkpoint=args.classifier_checkpoint,
        device=torch.device(args.device),
    )
    all_rows: list[dict] = []
    summaries: list[dict] = []
    for target_class in args.classes:
        for method in args.methods:
            samples, rows, coefficients, metadata = run_online_smc(
                models=models,
                method=method,
                target_class=target_class,
                particle_count=args.particle_count,
                seed=args.seed,
                native_steps=args.native_steps,
                controller_nodes=args.controller_nodes,
                ess_fraction=args.ess_fraction,
                ridge=args.ridge,
                coefficient_clip=args.coefficient_clip,
                geometry_chunk_size=args.geometry_chunk_size,
            )
            for row in rows:
                row["class"] = target_class
                row["seed"] = args.seed
                row["particle_count"] = args.particle_count
            all_rows.extend(rows)
            torch.save(
                {"samples": samples, "coefficients": coefficients},
                args.output / "samples" / f"class_{target_class}_{method}.pt",
            )
            save_image(
                samples,
                args.output / "samples" / f"class_{target_class}_{method}.png",
                nrow=max(1, int(math.sqrt(len(samples)))),
            )
            summaries.append({"class": target_class, "method": method, **metadata})
            write_csv(args.output / "per_node.csv", all_rows)
            write_csv(args.output / "summary.csv", summaries)
            print(json.dumps(summaries[-1], indent=2), flush=True)
    manifest = {
        "protocol": "dlsm-cifar10-online-reverse-sde-fk-smc-smoke-v1",
        "scientific_run": bool(args.scientific_run),
        "status": "scientific" if args.scientific_run else "smoke_test_only",
        "methods": args.methods,
        "classes": args.classes,
        "particle_count": args.particle_count,
        "seed": args.seed,
        "native_steps": args.native_steps,
        "controller_nodes": args.controller_nodes,
        "ess_fraction": args.ess_fraction,
        "ridge": args.ridge,
        "coefficient_clip": args.coefficient_clip,
        "device": args.device,
        "fk_rate": "corrected continuous reverse-SDE rate, pre-transition Euler potential",
        "controller_field": "0.5*a*class-score-gradient (PFO-equivalent physical field)",
        "online_non_anticipation": "fit before potential, resampling, and next Brownian draw",
        "proposal_only_distinction": (
            "existing DLSM Proposal-Only results use separately fitted frozen schedules "
            "and no FK weights/resampling"
        ),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
