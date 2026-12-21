"""Exploratory matched weakened-Anchor versus RCPT predictor--corrector test.

The target path remains q_t(x) p(c|x,t).  The Anchor proposal uses only
``anchor_scale`` times the target classifier score.  RCPT is refit around that
same Anchor from N particles, so the comparison does not handicap Anchor after
controller construction.  This is a controlled high-headroom stress condition,
not the standard DLSM benchmark.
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

from rcpt.controller import RCPTRiskCalibration, fit_weighted_vcg, weighted_residual_variance

from .deployment import evaluator_outputs, independent_evaluator, polynomial_kid
from .experiment import ParquetCIFAR10, class_images, marginal_states, stable_seed, terminal_accuracy
from .geometry import VESchedule, classifier_residual_geometry
from .models import load_dlsm_models, score_fn
from .pc_schedule_deployment import write_csv


def scaled_geometry(
    *, models, states: torch.Tensor, time_value: float, target_class: int,
    schedule: VESchedule, anchor_scale: float, probe_seed: int,
    target_power: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Residual for target power beta and Anchor guidance scale gamma."""
    t = torch.full((states.shape[0],), time_value, device=states.device, dtype=states.dtype)
    base = score_fn(models, states, t)
    geometry = classifier_residual_geometry(
        classifier=models.classifier,
        base_score=base,
        x=states,
        t=t,
        target_class=target_class,
        schedule=schedule,
        class_power=float(target_power),
        hutchinson_seed=probe_seed,
    )
    # For target q_t p(c|x,t)^beta and a PFO proposal at scale gamma,
    # g_{beta,gamma} = g_{beta,beta} + (gamma-beta) T_{p_beta}[phi_c].
    response = geometry.anchor_response + (
        float(anchor_scale) - float(target_power)
    ) * geometry.stein_features[:, target_class]
    if float(anchor_scale) == float(target_power) and not torch.allclose(
        response, geometry.anchor_response, rtol=2e-5, atol=2e-5
    ):
        raise RuntimeError("matched target/proposal scale does not reproduce base response")
    return response.detach().cpu(), geometry.stein_features.detach().cpu()


def controlled_score(
    *, models, x: torch.Tensor, t: torch.Tensor, target_class: int,
    coefficients: torch.Tensor, anchor_scale: float, schedule: VESchedule,
) -> torch.Tensor:
    with torch.enable_grad():
        x_var = x.detach().requires_grad_(True)
        sigma = schedule.sigma_min * (schedule.sigma_max / schedule.sigma_min) ** t
        # Match the stable log-probability potential used by the fitted
        # residual geometry. Adding a probability floor changes the field
        # for low-probability classes rather than merely stabilizing it.
        log_probabilities = torch.log_softmax(
            models.classifier(x_var, sigma), dim=-1
        )
        coefficient = coefficients.to(device=x.device, dtype=x.dtype)
        potential = float(anchor_scale) * log_probabilities[:, target_class]
        if bool(torch.count_nonzero(coefficient) != 0):
            potential = potential + log_probabilities @ coefficient
        classifier_gradient = torch.autograd.grad(potential.sum(), x_var)[0]
    with torch.no_grad():
        base_score = models.score(x.detach(), sigma)
    return base_score + classifier_gradient.detach()


def interpolate(node_times: torch.Tensor, coefficients: torch.Tensor, value: float) -> torch.Tensor:
    if value <= float(node_times[0]):
        return coefficients[0]
    if value >= float(node_times[-1]):
        return coefficients[-1]
    upper = int(torch.searchsorted(node_times, torch.tensor(value)).item())
    lower = upper - 1
    weight = (value - float(node_times[lower])) / float(node_times[upper] - node_times[lower])
    return (1 - weight) * coefficients[lower] + weight * coefficients[upper]


def generate_pc(
    *, models, target_class: int, coefficients: torch.Tensor,
    node_times: list[float], anchor_scale: float, count: int, seed: int,
    steps: int, snr: float,
) -> tuple[torch.Tensor, float, float, bool]:
    device = next(models.score.parameters()).device
    schedule = VESchedule.from_config(models.config)
    discrete_sigmas = torch.exp(torch.linspace(
        math.log(schedule.sigma_min), math.log(schedule.sigma_max), steps, device=device
    ))
    nodes = torch.as_tensor(node_times)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    x = (torch.randn(count, 3, 32, 32) * schedule.sigma_max).to(device)
    timesteps = torch.linspace(1.0, 1e-5, steps, device=device)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    final_mean = x
    finite = True
    for time_value in timesteps:
        t = torch.full((count,), time_value, device=device, dtype=x.dtype)
        coefficient = interpolate(nodes, coefficients, float(time_value))
        posterior = controlled_score(
            models=models, x=x, t=t, target_class=target_class,
            coefficients=coefficient, anchor_scale=anchor_scale, schedule=schedule,
        )
        noise = torch.randn_like(x)
        grad_norm = torch.norm(posterior.reshape(count, -1), dim=-1).mean()
        noise_norm = torch.norm(noise.reshape(count, -1), dim=-1).mean()
        step_size = (float(snr) * noise_norm / grad_norm) ** 2 * 2.0
        mean = x + step_size * posterior
        x = mean + torch.sqrt(2.0 * step_size) * noise
        posterior = controlled_score(
            models=models, x=x, t=t, target_class=target_class,
            coefficients=coefficient, anchor_scale=anchor_scale, schedule=schedule,
        )
        native_index = int((time_value * (steps - 1)).long().item())
        sigma = discrete_sigmas[native_index]
        adjacent = torch.zeros((), device=device) if native_index == 0 else discrete_sigmas[native_index - 1]
        diffusion = torch.sqrt(torch.clamp(sigma.square() - adjacent.square(), min=0))
        final_mean = x + diffusion.square() * posterior
        x = final_mean + diffusion * torch.randn_like(x)
        if not torch.isfinite(x).all():
            finite = False
            break
    torch.cuda.synchronize(device)
    return (
        final_mean.detach().cpu().clamp(0, 1),
        time.perf_counter() - started,
        torch.cuda.max_memory_allocated(device) / 2**20,
        finite,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anchor-scale", type=float, required=True)
    parser.add_argument("--seed", type=int, default=260829)
    parser.add_argument("--classes", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--n-fit", type=int, default=16)
    parser.add_argument("--n-eval", type=int, default=128)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--target-count", type=int, default=256)
    parser.add_argument("--num-times", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--snr", type=float, default=0.16)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not 0 <= args.anchor_scale <= 1:
        raise ValueError("anchor-scale must be in [0,1]")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "samples").mkdir()

    device = torch.device(args.device)
    models = load_dlsm_models(
        dlsm_root=Path("image/dlsm_rcpt/vendor/dlsm_official"),
        score_checkpoint=Path("image/dlsm_rcpt/checkpoints/cifar10_score_checkpoint.pth"),
        classifier_checkpoint=Path("image/dlsm_rcpt/checkpoints/cifar10_classifier_checkpoint.pth"),
        device=device,
    )
    schedule = VESchedule.from_config(models.config)
    train = ParquetCIFAR10(Path("image/dlsm_rcpt/data/cifar10_train.parquet"))
    test = ParquetCIFAR10(Path("image/dlsm_rcpt/data/cifar10_test.parquet"))
    evaluator = independent_evaluator(device)
    times = ((np.arange(args.num_times) + 0.5) / args.num_times).tolist()
    zero = torch.zeros(args.num_times, 10, dtype=torch.float64)
    deployments: list[dict] = []
    risks: list[dict] = []
    alpha_rows: list[dict] = []

    for target_class in args.classes:
        fit_clean = class_images(train, target_class, args.n_fit, stable_seed("weak-fit", args.seed, target_class))
        rcpt_coefficients = []
        for time_index, time_value in enumerate(times):
            states = marginal_states(
                fit_clean, t=time_value, schedule=schedule,
                seed=stable_seed("weak-fit-noise", args.seed, target_class, time_index), device=device,
            )
            response, features = scaled_geometry(
                models=models, states=states, time_value=time_value, target_class=target_class,
                schedule=schedule, anchor_scale=args.anchor_scale,
                probe_seed=stable_seed("weak-fit-probe", args.seed, target_class, time_index),
            )
            weights = torch.ones(args.n_fit, dtype=torch.float64) / args.n_fit
            fit = fit_weighted_vcg(features, response, weights, ridge=args.ridge)
            decision = RCPTRiskCalibration(
                ridge=args.ridge, loo_method="deletion", penalty_method="effective_rank"
            ).apply(fit)
            rcpt_coefficients.append(decision.coefficients.cpu())
            alpha_rows.append({
                "class": target_class, "time_index": time_index, "time": time_value,
                "alpha_rcpt": float(decision.alpha), "P_hat": float(decision.P_hat),
                "H_hat": float(decision.H_hat), "r_eff": float(decision.effective_rank),
            })
            del states
            torch.cuda.empty_cache()
        rcpt = torch.stack(rcpt_coefficients)

        eval_clean = class_images(test, target_class, args.n_eval, stable_seed("weak-eval", args.seed, target_class))
        accumulated = {"anchor": 0.0, "rcpt": 0.0}
        for time_index, time_value in enumerate(times):
            states = marginal_states(
                eval_clean, t=time_value, schedule=schedule,
                seed=stable_seed("weak-eval-noise", args.seed, target_class, time_index), device=device,
            )
            response, features = scaled_geometry(
                models=models, states=states, time_value=time_value, target_class=target_class,
                schedule=schedule, anchor_scale=args.anchor_scale,
                probe_seed=stable_seed("weak-eval-probe", args.seed, target_class, time_index),
            )
            weights = torch.ones(args.n_eval, dtype=torch.float64) / args.n_eval
            for method, coefficients in (("anchor", zero), ("rcpt", rcpt)):
                value = float(weighted_residual_variance(response, features, coefficients[time_index], weights))
                accumulated[method] += value / len(times)
            del states
            torch.cuda.empty_cache()
        for method in ("anchor", "rcpt"):
            risks.append({
                "class": target_class, "method": method, "integrated_risk": accumulated[method],
                "risk_ratio": accumulated[method] / accumulated["anchor"],
            })

        real = class_images(test, target_class, args.target_count, stable_seed("weak-target", args.seed, target_class))
        _, real_features = evaluator_outputs(evaluator, real, device=device)
        generation_seed = stable_seed("weak-deploy", args.seed, target_class)
        for method, coefficients in (("anchor", zero), ("rcpt", rcpt)):
            images, seconds, peak_mb, finite = generate_pc(
                models=models, target_class=target_class, coefficients=coefficients,
                node_times=times, anchor_scale=args.anchor_scale, count=args.count,
                seed=generation_seed, steps=args.steps, snr=args.snr,
            )
            logits, features = evaluator_outputs(evaluator, images, device=device)
            row = {
                "class": target_class, "method": method, "seed": args.seed,
                "anchor_scale": args.anchor_scale, "count": args.count,
                "independent_accuracy": float((logits.argmax(-1) == target_class).float().mean()),
                "dlsm_classifier_accuracy": terminal_accuracy(models, images, target_class),
                "evaluator_kid": polynomial_kid(features, real_features),
                "finite": finite, "seconds": seconds, "peak_memory_mb": peak_mb,
            }
            deployments.append(row)
            destination = args.output / "samples" / f"class_{target_class}"
            destination.mkdir(exist_ok=True)
            torch.save(images, destination / f"{method}.pt")
            save_image(images, destination / f"{method}.png", nrow=max(1, int(math.sqrt(args.count))))
            write_csv(args.output / "deployment.csv", deployments)
            print(json.dumps(row, indent=2), flush=True)

    write_csv(args.output / "risk.csv", risks)
    write_csv(args.output / "alpha.csv", alpha_rows)
    means = {}
    for method in ("anchor", "rcpt"):
        group = [r for r in deployments if r["method"] == method]
        means[method] = {
            key: float(np.mean([r[key] for r in group]))
            for key in ("independent_accuracy", "dlsm_classifier_accuracy", "evaluator_kid")
        }
    manifest = {
        "protocol": "dlsm-matched-weakened-anchor-rcpt-pc-exploratory-v1",
        "target_path_power": 1.0,
        "anchor_proposal_classifier_scale": args.anchor_scale,
        "seed": args.seed, "classes": args.classes, "n_fit": args.n_fit,
        "n_eval": args.n_eval, "count": args.count, "steps": args.steps,
        "snr": args.snr, "methods": ["anchor", "rcpt"],
        "selection_warning": "Exploratory weakened-Anchor stress condition; not a standard-baseline replacement.",
        "aggregate": means,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(means, indent=2), flush=True)


if __name__ == "__main__":
    main()
