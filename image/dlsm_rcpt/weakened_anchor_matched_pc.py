"""Matched predictor-only deployment for the weakened-Anchor RCPT stress test.

This wrapper reuses the fitting and evaluation protocol in
``weakened_anchor_pc`` but replaces its original both-stage score insertion by
the physically matched mapping: the Langevin corrector remains at the weakened
Anchor, while the reverse-SDE predictor receives one half of the PFO-fitted
score coefficient.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

from . import weakened_anchor_pc as base
from .geometry import VESchedule


def generate_pc(
    *, models, target_class: int, coefficients: torch.Tensor,
    node_times: list[float], anchor_scale: float, count: int, seed: int,
    steps: int, snr: float,
) -> tuple[torch.Tensor, float, float, bool]:
    device = next(models.score.parameters()).device
    schedule = VESchedule.from_config(models.config)
    discrete_sigmas = torch.exp(torch.linspace(
        math.log(schedule.sigma_min), math.log(schedule.sigma_max), steps,
        device=device,
    ))
    nodes = torch.as_tensor(node_times)
    zero = torch.zeros(coefficients.shape[-1], dtype=coefficients.dtype)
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
        coefficient = base.interpolate(nodes, coefficients, float(time_value))

        # The corrector stays at the same weakened Anchor for both methods.
        posterior = base.controlled_score(
            models=models, x=x, t=t, target_class=target_class,
            coefficients=zero, anchor_scale=anchor_scale, schedule=schedule,
        )
        noise = torch.randn_like(x)
        grad_norm = torch.norm(posterior.reshape(count, -1), dim=-1).mean()
        noise_norm = torch.norm(noise.reshape(count, -1), dim=-1).mean()
        step_size = (float(snr) * noise_norm / grad_norm) ** 2 * 2.0
        mean = x + step_size * posterior
        x = mean + torch.sqrt(2.0 * step_size) * noise

        # Match the PFO physical drift: a*(lambda/2) = 0.5*a*lambda.
        posterior = base.controlled_score(
            models=models, x=x, t=t, target_class=target_class,
            coefficients=0.5 * coefficient, anchor_scale=anchor_scale,
            schedule=schedule,
        )
        native_index = int((time_value * (steps - 1)).long().item())
        sigma = discrete_sigmas[native_index]
        adjacent = (
            torch.zeros((), device=device, dtype=x.dtype)
            if native_index == 0 else discrete_sigmas[native_index - 1]
        )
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
    # base.main resolves this module-global at runtime.
    base.generate_pc = generate_pc
    base.main()
    if "--output" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--output") + 1])
        manifest_path = output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.update({
            "protocol": "dlsm-matched-weakened-anchor-predictor-only-rcpt-pc-v1",
            "corrector": "same weakened Anchor for both methods",
            "predictor_rcpt_score_scale": 0.5,
            "physical_mapping": "a*(lambda/2)=0.5*a*lambda PFO drift field",
            "selection_warning": (
                "Exploratory predeclared anchor_scale=0.5 stress condition; "
                "not a replacement for the standard full-strength Anchor."
            ),
        })
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
