"""Frozen proposal-only Checker comparison on the selected exact schedule."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import torch

from ace_lib.ace_plus import polynomial_delta_velocity, simulate_ace_plus
from ace_lib.metrics.export import compute_sample_based_metrics
from ace_lib.utils import set_seed
from ace_plus_eval_script import load_models, make_gamma_fns, make_problem_fns
from optimizer_agnostic_rcpt.candidates import ECGCandidate, SVGDCandidate


SOURCE = ROOT / "results/checker_exact_schedule_frozen_n10000_best_20260922"
OUT = ROOT / "results/checker_exact_schedule_proposal_only_n10000_20260922"
SCHEDULE_NAMES = ("default_linear", "1-t**2", "cos_t")
SEED = 260841
FIT_N = 16
N = 10_000
STEPS = 200
METHODS = ("Anchor", "Frozen VCG", "Frozen RCPT", "Frozen ECG", "Frozen SVGD")


def load_schedules():
    folder = SOURCE / "schedules"
    return {
        "Frozen VCG": torch.load(folder / "vcg_schedule.pt", map_location="cpu", weights_only=False),
        "Frozen RCPT": torch.load(folder / "rcpt_schedule.pt", map_location="cpu", weights_only=False),
        "Frozen ECG": torch.load(folder / "ecg_schedule.pt", map_location="cpu", weights_only=False),
        "Frozen SVGD": torch.load(folder / "svgd_schedule.pt", map_location="cpu", weights_only=False),
    }


def frozen_anchor(base_anchor, method: str, schedule):
    def controlled(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        index = int(torch.clamp(torch.round(t.reshape(-1)[0] * STEPS), 0, STEPS - 1).item())
        if method in {"Frozen VCG", "Frozen RCPT"}:
            update = polynomial_delta_velocity(x, schedule[index].to(x), degree=2)
        elif method == "Frozen ECG":
            update = ECGCandidate(schedule["coefficients"][index].to(x.device)).field(x).to(x.dtype)
        elif method == "Frozen SVGD":
            candidate = SVGDCandidate(
                schedule["centers"][index], schedule["center_scores"][index],
                float(schedule["bandwidths"][index]),
            )
            update = candidate.field(x).to(x.dtype)
        else:
            raise ValueError(method)
        return base_anchor(x, t) + update
    return controlled


def summarize(diagnostics: list[dict]) -> dict[str, float]:
    frame = pd.DataFrame(diagnostics)
    return {
        "integrated_active_residual": float(np.sum(frame.var_selected * frame.dt)),
        "min_shadow_ess_fraction": float(frame.shadow_ess_after_increment.min() / N),
        "median_shadow_ess_fraction": float(frame.shadow_ess_after_increment.median() / N),
        "mean_velocity_update_rms": float(frame.velocity_update_rms.mean()),
        "resampling_count": int(frame.resampled.sum()),
        "final_unique_ancestors": int(frame.unique_ancestors.iloc[-1]),
    }


def density(samples: np.ndarray, edges: np.ndarray) -> np.ndarray:
    hist = np.histogram2d(samples[:, 0], samples[:, 1], bins=(edges, edges))[0].astype(float)
    hist = gaussian_filter(hist, sigma=1.25, mode="constant")
    return (hist / hist.sum()).T


def make_figures(rows: list[dict], arrays: dict[str, np.ndarray], target: np.ndarray):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    figure_dir = OUT / "figures"
    figure_dir.mkdir(exist_ok=True)
    lookup = {row["method"]: row for row in rows}
    panels = [("Target", target)] + [(m.replace("Frozen ", ""), arrays[m]) for m in METHODS]

    fig, axes = plt.subplots(1, 6, figsize=(12.0, 2.35), sharex=True, sharey=True)
    colors = ["#303030", "#5B6670", "#D27D2D", "#1565A8", "#6F5AA8", "#3A8D7C"]
    for index, ((label, values), ax, color) in enumerate(zip(panels, axes, colors)):
        ax.scatter(values[:, 0], values[:, 1], s=3.0, alpha=0.25 if index == 0 else 0.32,
                   color=color, edgecolors="none", rasterized=True)
        if index == 0:
            title = "Target"
        else:
            row = lookup[METHODS[index - 1]]
            display = "RCPT (Ours)" if label == "RCPT" else label
            title = display + f"\n$W_2$={row['W2']:.3f}, MMD={row['MMD']:.3f}"
        ax.set_title(title, fontsize=9.3, fontweight="bold" if label in {"Target", "RCPT"} else "normal")
        ax.set_xlim(-5.2, 5.2); ax.set_ylim(-5.2, 5.2); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(w_pad=0.35)
    fig.savefig(figure_dir / "checker_proposal_only_n10000_regular.pdf", bbox_inches="tight")
    fig.savefig(figure_dir / "checker_proposal_only_n10000_regular.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    edges = np.linspace(-5.2, 5.2, 181)
    dens = {"Target": density(target, edges)}
    dens.update({m: density(v, edges) for m, v in arrays.items()})
    target_d = dens["Target"]
    errors = {key: value - target_d for key, value in dens.items()}
    top_vmax = np.quantile(target_d[target_d > 0], 0.995)
    error_values = np.concatenate([np.abs(errors[m]).ravel() for m in METHODS])
    err_vmax = np.quantile(error_values[error_values > 0], 0.992)
    norm = TwoSlopeNorm(vmin=-err_vmax, vcenter=0.0, vmax=err_vmax)
    contour_level = np.quantile(target_d[target_d > 0], 0.66)
    keys = ["Target", *METHODS]
    titles = ["Target", "Anchor", "VCG", "RCPT (Ours)", "ECG", "SVGD"]
    fig, axes = plt.subplots(2, 6, figsize=(12.0, 4.45), sharex=True, sharey=True)
    extent = [edges[0], edges[-1], edges[0], edges[-1]]
    for column, (key, title) in enumerate(zip(keys, titles)):
        top = axes[0, column].imshow(dens[key], origin="lower", extent=extent, cmap="magma",
                                     vmin=0, vmax=top_vmax, interpolation="bilinear")
        axes[0, column].contour(target_d, levels=[contour_level], colors="white",
                                linewidths=0.65, origin="lower", extent=extent)
        if key == "Target":
            heading = title
        else:
            row = lookup[key]
            heading = title + f"\n$W_2$={row['W2']:.3f}, MMD={row['MMD']:.3f}"
        axes[0, column].set_title(heading, fontsize=9.3,
                                  fontweight="bold" if key in {"Target", "Frozen RCPT"} else "normal")
        bottom = axes[1, column].imshow(errors[key], origin="lower", extent=extent,
                                        cmap="RdBu_r", norm=norm, interpolation="bilinear")
        axes[1, column].contour(target_d, levels=[contour_level], colors="black",
                                linewidths=0.65, alpha=0.75, origin="lower", extent=extent)
        if key == "Target":
            axes[1, column].text(0.5, 0.5, "reference\n(zero error)", transform=axes[1, column].transAxes,
                                 ha="center", va="center", color="0.25", fontsize=9)
    axes[0, 0].set_ylabel("Terminal density")
    axes[1, 0].set_ylabel("Density error\n(method $-$ target)")
    for ax in axes.ravel():
        ax.set_xlim(-5.2, 5.2); ax.set_ylim(-5.2, 5.2); ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(left=0.055, right=0.925, bottom=0.035, top=0.90, wspace=0.055, hspace=0.10)
    cax1 = fig.add_axes([0.935, 0.545, 0.010, 0.325])
    cb1 = fig.colorbar(top, cax=cax1); cb1.set_label("Probability mass"); cb1.set_ticks([])
    cax2 = fig.add_axes([0.935, 0.105, 0.010, 0.325])
    cb2 = fig.colorbar(bottom, cax=cax2); cb2.set_label("Missing  <---->  excess"); cb2.set_ticks([])
    fig.savefig(figure_dir / "checker_proposal_only_n10000_density_error.pdf", bbox_inches="tight")
    fig.savefig(figure_dir / "checker_proposal_only_n10000_density_error.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "terminal_samples").mkdir(exist_ok=True)
    (OUT / "step_diagnostics").mkdir(exist_ok=True)
    schedules = load_schedules()
    target = np.load(SOURCE / "terminal_samples/target.npz")["samples"]
    metric_indices = np.load(SOURCE / "metric_indices.npy")
    device = torch.device("cuda:1")
    models = load_models(device, str(ROOT / "2d_synthetic/PretrainedToyModels"), list(SCHEDULE_NAMES))
    problem = make_problem_fns(models, A_cond=1, B_cond=1)
    gamma, d_gamma = make_gamma_fns(30.0, 2.0, 1.0)
    v_fn, s_fn, proj, emb, sigma, anchor = problem
    set_seed(SEED + 20_000)
    shared_x0 = torch.randn(N, 2, device=device)
    rows, arrays = [], {}
    for method in METHODS:
        started = time.perf_counter()
        deployed_anchor = anchor if method == "Anchor" else frozen_anchor(anchor, method, schedules[method])
        set_seed(SEED + 30_000)
        terminal, logw, _, _, _, diagnostics = simulate_ace_plus(
            x0=shared_x0.clone(), v_fn_list=v_fn, s_fn_list=s_fn, gamma_list=gamma,
            proj_list=proj, emb_list=emb, sigma_fn=sigma, v_anchor=deployed_anchor,
            d_gamma_list=d_gamma, n_steps=STEPS, device=device,
            resample=False, ess_threshold=0.7, use_ace_plus=False,
            basis_degree=2, ridge=1e-4, collect_diagnostics=True, progress=False,
            fit_fraction=FIT_N / N, correction_mode="none", risk_controller="none",
        )
        if not torch.isfinite(terminal).all():
            raise FloatingPointError(f"{method} produced nonfinite terminal samples")
        samples = terminal.detach().cpu()
        metric_samples = samples[metric_indices]
        metric_target = torch.from_numpy(target[metric_indices])
        w1, w2, mmd, tv = compute_sample_based_metrics(
            metric_samples.to(torch.float32), metric_target.to(torch.float32)
        )
        row = {
            "seed": SEED, "method": method, "deployment": "proposal_only",
            "schedule_expert1": SCHEDULE_NAMES[0], "schedule_expert2_anchor": SCHEDULE_NAMES[1],
            "schedule_expert3": SCHEDULE_NAMES[2], "fit_particles": FIT_N,
            "deployment_particles": N, "metric_particles": len(metric_indices), "steps": STEPS,
            "wall_seconds": time.perf_counter() - started,
            **summarize(diagnostics), "W1": float(w1), "W2": float(w2),
            "MMD": float(mmd), "TV": float(tv),
        }
        rows.append(row); arrays[method] = samples.numpy()
        pd.DataFrame(diagnostics).to_csv(
            OUT / "step_diagnostics" / (method.lower().replace(" ", "_") + ".csv"), index=False
        )
        np.savez_compressed(
            OUT / "terminal_samples" / (method.lower().replace(" ", "_") + ".npz"), samples=samples.numpy()
        )
        print(json.dumps(row), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    np.savez_compressed(OUT / "terminal_samples/target.npz", samples=target)
    np.save(OUT / "metric_indices.npy", metric_indices)
    make_figures(rows, arrays, target)
    (OUT / "metadata.json").write_text(json.dumps({
        "source_frozen_schedules": str(SOURCE / "schedules"),
        "schedule_combination": SCHEDULE_NAMES, "seed": SEED, "fit_particles": FIT_N,
        "deployment_particles_per_arm": N, "metric_particles_per_arm": len(metric_indices),
        "steps": STEPS, "controller_refit_during_deployment": False,
        "feynman_kac_correction": False, "resampling": False,
        "paired_initial_particles_and_rng": True,
    }, indent=2) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
