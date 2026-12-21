"""Append only Direct LOO to the selected frozen-schedule Checker figures.

All existing Target/Anchor/VCG/RCPT/ECG/SVGD samples and metrics are loaded
unchanged from the archived 10,000-particle runs.  This script performs one new
N_fit=16 online reference fit to record a Direct LOO schedule, replays only that
schedule under Proposal-Only and SMC, and appends its panel to both figures.
"""

from __future__ import annotations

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

from ace_lib.ace_plus import fit_weighted_vcg, polynomial_delta_velocity, simulate_ace_plus
from ace_lib.metrics.export import compute_sample_based_metrics
from ace_lib.utils import set_seed
from ace_plus_eval_script import load_models, make_gamma_fns, make_problem_fns
from rcpt.controller import DirectCVCalibration


SMC_SOURCE = ROOT / "results/checker_exact_schedule_frozen_n10000_best_20260922"
PROPOSAL_SOURCE = ROOT / "results/checker_exact_schedule_proposal_only_n10000_20260922"
OUT = ROOT / "results/checker_exact_schedule_directloo_append_20260923"
PAPER_OUT = ROOT / "ICLR2027_RCPT/figures"
SCHEDULE_NAMES = ("default_linear", "1-t**2", "cos_t")
SEED = 260841
FIT_N = 16
N = 10_000
STEPS = 200
RIDGE = 1e-4

EXISTING_METHODS = ("Anchor", "Frozen VCG", "Frozen RCPT", "Frozen ECG", "Frozen SVGD")
PLOT_METHODS = (
    "Anchor", "Frozen VCG", "Frozen RCPT", "Frozen Direct LOO", "Frozen ECG", "Frozen SVGD"
)
DISPLAY = {
    "Anchor": "Anchor",
    "Frozen VCG": "VCG",
    "Frozen RCPT": "RCPT (Ours)",
    "Frozen Direct LOO": "Direct LOO",
    "Frozen ECG": "ECG",
    "Frozen SVGD": "SVGD",
}
COLORS = {
    "Target": "#303030",
    "Anchor": "#5B6670",
    "Frozen VCG": "#D27D2D",
    "Frozen RCPT": "#1565A8",
    "Frozen Direct LOO": "#8B5FBF",
    "Frozen ECG": "#6F5AA8",
    "Frozen SVGD": "#3A8D7C",
}
HIGHLIGHT_METHOD = "Frozen RCPT"


def frozen_anchor(base_anchor, schedule: torch.Tensor):
    def controlled(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        index = int(torch.clamp(torch.round(t.reshape(-1)[0] * STEPS), 0, STEPS - 1).item())
        coefficient = schedule[index].to(x)
        return base_anchor(x, t) + polynomial_delta_velocity(x, coefficient, degree=2)
    return controlled


def systematic_readout(samples: torch.Tensor, log_weights: torch.Tensor, seed: int) -> torch.Tensor:
    weights = torch.softmax(log_weights.detach().cpu().reshape(-1).to(torch.float64), dim=0)
    count = weights.numel()
    generator = torch.Generator().manual_seed(seed)
    offset = torch.rand((), generator=generator, dtype=torch.float64) / count
    positions = offset + torch.arange(count, dtype=torch.float64) / count
    indices = torch.searchsorted(torch.cumsum(weights, dim=0), positions, right=False)
    return samples.detach().cpu()[indices.clamp_max(count - 1)]


def record_directloo_schedule(problem: tuple, gamma: list, device: torch.device):
    coefficients: list[torch.Tensor | None] = [None] * STEPS
    fit_rows: list[dict] = []
    direct = DirectCVCalibration(ridge=RIDGE)

    def callback(step, time_value, features, response, weights):
        fit = fit_weighted_vcg(features, response, weights, ridge=RIDGE)
        decision = direct.apply(fit)
        coefficients[step] = decision.coefficients.detach().cpu()
        fit_rows.append({
            "step": step,
            "time": time_value,
            "alpha": float(decision.alpha),
            "raw_coefficient_norm": float(torch.linalg.vector_norm(fit.coefficients)),
            "selected_coefficient_norm": float(torch.linalg.vector_norm(decision.coefficients)),
            **{key: float(value) for key, value in (direct.last_quadratic or {}).items()},
        })

    v_fn, s_fn, proj, emb, sigma, anchor, d_gamma = problem
    set_seed(SEED + 10_000)
    x0 = torch.randn(FIT_N, 2, device=device)
    _, _, _, _, _, diagnostics = simulate_ace_plus(
        x0=x0,
        v_fn_list=v_fn,
        s_fn_list=s_fn,
        gamma_list=gamma,
        proj_list=proj,
        emb_list=emb,
        sigma_fn=sigma,
        v_anchor=anchor,
        d_gamma_list=d_gamma,
        n_steps=STEPS,
        device=device,
        resample=True,
        ess_threshold=0.7,
        use_ace_plus=True,
        basis_degree=2,
        ridge=RIDGE,
        collect_diagnostics=True,
        progress=False,
        fit_fraction=1.0,
        correction_mode="resample",
        risk_controller="none",
        proposal_optimizer="vcg",
        candidate_method="direct_loo_scalar",
        diagnostic_callback=callback,
    )
    if any(value is None for value in coefficients):
        raise RuntimeError("Direct LOO schedule is incomplete")
    frame = pd.DataFrame(diagnostics)
    fit_frame = pd.DataFrame(fit_rows)
    if len(frame) != STEPS or len(fit_frame) != STEPS:
        raise RuntimeError("unexpected Direct LOO fit length")
    max_alpha_error = float(np.max(np.abs(frame.alpha.to_numpy() - fit_frame.alpha.to_numpy())))
    if max_alpha_error > 1e-4:
        raise AssertionError(f"callback/simulator Direct LOO alpha mismatch: {max_alpha_error}")
    return torch.stack([value for value in coefficients if value is not None]), frame, fit_frame


def summarize(diagnostics: list[dict], deployment: str) -> dict[str, float]:
    frame = pd.DataFrame(diagnostics)
    output = {
        "integrated_active_residual": float(np.sum(frame.var_selected * frame.dt)),
        "mean_velocity_update_rms": float(frame.velocity_update_rms.mean()),
        "resampling_count": int(frame.resampled.sum()),
        "final_unique_ancestors": int(frame.unique_ancestors.iloc[-1]),
    }
    if deployment == "smc":
        output.update({
            "final_lineage_fraction": float(frame.unique_ancestors.iloc[-1] / N),
            "min_ess_fraction": float(frame.ess_after_increment.min() / N),
            "median_ess_fraction": float(frame.ess_after_increment.median() / N),
        })
    else:
        output.update({
            "min_shadow_ess_fraction": float(frame.shadow_ess_after_increment.min() / N),
            "median_shadow_ess_fraction": float(frame.shadow_ess_after_increment.median() / N),
        })
    return output


def deploy_directloo(problem: tuple, gamma: list, schedule: torch.Tensor, deployment: str,
                     device: torch.device, target: np.ndarray, metric_indices: np.ndarray):
    v_fn, s_fn, proj, emb, sigma, anchor, d_gamma = problem
    set_seed(SEED + 20_000)
    x0 = torch.randn(N, 2, device=device)
    set_seed(SEED + 30_000)
    started = time.perf_counter()
    terminal, log_weights, _, _, _, diagnostics = simulate_ace_plus(
        x0=x0,
        v_fn_list=v_fn,
        s_fn_list=s_fn,
        gamma_list=gamma,
        proj_list=proj,
        emb_list=emb,
        sigma_fn=sigma,
        v_anchor=frozen_anchor(anchor, schedule),
        d_gamma_list=d_gamma,
        n_steps=STEPS,
        device=device,
        resample=deployment == "smc",
        ess_threshold=0.7,
        use_ace_plus=False,
        basis_degree=2,
        ridge=RIDGE,
        collect_diagnostics=True,
        progress=False,
        fit_fraction=FIT_N / N,
        correction_mode="resample" if deployment == "smc" else "none",
        risk_controller="none",
    )
    if not torch.isfinite(terminal).all():
        raise FloatingPointError("Direct LOO deployment produced nonfinite samples")
    evaluated = (
        systematic_readout(terminal, log_weights, SEED + 30_771)
        if deployment == "smc" else terminal.detach().cpu()
    )
    metric_samples = evaluated[metric_indices].to(torch.float32)
    metric_target = torch.from_numpy(target[metric_indices]).to(torch.float32)
    w1, w2, mmd, tv = compute_sample_based_metrics(metric_samples, metric_target)
    row = {
        "seed": SEED,
        "method": "Frozen Direct LOO",
        "deployment": deployment,
        "schedule_expert1": SCHEDULE_NAMES[0],
        "schedule_expert2_anchor": SCHEDULE_NAMES[1],
        "schedule_expert3": SCHEDULE_NAMES[2],
        "fit_particles": FIT_N,
        "deployment_particles": N,
        "metric_particles": len(metric_indices),
        "steps": STEPS,
        "wall_seconds": time.perf_counter() - started,
        **summarize(diagnostics, deployment),
        "W1": float(w1), "W2": float(w2), "MMD": float(mmd), "TV": float(tv),
    }
    return evaluated.numpy(), pd.DataFrame(diagnostics), row


def load_existing(deployment: str):
    source = SMC_SOURCE if deployment == "smc" else PROPOSAL_SOURCE
    frame = pd.read_csv(source / "results.csv")
    arrays = {}
    for method in EXISTING_METHODS:
        slug = method.lower().replace(" ", "_")
        with np.load(source / "terminal_samples" / f"{slug}.npz") as archive:
            arrays[method] = np.asarray(archive["samples"], dtype=np.float64)
    return source, frame, arrays


def density(samples: np.ndarray, edges: np.ndarray) -> np.ndarray:
    histogram = np.histogram2d(samples[:, 0], samples[:, 1], bins=(edges, edges))[0].astype(float)
    histogram = gaussian_filter(histogram, sigma=1.25, mode="constant")
    return (histogram / samples.shape[0]).T


def make_figures(deployment: str, frame: pd.DataFrame, arrays: dict[str, np.ndarray], target: np.ndarray):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    lookup = {row.method: row for row in frame.itertuples()}
    panels = [("Target", target)] + [(method, arrays[method]) for method in PLOT_METHODS]
    figure_dir = OUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    PAPER_OUT.mkdir(parents=True, exist_ok=True)

    columns = len(panels)
    fig, axes = plt.subplots(1, columns, figsize=(2.0 * columns, 2.35), sharex=True, sharey=True)
    for method, values, axis in [(m, v, a) for (m, v), a in zip(panels, axes)]:
        axis.scatter(values[:, 0], values[:, 1], s=3.0, alpha=0.25 if method == "Target" else 0.32,
                     color=COLORS[method], edgecolors="none", rasterized=True)
        if method == "Target":
            title = "Target"
        else:
            row = lookup[method]
            title = DISPLAY[method] + f"\n$W_2$={row.W2:.3f}, MMD={row.MMD:.3f}"
        axis.set_title(title, fontsize=9.3,
                       fontweight="bold" if method in {"Target", HIGHLIGHT_METHOD} else "normal")
        axis.set_xlim(-5.2, 5.2); axis.set_ylim(-5.2, 5.2); axis.set_aspect("equal")
        axis.set_xticks([]); axis.set_yticks([])
    fig.tight_layout(w_pad=0.35)
    stem = figure_dir / f"checker_{deployment}_directloo_appended_regular"
    for suffix, kwargs in (("pdf", {}), ("png", {"dpi": 240})):
        fig.savefig(stem.with_suffix(f".{suffix}"), bbox_inches="tight", **kwargs)
        fig.savefig((PAPER_OUT / stem.name).with_suffix(f".{suffix}"), bbox_inches="tight", **kwargs)
    plt.close(fig)

    edges = np.linspace(-5.2, 5.2, 181)
    densities = {method: density(values, edges) for method, values in panels}
    target_density = densities["Target"]
    errors = {method: values - target_density for method, values in densities.items()}
    top_vmax = np.quantile(target_density[target_density > 0], 0.995)
    error_values = np.concatenate([np.abs(errors[method]).ravel() for method in PLOT_METHODS])
    error_vmax = np.quantile(error_values[error_values > 0], 0.992)
    norm = TwoSlopeNorm(vmin=-error_vmax, vcenter=0.0, vmax=error_vmax)
    contour_level = np.quantile(target_density[target_density > 0], 0.66)
    extent = [edges[0], edges[-1], edges[0], edges[-1]]
    fig, axes = plt.subplots(2, columns, figsize=(2.0 * columns, 4.45), sharex=True, sharey=True)
    for column, (method, _) in enumerate(panels):
        top = axes[0, column].imshow(densities[method], origin="lower", extent=extent,
                                     cmap="magma", vmin=0, vmax=top_vmax, interpolation="bilinear")
        axes[0, column].contour(target_density, levels=[contour_level], colors="white",
                                linewidths=0.65, origin="lower", extent=extent)
        if method == "Target":
            title = "Target"
        else:
            row = lookup[method]
            title = DISPLAY[method] + f"\n$W_2$={row.W2:.3f}, MMD={row.MMD:.3f}"
        axes[0, column].set_title(title, fontsize=9.3,
                                  fontweight="bold" if method in {"Target", HIGHLIGHT_METHOD} else "normal")
        bottom = axes[1, column].imshow(errors[method], origin="lower", extent=extent,
                                        cmap="RdBu_r", norm=norm, interpolation="bilinear")
        axes[1, column].contour(target_density, levels=[contour_level], colors="black",
                                linewidths=0.65, alpha=0.75, origin="lower", extent=extent)
        if method == "Target":
            axes[1, column].text(0.5, 0.5, "reference\n(zero error)",
                                 transform=axes[1, column].transAxes, ha="center", va="center",
                                 color="0.25", fontsize=9)
    axes[0, 0].set_ylabel("Terminal density")
    axes[1, 0].set_ylabel("Density error\n(method $-$ target)")
    for axis in axes.ravel():
        axis.set_xlim(-5.2, 5.2); axis.set_ylim(-5.2, 5.2)
        axis.set_xticks([]); axis.set_yticks([])
    fig.subplots_adjust(left=0.047, right=0.938, bottom=0.035, top=0.90, wspace=0.055, hspace=0.10)
    cax1 = fig.add_axes([0.947, 0.545, 0.008, 0.325])
    cb1 = fig.colorbar(top, cax=cax1); cb1.set_label("Probability mass"); cb1.set_ticks([])
    cax2 = fig.add_axes([0.947, 0.105, 0.008, 0.325])
    cb2 = fig.colorbar(bottom, cax=cax2); cb2.set_label("Missing  <---->  excess"); cb2.set_ticks([])
    stem = figure_dir / f"checker_{deployment}_directloo_appended_density_error"
    for suffix, kwargs in (("pdf", {}), ("png", {"dpi": 240})):
        fig.savefig(stem.with_suffix(f".{suffix}"), bbox_inches="tight", **kwargs)
        fig.savefig((PAPER_OUT / stem.name).with_suffix(f".{suffix}"), bbox_inches="tight", **kwargs)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "schedules").mkdir(exist_ok=True)
    (OUT / "step_diagnostics").mkdir(exist_ok=True)
    (OUT / "terminal_samples").mkdir(exist_ok=True)
    device = torch.device("cuda:1")
    models = load_models(device, str(ROOT / "2d_synthetic/PretrainedToyModels"), list(SCHEDULE_NAMES))
    base_problem = make_problem_fns(models, A_cond=1, B_cond=1)
    gamma, d_gamma = make_gamma_fns(30.0, 2.0, 1.0)
    problem = (*base_problem, d_gamma)

    schedule, fit_diagnostics, fit_rows = record_directloo_schedule(problem, gamma, device)
    torch.save(schedule, OUT / "schedules/directloo_schedule.pt")
    fit_diagnostics.to_csv(OUT / "step_diagnostics/directloo_reference.csv", index=False)
    fit_rows.to_csv(OUT / "directloo_fit.csv", index=False)

    target = np.load(SMC_SOURCE / "terminal_samples/target.npz")["samples"]
    metric_indices = np.load(SMC_SOURCE / "metric_indices.npy")
    new_rows = {}
    for deployment in ("proposal_only", "smc"):
        short = "proposal" if deployment == "proposal_only" else "smc"
        samples, diagnostics, row = deploy_directloo(
            problem, gamma, schedule, short, device, target, metric_indices
        )
        new_rows[short] = row
        diagnostics.to_csv(OUT / "step_diagnostics" / f"directloo_{short}.csv", index=False)
        np.savez_compressed(OUT / "terminal_samples" / f"directloo_{short}.npz", samples=samples)
        source, existing, arrays = load_existing(short)
        arrays["Frozen Direct LOO"] = samples
        combined = pd.concat([existing, pd.DataFrame([row])], ignore_index=True, sort=False)
        combined.to_csv(OUT / f"results_{short}.csv", index=False)
        make_figures(short, combined, arrays, target)

    caption = (
        "Checker terminal samples for the exact common-endpoint schedule "
        "default_linear / 1-t^2 / cos_t. Existing Target, Anchor, VCG, RCPT, ECG, "
        "and SVGD panels are copied unchanged from the archived paired seed-260841 "
        "runs. Only Direct LOO is newly fit and replayed, using the same N_fit=16, "
        "10,000-particle deployment, 200-step discretization, initial particles, "
        "stochastic streams, target cohort, and fixed 2,000-sample metric subset."
    )
    (OUT / "CAPTION.txt").write_text(caption + "\n")
    (OUT / "metadata.json").write_text(json.dumps({
        "existing_smc_source": str(SMC_SOURCE),
        "existing_proposal_source": str(PROPOSAL_SOURCE),
        "new_method_only": "Frozen Direct LOO",
        "schedule_combination": SCHEDULE_NAMES,
        "seed": SEED, "fit_particles": FIT_N, "deployment_particles": N,
        "metric_particles": len(metric_indices), "steps": STEPS,
        "existing_arms_rerun": False,
        "paired_initial_particles_and_rng": True,
        "directloo_results": new_rows,
    }, indent=2) + "\n")
    print(json.dumps(new_rows, indent=2))
    print(OUT)


if __name__ == "__main__":
    main()
