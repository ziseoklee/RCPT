"""Canonical five-method checker suite and finite-particle ablations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rcpt.correction import select_gate_step  # noqa: E402
from rcpt.methods import METHOD_REGISTRY  # noqa: E402
from rcpt.runio import RunRecord, RunWriter, canonical_run_dir  # noqa: E402

from ace_lib.ace_plus import simulate_ace_plus  # noqa: E402
from ace_lib.metrics.export import compute_sample_based_metrics  # noqa: E402
from ace_lib.sample_data import ground_truth_hcg  # noqa: E402
from ace_lib.utils import set_seed  # noqa: E402
from ace_plus_eval_script import load_models, make_gamma_fns, make_problem_fns  # noqa: E402


METHODS = ("anchor_smc", "vcg_smc", "rcpt_smc", "vcg_smc_gate", "rcpt_smc_gate")
PROPOSALS = ("anchor_proposal", "vcg_proposal", "rcpt_proposal")
ABLATIONS = {
    "fixed_alpha_025": ("fixed", 0.25, False), "fixed_alpha_050": ("fixed", 0.50, False),
    "fixed_alpha_075": ("fixed", 0.75, False), "hard_selector": ("hard_selector", None, False),
    "rcpt": ("rcpt", None, False), "gate_only": ("none", None, True), "rcpt_gate": ("rcpt", None, True),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/rcpt_main")
    parser.add_argument("--model-path", type=Path, default=ROOT / "2d_synthetic/PretrainedToyModels")
    parser.add_argument("--particle-counts", type=int, nargs="+", default=[8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--num-steps", type=int, default=200)
    parser.add_argument("--target-particles", type=int, default=1024)
    parser.add_argument("--pilot-particles", type=int, default=256)
    parser.add_argument("--pilot-steps", type=int, default=200)
    parser.add_argument("--gate-tolerance", type=float, default=0.4)
    parser.add_argument("--ess-threshold", type=float, default=0.7)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--rcpt-loo-method", choices=["deletion", "leverage"], default="deletion")
    parser.add_argument("--basis-degree", type=int, default=2)
    parser.add_argument("--lambda-clip", type=float)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--include-proposal-only", action="store_true")
    parser.add_argument(
        "--proposal-only",
        action="store_true",
        help="Run only Anchor/VCG/RCPT proposals with correction and resampling disabled.",
    )
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS),
        default=list(METHODS),
        help="Canonical corrected methods to run (defaults to all five).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse complete method/seed cells instead of overwriting them.",
    )
    parser.add_argument(
        "--skip-per-seed-figures",
        action="store_true",
        help="Do not render one diagnostic panel per seed.",
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def summarize_steps(steps):
    def integrate(key): return float(sum(float(row[key]) * float(row["dt"]) for row in steps))
    ess = [float(row["ess_after_increment"]) for row in steps]
    resampling = [row for row in steps if int(row["resampled"])]
    return {
        "integrated_anchor_residual": integrate("var_anchor"),
        "integrated_same_particle_residual": integrate("fit_var_selected"),
        "integrated_heldout_residual": integrate("holdout_var_selected") if all(np.isfinite(row["holdout_var_selected"]) for row in steps) else integrate("loo_residual"),
        "loo_residual": integrate("loo_residual"), "minimum_ess": min(ess),
        "resampling_count": len(resampling), "first_resampling_time": resampling[0]["t"] if resampling else None,
        "unique_ancestry_terminal": int(steps[-1]["unique_ancestors"]),
        "alpha_mean": float(np.mean([row["alpha"] for row in steps])),
        "H_hat_mean": float(np.mean([row["H_hat"] for row in steps])), "P_hat_mean": float(np.mean([row["P_hat"] for row in steps])),
        "effective_rank_mean": float(np.mean([row["effective_rank"] for row in steps])),
        "max_leverage": float(np.max([row["max_leverage"] for row in steps])),
        "coefficient_norm_mean": float(np.mean([row["lambda_norm"] for row in steps])),
        "condition_number_excess": float(sum((row["condition_number_selected"] - 1) * row["dt"] for row in steps)),
        "clipping_count": int(sum(row["clip_event"] for row in steps)), "fallback_count": int(sum(row["fallback_event"] for row in steps)),
        "active_correction_fraction": float(np.mean([row["correction_active"] for row in steps])),
    }


def systematic_terminal_resample(
    samples: torch.Tensor, weights: torch.Tensor, seed: int
) -> torch.Tensor:
    """Return an equally weighted terminal sample from a weighted SMC measure."""
    weights = weights.detach().cpu().reshape(-1).to(torch.float64)
    weights = weights / weights.sum().clamp_min(1e-15)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    offset = torch.rand((), generator=generator, dtype=torch.float64) / len(weights)
    positions = offset + torch.arange(len(weights), dtype=torch.float64) / len(weights)
    indices = torch.searchsorted(torch.cumsum(weights, dim=0), positions, right=False)
    return samples.detach().cpu()[indices.clamp_max(len(weights) - 1)]


def panel(rows, target, path, n, seed):
    fig, axes = plt.subplots(
        1,
        len(rows) + 1,
        figsize=(2.0 * (len(rows) + 1), 2.1),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes = axes[0]
    axes[0].scatter(target[:, 0], target[:, 1], s=3, alpha=.35, color="#222222"); axes[0].set_title("Target", fontsize=8)
    for ax, row in zip(axes[1:], rows):
        archive = np.load(row["sample_path"])
        samples = archive["resampled_samples"] if "resampled_samples" in archive else archive["samples"]
        spec = METHOD_REGISTRY[row["method_slug"]]
        ax.scatter(samples[:, 0], samples[:, 1], s=18, alpha=.8, color=spec.color); ax.set_title(spec.display_name, fontsize=8)
    for ax in axes:
        ax.set_xlim(-4.5, 4.5); ax.set_ylim(-4.5, 4.5); ax.set_aspect("equal"); ax.tick_params(labelsize=6)
    fig.suptitle(f"Checker, N={n}, seed={seed}", fontsize=9); fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight"); fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight"); plt.close(fig)


def main():
    args = parse_args()
    if args.proposal_only and args.include_proposal_only:
        raise ValueError("--proposal-only and --include-proposal-only are mutually exclusive.")
    if args.smoke:
        args.num_steps = min(args.num_steps, 8); args.pilot_steps = min(args.pilot_steps, 12)
        args.pilot_particles = min(args.pilot_particles, 32); args.target_particles = min(args.target_particles, 128)
    device = torch.device(args.device)
    models = load_models(device, str(args.model_path), ["cos_t", "ddpm_linear", "default_linear"])
    v_fn, s_fn, proj, emb, sigma, anchor = make_problem_fns(models, A_cond=1, B_cond=1)
    gamma, d_gamma = make_gamma_fns(30.0, 2.0, 1.0)
    # Match the established checker evaluation protocol: each evaluation seed
    # gets a deterministic, independent target sample shared by every method
    # and particle count.  The old code sampled one target before setting any
    # seed, so terminal metrics were not exactly reproducible.
    targets = {}
    for seed in args.seeds:
        set_seed(800_000 + seed)
        targets[seed] = ground_truth_hcg(args.target_particles, cond_A=1, cond_B=1)
    selected_methods = (
        list(PROPOSALS)
        if args.proposal_only
        else list(args.methods) + (list(PROPOSALS) if args.include_proposal_only else [])
    )
    gate_time = None
    if any(METHOD_REGISTRY[slug].correction_policy == "pilot_residual_gate" for slug in selected_methods):
        set_seed(271828); pilot_x = torch.randn(args.pilot_particles, 2, device=device)
        _, _, _, _, _, pilot_steps = simulate_ace_plus(
            x0=pilot_x, v_fn_list=v_fn, s_fn_list=s_fn, gamma_list=gamma, proj_list=proj, emb_list=emb,
            sigma_fn=sigma, v_anchor=anchor, d_gamma_list=d_gamma, n_steps=args.pilot_steps, device=device,
            resample=True, ess_threshold=args.ess_threshold, use_ace_plus=True, basis_degree=args.basis_degree,
            ridge=args.ridge, correction_mode="resample", progress=False, risk_controller="none",
        )
        variances = [row["var_selected"] for row in pilot_steps]
        pilot_gate_index = select_gate_step(variances, np.linspace(0, 1, len(variances) + 1), args.gate_tolerance)
        gate_time = pilot_gate_index / len(variances)
        pilot_dir = args.output_root / "checker" / "pilots"; pilot_dir.mkdir(parents=True, exist_ok=True)
        (pilot_dir / "gate.json").write_text(json.dumps({"gate_step": pilot_gate_index, "gate_time": gate_time, "tolerance": args.gate_tolerance, "variance": variances}, indent=2) + "\n")

    for n in args.particle_counts:
        for seed in args.seeds:
            target = targets[seed]
            methods = list(selected_methods)
            if args.ablation:
                methods += ["fixed_alpha_025", "fixed_alpha_050", "fixed_alpha_075", "hard_selector"]
            panel_rows = []
            for slug in methods:
                spec = METHOD_REGISTRY[slug]
                set_seed(seed); x0 = torch.randn(n, 2, device=device)
                correction_mode = "none" if spec.correction_policy == "none" else "resample"
                stop = gate_time if spec.correction_policy == "pilot_residual_gate" else None
                use_vcg = spec.proposal_engine == "vcg"
                risk = spec.risk_controller
                fixed_alpha = None
                if risk.startswith("fixed_"):
                    fixed_alpha = float(risk.split("_")[1]) / 100.0
                    risk = "fixed"
                run_dir = canonical_run_dir(args.output_root, "checker", slug, n, seed)
                record_path = run_dir / "run_record.json"
                metrics_path = run_dir / "metrics.json"
                sample_path = run_dir / "samples/terminal_samples.npz"
                if (
                    args.resume
                    and record_path.exists()
                    and metrics_path.exists()
                    and sample_path.exists()
                ):
                    existing_record = json.loads(record_path.read_text())
                    if existing_record.get("status") == "complete":
                        metrics = json.loads(metrics_path.read_text())
                        row = {
                            "method_slug": slug,
                            "sample_path": str(sample_path),
                            **metrics,
                        }
                        if slug in methods:
                            panel_rows.append(row)
                        print(f"Reused checker/{slug}/n_{n}/seed_{seed}")
                        continue
                record = RunRecord.create(task="checker", subtask="A1_B1", method_slug=slug, seed=seed,
                    particle_count=n, num_steps=args.num_steps, model="checker score networks", checkpoint=str(args.model_path),
                    device=str(device), dtype="float32", target_path="ACE checker path",
                    gate_tolerance=args.gate_tolerance if stop is not None else None,
                    gate_step=round(stop * args.num_steps) if stop is not None else None, ridge=args.ridge, coefficient_clip=args.lambda_clip)
                with RunWriter(run_dir, record, config=vars(args)) as writer:
                    samples, final_logw, _, _, _, steps = simulate_ace_plus(
                        x0=x0, v_fn_list=v_fn, s_fn_list=s_fn, gamma_list=gamma, proj_list=proj, emb_list=emb,
                        sigma_fn=sigma, v_anchor=anchor, d_gamma_list=d_gamma, n_steps=args.num_steps, device=device,
                        resample=correction_mode == "resample", ess_threshold=args.ess_threshold, use_ace_plus=use_vcg,
                        basis_degree=args.basis_degree, ridge=args.ridge, lambda_clip=args.lambda_clip,
                        correction_mode=correction_mode, correction_stop_time=stop, progress=False,
                        risk_controller=risk, fixed_alpha=fixed_alpha,
                        rcpt_loo_method=args.rcpt_loo_method)
                    for row in steps: writer.log_step(row)
                    metric_generator = torch.Generator().manual_seed(800_000 + seed)
                    target_indices = torch.randint(0, len(target), (len(samples),), generator=metric_generator)
                    metric_target = target[target_indices]
                    terminal_weights = torch.softmax(
                        final_logw.detach().cpu().reshape(-1), dim=0
                    )
                    metric_samples = systematic_terminal_resample(
                        samples, terminal_weights, seed=9_000_000 + seed
                    )
                    w1, w2, mmd, tv = compute_sample_based_metrics(
                        metric_target, metric_samples
                    )
                    metrics = {"w1": float(w1), "w2": float(w2), "mmd": float(mmd), "tv": float(tv), **summarize_steps(steps)}
                    metrics = {key: (None if isinstance(value, float) and not np.isfinite(value) else value) for key, value in metrics.items()}
                    writer.write_metrics(metrics)
                    terminal_weights_array = terminal_weights.numpy()
                    np.savez_compressed(
                        sample_path,
                        samples=samples.detach().cpu().numpy(),
                        weights=terminal_weights_array,
                        resampled_samples=metric_samples.numpy(),
                        target_seed=800_000 + seed,
                    )
                row = {"method_slug": slug, "sample_path": str(sample_path), **metrics}
                if slug in methods: panel_rows.append(row)
            if not args.skip_per_seed_figures:
                panel(panel_rows, target.numpy(), args.output_root / "checker/figures" / f"checker_n{n}_seed{seed}", n, seed)

    if args.ablation:
        commands = args.output_root / "checker/ablation_matrix.json"
        commands.write_text(json.dumps(ABLATIONS, indent=2) + "\n")
    print(f"Wrote checker runs under {args.output_root / 'checker'}")


if __name__ == "__main__": main()
