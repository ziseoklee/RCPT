"""Run ACE vs ACE+ on the 2D synthetic HCG experiment.

Usage examples:

  python ace_plus_eval_script.py --device cuda --bs 10000 --n_steps 1000 --seeds 0 1 2 3 4 \
      --bump 30 --ramp 2 --basis_degree 2 --ridge 1e-4

For a quick sanity run after checkpoints exist:

  python ace_plus_eval_script.py --device cuda --bs 2000 --n_steps 200 --seeds 0 \
      --bump 30 --ramp 2 --skip_metrics

This script expects the original 2D synthetic PretrainedToyModels directory.
Create it first with:

  python ace_lib/train_toy_models.py
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ace_lib.ace_plus import simulate_ace_plus
from ace_lib.interpolant import MLPInstFlexible
from ace_lib.metrics.export import compute_sample_based_metrics
from ace_lib.sample_data import ground_truth_hcg, plot_diagnostics
from ace_lib.utils import get_experiment_dir, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ACE+ per-step g_t minimization experiment")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bs", type=int, default=10000)
    p.add_argument("--n_steps", type=int, default=1000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--ess_threshold", type=float, default=0.7)
    p.add_argument("--bump", type=float, default=30.0)
    p.add_argument("--ramp", type=float, default=2.0)
    p.add_argument("--weight", type=float, default=1.0)
    p.add_argument("--basis_degree", type=int, default=2, help="Polynomial ACE+ vector-field basis degree. 1=affine, 2=quadratic.")
    p.add_argument("--ridge", type=float, default=1e-4)
    p.add_argument("--lambda_clip", type=float, default=None)
    p.add_argument(
        "--fit_fraction",
        type=float,
        default=1.0,
        help="Fraction of particles used to fit each proposal coefficient; the remainder is held out.",
    )
    p.add_argument("--split_seed", type=int, default=1729)
    p.add_argument("--model_path", default="PretrainedToyModels")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--skip_metrics", action="store_true", help="Skip W1/W2/MMD/TV sample metrics for faster smoke tests.")
    p.add_argument("--no_plots", action="store_true")
    return p.parse_args()


def require_checkpoints(model_path: str, schedule_combination: List[str]) -> None:
    required = [
        f"u_model1_X_given_A_alpha={schedule_combination[0]}.pth",
        f"s_model1_X_given_A_alpha={schedule_combination[0]}.pth",
        f"u_model2_XY_given_B_alpha={schedule_combination[1]}.pth",
        f"s_model2_XY_given_B_alpha={schedule_combination[1]}.pth",
        f"u_model3_X_alpha={schedule_combination[2]}.pth",
        f"s_model3_X_alpha={schedule_combination[2]}.pth",
    ]
    missing = [f for f in required if not Path(model_path, f).exists()]
    if missing:
        msg = "Missing pretrained checkpoints under %s:\n  %s\nRun: python ace_lib/train_toy_models.py" % (
            model_path, "\n  ".join(missing)
        )
        raise FileNotFoundError(msg)


def load_models(device: torch.device, model_path: str, schedule_combination: List[str]):
    require_checkpoints(model_path, schedule_combination)
    u_model1 = MLPInstFlexible(z_dim=1, cond_dim=1, width=256, depth=4, output_dim=1).to(device)
    s_model1 = MLPInstFlexible(z_dim=1, cond_dim=1, width=256, depth=4, output_dim=1).to(device)
    u_model2 = MLPInstFlexible(z_dim=2, cond_dim=1, width=256, depth=4, output_dim=2).to(device)
    s_model2 = MLPInstFlexible(z_dim=2, cond_dim=1, width=256, depth=4, output_dim=2).to(device)
    u_model3 = MLPInstFlexible(z_dim=1, cond_dim=0, width=256, depth=4, output_dim=1).to(device)
    s_model3 = MLPInstFlexible(z_dim=1, cond_dim=0, width=256, depth=4, output_dim=1).to(device)

    ckpts = [
        (u_model1, f"u_model1_X_given_A_alpha={schedule_combination[0]}.pth"),
        (s_model1, f"s_model1_X_given_A_alpha={schedule_combination[0]}.pth"),
        (u_model2, f"u_model2_XY_given_B_alpha={schedule_combination[1]}.pth"),
        (s_model2, f"s_model2_XY_given_B_alpha={schedule_combination[1]}.pth"),
        (u_model3, f"u_model3_X_alpha={schedule_combination[2]}.pth"),
        (s_model3, f"s_model3_X_alpha={schedule_combination[2]}.pth"),
    ]
    for model, filename in ckpts:
        model.load_state_dict(torch.load(Path(model_path, filename), map_location=device))
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
    return u_model1, s_model1, u_model2, s_model2, u_model3, s_model3


def make_problem_fns(models, A_cond: int, B_cond: int):
    u_model1, s_model1, u_model2, s_model2, u_model3, s_model3 = models

    def v1_fn(x, t, A): return u_model1(x, t, A)
    def s1_fn(x, t, A): return s_model1(x, t, A)
    def v2_fn(z, t, B): return u_model2(z, t, B)
    def s2_fn(z, t, B): return s_model2(z, t, B)
    def v3_fn(x, t): return u_model3(x, t)
    def s3_fn(x, t): return s_model3(x, t)
    def sigma_fn(t): return 0.5 * torch.ones_like(t)

    v_fn_list = [
        lambda x, t: v1_fn(x[:, :1], t, torch.full((x.size(0), 1), A_cond, device=x.device)),
        lambda x, t: v2_fn(x, t, torch.full((x.size(0), 1), B_cond, device=x.device)),
        lambda x, t: v3_fn(x[:, :1], t),
    ]
    s_fn_list = [
        lambda x, t: s1_fn(x[:, :1], t, torch.full((x.size(0), 1), A_cond, device=x.device)),
        lambda x, t: s2_fn(x, t, torch.full((x.size(0), 1), B_cond, device=x.device)),
        lambda x, t: s3_fn(x[:, :1], t),
    ]
    proj_list = [
        lambda z: z[:, :1],
        lambda z: z,
        lambda z: z[:, :1],
    ]
    emb_list = [
        lambda x: torch.cat([x, torch.zeros(x.size(0), 1, device=x.device)], dim=1),
        lambda z: z,
        lambda x: torch.cat([x, torch.zeros(x.size(0), 1, device=x.device)], dim=1),
    ]
    v_anchor = lambda z, t: v2_fn(z, t, torch.full((z.size(0), 1), B_cond, device=z.device))
    return v_fn_list, s_fn_list, proj_list, emb_list, sigma_fn, v_anchor


def make_gamma_fns(bump: float, ramp: float, weight: float):
    gamma_list = [
        lambda t: torch.ones_like(t) + bump * t * (1.0 - t) + ramp * t,
        lambda t: torch.ones_like(t) * weight,
        lambda t: -torch.ones_like(t) * weight,
    ]
    d_gamma_list = [
        lambda t: torch.zeros_like(t) + bump * (1.0 - 2.0 * t) + ramp,
        lambda t: torch.zeros_like(t),
        lambda t: torch.zeros_like(t),
    ]
    return gamma_list, d_gamma_list


def summarize_diagnostics(diag: List[Dict[str, float]], dt: float) -> Dict[str, float]:
    df = pd.DataFrame(diag)
    if df.empty:
        return {}
    has_holdout = int(df["holdout_n"].iloc[0]) > 0
    step_sizes = df["dt"] if "dt" in df else pd.Series(dt, index=df.index)
    # Discrete-time estimates of the local objective and its floor.
    return {
        "J_anchor": float((df["var_anchor"] * step_sizes).sum()),
        "J_selected": float((df["var_selected"] * step_sizes).sum()),
        "J_floor": float((df["floor"] * step_sizes).sum()),
        "J_fit_selected": float((df["fit_var_selected"] * step_sizes).sum()),
        "J_holdout_anchor": float((df["holdout_var_anchor"] * step_sizes).sum()) if has_holdout else np.nan,
        "J_holdout_selected": float((df["holdout_var_selected"] * step_sizes).sum()) if has_holdout else np.nan,
        "mean_R2": float(df["r2"].mean()),
        "median_R2": float(df["r2"].median()),
        "mean_var_reduction_frac": float(1.0 - df["var_selected"].sum() / max(df["var_anchor"].sum(), 1e-12)),
        "mean_floor_frac_of_anchor": float(df["floor"].sum() / max(df["var_anchor"].sum(), 1e-12)),
        "mean_lambda_norm": float(df["lambda_norm"].mean()),
        "max_lambda_norm": float(df["lambda_norm"].max()),
        "mean_effective_rank": float(df["effective_rank"].mean()),
        "mean_matrix_rank": float(df["matrix_rank"].mean()),
        "fit_n": int(df["fit_n"].iloc[0]),
        "holdout_n": int(df["holdout_n"].iloc[0]),
        "min_ess": float(df["ess_after_increment"].min()),
        "mean_ess": float(df["ess_after_increment"].mean()),
    }


def plot_method_comparison(result_df: pd.DataFrame, out_dir: str) -> None:
    plt.figure(figsize=(7, 4))
    grouped = result_df.groupby("Method")["n_resamples"].agg(["mean", "std"])
    grouped["mean"].plot(kind="bar", yerr=grouped["std"], capsize=4)
    plt.ylabel("resampling steps")
    plt.title("ACE vs ACE+: resampling count")
    plt.tight_layout()
    plt.savefig(Path(out_dir, "resampling_count_comparison.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4))
    grouped = result_df.groupby("Method")[["J_anchor", "J_selected", "J_floor"]].mean()
    grouped.plot(kind="bar")
    plt.ylabel("integrated empirical Var(g_t)")
    plt.title("Empirical lower-bound diagnostics")
    plt.tight_layout()
    plt.savefig(Path(out_dir, "variance_floor_comparison.png"), dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    set_seed(0)

    schedule_combination = ["cos_t", "ddpm_linear", "default_linear"]
    out_dir = args.out_dir or get_experiment_dir(
        f"ace_plus_runs_{datetime.now().strftime('%Y%m%d')}",
        f"bump{args.bump}_ramp{args.ramp}_{datetime.now().strftime('%H%M%S')}",
    )
    os.makedirs(out_dir, exist_ok=True)
    print("device:", device)
    print("output directory:", out_dir)

    models = load_models(device, args.model_path, schedule_combination)
    v_fn_list, s_fn_list, proj_list, emb_list, sigma_fn, v_anchor = make_problem_fns(models, A_cond=1, B_cond=1)
    gamma_list, d_gamma_list = make_gamma_fns(args.bump, args.ramp, args.weight)

    with open(Path(out_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"schedule_combination": schedule_combination}, f, indent=2)

    all_results = []
    dt = 1.0 / args.n_steps

    for seed in tqdm(args.seeds, desc="seeds"):
        for method_name, use_plus in [("ACE", False), ("ACE+", True)]:
            set_seed(seed)
            x0 = torch.randn(args.bs, 2, device=device)
            samples, logw_final, logw_history, sample_history, resample_history, diagnostics = simulate_ace_plus(
                x0=x0,
                v_fn_list=v_fn_list,
                s_fn_list=s_fn_list,
                proj_list=proj_list,
                emb_list=emb_list,
                sigma_fn=sigma_fn,
                v_anchor=v_anchor,
                gamma_list=gamma_list,
                d_gamma_list=d_gamma_list,
                t0=0.0,
                t1=1.0,
                n_steps=args.n_steps,
                device=device,
                ess_threshold=args.ess_threshold,
                resample=True,
                use_ace_plus=use_plus,
                basis_degree=args.basis_degree,
                ridge=args.ridge,
                lambda_clip=args.lambda_clip,
                collect_diagnostics=True,
                progress=True,
                fit_fraction=args.fit_fraction,
                split_seed=args.split_seed + seed,
            )
            diag_df = pd.DataFrame(diagnostics)
            diag_path = Path(out_dir, f"diagnostics_{method_name}_seed{seed}.csv")
            diag_df.to_csv(diag_path, index=False)
            summary = summarize_diagnostics(diagnostics, dt=dt)

            samples_cpu = samples.detach().cpu()
            metrics = {"W1": np.nan, "W2": np.nan, "MMD": np.nan, "TV": np.nan}
            if not args.skip_metrics:
                samples_gt = ground_truth_hcg(args.bs, cond_A=1, cond_B=1)
                w1, w2, mmd_rbf, total_var = compute_sample_based_metrics(samples_gt, samples_cpu)
                metrics = {"W1": w1, "W2": w2, "MMD": mmd_rbf, "TV": total_var}

            if not args.no_plots:
                plot_diagnostics(
                    samples_cpu.numpy(),
                    logw_final.detach().cpu(),
                    logw_history,
                    save_name=str(Path(out_dir, f"{method_name}_seed{seed}")),
                )
                plt.close("all")

            all_results.append({
                "Method": method_name,
                "seed": seed,
                "Bump": args.bump,
                "Ramp": args.ramp,
                "weight": args.weight,
                "basis_degree": args.basis_degree,
                "ridge": args.ridge,
                "n_resamples": len(resample_history),
                "resample_steps": " ".join(map(str, resample_history)),
                **summary,
                **metrics,
            })
            pd.DataFrame(all_results).to_csv(Path(out_dir, "ace_plus_results.csv"), index=False)
            print(pd.DataFrame(all_results).tail(1).T)

    result_df = pd.DataFrame(all_results)
    result_df.to_csv(Path(out_dir, "ace_plus_results.csv"), index=False)
    summary_df = result_df.groupby("Method").agg({
        "n_resamples": ["mean", "std"],
        "J_anchor": ["mean", "std"],
        "J_selected": ["mean", "std"],
        "J_floor": ["mean", "std"],
        "mean_R2": ["mean", "std"],
        "min_ess": ["mean", "std"],
        "W1": ["mean", "std"],
        "W2": ["mean", "std"],
        "MMD": ["mean", "std"],
        "TV": ["mean", "std"],
    }).reset_index()
    summary_df.to_csv(Path(out_dir, "ace_plus_summary_by_method.csv"), index=False)
    if not args.no_plots:
        plot_method_comparison(result_df, out_dir)
    print("\nSaved:")
    print(" ", Path(out_dir, "ace_plus_results.csv"))
    print(" ", Path(out_dir, "ace_plus_summary_by_method.csv"))
    print("Per-step lower-bound diagnostics are in diagnostics_ACE*_seed*.csv")


if __name__ == "__main__":
    main()
