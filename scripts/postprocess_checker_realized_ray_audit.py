"""Add paired inference, runtime, and claim-facing summaries to the Checker audit."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy.stats import spearmanr


ORDER = ["anchor", "vcg", "direct_loo", "loo_ridge", "loo_pcr", "ray_oracle", "structured_rcpt"]
LABEL = {
    "anchor": "Anchor",
    "vcg": "VCG",
    "direct_loo": "Direct LOO (calibration ablation)",
    "loo_ridge": "LOO-selected ridge",
    "loo_pcr": "LOO-selected PCR",
    "ray_oracle": "Ray oracle (diagnostic)",
    "structured_rcpt": "Structured RCPT",
}


def bootstrap(values: np.ndarray, seed: int, reps: int = 20000):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(reps, len(values)))].mean(axis=1)
    return tuple(float(x) for x in np.quantile(draws, [.025, .975]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    root = args.results
    per_time = pd.read_csv(root / "per_time_results.csv")
    per_fit = pd.read_csv(root / "per_fit_results.csv")
    endpoint = pd.read_csv(root / "endpoint_results.csv")
    theorem = pd.read_csv(root / "theorem_expectation_audit.csv")

    comparisons = []
    for fit_n in sorted(per_fit.fit_n.unique()):
        pivot = per_fit[per_fit.fit_n == fit_n].pivot(index="seed", columns="method", values="risk_over_anchor")
        for left in ["direct_loo", "loo_ridge", "loo_pcr", "structured_rcpt"]:
            for right in ["anchor", "vcg", "direct_loo", "loo_ridge", "loo_pcr", "structured_rcpt"]:
                if left == right:
                    continue
                delta = (pivot[left] - pivot[right]).dropna().to_numpy(float)
                lo, hi = bootstrap(delta, 260926 + int(fit_n) + 19 * ORDER.index(left) + ORDER.index(right))
                comparisons.append({
                    "fit_n": fit_n, "left": left, "right": right,
                    "left_label": LABEL[left], "right_label": LABEL[right], "pairs": len(delta),
                    "mean_left_minus_right": float(delta.mean()), "median_left_minus_right": float(np.median(delta)),
                    "bootstrap95_low": lo, "bootstrap95_high": hi,
                    "left_wins": int((delta < -1e-12).sum()), "ties": int((np.abs(delta) <= 1e-12).sum()),
                    "left_loses": int((delta > 1e-12).sum()),
                })
    paired = pd.DataFrame(comparisons)
    paired.to_csv(root / "paired_risk_comparisons.csv", index=False)

    calibration_rows = []
    scalar = per_time[per_time.method == "structured_rcpt"]
    for fit_n, frame in scalar.groupby("fit_n"):
        seed_integrated = frame.groupby("seed").apply(
            lambda x: pd.Series({
                "S": float(np.sum(x.time_weight * x.S)), "q": float(np.sum(x.time_weight * x.q)),
                "P": float(np.sum(x.time_weight * x.P_hat)), "kappa": float(np.sum(x.time_weight * x.kappa)),
            }), include_groups=False
        )
        alpha_struct = per_time[(per_time.fit_n == fit_n) & (per_time.method == "structured_rcpt")]
        alpha_direct = per_time[(per_time.fit_n == fit_n) & (per_time.method == "direct_loo")]
        calibration_rows.append({
            "fit_n": fit_n,
            "seed_level_spearman_S_q": float(spearmanr(seed_integrated.S, seed_integrated.q).statistic),
            "seed_level_spearman_P_kappa": float(spearmanr(seed_integrated.P, seed_integrated.kappa).statistic),
            "cell_negative_kappa_fraction": float((frame.kappa < 0).mean()),
            "median_S_over_q": float(frame.S_over_q.median()),
            "median_P_minus_kappa": float((frame.P_hat - frame.kappa).median()),
            "structured_alpha_mae": float(np.mean(np.abs(alpha_struct.alpha - alpha_struct.alpha_oracle))),
            "direct_alpha_mae": float(np.mean(np.abs(alpha_direct.alpha - alpha_direct.alpha_oracle))),
        })
    calibration = pd.DataFrame(calibration_rows)
    calibration.to_csv(root / "calibration_summary.csv", index=False)

    runtime_rows = []
    for path in sorted((root / "schedules").glob("*.pt")):
        item = torch.load(path, map_location="cpu", weights_only=False)
        for method, seconds in item["selector_runtime_seconds"].items():
            runtime_rows.append({"stage":"selector","fit_n":item["fit_n"],"seed":item["seed"],"method":method,"seconds":seconds})
        runtime_rows.append({"stage":"fit_total","fit_n":item["fit_n"],"seed":item["seed"],"method":"common_fit_and_all_selectors","seconds":item["fit_runtime_seconds"]})
    for _, row in endpoint.iterrows():
        runtime_rows.append({"stage":f"deploy_{row.deployment}","fit_n":row.fit_n,"seed":row.seed,"method":row.method,"seconds":row.runtime_seconds})
    runtime = pd.DataFrame(runtime_rows)
    runtime.to_csv(root / "runtime.csv", index=False)

    manifest_rows = []
    for shard in (0, 1):
        path = root / f"reference_shard_{shard}.pt"
        item = torch.load(path, map_location="cpu", weights_only=False)
        manifest_rows.append({"stage": "reference", "fit_n": "", "seed": item["seed"], "deployment": "", "artifact": str(path), "status": "complete", "runtime_seconds": item["runtime_seconds"]})
    for path in sorted((root / "schedules").glob("fit_n*_seed*.pt")):
        item = torch.load(path, map_location="cpu", weights_only=False)
        manifest_rows.append({"stage": "fit", "fit_n": item["fit_n"], "seed": item["seed"], "deployment": "", "artifact": str(path), "status": "complete", "runtime_seconds": item["fit_runtime_seconds"]})
    for deployment in ("proposal", "smc"):
        for path in sorted((root / "endpoint").glob(f"{deployment}_n*_seed*.csv")):
            frame = pd.read_csv(path)
            manifest_rows.append({"stage": "deploy", "fit_n": int(frame.fit_n.iloc[0]), "seed": int(frame.seed.iloc[0]), "deployment": deployment, "artifact": str(path), "status": "complete_with_method_failures" if (frame.status != "complete").any() else "complete", "runtime_seconds": float(frame.runtime_seconds.sum())})
    pd.DataFrame(manifest_rows).to_csv(root / "RUN_MANIFEST.csv", index=False)

    missing = []
    for n in (8, 16, 32):
        for seed in range(10):
            for expected in [root / "schedules" / f"fit_n{n}_seed{seed}.pt", root / "per_time" / f"fit_n{n}_seed{seed}.csv", root / "endpoint" / f"proposal_n{n}_seed{seed}.csv", root / "endpoint" / f"smc_n{n}_seed{seed}.csv"]:
                if not expected.exists():
                    missing.append(str(expected))
    failure_lines = ["# Failures and exclusions", ""]
    failure_lines.append(f"- Missing planned scientific artifacts: {len(missing)}.")
    failure_lines.extend(f"  - `{path}`" for path in missing)
    failed_rows = endpoint[endpoint.status != "complete"] if "status" in endpoint else endpoint.iloc[0:0]
    failure_lines.append(f"- Endpoint rows marked non-complete: {len(failed_rows)}.")
    for (deployment, fit_n, method, status), count in failed_rows.groupby(["deployment", "fit_n", "method", "status"]).size().items():
        failure_lines.append(f"  - {deployment}, N={fit_n}, {LABEL[method]}: {count} ({status}).")
    failure_lines += [
        "- The first production batch launcher encoded literal `\\n` characters; argparse rejected the first command before any fit began. The initial slow foldwise runs were intentionally stopped before aggregation, moved from GPU to deterministic CPU float64 linear algebra, and all 30 fits were rerun from their predeclared seeds. Endpoint workers were later rebalanced; completed files were retained and interrupted in-memory cells wrote no output and were rerun.",
        "- Exact normalized intermediate Checker target quadrature is unavailable. Risks are explicitly reference-law risks from two independent corrected Anchor-SMC shards.",
        "- No semantic two-group split exists for this Checker dictionary, so fold-recomputed PCR is the prespecified fallback.",
        "- No molecular Experiment-2 extension was computed because archived molecular files lack the raw foldwise fitting matrices. The larger molecular design is prepared but unlaunched.",
    ]
    (root / "FAILURES_AND_EXCLUSIONS.md").write_text("\n".join(failure_lines) + "\n")

    key_pairs = paired[(paired.left == "structured_rcpt") & paired.right.isin(["direct_loo","loo_ridge","loo_pcr","vcg","anchor"])]
    endpoint_means = endpoint.groupby(["deployment","fit_n","method"])[["W2","MMD","TV"]].mean().reset_index()

    additions = ["", "## Paired scientific comparisons", ""]
    for _, row in key_pairs.iterrows():
        additions.append(
            f"- N={int(row.fit_n)}, Structured RCPT minus {LABEL[row.right]} risk/Anchor: "
            f"{row.mean_left_minus_right:+.4g} (paired bootstrap 95% CI [{row.bootstrap95_low:+.4g}, {row.bootstrap95_high:+.4g}]); "
            f"wins/ties/losses {int(row.left_wins)}/{int(row.ties)}/{int(row.left_loses)}."
        )
    additions += ["", "## Realized calibration answer", ""]
    for _, row in calibration.iterrows():
        additions.append(
            f"- N={int(row.fit_n)}: seed-level Spearman S--q {row.seed_level_spearman_S_q:.3f}; "
            f"P-hat--kappa {row.seed_level_spearman_P_kappa:.3f}; negative kappa {row.cell_negative_kappa_fraction:.1%}; "
            f"amplitude MAE to ray oracle {row.structured_alpha_mae:.3f} (Structured) versus {row.direct_alpha_mae:.3f} (Direct LOO)."
        )
    additions += [
        "",
        "The comparison directly answers the calibration question: S and P-hat are useful for choosing a realized amplitude only insofar as they track q and kappa on independent reference states. Negative kappa is especially diagnostic because any nonnegative penalty proxy cannot represent it pointwise.",
        "",
        "## Runtime and completeness",
        "",
        f"All {len(per_fit)} per-fit method records and {len(endpoint)} endpoint rows were aggregated. Mean selector and deployment costs are in `runtime.csv`; all planned failures or omissions are in `FAILURES_AND_EXCLUSIONS.md`.",
    ]
    report_path = root / "REPORT.md"
    report_base = report_path.read_text().split("\n## Paired scientific comparisons", 1)[0].rstrip()
    report_path.write_text(report_base + "\n" + "\n".join(additions) + "\n")

    claims = (root / "CLAIM_AUDIT.md").read_text().split("\n## Matched alternatives", 1)[0].rstrip() + "\n\n## Matched alternatives\n\n"
    for n in (8,16,32):
        frame = key_pairs[key_pairs.fit_n == n]
        best = frame.loc[frame.mean_left_minus_right.idxmax()] if len(frame) else None
        if best is not None:
            claims += f"- At N={n}, the largest Structured-minus-comparator risk difference is {best.mean_left_minus_right:+.4g} versus {LABEL[best.right]}; see the paired CI before describing it as decisive.\n"
    (root / "CLAIM_AUDIT.md").write_text(claims)

    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for method, marker in [("anchor", "o"), ("vcg", "^"), ("direct_loo", "D"), ("structured_rcpt", "s")]:
        frame = per_fit[per_fit.method == method].groupby("fit_n").integrated_ray_regret.agg(["mean", "sem"]).reset_index()
        ax.errorbar(frame.fit_n, frame["mean"], yerr=frame["sem"], marker=marker, capsize=3, label=LABEL[method])
    ax.set(xlabel="Fitting particles", ylabel="Integrated regret to ray oracle", yscale="log")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(root / "figures" / "ray_regret_by_fit_n.pdf")
    fig.savefig(root / "figures" / "ray_regret_by_fit_n.png", dpi=220)
    plt.close(fig)

    endpoint_pairs = []
    endpoint_rng = np.random.default_rng(260926)
    for (deployment, fit_n), frame in endpoint.groupby(["deployment", "fit_n"]):
        pivot = frame[frame.status == "complete"].pivot(index="seed", columns="method", values="W2")
        for other in ["anchor", "direct_loo", "loo_ridge", "loo_pcr"]:
            delta = (pivot["structured_rcpt"] - pivot[other]).dropna().to_numpy(float)
            draws = delta[endpoint_rng.integers(0, len(delta), size=(20000, len(delta)))].mean(axis=1)
            low, high = np.quantile(draws, [.025, .975])
            endpoint_pairs.append({
                "deployment": deployment, "fit_n": fit_n, "other": other, "pairs": len(delta),
                "mean_structured_minus_other_W2": float(delta.mean()),
                "bootstrap95_low": float(low), "bootstrap95_high": float(high),
                "structured_wins": int((delta < 0).sum()),
            })
    pd.DataFrame(endpoint_pairs).to_csv(root / "endpoint_paired_w2.csv", index=False)


if __name__ == "__main__":
    main()
