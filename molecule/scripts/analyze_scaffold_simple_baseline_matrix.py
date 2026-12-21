#!/usr/bin/env python3
"""Aggregate a paired scaffold simple-baseline matrix across pockets and seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

from analyze_scaffold_pilot_deployment import (
    molecule_annotations,
    read_run_dir,
    summarize_rows,
)


CONFIG_TO_METHOD = {
    "alpha025": "fixed_alpha_025",
    "alpha050": "fixed_alpha_050",
    "alpha075": "fixed_alpha_075",
    "ridge1e3": "ridge_1e3",
    "ridge1e2": "ridge_1e2",
    "rank2": "rank_2",
    "ema09": "ema_09",
    "clip025": "norm_clip_025",
}
DISPLAY = {
    "anchor": "Anchor",
    "vcg": "VCG",
    "rcpt": "Stabilized RCPT-Select",
    "fixed_alpha_025": r"Fixed $\alpha=0.25$",
    "fixed_alpha_050": r"Fixed $\alpha=0.50$",
    "fixed_alpha_075": r"Fixed $\alpha=0.75$",
    "ridge_1e3": r"Ridge $\rho=10^{-3}$",
    "ridge_1e2": r"Ridge $\rho=10^{-2}$",
    "rank_2": "Rank-2 VCG",
    "ema_09": r"VCG + EMA $\beta=0.9$",
    "norm_clip_025": r"VCG + norm cap $0.25$",
}
METRICS = (
    "validity",
    "valid_scaffold_yield",
    "valid_scaffold_affinity_improved_yield",
    "unique_useful_yield",
    "qed_mean_valid",
    "sa_mean_valid",
    "qvina_best_valid",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument(
        "--data-root", type=Path, default=Path("data/crossdocked")
    )
    return parser.parse_args()


def read_evaluated_arm(
    *,
    root: Path,
    task_id: int,
    source_arm: str,
    method: str,
    data_root: Path,
    replicate: str,
) -> dict[str, object]:
    run_dir = read_run_dir(root / "deployment" / source_arm)
    inference = json.loads((run_dir / "inference_status.json").read_text())
    if inference.get("status") != "complete":
        raise RuntimeError(f"Incomplete inference: {run_dir}")
    with (run_dir / "evaluation" / "samples.csv").open(newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if int(row["task_id"]) == task_id
        ]
    if not rows:
        raise RuntimeError(f"No evaluated task-{task_id} samples in {run_dir}")
    task = torch.load(
        data_root / "processed" / f"{task_id}.pt", weights_only=False
    )
    scaffold = Chem.RemoveHs(task["scaffold"])
    smiles, retained = molecule_annotations(
        rows, scaffold=scaffold
    )
    summary = summarize_rows(
        rows, smiles=smiles, scaffold_retained=retained
    )

    risk_ratios: list[float] = []
    for path in sorted(
        run_dir.glob(
            f"inference/{task_id}/trial_*_diagnostics/ace_plus_summary.json"
        )
    ):
        payload = json.loads(path.read_text())
        anchor = float(payload["integrated_same_particle_var_anchor"])
        active = float(payload["integrated_same_particle_var_selected"])
        risk_ratios.append(active / max(anchor, 1e-12))
    runtime = json.loads((run_dir / "runtime_profile_summary.json").read_text())
    return {
        "task_id": task_id,
        "replicate": replicate,
        "method": method,
        "display_name": DISPLAY[method],
        "run_dir": str(run_dir),
        **summary,
        "active_path_risk_ratio_to_anchor": (
            float(np.mean(risk_ratios)) if risk_ratios else float("nan")
        ),
        "mean_sampling_seconds": float(runtime["mean_sampling_seconds"]),
    }


def main() -> None:
    args = parse_args()
    study_root = args.study_root.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    rows: list[dict[str, object]] = []
    missing: list[str] = []

    for task_root in sorted(study_root.glob("task_*")):
        try:
            task_id = int(task_root.name.removeprefix("task_"))
        except ValueError:
            continue
        for seed_root in sorted(task_root.glob("seed_*")):
            replicate = seed_root.name.removeprefix("seed_")
            base = seed_root / "config_base"
            for source_arm in ("anchor", "vcg", "rcpt"):
                try:
                    rows.append(
                        read_evaluated_arm(
                            root=base,
                            task_id=task_id,
                            source_arm=source_arm,
                            method=source_arm,
                            data_root=data_root,
                            replicate=replicate,
                        )
                    )
                except (FileNotFoundError, RuntimeError) as error:
                    missing.append(f"{base}:{source_arm}: {error}")
            for config, method in CONFIG_TO_METHOD.items():
                config_root = seed_root / f"config_{config}"
                if not config_root.exists():
                    continue
                try:
                    rows.append(
                        read_evaluated_arm(
                            root=config_root,
                            task_id=task_id,
                            source_arm="vcg",
                            method=method,
                            data_root=data_root,
                            replicate=replicate,
                        )
                    )
                except (FileNotFoundError, RuntimeError) as error:
                    missing.append(f"{config_root}:vcg: {error}")

    if not rows:
        raise RuntimeError(f"No completed baseline rows found below {study_root}")
    raw = pd.DataFrame(rows)
    analysis = study_root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    raw.to_csv(analysis / "simple_baseline_raw.csv", index=False)

    summary_rows: list[dict[str, object]] = []
    for method, frame in raw.groupby("method", sort=False):
        row: dict[str, object] = {
            "method": method,
            "display_name": DISPLAY.get(method, method),
            "num_pocket_seed_units": len(frame),
            "num_pockets": frame["task_id"].nunique(),
            "num_candidates": int(frame["num_candidates"].sum()),
        }
        for metric in (*METRICS, "active_path_risk_ratio_to_anchor"):
            values = pd.to_numeric(frame[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_median"] = float(values.median())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(analysis / "simple_baseline_summary.csv", index=False)

    effects: list[dict[str, object]] = []
    keys = ["task_id", "replicate"]
    rcpt = raw[raw["method"] == "rcpt"].set_index(keys)
    for method in raw["method"].drop_duplicates():
        if method == "rcpt":
            continue
        baseline = raw[raw["method"] == method].set_index(keys)
        common = rcpt.index.intersection(baseline.index)
        for metric in (*METRICS, "active_path_risk_ratio_to_anchor"):
            delta = (
                pd.to_numeric(rcpt.loc[common, metric], errors="coerce")
                - pd.to_numeric(baseline.loc[common, metric], errors="coerce")
            ).dropna()
            effects.append(
                {
                    "comparison": f"rcpt_minus_{method}",
                    "metric": metric,
                    "num_paired_units": len(delta),
                    "mean_paired_delta": (
                        float(delta.mean()) if len(delta) else float("nan")
                    ),
                    "median_paired_delta": (
                        float(delta.median()) if len(delta) else float("nan")
                    ),
                    "positive": int((delta > 0).sum()),
                    "zero": int((delta == 0).sum()),
                    "negative": int((delta < 0).sum()),
                }
            )
    pd.DataFrame(effects).to_csv(
        analysis / "simple_baseline_paired_effects.csv", index=False
    )
    (analysis / "missing_or_incomplete.txt").write_text(
        "\n".join(missing) + ("\n" if missing else "")
    )

    lines = [
        "# Scaffold simple-baseline comparison",
        "",
        f"- Completed pocket–seed rows: `{raw[keys].drop_duplicates().shape[0]}`",
        f"- Pockets: `{raw['task_id'].nunique()}`",
        f"- Missing/incomplete arm records: `{len(missing)}`",
        "- Each baseline is fixed before its independent deployment. No deployment "
        "metric is used to tune its hyperparameter.",
        "",
        "| Method | Units | Risk / Anchor ↓ | Valid ↑ | Scaffold ↑ | Useful ↑ | Unique useful ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['display_name']} | {row['num_pocket_seed_units']} | "
            f"{row['active_path_risk_ratio_to_anchor_mean']:.3f} | "
            f"{row['validity_mean']:.3f} | "
            f"{row['valid_scaffold_yield_mean']:.3f} | "
            f"{row['valid_scaffold_affinity_improved_yield_mean']:.3f} | "
            f"{row['unique_useful_yield_mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            "The active-path risk ratios are measured on each method's own "
            "deployment trajectory. They are not a same-state counterfactual "
            "comparison; use them together with the paired end-to-end metrics.",
            "",
        ]
    )
    (analysis / "report.md").write_text("\n".join(lines))
    print(f"wrote {analysis / 'report.md'}")
    print(f"wrote {analysis / 'simple_baseline_raw.csv'}")
    print(f"wrote {analysis / 'simple_baseline_summary.csv'}")
    print(f"wrote {analysis / 'simple_baseline_paired_effects.csv'}")


if __name__ == "__main__":
    main()
