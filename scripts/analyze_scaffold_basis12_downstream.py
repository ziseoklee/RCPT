#!/usr/bin/env python3
"""Aggregate the frozen N=16 twelve-basis VCG/RCPT chemistry check."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, DataStructs


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "molecule" / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "molecule" / "src"))
from analyze_scaffold_pilot_deployment import (  # noqa: E402
    molecule_annotations,
    read_run_dir,
    summarize_rows,
)
from diffsbdd.constants import dataset_params  # noqa: E402
from evaluation.metrics.druglikeness import evaluate_druglikeness  # noqa: E402
from postprocessing import MoleculeBuilder  # noqa: E402
from postprocessing.topology import replace_mol_topology_by_fragment  # noqa: E402
from sampling.moe_layout import ATOM_TYPE_INDEX  # noqa: E402


ARMS = ("vcg", "rcpt")
SUMMARY_ARMS = ("anchor", "vcg", "rcpt")
METRICS = (
    ("validity", "Validity", "higher"),
    ("valid_scaffold_yield", "Valid-scaffold yield", "higher"),
    ("uniqueness_valid", "Uniqueness among valid", "higher"),
    ("diversity_valid", "Fingerprint diversity", "higher"),
    ("qed_mean_valid", "QED among valid", "higher"),
    ("sa_mean_valid", "SA among valid", "higher"),
    ("lipinski_mean_valid", "Lipinski among valid", "higher"),
    ("scaffold_retention_valid", "Scaffold retention among valid", "higher"),
    ("active_path_risk_ratio_to_anchor", "Active-path risk / Anchor", "lower"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def fingerprint_diversity(smiles: list[str]) -> float:
    molecules = [Chem.MolFromSmiles(value) for value in smiles if value]
    molecules = [molecule for molecule in molecules if molecule is not None]
    if len(molecules) < 2:
        return 0.0
    fingerprints = [Chem.RDKFingerprint(molecule) for molecule in molecules]
    distances: list[float] = []
    for index, fingerprint in enumerate(fingerprints):
        similarities = DataStructs.BulkTanimotoSimilarity(
            fingerprint, fingerprints[index + 1 :]
        )
        distances.extend(1.0 - float(value) for value in similarities)
    return mean(distances)


def active_path_risk(run_dir: Path, task: int) -> float:
    ratios: list[float] = []
    pattern = f"inference/{task}/trial_*_diagnostics/ace_plus_summary.json"
    for path in sorted(run_dir.glob(pattern)):
        payload = json.loads(path.read_text())
        anchor = float(payload["integrated_same_particle_var_anchor"])
        selected = float(payload["integrated_same_particle_var_selected"])
        if anchor <= 0 or not math.isfinite(anchor) or not math.isfinite(selected):
            raise ValueError(f"invalid active-path risk in {path}")
        ratios.append(selected / anchor)
    if not ratios:
        raise FileNotFoundError(f"no transport summaries below {run_dir}")
    return mean(ratios)


def read_arm(
    *, experiment_root: Path, data_root: Path, task: int, arm: str
) -> dict[str, object]:
    run_dir = read_run_dir(experiment_root / "deployment" / arm)
    status = json.loads((run_dir / "inference_status.json").read_text())
    if status.get("status") != "complete":
        raise RuntimeError(f"incomplete inference: {run_dir}")
    samples_path = run_dir / "evaluation" / "samples.csv"
    with samples_path.open(newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle) if int(row["task_id"]) == task
        ]
    if len(rows) != 16:
        raise ValueError(f"{task}/{arm} has {len(rows)} rows, expected 16")
    task_payload = torch.load(
        data_root / "processed" / f"{task}.pt", weights_only=False
    )
    scaffold = Chem.RemoveHs(task_payload["scaffold"])
    smiles, retained = molecule_annotations(rows, scaffold=scaffold)
    summary = summarize_rows(
        rows, smiles=smiles, scaffold_retained=retained
    )
    valid_smiles = [
        smiles[index]
        for index, row in enumerate(rows)
        if float(row.get("validity", 0.0)) > 0.5 and smiles[index]
    ]
    return {
        "task_id": task,
        "arm": arm,
        "run_dir": str(run_dir),
        **summary,
        "diversity_valid": fingerprint_diversity(valid_smiles),
        "active_path_risk_ratio_to_anchor": active_path_risk(run_dir, task),
    }


def read_saved_anchor(
    *, experiment_root: Path, data_root: Path, task: int
) -> dict[str, object]:
    """Decode the exact saved common-state Anchor terminal population."""
    run_dir = read_run_dir(experiment_root / "deployment" / "anchor")
    tensor_paths = sorted(
        run_dir.glob(
            f"inference/{task}/trial_*_diagnostics/terminal_particles.pt"
        )
    )
    if len(tensor_paths) != 1:
        raise ValueError(
            f"task {task} has {len(tensor_paths)} Anchor terminal tensors"
        )
    payload = torch.load(tensor_paths[0], weights_only=False)
    ligand_xh = payload["ligand_xh"]
    if tuple(ligand_xh.shape[:1]) != (16,):
        raise ValueError(
            f"task {task} Anchor tensor has shape {tuple(ligand_xh.shape)}"
        )
    task_payload = torch.load(
        data_root / "processed" / f"{task}.pt", weights_only=False
    )
    fragment = task_payload["scaffold"]
    atom_decoder = dataset_params["crossdock"]["atom_decoder"]
    fragment_types: list[int] = []
    for atom in fragment.GetAtoms():
        symbol = atom.GetSymbol()
        index = ATOM_TYPE_INDEX.get(symbol, ATOM_TYPE_INDEX["others"])
        if index >= len(atom_decoder):
            raise ValueError(
                f"task {task} scaffold atom {symbol!r} is unsupported by "
                "the saved CrossDocked molecule builder"
            )
        fragment_types.append(index)
    molecules = MoleculeBuilder.build_batch(
        xh=ligand_xh,
        dataset_info=dataset_params["crossdock"],
        fragment_atom_types=torch.tensor(fragment_types),
        x_dims=3,
        add_coords=True,
        add_hydrogens=False,
        sanitize=False,
        relax_iter=0,
        largest_frag=False,
    )
    replaced = []
    for molecule in molecules:
        if molecule is None:
            replaced.append(None)
            continue
        try:
            replaced.append(
                replace_mol_topology_by_fragment(
                    molecule,
                    fragment,
                    list(range(fragment.GetNumAtoms())),
                )
            )
        except Exception:
            replaced.append(None)

    metric_rows: list[dict[str, object]] = []
    smiles: list[str] = []
    retained: list[int] = []
    scaffold = Chem.RemoveHs(fragment)
    for molecule in replaced:
        metric_rows.append(evaluate_druglikeness(molecule))
        if molecule is None:
            smiles.append("")
            retained.append(0)
            continue
        candidate = copy.deepcopy(molecule)
        try:
            Chem.SanitizeMol(candidate)
            smiles.append(Chem.MolToSmiles(candidate, isomericSmiles=True))
            retained.append(int(candidate.HasSubstructMatch(scaffold)))
        except Exception:
            smiles.append("")
            retained.append(0)
    summary = summarize_rows(
        metric_rows, smiles=smiles, scaffold_retained=retained
    )
    valid_smiles = [
        smiles[index]
        for index, row in enumerate(metric_rows)
        if float(row["validity"]) > 0.5 and smiles[index]
    ]
    return {
        "task_id": task,
        "arm": "anchor",
        "run_dir": str(run_dir),
        **summary,
        "diversity_valid": fingerprint_diversity(valid_smiles),
        "active_path_risk_ratio_to_anchor": 1.0,
    }


def bootstrap_interval(values: list[float]) -> tuple[float, float]:
    finite = np.asarray([value for value in values if math.isfinite(value)])
    if not len(finite):
        return float("nan"), float("nan")
    generator = np.random.default_rng(20260820)
    draws = generator.choice(
        finite, size=(100_000, len(finite)), replace=True
    ).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("")
        return
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    data_root = PROJECT_ROOT / "molecule" / "data" / "crossdocked"
    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    missing: list[str] = []
    for task_root in sorted(source_root.glob("task_*")):
        try:
            task = int(task_root.name.removeprefix("task_"))
        except ValueError:
            continue
        experiment_root = task_root / "seed_271828" / "run"
        for arm in ARMS:
            try:
                rows.append(
                    read_arm(
                        experiment_root=experiment_root,
                        data_root=data_root,
                        task=task,
                        arm=arm,
                    )
                )
            except (FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
                missing.append(f"task={task} arm={arm}: {error}")

    paired_tasks = sorted(
        task
        for task in {int(row["task_id"]) for row in rows}
        if any(
            int(row["task_id"]) == task and row["arm"] == "vcg" for row in rows
        )
        and any(
            int(row["task_id"]) == task and row["arm"] == "rcpt" for row in rows
        )
    )
    rows = [row for row in rows if int(row["task_id"]) in paired_tasks]
    for task in paired_tasks:
        experiment_root = source_root / f"task_{task}" / "seed_271828" / "run"
        try:
            rows.append(
                read_saved_anchor(
                    experiment_root=experiment_root,
                    data_root=data_root,
                    task=task,
                )
            )
        except (FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
            missing.append(f"task={task} arm=anchor_posthoc: {error}")

    analysis = output_root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("no completed downstream arms")
    write_csv(analysis / "pocket_arm_metrics.csv", rows)
    (analysis / "missing_or_incomplete.txt").write_text(
        "\n".join(missing) + ("\n" if missing else "")
    )

    summaries: list[dict[str, object]] = []
    for arm in SUMMARY_ARMS:
        arm_rows = [row for row in rows if row["arm"] == arm]
        summary: dict[str, object] = {
            "arm": arm,
            "complete_pockets": len(arm_rows),
            "num_candidates": sum(int(row["num_candidates"]) for row in arm_rows),
        }
        for key, _, _ in METRICS:
            summary[key] = mean([float(row[key]) for row in arm_rows])
        summaries.append(summary)
    write_csv(analysis / "method_summary.csv", summaries)

    by_key = {
        (int(row["task_id"]), str(row["arm"])): row for row in rows
    }
    common = sorted(
        task
        for task in {int(row["task_id"]) for row in rows}
        if all((task, arm) in by_key for arm in SUMMARY_ARMS)
    )
    effects: list[dict[str, object]] = []
    comparisons = (
        ("rcpt_minus_vcg", "rcpt", "vcg"),
        ("rcpt_minus_anchor", "rcpt", "anchor"),
        ("vcg_minus_anchor", "vcg", "anchor"),
    )
    for comparison, left, right in comparisons:
        for key, label, direction in METRICS:
            deltas = [
                float(by_key[(task, left)][key])
                - float(by_key[(task, right)][key])
                for task in common
            ]
            finite_deltas = [value for value in deltas if math.isfinite(value)]
            low, high = bootstrap_interval(finite_deltas)
            effects.append(
                {
                    "comparison": comparison,
                    "metric": key,
                    "label": label,
                    "favorable_direction": direction,
                    "paired_pockets": len(finite_deltas),
                    "mean_difference": mean(finite_deltas),
                    "bootstrap95_low": low,
                    "bootstrap95_high": high,
                    "positive": sum(value > 0 for value in finite_deltas),
                    "ties": sum(value == 0 for value in finite_deltas),
                    "negative": sum(value < 0 for value in finite_deltas),
                }
            )
    write_csv(analysis / "paired_effects.csv", effects)

    summary_by_arm = {str(row["arm"]): row for row in summaries}
    lines = [
        "# Twelve-field scaffold downstream check",
        "",
        f"Status: **{'complete' if len(common) == 76 else 'interim'}** "
        f"({len(common)}/76 paired pockets; {len(missing)} missing arm records).",
        "",
        "| Method | Validity | Valid scaffold | Unique valid | Diversity | QED | SA | Risk / Anchor |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label in (
        ("anchor", "Anchor"),
        ("vcg", "12-field VCG"),
        ("rcpt", "12-field RCPT"),
    ):
        row = summary_by_arm.get(arm, {})
        lines.append(
            f"| {label} | {float(row.get('validity', float('nan'))):.4f} | "
            f"{float(row.get('valid_scaffold_yield', float('nan'))):.4f} | "
            f"{float(row.get('uniqueness_valid', float('nan'))):.4f} | "
            f"{float(row.get('diversity_valid', float('nan'))):.4f} | "
            f"{float(row.get('qed_mean_valid', float('nan'))):.4f} | "
            f"{float(row.get('sa_mean_valid', float('nan'))):.4f} | "
            f"{float(row.get('active_path_risk_ratio_to_anchor', float('nan'))):.4f} |"
        )
    for comparison, left, right in comparisons:
        lines.extend(
            [
                "",
                f"## Paired {left.upper()} minus {right.upper()} effects",
                "",
            ]
        )
        for effect in effects:
            if effect["comparison"] != comparison:
                continue
            lines.append(
                f"- {effect['label']}: {float(effect['mean_difference']):+.4f}, "
                f"bootstrap 95% [{float(effect['bootstrap95_low']):+.4f}, "
                f"{float(effect['bootstrap95_high']):+.4f}]; directions "
                f"+/0/− = {effect['positive']}/{effect['ties']}/"
                f"{effect['negative']}."
            )
    lines.extend(
        [
            "",
            "These are active-path terminal-distribution results. They answer a "
            "different question from the common-state risk audit, and docking is "
            "not included in this first stage.",
            "",
        ]
    )
    report = "\n".join(lines)
    (analysis / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
