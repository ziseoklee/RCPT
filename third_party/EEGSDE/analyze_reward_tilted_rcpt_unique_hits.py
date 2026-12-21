"""Compute duplicate-penalized unique molecular hit yield for the paper benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student_t, ttest_1samp

from analyze_reward_tilted_rcpt_multi import METHODS


LABELS = {
    "anchor_proposal": "Anchor",
    "vcg_proposal": "VCG",
    "rcpt_proposal": "RCPT",
}
COHORTS = {
    "primary8": tuple(range(271828, 271836)),
}
AGGREGATE_METRICS = (
    "unique_valid_count",
    "unique_valid_yield",
    "original_rdkit_unique_count",
    "canonical_identity_merge_count",
    "unique_target_hit_count",
    "unique_hit_yield",
    "unique_identity_mae",
    "sample_level_mae_valid",
    "sample_level_mae_all_unweighted",
    "original_weighted_sample_mae",
)


def summarize(values):
    values = [float(value) for value in values]
    n = len(values)
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    half_width = student_t.ppf(0.975, n - 1) * se if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
        "values": values,
    }


def property_mads(summary, method):
    records = summary["methods"][method]["target_metrics"]["per_property"]
    mads = []
    for property_name in ("alpha", "gap"):
        record = records[property_name]
        standardized = float(record["evaluator_standardized_mae"])
        physical = float(record["evaluator_physical_mae"])
        if standardized <= 0:
            raise ValueError(f"cannot recover {property_name} MAD from zero MAE")
        mads.append(physical / standardized)
    return np.asarray(mads, dtype=np.float64)


def canonical_isomeric_smiles(samples, dataset_info):
    from rdkit import Chem
    from qm9.rdkit_functions import build_molecule, mol2smiles

    identities = []
    for index in range(len(samples["positions"])):
        n_nodes = int(samples["node_mask"][index].sum().item())
        positions = samples["positions"][index, :n_nodes]
        atom_types = samples["one_hot"][index, :n_nodes].argmax(dim=1)
        molecule = build_molecule(positions, atom_types, dataset_info)
        smiles = mol2smiles(molecule)
        if smiles is None:
            identities.append(None)
            continue
        fragments = Chem.rdmolops.GetMolFrags(molecule, asMols=True)
        largest = max(fragments, default=molecule, key=lambda mol: mol.GetNumAtoms())
        smiles = mol2smiles(largest)
        if smiles is None:
            identities.append(None)
            continue
        canonical_molecule = Chem.MolFromSmiles(smiles)
        if canonical_molecule is None:
            identities.append(None)
            continue
        identities.append(
            Chem.MolToSmiles(
                canonical_molecule,
                canonical=True,
                isomericSmiles=True,
            )
        )
    return identities


def load_dataset_info(first_summary):
    from configs.datasets_config import get_dataset_info

    args_path = Path(first_summary["config"]["args_generators_path"])
    if not args_path.is_absolute():
        args_path = Path.cwd() / args_path
    with args_path.open("rb") as handle:
        generator_args = pickle.load(handle)
    return get_dataset_info(generator_args.dataset, generator_args.remove_h)


def analyze_method(summary_path, summary, method, dataset_info, generation_budget):
    sample_path = summary_path.parent / f"{method}_samples.pt"
    if not sample_path.exists():
        raise FileNotFoundError(
            f"missing retained candidates for identity analysis: {sample_path}"
        )
    samples = torch.load(sample_path, map_location="cpu", weights_only=False)
    sample_count = int(len(samples["positions"]))
    if sample_count != generation_budget:
        raise ValueError(
            f"{sample_path} contains {sample_count} samples, expected fixed "
            f"generation budget {generation_budget}"
        )

    evaluator = samples["evaluator_prediction"].detach().cpu().numpy().astype(np.float64)
    target = np.asarray(
        [summary["target"]["alpha"], summary["target"]["gap"]], dtype=np.float64
    )
    mads = property_mads(summary, method)
    errors = np.abs(evaluator - target) / mads
    joint_errors = errors.mean(axis=1)
    weights = samples["sample_weight"].detach().cpu().numpy().astype(np.float64)
    weighted_mae = float(np.dot(joint_errors, weights))
    original_mae = float(
        summary["methods"][method]["target_metrics"][
            "evaluator_joint_standardized_mae"
        ]
    )
    if not np.isclose(weights.sum(), 1.0, atol=1e-7):
        raise ValueError(f"{sample_path} sample weights sum to {weights.sum()}")
    if not np.isclose(weighted_mae, original_mae, rtol=2e-6, atol=2e-6):
        raise ValueError(
            f"{sample_path} reconstructed MAE {weighted_mae} != summary {original_mae}"
        )

    identities = canonical_isomeric_smiles(samples, dataset_info)
    groups = defaultdict(list)
    for index, identity in enumerate(identities):
        if identity is not None:
            groups[identity].append(index)

    valid_indices = np.asarray(
        [index for index, identity in enumerate(identities) if identity is not None],
        dtype=np.int64,
    )
    valid_count = int(len(valid_indices))
    unique_count = int(len(groups))
    chemistry = summary["methods"][method]["chemistry"]
    expected_valid = round(float(chemistry["validity"]) * generation_budget)
    expected_unique = round(float(chemistry["uniqueness"]) * expected_valid)
    if valid_count != expected_valid:
        raise ValueError(
            f"{sample_path} canonical validity count {valid_count} does not match "
            f"the original chemistry count {expected_valid}"
        )
    # The benchmark's original RDKit uniqueness is computed directly from the
    # largest-fragment SMILES.  Re-parsing and canonicalizing those strings can
    # deliberately merge explicit-hydrogen spellings of the same heavy-molecule
    # identity, so the stricter identity count may be smaller but never larger.
    if unique_count > expected_unique:
        raise ValueError(
            f"{sample_path} strict canonical identity count {unique_count} exceeds "
            f"the original RDKit uniqueness count {expected_unique}"
        )

    tolerance = float(
        summary["methods"][method]["target_metrics"]["success_tolerance_mad"]
    )
    group_rows = []
    group_joint_errors = []
    unique_hits = 0
    for identity, indices in sorted(groups.items()):
        group_error = errors[indices].mean(axis=0)
        group_joint = float(group_error.mean())
        target_hit = bool(np.all(group_error <= tolerance))
        unique_hits += int(target_hit)
        group_joint_errors.append(group_joint)
        group_rows.append({
            "canonical_isomeric_smiles": identity,
            "duplicate_count": len(indices),
            "mean_alpha_standardized_error": float(group_error[0]),
            "mean_gap_standardized_error": float(group_error[1]),
            "mean_joint_standardized_error": group_joint,
            "target_hit": int(target_hit),
        })

    sample_hits = int(
        np.sum(np.all(errors <= tolerance, axis=1) & np.asarray(
            [identity is not None for identity in identities]
        ))
    )
    return {
        "sample_count": sample_count,
        "valid_sample_count": valid_count,
        "valid_sample_yield": valid_count / generation_budget,
        "unique_valid_count": unique_count,
        "unique_valid_yield": unique_count / generation_budget,
        "original_rdkit_unique_count": expected_unique,
        "canonical_identity_merge_count": expected_unique - unique_count,
        "duplicate_valid_count": valid_count - unique_count,
        "sample_target_hit_count": sample_hits,
        "sample_hit_yield": sample_hits / generation_budget,
        "unique_target_hit_count": unique_hits,
        "unique_hit_yield": unique_hits / generation_budget,
        "duplicate_hit_penalty_count": sample_hits - unique_hits,
        "unique_identity_mae": float(np.mean(group_joint_errors)),
        "sample_level_mae_valid": float(joint_errors[valid_indices].mean()),
        "sample_level_mae_all_unweighted": float(joint_errors.mean()),
        "original_weighted_sample_mae": original_mae,
        "success_tolerance_mad": tolerance,
        "alpha_mad": float(mads[0]),
        "gap_mad": float(mads[1]),
    }, group_rows


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_cached_metric_rows(path):
    integer_fields = {
        "seed", "deploy_seed", "generation_budget", "sample_count",
        "valid_sample_count", "unique_valid_count", "duplicate_valid_count",
        "original_rdkit_unique_count", "canonical_identity_merge_count",
        "sample_target_hit_count", "unique_target_hit_count",
        "duplicate_hit_penalty_count",
    }
    text_fields = {"method", "display_name"}
    with path.open() as handle:
        rows = []
        for raw in csv.DictReader(handle):
            row = {}
            for key, value in raw.items():
                if key in text_fields:
                    row[key] = value
                elif key in integer_fields:
                    row[key] = int(value)
                else:
                    row[key] = float(value)
            rows.append(row)
    return rows


def fmt(record, scale=1.0):
    return f"{record['mean'] * scale:.3f} ± {record['sd'] * scale:.3f}"


def run(root, generation_budget=128, reuse_metrics=False):
    root = Path(root)
    analysis_dir = root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    if reuse_metrics:
        rows = load_cached_metric_rows(analysis_dir / "unique_hit_metrics.csv")
        group_audit_rows = None
    else:
        from rdkit import RDLogger

        summary_paths = sorted(root.glob("seed_*/smc/summary.json"))
        if not summary_paths:
            raise FileNotFoundError(f"no seed_*/smc/summary.json below {root}")
        first_summary = json.loads(summary_paths[0].read_text())
        dataset_info = load_dataset_info(first_summary)
        RDLogger.DisableLog("rdApp.*")

        rows = []
        group_audit_rows = []
        for summary_path in summary_paths:
            summary = json.loads(summary_path.read_text())
            seed = int(summary["config"]["fit_seed"])
            for method in METHODS:
                metrics, groups = analyze_method(
                    summary_path, summary, method, dataset_info, generation_budget
                )
                rows.append({
                    "seed": seed,
                    "deploy_seed": int(summary["config"]["deploy_seed"]),
                    "method": method,
                    "display_name": LABELS[method],
                    "generation_budget": generation_budget,
                    **metrics,
                })
                for group in groups:
                    group_audit_rows.append({
                        "seed": seed,
                        "method": method,
                        **group,
                    })

    row_lookup = {(row["seed"], row["method"]): row for row in rows}
    payload = {
        "selection": {
            "recommended_primary": "primary8",
            "primary8": (
                "All eight seeds belong to one planned benchmark. They completed "
                "sequentially only because of compute scheduling; completion order "
                "does not define separate inferential cohorts."
            ),
        },
        "definition": {
            "identity": "RDKit canonical isomeric SMILES of the largest valid fragment",
            "identity_note": (
                "The retained largest-fragment SMILES is re-parsed before final "
                "canonicalization. This intentionally merges explicit-hydrogen "
                "spellings that the benchmark's original uniqueness calculation "
                "can count separately."
            ),
            "group_error": "mean absolute evaluator error in MAD units within identity",
            "hit_rule": "both group-mean alpha and gap errors <= success_tolerance_mad",
            "denominator": generation_budget,
            "ordinary_sample_mae": (
                "unweighted evaluator joint standardized MAE over valid sample "
                "occurrences"
            ),
            "original_weighted_mae": (
                "original SMC-weighted evaluator joint standardized MAE over all "
                "generation slots"
            ),
        },
        "generation_budget": generation_budget,
        "cohorts": {},
        "paired": {},
    }
    paired_csv_rows = []
    for cohort, configured_seeds in COHORTS.items():
        seeds = [seed for seed in configured_seeds if (seed, METHODS[0]) in row_lookup]
        if not seeds:
            continue
        payload["cohorts"][cohort] = {"seeds": seeds, "methods": {}}
        for method in METHODS:
            selected = [row_lookup[(seed, method)] for seed in seeds]
            payload["cohorts"][cohort]["methods"][method] = {
                metric: summarize(row[metric] for row in selected)
                for metric in AGGREGATE_METRICS
            }

        payload["paired"][cohort] = {}
        for comparator in ("anchor_proposal", "vcg_proposal"):
            comparisons = {}
            definitions = {
                "unique_hit_count_gain": ("unique_target_hit_count", "higher"),
                "unique_hit_yield_gain": ("unique_hit_yield", "higher"),
                "unique_valid_count_gain": ("unique_valid_count", "higher"),
                "unique_identity_mae_gain": ("unique_identity_mae", "lower"),
            }
            for name, (metric, direction) in definitions.items():
                values = []
                for seed in seeds:
                    rcpt = float(row_lookup[(seed, "rcpt_proposal")][metric])
                    baseline = float(row_lookup[(seed, comparator)][metric])
                    values.append(
                        rcpt - baseline if direction == "higher" else baseline - rcpt
                    )
                record = summarize(values)
                record["wins"] = sum(value > 0 for value in values)
                record["ties"] = sum(value == 0 for value in values)
                record["p_two_sided"] = float(ttest_1samp(values, 0.0).pvalue)
                comparisons[name] = record
                paired_csv_rows.append({
                    "cohort": cohort,
                    "comparator": comparator,
                    "metric": name,
                    **{
                        key: record[key]
                        for key in (
                            "n", "mean", "sd", "se", "ci95_low", "ci95_high",
                            "wins", "ties", "p_two_sided",
                        )
                    },
                })
            payload["paired"][cohort][comparator] = comparisons

    write_csv(analysis_dir / "unique_hit_metrics.csv", rows)
    if group_audit_rows is not None:
        write_csv(analysis_dir / "unique_hit_identity_groups.csv", group_audit_rows)
    write_csv(analysis_dir / "unique_hit_paired_effects.csv", paired_csv_rows)
    (analysis_dir / "unique_hit_summary.json").write_text(
        json.dumps(payload, indent=2)
    )

    lines = [
        "# Duplicate-penalized unique molecular hit yield",
        "",
        f"Each method has a fixed denominator of {generation_budget} generation slots. "
        "Valid molecules are converted to RDKit canonical isomeric SMILES after the "
        "same largest-fragment validity handling used by the original benchmark. "
        "The SMILES are re-parsed before final canonicalization, so explicit-hydrogen "
        "spellings of the same heavy-molecule identity are deliberately merged; this "
        "strict unique count can therefore be slightly below the benchmark's ordinary "
        "RDKit uniqueness count. "
        "Per-property absolute evaluator errors are standardized by the training MAD "
        "and averaged within each identity. An identity is a hit only when both "
        "group-average errors pass the existing 1-MAD threshold.",
        "",
        f"**Primary endpoint:** unique target hits per {generation_budget} generation slots. Higher is "
        "better; duplicates and invalid generations both consume budget without adding "
        "a hit.",
        "",
        "All eight seeds were run as one planned benchmark. Their sequential "
        "completion reflects compute scheduling only, so they are analyzed as a "
        "single primary cohort.",
        "",
    ]
    for cohort in COHORTS:
        if cohort not in payload["cohorts"]:
            continue
        cohort_record = payload["cohorts"][cohort]
        lines.extend([
            f"## {cohort}",
            "",
            f"Seeds: {', '.join(map(str, cohort_record['seeds']))}.",
            "",
            f"| Method | Unique valid /{generation_budget} ↑ | Unique hits /{generation_budget} ↑ | "
            "Unique-hit yield ↑ | Unique-ID MAE ↓ | Valid-sample MAE ↓ | "
            "Original weighted MAE ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for method in METHODS:
            metrics = cohort_record["methods"][method]
            lines.append(
                f"| {LABELS[method]} | {fmt(metrics['unique_valid_count'])} | "
                f"{fmt(metrics['unique_target_hit_count'])} | "
                f"{fmt(metrics['unique_hit_yield'], 100)}% | "
                f"{fmt(metrics['unique_identity_mae'])} | "
                f"{fmt(metrics['sample_level_mae_valid'])} | "
                f"{fmt(metrics['original_weighted_sample_mae'])} |"
            )
        lines.extend([
            "",
            "Paired RCPT effects (positive favors RCPT):",
            "",
        ])
        for comparator in ("anchor_proposal", "vcg_proposal"):
            comparison = payload["paired"][cohort][comparator]
            hit = comparison["unique_hit_count_gain"]
            mae = comparison["unique_identity_mae_gain"]
            lines.append(
                f"- vs {LABELS[comparator]}: unique-hit gain "
                f"{hit['mean']:.3f}/{generation_budget} (95% CI {hit['ci95_low']:.3f} to "
                f"{hit['ci95_high']:.3f}; wins/ties "
                f"{hit['wins']}/{hit['ties']} of {hit['n']}; two-sided paired "
                f"t-test p={hit['p_two_sided']:.4f}), unique-ID MAE gain "
                f"{mae['mean']:.4f}."
            )
        lines.append("")

    lines.extend([
        "## Per-seed values",
        "",
        "| Seed | Method | Valid | Unique valid | Sample hits | Unique hits | "
        "Unique-ID MAE | Valid-sample MAE | Original weighted MAE |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(
            f"| {row['seed']} | {row['display_name']} | "
            f"{row['valid_sample_count']} | {row['unique_valid_count']} | "
            f"{row['sample_target_hit_count']} | "
            f"{row['unique_target_hit_count']} | "
            f"{row['unique_identity_mae']:.4f} | "
            f"{row['sample_level_mae_valid']:.4f} | "
            f"{row['original_weighted_sample_mae']:.4f} |"
        )
    lines.extend([
        "",
        "The original weighted MAE is reproduced directly from the retained evaluator "
        "predictions and SMC weights for alignment validation. `Valid-sample MAE` is "
        "the unweighted occurrence-level MAE after excluding invalid molecules. The "
        "identity-level CSV records every canonical SMILES, duplicate multiplicity, "
        "group-average property errors, and hit decision for auditing.",
        "",
    ])
    report = "\n".join(lines)
    (analysis_dir / "unique_hit_report.md").write_text(report)
    print(report)
    return rows, payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--generation-budget", type=int, default=128)
    parser.add_argument(
        "--reuse-metrics",
        action="store_true",
        help=(
            "Regenerate aggregate outputs from analysis/unique_hit_metrics.csv "
            "without loading retained molecules or RDKit."
        ),
    )
    args = parser.parse_args()
    run(
        args.root,
        generation_budget=args.generation_budget,
        reuse_metrics=args.reuse_metrics,
    )
