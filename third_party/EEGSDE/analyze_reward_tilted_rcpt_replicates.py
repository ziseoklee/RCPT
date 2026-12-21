"""Aggregate repeated normalized RCPT reward benchmark runs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from analyze_reward_tilted_rcpt_multi import METHODS, compare, flatten_method


MODES = ("smc", "proposal_n64")
METRICS = (
    "evaluator_joint_standardized_mae",
    "evaluator_joint_success_rate",
    "reward_evaluator_disagreement",
    "reward_optimism_gap",
    "conditioning_mu_standardized_mae",
    "molecule_stability",
    "validity",
    "uniqueness",
    "minimum_ess",
    "terminal_lineages",
    "resampling_events",
    "minimum_batch_lineages",
    "severe_lineage_collapse_fraction",
    "runtime_seconds",
)


def finite_values(rows, key):
    return [float(row[key]) for row in rows if row.get(key) is not None]


def stats(values):
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else None,
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0 if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def fmt(value):
    return "NA" if value is None else f"{value:.4g}"


def fmt_stat(record):
    if record["mean"] is None:
        return "NA"
    return f"{record['mean']:.4g} ± {record['sd']:.3g}"


def discover(root):
    records = []
    for seed_dir in sorted(root.glob("seed_*")):
        for mode in MODES:
            path = seed_dir / mode / "summary.json"
            if path.exists():
                records.append((seed_dir.name, mode, path, json.loads(path.read_text())))
    return records


def dictionary_description(configs):
    """Describe the frozen controller dictionary encoded by the run configs."""
    records = list(configs.values())
    if not records:
        return "RCPT"
    first = records[0]
    keys = (
        "reward_basis_order",
        "reward_basis_family",
        "include_base_drift_basis",
        "reward_betas",
    )
    for record in records[1:]:
        if any(record.get(key) != first.get(key) for key in keys):
            return "mixed-dictionary RCPT"
    order = first.get("reward_basis_order")
    betas = first.get("reward_betas")
    if order is None or not isinstance(betas, list):
        return "RCPT"
    field_count = int(order) * len(betas)
    if first.get("include_base_drift_basis"):
        field_count += 1
    family = first.get("reward_basis_family")
    family_text = f" {str(family).title()}" if family else ""
    return f"{field_count}-field{family_text} RCPT"


def run(root):
    root = Path(root)
    discovered = discover(root)
    if not discovered:
        raise FileNotFoundError(f"no seed_*/{{smc,proposal_n64}}/summary.json below {root}")

    rows = []
    configs = {}
    for seed_label, mode, path, summary in discovered:
        config = summary.get("config", {})
        configs[f"{seed_label}/{mode}"] = config
        for method in METHODS:
            if method not in summary["methods"]:
                continue
            base = flatten_method(
                mode,
                method,
                summary["methods"][method],
                config.get("deploy_particles"),
            )
            rows.append({
                "seed_label": seed_label,
                "fit_seed": config.get("fit_seed"),
                "deploy_seed": config.get("deploy_seed"),
                "deploy_batches": config.get("deploy_batches"),
                "diffusion_steps": config.get("diffusion_steps"),
                "normalized_basis": config.get("normalize_basis_rms"),
                "include_base_drift_basis": config.get("include_base_drift_basis"),
                **base,
            })

    aggregate = defaultdict(dict)
    for mode in MODES:
        for method in METHODS:
            selected = [row for row in rows if row["mode"] == mode and row["method"] == method]
            if selected:
                aggregate[mode][method] = {
                    key: stats(finite_values(selected, key)) for key in METRICS
                }

    paired = defaultdict(list)
    for seed_label in sorted({row["seed_label"] for row in rows}):
        for mode in MODES:
            selected = {
                row["method"]: row
                for row in rows
                if row["seed_label"] == seed_label and row["mode"] == mode
            }
            if "rcpt_proposal" not in selected:
                continue
            for comparator in ("anchor_proposal", "vcg_proposal"):
                if comparator not in selected:
                    continue
                result = compare(selected["rcpt_proposal"], selected[comparator])
                result.update({"seed_label": seed_label, "mode": mode})
                paired[mode].append(result)

    paired_summary = defaultdict(dict)
    for mode, results in paired.items():
        for comparator in ("anchor_proposal", "vcg_proposal"):
            selected = [x for x in results if x["comparator"] == comparator]
            if not selected:
                continue
            paired_summary[mode][comparator] = {
                "evaluator_target_mae_gain": stats(
                    [x["evaluator_target_mae_gain"] for x in selected]
                ),
                "joint_success_rate_gain": stats(
                    [x["joint_success_rate_gain"] for x in selected]
                ),
                "reward_evaluator_disagreement_change": stats(
                    [x["reward_evaluator_disagreement_change"] for x in selected]
                ),
                "pass_count": sum(x["passes_descriptive_gate"] for x in selected),
                "n": len(selected),
            }

    analysis_dir = root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    with open(analysis_dir / "replicate_metrics.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "configs": configs,
        "aggregate": aggregate,
        "paired_comparisons": paired,
        "paired_summary": paired_summary,
    }
    (analysis_dir / "replicate_summary.json").write_text(json.dumps(payload, indent=2))

    dictionary = dictionary_description(configs)
    lines = [
        f"# Normalized {dictionary} replicated benchmark",
        "",
        "Each table reports mean ± sample SD across fit seeds. Anchor is included in "
        "every comparison. The primary endpoint is independent-evaluator joint "
        "standardized MAE (lower is better); guidance reward alone is not evidence of gain.",
        "",
    ]
    for mode in MODES:
        if mode not in aggregate:
            continue
        lines.extend([
            f"## {mode.replace('_', ' ').title()}",
            "",
            "| Method | Eval MAE ↓ | Success ↑ | Disagreement ↓ | Mol stable ↑ | "
            "Validity ↑ | Uniqueness ↑ | Min ESS ↑ | Lineages ↑ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for method in METHODS:
            if method not in aggregate[mode]:
                continue
            item = aggregate[mode][method]
            label = {"anchor_proposal": "Anchor", "vcg_proposal": "VCG", "rcpt_proposal": "RCPT"}[method]
            lines.append(
                f"| {label} | {fmt_stat(item['evaluator_joint_standardized_mae'])} | "
                f"{fmt_stat(item['evaluator_joint_success_rate'])} | "
                f"{fmt_stat(item['reward_evaluator_disagreement'])} | "
                f"{fmt_stat(item['molecule_stability'])} | {fmt_stat(item['validity'])} | "
                f"{fmt_stat(item['uniqueness'])} | {fmt_stat(item['minimum_ess'])} | "
                f"{fmt_stat(item['terminal_lineages'])} |"
            )
        if mode == "smc":
            lines.extend([
                "",
                "A severe genealogy event is defined here as at most 12.5% of particle "
                "lineages surviving a deployment batch (≤2 of 16 in this pilot).",
                "",
                "| Method | Resampling events ↓ | Minimum batch lineages ↑ | "
                "Severe-collapse batch fraction ↓ |",
                "|---|---:|---:|---:|",
            ])
            for method in METHODS:
                if method not in aggregate[mode]:
                    continue
                item = aggregate[mode][method]
                label = {"anchor_proposal": "Anchor", "vcg_proposal": "VCG", "rcpt_proposal": "RCPT"}[method]
                lines.append(
                    f"| {label} | {fmt_stat(item['resampling_events'])} | "
                    f"{fmt_stat(item['minimum_batch_lineages'])} | "
                    f"{fmt_stat(item['severe_lineage_collapse_fraction'])} |"
                )
        if mode in paired_summary:
            lines.extend([
                "",
                "| RCPT comparison | Eval-MAE gain ↑ | Success gain ↑ | "
                "Disagreement change ↓ | Descriptive passes |",
                "|---|---:|---:|---:|---:|",
            ])
            for comparator in ("anchor_proposal", "vcg_proposal"):
                if comparator not in paired_summary[mode]:
                    continue
                result = paired_summary[mode][comparator]
                label = "Anchor" if comparator == "anchor_proposal" else "VCG"
                lines.append(
                    f"| vs {label} | {fmt_stat(result['evaluator_target_mae_gain'])} | "
                    f"{fmt_stat(result['joint_success_rate_gain'])} | "
                    f"{fmt_stat(result['reward_evaluator_disagreement_change'])} | "
                    f"{result['pass_count']}/{result['n']} |"
                )
        if mode == "proposal_n64":
            lines.extend([
                "",
                "Proposal-only has no resampling, so full lineage count is mechanical. "
                "It diagnoses proposal quality and Monte Carlo variance, not genealogical collapse.",
            ])
        lines.append("")
    lines.extend([
        "## Decision rule",
        "",
        "Prefer normalized RCPT for a longer run only if its independent-evaluator MAE "
        "improves against both Anchor and VCG without materially increasing reward/evaluator "
        "disagreement or degrading chemistry. In SMC, higher ESS and more lineages are "
        "supporting efficiency evidence, not substitutes for target quality.",
        "",
    ])
    report = "\n".join(lines)
    (analysis_dir / "replicate_report.md").write_text(report)
    print(report)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    run(parser.parse_args().root)
