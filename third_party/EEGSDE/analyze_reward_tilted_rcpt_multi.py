"""Create machine-readable and paper-readable reports for the alpha+gap pilot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METHODS = ("anchor_proposal", "vcg_proposal", "rcpt_proposal")
MODES = ("proposal_only", "smc")


def flatten_method(mode, method, record, particles_per_batch=None):
    target = record["target_metrics"]
    particles_per_batch = particles_per_batch or record["samples"]
    chemistry = record.get("chemistry", {})
    fkc = record["feynman_kac"]
    controller = record["controller"]
    row = {
        "mode": mode,
        "method": method,
        "display_name": record["display_name"],
        "particles_per_batch": particles_per_batch,
        "samples": record["samples"],
        "evaluator_joint_standardized_mae": target["evaluator_joint_standardized_mae"],
        "guidance_joint_standardized_mae": target["guidance_joint_standardized_mae"],
        "evaluator_joint_success_rate": target["evaluator_joint_success_rate"],
        "reward_evaluator_disagreement": target["reward_evaluator_disagreement"],
        "reward_optimism_gap": target["reward_optimism_gap"],
        "conditioning_mu_standardized_mae": target["conditioning_mu_standardized_mae"],
        "molecule_stability": chemistry.get("molecule_stability"),
        "atom_stability": chemistry.get("atom_stability"),
        "validity": chemistry.get("validity"),
        "uniqueness": chemistry.get("uniqueness"),
        "novelty": chemistry.get("novelty"),
        "minimum_ess": fkc["mean_minimum_ess"],
        "terminal_ess": fkc["mean_terminal_ess"],
        "terminal_lineages": fkc["mean_terminal_lineages"],
        "resampling_events": fkc["total_resampling_events"],
        "minimum_batch_lineages": min(
            batch["terminal_lineages"] for batch in fkc["batches"]
        ),
        "severe_lineage_collapse_fraction": sum(
            batch["terminal_lineages"] / particles_per_batch <= 0.125
            for batch in fkc["batches"]
        ) / len(fkc["batches"]),

        "fit_selected_to_anchor_ratio": record.get("fit_controller", {}).get(
            "mean_selected_to_anchor_ratio"
        ),
        "fit_alpha": record.get("fit_controller", {}).get("mean_alpha"),
        "deploy_selected_to_anchor_ratio": controller["mean_selected_to_anchor_ratio"],
        "runtime_seconds": record["runtime_seconds"],
    }
    for property_name in ("alpha", "gap"):
        prop = target["per_property"][property_name]
        row[f"{property_name}_evaluator_standardized_mae"] = prop[
            "evaluator_standardized_mae"
        ]
        row[f"{property_name}_guidance_standardized_mae"] = prop[
            "guidance_standardized_mae"
        ]
    return row


def compare(rcpt, comparator):
    chemistry_ok = True
    chemistry_checks = {}
    for key in ("molecule_stability", "validity", "uniqueness"):
        if rcpt[key] is not None and comparator[key] is not None:
            chemistry_checks[key] = rcpt[key] - comparator[key]
            tolerance = -0.10 if key == "uniqueness" else -0.05
            chemistry_ok &= chemistry_checks[key] >= tolerance
    target_gain = (
        comparator["evaluator_joint_standardized_mae"]
        - rcpt["evaluator_joint_standardized_mae"]
    )
    success_gain = (
        rcpt["evaluator_joint_success_rate"]
        - comparator["evaluator_joint_success_rate"]
    )
    disagreement_change = (
        rcpt["reward_evaluator_disagreement"]
        - comparator["reward_evaluator_disagreement"]
    )
    optimism_increase = max(0.0, rcpt["reward_optimism_gap"]) - max(
        0.0, comparator["reward_optimism_gap"]
    )
    no_hacking_signal = disagreement_change <= 0.10 and optimism_increase <= 0.10
    uniqueness_ok = rcpt["uniqueness"] is None or rcpt["uniqueness"] >= 0.50
    if rcpt["mode"] == "smc":
        particle_denominator = rcpt.get("particles_per_batch", rcpt["samples"])
        lineage_fraction = rcpt["terminal_lineages"] / particle_denominator
        minimum_ess_fraction = rcpt["minimum_ess"] / particle_denominator
        particle_health_ok = lineage_fraction >= 0.25 and minimum_ess_fraction >= 0.10
    else:
        lineage_fraction = 1.0
        minimum_ess_fraction = 1.0
        particle_health_ok = True
    no_distribution_collapse = uniqueness_ok and particle_health_ok

    return {
        "comparator": comparator["method"],
        "evaluator_target_mae_gain": target_gain,
        "joint_success_rate_gain": success_gain,
        "reward_evaluator_disagreement_change": disagreement_change,
        "positive_optimism_change": optimism_increase,
        "chemistry_changes": chemistry_checks,
        "target_improved": target_gain > 0,
        "no_reward_hacking_signal": no_hacking_signal,
        "chemistry_not_materially_degraded": chemistry_ok,
        "lineage_fraction": lineage_fraction,
        "minimum_ess_fraction": minimum_ess_fraction,
        "no_distribution_collapse": no_distribution_collapse,
        "passes_descriptive_gate": (
            target_gain > 0 and no_hacking_signal and chemistry_ok
            and no_distribution_collapse
        ),
        "note": "Descriptive only: use repeated batches/seeds for uncertainty claims.",
    }


def markdown_report(root, summaries, rows, comparisons):
    lines = [
        "# Alpha + gap reward-tilted RCPT pilot",
        "",
        "The primary outcome is independent-evaluator joint standardized MAE "
        "(lower is better), not the guidance-model reward. A result is flagged "
        "as a possible reward-hacking failure if evaluator improvement is absent, "
        "guidance/evaluator disagreement rises materially, or chemistry degrades.",
        "",
    ]
    for mode in MODES:
        if mode not in summaries:
            continue
        target = summaries[mode]["target"]
        lines.extend([
            f"## {mode.replace('_', ' ').title()}",
            "",
            f"Jointly feasible held-out target: QM9 index {target['qm9_index']}, "
            f"mu={target['mu']:.4g}, alpha={target['alpha']:.4g}, "
            f"gap={target['gap']:.4g}.",
            "",
            "| Method | Eval joint MAE ↓ | Guidance joint MAE ↓ | Joint success ↑ | "
            "Disagreement ↓ | Mol stable ↑ | Validity ↑ | Min ESS ↑ | Lineages ↑ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in [x for x in rows if x["mode"] == mode]:
            value = lambda key: "NA" if row[key] is None else f"{row[key]:.4g}"
            lines.append(
                f"| {row['display_name']} | {value('evaluator_joint_standardized_mae')} | "
                f"{value('guidance_joint_standardized_mae')} | "
                f"{value('evaluator_joint_success_rate')} | "
                f"{value('reward_evaluator_disagreement')} | "
                f"{value('molecule_stability')} | {value('validity')} | "
                f"{value('minimum_ess')} | {value('terminal_lineages')} |"
            )
        lines.extend(["", "RCPT descriptive comparisons:", ""])
        for result in comparisons.get(mode, []):
            verdict = "PASS" if result["passes_descriptive_gate"] else "NO PASS"
            lines.append(
                f"- vs {result['comparator']}: {verdict}; evaluator MAE gain "
                f"{result['evaluator_target_mae_gain']:+.4g}, success gain "
                f"{result['joint_success_rate_gain']:+.4g}, disagreement change "
                f"{result['reward_evaluator_disagreement_change']:+.4g}, "
                f"distribution-collapse gate "
                f"{'pass' if result['no_distribution_collapse'] else 'fail'}."
            )
        if mode == "smc":
            lines.extend([
                "",
                "For SMC, proposal quality should primarily appear as higher ESS, "
                "more surviving lineages, fewer resampling events, or lower run-to-run "
                "variance. Large weighted reward differences are not automatically a "
                "benefit because all correctly weighted proposals share the same target "
                "as particle count grows.",
            ])
        lines.append("")
    lines.extend([
        "## Interpretation guardrail",
        "",
        "A higher guidance reward alone is not success. Call the result useful only "
        "when independent alpha/gap evaluators improve while mu conditioning and "
        "molecular stability/validity are retained. Uniqueness, ESS, and lineage count "
        "measure different forms of collapse; none alone proves distribution fidelity.",
        "",
    ])
    return "\n".join(lines)


def run(root):
    root = Path(root)
    summaries, rows = {}, []
    for mode in MODES:
        path = root / mode / "summary.json"
        if not path.exists():
            continue
        summaries[mode] = json.loads(path.read_text())
        for method in METHODS:
            if method in summaries[mode]["methods"]:
                rows.append(flatten_method(
                    mode,
                    method,
                    summaries[mode]["methods"][method],
                    summaries[mode].get("config", {}).get("deploy_particles"),
                ))
    if not rows:
        raise FileNotFoundError(f"no proposal_only/smc summaries below {root}")
    comparisons = {}
    for mode in summaries:
        by_method = {x["method"]: x for x in rows if x["mode"] == mode}
        if "rcpt_proposal" in by_method:
            comparisons[mode] = [
                compare(by_method["rcpt_proposal"], by_method[other])
                for other in ("anchor_proposal", "vcg_proposal")
                if other in by_method
            ]
    analysis_dir = root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    with open(analysis_dir / "metrics.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (analysis_dir / "comparisons.json").write_text(json.dumps(comparisons, indent=2))
    report = markdown_report(root, summaries, rows, comparisons)
    (analysis_dir / "report.md").write_text(report)
    print(report)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    run(parser.parse_args().root)
