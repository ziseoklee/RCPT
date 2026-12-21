#!/usr/bin/env python3
"""Compare completed ACE and ACE+ CrossDocked evaluation summaries."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

KEY_METRICS = (
    "num_tasks",
    "num_samples",
    "num_existing_samples",
    "missing_sample_rate",
    "validity_mean",
    "QED_mean",
    "SA_mean",
    "Lipinski_mean",
    "qvina_fail_rate",
    "qvina_complete_fail_rate",
    "qvina_best_mean",
    "qvina_top3_mean",
    "qvina_mean",
    "qvina_median_mean",
    "qvina_optimized_rate_mean",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ace-run", type=Path, required=True)
    parser.add_argument("--ace-plus-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ace_summary_path = args.ace_run / "evaluation" / "summary.csv"
    ace_plus_summary_path = args.ace_plus_run / "evaluation" / "summary.csv"
    ace = read_summary(ace_summary_path)
    ace_plus = read_summary(ace_plus_summary_path)

    metrics = ordered_metrics(ace, ace_plus)
    rows = [comparison_row(metric, ace.get(metric), ace_plus.get(metric)) for metric in metrics]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "ace_vs_ace_plus.csv"
    json_path = args.output_dir / "ace_vs_ace_plus.json"
    markdown_path = args.output_dir / "ace_vs_ace_plus.md"

    write_comparison_csv(csv_path, rows)
    payload = {
        "ace_run": str(args.ace_run.resolve()),
        "ace_plus_run": str(args.ace_plus_run.resolve()),
        "ace_evaluation_summary": str(ace_summary_path.resolve()),
        "ace_plus_evaluation_summary": str(ace_plus_summary_path.resolve()),
        "metrics": rows,
        "ace_plus_sampler_diagnostics": read_optional_json(args.ace_plus_run / "ace_plus_summary.json"),
        "ace_resampling_diagnostics": read_optional_json(args.ace_run / "resampling_summary.json"),
        "ace_plus_resampling_diagnostics": read_optional_json(
            args.ace_plus_run / "resampling_summary.json"
        ),
    }
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    markdown_path.write_text(render_markdown(payload, rows))

    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    print(f"wrote {markdown_path}")


def read_summary(path: Path) -> dict[str, float]:
    if not path.exists():
        raise FileNotFoundError(f"CrossDocked evaluation summary does not exist: {path}")
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one summary row in {path}, found {len(rows)}.")

    summary: dict[str, float] = {}
    for key, value in rows[0].items():
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        summary[key] = parsed
    return summary


def ordered_metrics(ace: dict[str, float], ace_plus: dict[str, float]) -> list[str]:
    available = set(ace) | set(ace_plus)
    front = [metric for metric in KEY_METRICS if metric in available]
    return front + sorted(available - set(front))


def comparison_row(metric: str, ace: float | None, ace_plus: float | None) -> dict[str, Any]:
    delta = None
    relative_change_percent = None
    if is_finite(ace) and is_finite(ace_plus):
        delta = float(ace_plus - ace)
        if ace != 0:
            relative_change_percent = float(100.0 * delta / abs(ace))

    direction = preferred_direction(metric)
    winner = ""
    if delta is not None and not math.isclose(delta, 0.0, rel_tol=1e-9, abs_tol=1e-12):
        if direction == "higher":
            winner = "ACE+" if delta > 0 else "ACE"
        elif direction == "lower":
            winner = "ACE+" if delta < 0 else "ACE"
    elif delta is not None and direction:
        winner = "tie"

    return {
        "metric": metric,
        "ACE": finite_or_none(ace),
        "ACE_PLUS": finite_or_none(ace_plus),
        "delta_ACE_PLUS_minus_ACE": delta,
        "relative_change_percent": relative_change_percent,
        "preferred_direction": direction,
        "winner": winner,
    }


def preferred_direction(metric: str) -> str:
    lower_tokens = (
        "missing_sample_rate",
        "qvina_affinity",
        "qvina_best",
        "qvina_top3",
        "qvina_worst",
        "qvina_mean",
        "qvina_median",
        "qvina_top25p",
        "qvina_top50p",
        "qvina_top75p",
        "qvina_top100p",
        "qvina_fail_rate",
        "qvina_complete_fail_rate",
    )
    higher_tokens = (
        "num_existing_samples",
        "validity",
        "QED",
        "SA",
        "Lipinski",
        "optimized_rate",
    )
    if metric.endswith("_std") or metric in {"num_tasks", "num_samples", "LogP_mean", "LogP_std"}:
        return ""
    if any(token in metric for token in lower_tokens):
        return "lower"
    if any(token in metric for token in higher_tokens):
        return "higher"
    return ""


def write_comparison_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_markdown(payload: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# ACE vs ACE+ CrossDocked2020 comparison",
        "",
        f"- ACE run: `{payload['ace_run']}`",
        f"- ACE+ run: `{payload['ace_plus_run']}`",
        "",
        "Positive delta means ACE+ has a larger value. The winner column is only filled when the metric has a clear",
        "preferred direction; more-negative QuickVina values are treated as better.",
        "",
        "| Metric | ACE | ACE+ | Delta | Change (%) | Preferred | Winner |",
        "|---|---:|---:|---:|---:|:---:|:---:|",
    ]
    for row in rows:
        lines.append(
            "| {metric} | {ace} | {ace_plus} | {delta} | {relative} | {direction} | {winner} |".format(
                metric=row["metric"],
                ace=format_number(row["ACE"]),
                ace_plus=format_number(row["ACE_PLUS"]),
                delta=format_number(row["delta_ACE_PLUS_minus_ACE"]),
                relative=format_number(row["relative_change_percent"]),
                direction=row["preferred_direction"] or "—",
                winner=row["winner"] or "—",
            )
        )

    diagnostics = payload.get("ace_plus_sampler_diagnostics")
    if diagnostics:
        lines.extend(
            [
                "",
                "## ACE+ sampler diagnostics",
                "",
                "These are local same-particle diagnostics, not a claim of global closed-loop optimality.",
                "",
            ]
        )
        for key in (
            "ace_plus_divergence_interval",
            "number_of_divergence_refresh_steps",
            "mean_divergence_refresh_steps_per_condition_trial",
            "number_of_resampling_steps",
            "mean_final_ess",
            "mean_cess_improvement",
            "median_cess_improvement",
            "mean_integrated_same_particle_var_anchor",
            "mean_integrated_same_particle_var_selected",
            "mean_integrated_floor",
            "mean_r2",
        ):
            if key in diagnostics:
                lines.append(f"- {key}: {format_number(diagnostics[key])}")

    ace_resampling = payload.get("ace_resampling_diagnostics")
    ace_plus_resampling = payload.get("ace_plus_resampling_diagnostics")
    if ace_resampling or ace_plus_resampling:
        lines.extend(
            [
                "",
                "## Resampling diagnostics",
                "",
                "ESS is reported as ESS divided by particle count. Events occur only during the SDE phase.",
                "",
                "| Metric | ACE | ACE+ |",
                "|---|---:|---:|",
            ]
        )
        for key in (
            "resampling_strategy",
            "ess_threshold_fraction",
            "number_of_resampling_events",
            "mean_events_per_condition_trial",
            "resampling_event_rate",
            "mean_ess_fraction_before_resampling",
            "median_ess_fraction_before_resampling",
            "min_ess_fraction_before_resampling",
            "mean_ess_fraction_at_resampling",
            "mean_unique_ancestors_at_resampling",
        ):
            lines.append(
                f"| {key} | {format_value((ace_resampling or {}).get(key))} | "
                f"{format_value((ace_plus_resampling or {}).get(key))} |"
            )
    lines.append("")
    return "\n".join(lines)


def read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def is_finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def finite_or_none(value: float | None) -> float | None:
    return float(value) if is_finite(value) else None


def format_number(value: object) -> str:
    if not isinstance(value, int | float) or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):.6g}"


def format_value(value: object) -> str:
    if isinstance(value, str):
        return value
    return format_number(value)


if __name__ == "__main__":
    main()
