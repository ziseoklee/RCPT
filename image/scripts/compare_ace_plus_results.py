#!/usr/bin/env python3
"""Compare completed COCO-MIG ACE and ACE+ evaluations."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument(
        "--image-run-prefix",
        default=None,
        help="Image-directory prefix when metric names include a level suffix.",
    )
    parser.add_argument("--level", type=int, choices=range(5), default=None)
    parser.add_argument("--backbones", nargs="+", default=["sd15", "sd21"])
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def flatten_metrics(payload: dict[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, value in payload.items():
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            metrics[key] = float(value)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if isinstance(item, (int, float)) and math.isfinite(float(item)):
                    metrics[f"{key}_{index}"] = float(item)
    return metrics


def keep_requested_level(metrics: dict[str, float], level: int | None) -> dict[str, float]:
    if level is None:
        return metrics
    selected: dict[str, float] = {}
    for key, value in metrics.items():
        match = re.search(r"_level(?:_success)?_ratio_(\d+)$|_level_(\d+)$", key)
        metric_level = next((int(group) for group in match.groups() if group is not None), None) if match else None
        if metric_level is None or metric_level == level:
            selected[key] = value
    return selected


def summarize_diagnostics(path: Path, level: int | None) -> dict[str, Any] | None:
    if not path.exists():
        return None
    records_by_key: dict[str, dict[str, Any]] = {}
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if level is not None and int(record.get("level", -1)) != level:
                continue
            records_by_key[str(record["sample_key"])] = record
    records = list(records_by_key.values())
    if not records:
        return None
    aggregate_keys = {
        "mean_var_anchor": "mean_var_anchor",
        "mean_var_selected": "mean_var_selected",
        "mean_r2": "mean_r2",
        "mean_cess_improvement": "mean_cess_improvement",
    }
    summary: dict[str, Any] = {"num_images_with_diagnostics": len(records)}
    for source_key, output_key in aggregate_keys.items():
        values = [float(record[source_key]) for record in records if source_key in record]
        if values:
            summary[output_key] = sum(values) / len(values)
    return summary


def summarize_resampling_records(path: Path, level: int | None) -> dict[str, Any] | None:
    if not path.exists():
        return None
    records_by_key: dict[str, dict[str, Any]] = {}
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if level is not None and int(record.get("level", -1)) != level:
                continue
            records_by_key[str(record["sample_key"])] = record
    records = list(records_by_key.values())
    if not records:
        return None

    def mean(key: str) -> float:
        values = [float(record[key]) for record in records if key in record]
        return sum(values) / len(values)

    return {
        "num_images_with_diagnostics": len(records),
        "resample_mode": records[0]["resample_mode"],
        "ess_threshold": records[0]["ess_threshold"],
        "ess_threshold_particles": records[0]["ess_threshold_particles"],
        "total_resampling_events": sum(int(record["number_of_resampling_steps"]) for record in records),
        "mean_resampling_events_per_image": mean("number_of_resampling_steps"),
        "mean_normalized_ess_after_increment": mean("mean_normalized_ess_after_increment"),
        "minimum_normalized_ess_after_increment": min(
            float(record["minimum_normalized_ess_after_increment"]) for record in records
        ),
    }


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required result does not exist: {path}")
    return json.loads(path.read_text())


def comparison_rows(
    backbone: str,
    ace: dict[str, float],
    ace_plus: dict[str, float],
) -> list[dict[str, Any]]:
    rows = []
    for metric in sorted(set(ace) | set(ace_plus)):
        ace_value = ace.get(metric)
        plus_value = ace_plus.get(metric)
        delta = None if ace_value is None or plus_value is None else plus_value - ace_value
        relative = None
        if delta is not None and ace_value != 0.0:
            relative = 100.0 * delta / abs(ace_value)
        winner = ""
        if delta is not None:
            if math.isclose(delta, 0.0, rel_tol=1e-9, abs_tol=1e-12):
                winner = "tie"
            else:
                # Every scalar reported by the COCO-MIG evaluator is a
                # similarity, success ratio, or IoU for which higher is better.
                winner = "ACE+" if delta > 0.0 else "ACE"
        rows.append(
            {
                "backbone": backbone,
                "metric": metric,
                "ACE": ace_value,
                "ACE_PLUS": plus_value,
                "delta_ACE_PLUS_minus_ACE": delta,
                "relative_change_percent": relative,
                "preferred_direction": "higher",
                "winner": winner,
            }
        )
    return rows


def format_number(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# ACE vs ACE+ COCO-MIG comparison",
        "",
        f"- Run prefix: `{payload['run_prefix']}`",
        f"- Image root: `{payload['image_root']}`",
        f"- Result root: `{payload['result_root']}`",
        "",
        "All evaluator metrics are higher-is-better. Positive deltas favor ACE+.",
        "",
        "| Backbone | Metric | ACE | ACE+ | Delta | Change (%) | Winner |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]
    for row in payload["metrics"]:
        lines.append(
            "| {backbone} | {metric} | {ace} | {plus} | {delta} | {relative} | {winner} |".format(
                backbone=row["backbone"],
                metric=row["metric"],
                ace=format_number(row["ACE"]),
                plus=format_number(row["ACE_PLUS"]),
                delta=format_number(row["delta_ACE_PLUS_minus_ACE"]),
                relative=format_number(row["relative_change_percent"]),
                winner=row["winner"] or "—",
            )
        )

    diagnostics = payload.get("ace_plus_diagnostics", {})
    if diagnostics:
        lines.extend(
            [
                "",
                "## ACE+ proposal diagnostics",
                "",
                "These are local same-particle variance diagnostics, not a global optimality claim.",
                "",
                "| Backbone | Images | Anchor variance | Selected variance | Mean R² | CESS improvement |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for backbone, summary in diagnostics.items():
            lines.append(
                "| {backbone} | {count} | {anchor} | {selected} | {r2} | {cess} |".format(
                    backbone=backbone,
                    count=format_number(summary.get("num_images_with_diagnostics")),
                    anchor=format_number(summary.get("mean_var_anchor")),
                    selected=format_number(summary.get("mean_var_selected")),
                    r2=format_number(summary.get("mean_r2")),
                    cess=format_number(summary.get("mean_cess_improvement")),
                )
            )

    resampling = payload.get("resampling_diagnostics", {})
    if resampling:
        lines.extend(
            [
                "",
                "## ESS and resampling diagnostics",
                "",
                "Normalized ESS is ESS divided by the number of particles.",
                "",
                "| Backbone | Method | Images | Mode | Threshold | Events | Events/image | Mean ESS/N | Min ESS/N |",
                "|---|---|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for backbone, methods in resampling.items():
            for method, summary in methods.items():
                lines.append(
                    "| {backbone} | {method} | {count} | {mode} | {threshold} | {events} | {events_per_image} | {mean_ess} | {min_ess} |".format(
                        backbone=backbone,
                        method=method.upper(),
                        count=format_number(summary.get("num_images_with_diagnostics")),
                        mode=summary.get("resample_mode", "—"),
                        threshold=format_number(summary.get("ess_threshold")),
                        events=format_number(summary.get("total_resampling_events")),
                        events_per_image=format_number(summary.get("mean_resampling_events_per_image")),
                        mean_ess=format_number(summary.get("mean_normalized_ess_after_increment")),
                        min_ess=format_number(summary.get("minimum_normalized_ess_after_increment")),
                    )
                )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    image_run_prefix = args.image_run_prefix or args.run_prefix
    rows: list[dict[str, Any]] = []
    diagnostics: dict[str, dict[str, Any]] = {}
    resampling_diagnostics: dict[str, dict[str, dict[str, Any]]] = {}
    source_files: dict[str, dict[str, str]] = {}
    for backbone in args.backbones:
        names = {
            "ace": f"{args.run_prefix}_{backbone}_ace",
            "ace_plus": f"{args.run_prefix}_{backbone}_ace_plus",
        }
        ace_path = args.result_root / f"metric_{names['ace']}.json"
        plus_path = args.result_root / f"metric_{names['ace_plus']}.json"
        rows.extend(
            comparison_rows(
                backbone,
                keep_requested_level(flatten_metrics(read_json(ace_path)), args.level),
                keep_requested_level(flatten_metrics(read_json(plus_path)), args.level),
            )
        )
        diagnostic_path = (
            args.image_root
            / f"{image_run_prefix}_{backbone}_ace_plus"
            / "ace_plus_diagnostics.jsonl"
        )
        diagnostic_summary = summarize_diagnostics(diagnostic_path, args.level)
        if diagnostic_summary is not None:
            diagnostics[backbone] = diagnostic_summary
        method_resampling: dict[str, dict[str, Any]] = {}
        for method in ("ace", "ace_plus"):
            resampling_path = (
                args.image_root
                / f"{image_run_prefix}_{backbone}_{method}"
                / "resampling_diagnostics.jsonl"
            )
            resampling_summary = summarize_resampling_records(resampling_path, args.level)
            if resampling_summary is not None:
                method_resampling[method] = resampling_summary
        if method_resampling:
            resampling_diagnostics[backbone] = method_resampling
        source_files[backbone] = {"ace": str(ace_path), "ace_plus": str(plus_path)}

    payload = {
        "run_prefix": args.run_prefix,
        "image_run_prefix": image_run_prefix,
        "level": args.level,
        "image_root": str(args.image_root.resolve()),
        "result_root": str(args.result_root.resolve()),
        "source_files": source_files,
        "metrics": rows,
        "ace_plus_diagnostics": diagnostics,
        "resampling_diagnostics": resampling_diagnostics,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "ace_vs_ace_plus.csv"
    json_path = args.output_dir / "ace_vs_ace_plus.json"
    markdown_path = args.output_dir / "ace_vs_ace_plus.md"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    markdown_path.write_text(render_markdown(payload))
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    print(f"wrote {markdown_path}")


if __name__ == "__main__":
    main()
