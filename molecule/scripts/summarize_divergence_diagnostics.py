#!/usr/bin/env python3
"""Aggregate per-trial velocity-trick/Hutchinson errors by sampling timestep."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

PRIMARY_METRIC = "divergence_relative_l2_error"
BASE_METRICS = (
    PRIMARY_METRIC,
    "divergence_relative_abs_error_mean",
    "divergence_relative_abs_error_median",
    "divergence_relative_abs_error_max",
    "divergence_rmse",
    "velocitytrick_divergence_rms",
    "hutchinson_divergence_rms",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_paths = sorted(
        args.run_dir.glob("inference/*/trial_*_diagnostics/ace_plus_diagnostics.csv")
    )
    if not source_paths:
        raise FileNotFoundError(f"No ACE+ diagnostics CSV files found below {args.run_dir}.")

    rows = read_rows(source_paths)
    metric_names = list(BASE_METRICS)
    expert_metrics = sorted(
        {
            key
            for row in rows
            for key in row
            if key.startswith("divergence_relative_l2_error_expert_")
        },
        key=lambda key: int(key.rsplit("_", 1)[1]),
    )
    metric_names.extend(expert_metrics)
    by_step = aggregate_by_step(rows, metric_names)
    valid_rows = [row for row in rows if int(row["divergence_error_valid"]) == 1]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "divergence_error_by_timestep.csv"
    json_path = args.output_dir / "divergence_error_summary.json"
    write_csv(csv_path, by_step)

    primary_values = finite_values(valid_rows, PRIMARY_METRIC)
    summary = {
        "run_dir": str(args.run_dir.resolve()),
        "source_files": [str(path.resolve()) for path in source_paths],
        "num_source_files": len(source_paths),
        "num_rows": len(rows),
        "num_valid_rows": len(valid_rows),
        "num_warm_start_rows": len(rows) - len(valid_rows),
        "relative_error_definition": "||velocitytrick-hutchinson||_2 / max(||hutchinson||_2, epsilon)",
        "hutchinson_is_stochastic_reference": True,
        "mean_relative_l2_error": mean(primary_values),
        "median_relative_l2_error": median(primary_values),
        "p90_relative_l2_error": percentile(primary_values, 0.90),
        "p95_relative_l2_error": percentile(primary_values, 0.95),
        "max_relative_l2_error": max(primary_values, default=0.0),
        "per_timestep_csv": str(csv_path.resolve()),
    }
    json_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")


def read_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open(newline="") as handle:
            file_rows = list(csv.DictReader(handle))
        for row in file_rows:
            if PRIMARY_METRIC not in row or "divergence_error_valid" not in row:
                raise ValueError(f"Divergence comparison columns are missing from {path}.")
            row["source_file"] = str(path)
            rows.append(row)
    if not rows:
        raise ValueError("Divergence diagnostic files contain no rows.")
    return rows


def aggregate_by_step(
    rows: list[dict[str, str]],
    metric_names: list[str],
) -> list[dict[str, float | int]]:
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["step"])].append(row)

    output: list[dict[str, float | int]] = []
    for step in sorted(grouped):
        step_rows = grouped[step]
        valid_rows = [row for row in step_rows if int(row["divergence_error_valid"]) == 1]
        result: dict[str, float | int] = {
            "step": step,
            "t": mean(finite_values(step_rows, "t")),
            "num_rows": len(step_rows),
            "num_valid_rows": len(valid_rows),
            "num_warm_start_rows": len(step_rows) - len(valid_rows),
        }
        for metric in metric_names:
            values = finite_values(valid_rows, metric)
            result[f"{metric}_mean"] = mean(values)
            result[f"{metric}_median"] = median(values)
            result[f"{metric}_std"] = statistics.pstdev(values) if len(values) > 1 else 0.0
        output.append(result)
    return output


def finite_values(rows: list[dict[str, str]], key: str) -> list[float]:
    values = []
    for row in rows:
        try:
            value = float(row[key])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return values


def mean(values: list[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = quantile * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def write_csv(path: Path, rows: list[dict[str, float | int]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty timestep summary.")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
