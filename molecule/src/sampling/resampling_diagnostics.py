"""Resampling trigger and event logging shared by ACE and ACE+."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any, Sequence


EVENT_COLUMNS = (
    "step",
    "t",
    "phase",
    "sampler",
    "apply_feynman_kac_correction",
    "resampling_strategy",
    "resampling_step_interval",
    "do_resample",
    "resampling_eligible",
    "ess_before_resampling",
    "ess_fraction",
    "ess_threshold_fraction",
    "ess_threshold_absolute",
    "criterion_met",
    "resampled",
    "num_unique_ancestors",
    "max_offspring",
    "ancestry",
    "num_unique_initial_lineages",
    "initial_lineage_ancestry",
)


def resampling_checkpoint_met(
    *,
    strategy: str,
    step: int,
    step_interval: int,
) -> bool:
    """Return whether this step is eligible for the configured decision rule."""
    normalized_strategy = strategy.lower()
    if normalized_strategy == "fixed_interval":
        return step % step_interval == 0
    if normalized_strategy == "ess_threshold":
        return True
    if normalized_strategy == "ess_threshold_interval":
        # Check after each complete block of ``step_interval`` SDE updates.
        return (step + 1) % step_interval == 0
    raise ValueError(
        f"Unsupported resampling strategy {strategy!r}; expected "
        "'fixed_interval', 'ess_threshold', or 'ess_threshold_interval'."
    )


def resampling_criterion_met(
    *,
    strategy: str,
    step: int,
    step_interval: int,
    ess: float,
    batch_size: int,
    ess_threshold: float,
) -> bool:
    """Return the strategy criterion; the caller separately applies ``do_resample``."""
    normalized_strategy = strategy.lower()
    if normalized_strategy == "fixed_interval":
        return resampling_checkpoint_met(
            strategy=strategy,
            step=step,
            step_interval=step_interval,
        )
    if normalized_strategy == "ess_threshold":
        # Deliberately strict: equality with the threshold does not resample.
        return ess < ess_threshold * batch_size
    if normalized_strategy == "ess_threshold_interval":
        return resampling_checkpoint_met(
            strategy=strategy,
            step=step,
            step_interval=step_interval,
        ) and ess < ess_threshold * batch_size
    raise ValueError(
        f"Unsupported resampling strategy {strategy!r}; expected "
        "'fixed_interval', 'ess_threshold', or 'ess_threshold_interval'."
    )


def resolve_resampling_diagnostics_path(
    configured_path: str | None,
    diagnostics_dir: Path | None,
) -> Path | None:
    if configured_path:
        path = Path(configured_path)
        return path if path.suffix.lower() == ".csv" else path / "resampling_events.csv"
    if diagnostics_dir is None:
        return None
    return Path(diagnostics_dir) / "resampling_events.csv"


def save_resampling_events(
    rows: Sequence[dict[str, float | int | str]],
    *,
    csv_path: Path,
    sampler: str,
    batch_size: int,
    total_steps: int,
    strategy: str,
    step_interval: int,
    ess_threshold: float,
) -> dict[str, Any]:
    """Write a per-timestep event log and its per-trial summary."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EVENT_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_resampling_rows(
        rows,
        sampler=sampler,
        batch_size=batch_size,
        total_steps=total_steps,
        strategy=strategy,
        step_interval=step_interval,
        ess_threshold=ess_threshold,
    )
    summary["events_csv"] = str(csv_path)
    summary_path = csv_path.with_name("resampling_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def summarize_resampling_rows(
    rows: Sequence[dict[str, float | int | str]],
    *,
    sampler: str,
    batch_size: int,
    total_steps: int,
    strategy: str,
    step_interval: int,
    ess_threshold: float,
) -> dict[str, Any]:
    sde_rows = [row for row in rows if row["phase"] == "sde"]
    eligible_rows = [row for row in sde_rows if int(row["resampling_eligible"]) == 1]
    event_rows = [row for row in eligible_rows if int(row["resampled"]) == 1]
    ess_fractions = [float(row["ess_fraction"]) for row in eligible_rows]
    event_ess_fractions = [float(row["ess_fraction"]) for row in event_rows]
    unique_at_events = [float(row["num_unique_ancestors"]) for row in event_rows]
    lineage_counts = [
        float(row["num_unique_initial_lineages"])
        for row in rows
        if "num_unique_initial_lineages" in row
    ]
    event_lineage_counts = [
        float(row["num_unique_initial_lineages"])
        for row in event_rows
        if "num_unique_initial_lineages" in row
    ]
    terminal_lineages = lineage_counts[-1] if lineage_counts else None
    return {
        "sampler": sampler,
        "resampling_strategy": strategy,
        "resampling_step_interval": step_interval,
        "ess_threshold_fraction": ess_threshold,
        "ess_threshold_absolute": ess_threshold * batch_size,
        "batch_size": batch_size,
        "num_sampling_steps": total_steps,
        "num_timesteps_logged": len(rows),
        "num_sde_steps": len(sde_rows),
        "num_eligible_sde_steps": len(eligible_rows),
        "number_of_resampling_events": len(event_rows),
        "resampling_event_rate": len(event_rows) / max(len(eligible_rows), 1),
        "mean_ess_fraction_before_resampling": _mean_or_none(ess_fractions),
        "median_ess_fraction_before_resampling": _median_or_none(ess_fractions),
        "min_ess_fraction_before_resampling": min(ess_fractions) if ess_fractions else None,
        "mean_ess_fraction_at_resampling": _mean_or_none(event_ess_fractions),
        "mean_unique_ancestors_at_resampling": _mean_or_none(unique_at_events),
        "mean_unique_ancestor_fraction_at_resampling": (
            _mean_or_none(unique_at_events) / batch_size if unique_at_events else None
        ),
        "mean_unique_initial_lineages_at_resampling": _mean_or_none(event_lineage_counts),
        "min_unique_initial_lineages": min(lineage_counts) if lineage_counts else None,
        "terminal_unique_initial_lineages": terminal_lineages,
        "terminal_unique_initial_lineage_fraction": (
            terminal_lineages / batch_size if terminal_lineages is not None else None
        ),
    }


def aggregate_resampling_logs(log_paths: Sequence[Path], output_dir: Path) -> dict[str, Any]:
    """Aggregate all per-trial logs in one benchmark run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    combined: list[dict[str, str]] = []
    for path in log_paths:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                combined.append(
                    {
                        "condition_id": path.parents[1].name,
                        "trial_id": path.parent.name.removeprefix("trial_").removesuffix("_diagnostics"),
                        **row,
                    }
                )

    combined_path = output_dir / "resampling_events.csv"
    fieldnames = ["condition_id", "trial_id", *EVENT_COLUMNS]
    with combined_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(combined)

    eligible_rows = [
        row
        for row in combined
        if row["phase"] == "sde" and int(row["resampling_eligible"]) == 1
    ]
    event_rows = [row for row in eligible_rows if int(row["resampled"]) == 1]
    condition_trials = {(row["condition_id"], row["trial_id"]) for row in combined}
    ess_fractions = [float(row["ess_fraction"]) for row in eligible_rows]
    event_ess = [float(row["ess_fraction"]) for row in event_rows]
    unique_at_events = [float(row["num_unique_ancestors"]) for row in event_rows]
    lineage_counts = [
        float(row["num_unique_initial_lineages"])
        for row in combined
        if row.get("num_unique_initial_lineages", "") != ""
    ]
    terminal_lineage_counts: list[float] = []
    for condition_id, trial_id in condition_trials:
        trial_rows = [
            row
            for row in combined
            if row["condition_id"] == condition_id and row["trial_id"] == trial_id
        ]
        trial_lineages = [
            float(row["num_unique_initial_lineages"])
            for row in trial_rows
            if row.get("num_unique_initial_lineages", "") != ""
        ]
        if trial_lineages:
            terminal_lineage_counts.append(trial_lineages[-1])
    batch_sizes = {
        float(row["ess_threshold_absolute"]) / float(row["ess_threshold_fraction"])
        for row in combined
        if float(row["ess_threshold_fraction"]) > 0
    }
    batch_size = next(iter(batch_sizes)) if len(batch_sizes) == 1 else None
    strategies = {row["resampling_strategy"] for row in combined}
    step_intervals = {
        int(row["resampling_step_interval"])
        for row in combined
        if row.get("resampling_step_interval", "") != ""
    }
    thresholds = {float(row["ess_threshold_fraction"]) for row in combined}
    samplers = {row["sampler"] for row in combined}
    summary: dict[str, Any] = {
        "sampler": next(iter(samplers)) if len(samplers) == 1 else "mixed",
        "resampling_strategy": next(iter(strategies)) if len(strategies) == 1 else "mixed",
        "resampling_step_interval": (
            next(iter(step_intervals)) if len(step_intervals) == 1 else None
        ),
        "ess_threshold_fraction": next(iter(thresholds)) if len(thresholds) == 1 else None,
        "num_condition_trials": len(condition_trials),
        "num_timesteps_logged": len(combined),
        "num_eligible_sde_steps": len(eligible_rows),
        "number_of_resampling_events": len(event_rows),
        "mean_events_per_condition_trial": len(event_rows) / max(len(condition_trials), 1),
        "resampling_event_rate": len(event_rows) / max(len(eligible_rows), 1),
        "mean_ess_fraction_before_resampling": _mean_or_none(ess_fractions),
        "median_ess_fraction_before_resampling": _median_or_none(ess_fractions),
        "min_ess_fraction_before_resampling": min(ess_fractions) if ess_fractions else None,
        "mean_ess_fraction_at_resampling": _mean_or_none(event_ess),
        "mean_unique_ancestors_at_resampling": _mean_or_none(unique_at_events),
        "mean_unique_ancestor_fraction_at_resampling": (
            _mean_or_none(unique_at_events) / batch_size
            if unique_at_events and batch_size is not None
            else None
        ),
        "min_unique_initial_lineages": min(lineage_counts) if lineage_counts else None,
        "mean_terminal_unique_initial_lineages": _mean_or_none(terminal_lineage_counts),
        "mean_terminal_unique_initial_lineage_fraction": (
            _mean_or_none(terminal_lineage_counts) / batch_size
            if terminal_lineage_counts and batch_size is not None
            else None
        ),
        "events_csv": str(combined_path),
    }
    (output_dir / "resampling_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def _mean_or_none(values: Sequence[float]) -> float | None:
    finite = [value for value in values if math.isfinite(value)]
    return mean(finite) if finite else None


def _median_or_none(values: Sequence[float]) -> float | None:
    finite = [value for value in values if math.isfinite(value)]
    return median(finite) if finite else None
