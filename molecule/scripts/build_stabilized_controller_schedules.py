#!/usr/bin/env python3
"""Build temporally pooled RCPT candidates from one independent pilot trace."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-sampling-steps", type=int, required=True)
    parser.add_argument("--pilot-particles", type=int, required=True)
    parser.add_argument("--pilot-seed", type=int, required=True)
    parser.add_argument("--max-rank", type=int, required=True)
    parser.add_argument("--full-vcg-schedule", type=Path, required=True)
    parser.add_argument("--anchor-schedule", type=Path, required=True)
    parser.add_argument("--penalty-scales", type=float, nargs="+", required=True)
    parser.add_argument("--risk-window", type=int, default=21)
    parser.add_argument("--coefficient-window", type=int, default=9)
    parser.add_argument("--coefficient-clip", type=float, default=1.0)
    parser.add_argument("--alpha-epsilon", type=float, default=1e-12)
    return parser.parse_args()


def finite(row: dict[str, str], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Missing/non-numeric {key} at step {row.get('step')}") from error
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {key} at step {row.get('step')}")
    return value


def rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    if window == 1:
        return values.copy()
    radius = window // 2
    padded = np.pad(values, ((radius, radius),) + ((0, 0),) * (values.ndim - 1), mode="edge")
    return np.stack(
        [np.median(padded[index : index + window], axis=0) for index in range(len(values))]
    )


def gamma_label(value: float) -> str:
    return f"{value:.6g}".replace("-", "m").replace(".", "p")


def main() -> None:
    args = parse_args()
    if args.pilot_particles <= args.max_rank + 1:
        raise ValueError(
            "Stabilized fitting requires pilot_particles > max_rank + 1."
        )
    for name, value in (
        ("risk_window", args.risk_window),
        ("coefficient_window", args.coefficient_window),
    ):
        if value <= 0 or value % 2 == 0:
            raise ValueError(f"{name} must be a positive odd integer")
    if args.coefficient_clip <= 0 or not math.isfinite(args.coefficient_clip):
        raise ValueError("coefficient_clip must be positive and finite")
    scales = list(dict.fromkeys(float(value) for value in args.penalty_scales))
    if not scales or any(value < 0 or not math.isfinite(value) for value in scales):
        raise ValueError("penalty scales must be distinct, finite, and nonnegative")

    pilot_path = args.pilot_csv.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with pilot_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty pilot trace: {pilot_path}")
    lambda_indices = sorted(
        int(name.removeprefix("raw_lambda_"))
        for name in rows[0]
        if name.startswith("raw_lambda_")
        and name.removeprefix("raw_lambda_").isdigit()
    )
    if lambda_indices != list(range(len(lambda_indices))) or not lambda_indices:
        raise ValueError("Pilot trace requires contiguous raw_lambda_* columns")
    basis_names = [rows[0][f"basis_{index}_name"] for index in lambda_indices]
    for expected_step, row in enumerate(rows):
        if int(row["step"]) != expected_step:
            raise ValueError("Pilot steps must be contiguous from zero")
        if [row[f"basis_{index}_name"] for index in lambda_indices] != basis_names:
            raise ValueError(f"Basis changed at step {expected_step}")

    raw_coefficients = np.asarray(
        [
            [finite(row, f"raw_lambda_{index}") for index in lambda_indices]
            for row in rows
        ],
        dtype=float,
    )
    empirical_gain = np.asarray(
        [finite(row, "empirical_gain") for row in rows], dtype=float
    )
    base_penalty = np.asarray(
        [
            finite(row, "loo_residual")
            * finite(row, "effective_rank")
            / max(finite(row, "regression_effective_count"), 1e-12)
            for row in rows
        ],
        dtype=float,
    )
    loo_residual = np.asarray(
        [finite(row, "loo_residual") for row in rows], dtype=float
    )
    fallback = np.asarray(
        [int(float(row.get("fallback_event", "0"))) for row in rows], dtype=int
    )

    # Median pooling in log space keeps isolated high-leverage LOO explosions
    # from suppressing an extended portion of the schedule.
    pooled_gain = np.expm1(
        rolling_median(np.log1p(np.maximum(empirical_gain, 0.0)), args.risk_window)
    )
    pooled_penalty = np.expm1(
        rolling_median(np.log1p(np.maximum(base_penalty, 0.0)), args.risk_window)
    )
    pooled_loo = np.expm1(
        rolling_median(np.log1p(np.maximum(loo_residual, 0.0)), args.risk_window)
    )
    pooled_coefficients = rolling_median(
        raw_coefficients, args.coefficient_window
    )

    created = datetime.now(timezone.utc).isoformat()
    pilot_hash = hashlib.sha256(pilot_path.read_bytes()).hexdigest()
    candidates: list[dict[str, object]] = []
    for scale in scales:
        scaled_penalty = scale * pooled_penalty
        headroom = np.maximum(pooled_gain - scaled_penalty, 0.0)
        alpha = headroom / np.maximum(
            headroom + scaled_penalty, args.alpha_epsilon
        )
        alpha = np.clip(alpha, 0.0, 1.0)
        coefficients = np.clip(
            alpha[:, None] * pooled_coefficients,
            -args.coefficient_clip,
            args.coefficient_clip,
        )
        coefficients[fallback.astype(bool)] = 0.0
        alpha[fallback.astype(bool)] = 0.0
        label = gamma_label(scale)
        controller_name = f"frozen_candidate_g{label}"
        schedule_path = output_dir / f"gamma_{label}.json"
        steps = []
        for index, row in enumerate(rows):
            steps.append(
                {
                    "step": index,
                    "t": finite(row, "t"),
                    "coefficients": coefficients[index].tolist(),
                    "alpha": float(alpha[index]),
                    "H_hat": float(headroom[index]),
                    "P_hat": float(scaled_penalty[index]),
                    "empirical_gain": float(pooled_gain[index]),
                    "loo_residual": float(pooled_loo[index]),
                    "effective_rank": finite(row, "effective_rank"),
                    "regression_effective_count": finite(
                        row, "regression_effective_count"
                    ),
                    "max_leverage": finite(row, "max_leverage"),
                    "fallback_event": int(fallback[index]),
                    "clip_event": int(
                        np.any(
                            np.abs(alpha[index] * pooled_coefficients[index])
                            > args.coefficient_clip
                        )
                    ),
                }
            )
        payload = {
            "schema_version": 1,
            "controller_name": controller_name,
            "created_utc": created,
            "num_sampling_steps": args.num_sampling_steps,
            "num_sde_steps": len(steps),
            "basis_names": basis_names,
            "pilot": {
                "particles": args.pilot_particles,
                "seed": args.pilot_seed,
                "max_rank": args.max_rank,
                "diagnostics_csv": str(pilot_path),
                "diagnostics_sha256": pilot_hash,
            },
            "stabilization": {
                "penalty_scale": scale,
                "risk_window": args.risk_window,
                "coefficient_window": args.coefficient_window,
                "risk_pooling": "centered_rolling_median_log1p",
                "coefficient_pooling": "centered_rolling_median",
                "selected_on_disjoint_calibration": False,
            },
            "steps": steps,
        }
        schedule_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        candidates.append(
            {
                "controller_name": controller_name,
                "candidate_kind": "rank_restricted_rcpt",
                "penalty_scale": scale,
                "path": str(schedule_path),
            }
        )

    for kind, source_path, controller_name in (
        ("full_rank_vcg_reference", args.full_vcg_schedule, "frozen_candidate_full_vcg"),
        ("anchor_reference", args.anchor_schedule, "frozen_candidate_anchor"),
    ):
        source_path = source_path.expanduser().resolve()
        payload = json.loads(source_path.read_text())
        if payload.get("basis_names") != basis_names:
            raise ValueError(f"Reference schedule basis mismatch: {source_path}")
        if len(payload.get("steps", [])) != len(rows):
            raise ValueError(f"Reference schedule length mismatch: {source_path}")
        payload["controller_name"] = controller_name
        payload["stabilization"] = {
            "candidate_kind": kind,
            "selected_on_disjoint_calibration": False,
        }
        output_path = output_dir / f"{kind}.json"
        output_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        candidates.append(
            {
                "controller_name": controller_name,
                "candidate_kind": kind,
                "penalty_scale": None,
                "path": str(output_path),
            }
        )

    manifest = {
        "schema_version": 1,
        "pilot_csv": str(pilot_path),
        "pilot_sha256": pilot_hash,
        "pilot_particles": args.pilot_particles,
        "pilot_seed": args.pilot_seed,
        "max_rank": args.max_rank,
        "risk_window": args.risk_window,
        "coefficient_window": args.coefficient_window,
        "candidates": candidates,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    (output_dir / "hydra_shadow_list.txt").write_text(
        "[" + ",".join(str(row["path"]) for row in candidates) + "]\n"
    )
    print(f"wrote {output_dir / 'manifest.json'}")
    print(f"wrote {len(candidates)} stabilized controller candidates")


if __name__ == "__main__":
    main()
