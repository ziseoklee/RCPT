#!/usr/bin/env python3
"""Convert one pilot ACE+ diagnostic trace into a frozen deployment schedule."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--controller-name",
        required=True,
        help=(
            "Schedule identifier. It must start with 'frozen_' and contain only "
            "letters, digits, and underscores."
        ),
    )
    parser.add_argument("--num-sampling-steps", type=int, required=True)
    parser.add_argument("--pilot-particles", type=int, required=True)
    parser.add_argument("--pilot-seed", type=int, required=True)
    parser.add_argument(
        "--coefficient-prefix",
        choices=("lambda_", "raw_lambda_", "directloo_lambda_"),
        default="lambda_",
        help=(
            "Diagnostic coefficient columns to freeze. Use raw_lambda_ to "
            "reconstruct ordinary VCG from an RCPT fit on the identical pilot."
        ),
    )
    parser.add_argument(
        "--zero",
        action="store_true",
        help="Use the pilot only as a time/basis template and write zero coefficients.",
    )
    parser.add_argument(
        "--coefficient-scale",
        type=float,
        default=1.0,
        help="Fixed scalar shrinkage applied to every pilot coefficient.",
    )
    parser.add_argument(
        "--ema-beta",
        type=float,
        default=0.0,
        help=(
            "Causal temporal EMA coefficient in [0,1). Zero leaves the schedule "
            "unsmoothed."
        ),
    )
    parser.add_argument(
        "--norm-clip",
        type=float,
        default=None,
        help="Optional per-step L2 norm cap applied after scaling and smoothing.",
    )
    return parser.parse_args()


def finite(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    result = default if value == "" else float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite {key} at pilot step {row.get('step')}.")
    return result


def main() -> None:
    args = parse_args()
    if args.num_sampling_steps <= 0 or args.pilot_particles <= 0:
        raise ValueError("Sampling steps and pilot particles must be positive.")
    if not re.fullmatch(r"frozen_[A-Za-z0-9_]+", args.controller_name):
        raise ValueError(
            "controller-name must start with 'frozen_' and contain only "
            "letters, digits, and underscores."
        )
    if not math.isfinite(args.coefficient_scale) or args.coefficient_scale < 0:
        raise ValueError("coefficient-scale must be finite and nonnegative.")
    if not math.isfinite(args.ema_beta) or not 0.0 <= args.ema_beta < 1.0:
        raise ValueError("ema-beta must be finite and lie in [0,1).")
    if args.norm_clip is not None and (
        not math.isfinite(args.norm_clip) or args.norm_clip <= 0
    ):
        raise ValueError("norm-clip must be a positive finite value or omitted.")
    if args.zero and (
        args.coefficient_scale != 1.0
        or args.ema_beta != 0.0
        or args.norm_clip is not None
    ):
        raise ValueError(
            "--zero cannot be combined with coefficient scaling, EMA, or norm clipping."
        )
    pilot_path = args.pilot_csv.expanduser().resolve()
    if not pilot_path.is_file():
        raise FileNotFoundError(pilot_path)

    with pilot_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Pilot diagnostic trace is empty: {pilot_path}")

    coefficient_prefix = args.coefficient_prefix
    lambda_indices = sorted(
        int(name.removeprefix(coefficient_prefix))
        for name in rows[0]
        if name.startswith(coefficient_prefix)
        and name.removeprefix(coefficient_prefix).isdigit()
    )
    if lambda_indices != list(range(len(lambda_indices))) or not lambda_indices:
        raise ValueError(
            f"Pilot CSV must have contiguous {coefficient_prefix}0, "
            f"{coefficient_prefix}1, ... columns."
        )
    basis_names = [rows[0][f"basis_{index}_name"] for index in lambda_indices]
    if any(not name for name in basis_names):
        raise ValueError("Pilot CSV is missing one or more basis names.")

    raw_coefficients: list[list[float]] = []
    for row in rows:
        raw_coefficients.append(
            [
                0.0
                if args.zero
                else finite(row, f"{coefficient_prefix}{index}")
                for index in lambda_indices
            ]
        )

    transformed_coefficients: list[list[float]] = []
    ema_state: list[float] | None = None
    for values in raw_coefficients:
        transformed = [args.coefficient_scale * value for value in values]
        if args.ema_beta > 0.0:
            if ema_state is None:
                ema_state = transformed
            else:
                ema_state = [
                    args.ema_beta * previous
                    + (1.0 - args.ema_beta) * current
                    for previous, current in zip(
                        ema_state, transformed, strict=True
                    )
                ]
            transformed = list(ema_state)
        if args.norm_clip is not None:
            norm = math.sqrt(sum(value * value for value in transformed))
            if norm > args.norm_clip:
                factor = args.norm_clip / norm
                transformed = [factor * value for value in transformed]
        transformed_coefficients.append(transformed)

    steps: list[dict[str, object]] = []
    for expected_step, row in enumerate(rows):
        step = int(row["step"])
        if step != expected_step:
            raise ValueError("Pilot diagnostics must contain contiguous steps beginning at zero.")
        row_basis = [row[f"basis_{index}_name"] for index in lambda_indices]
        if row_basis != basis_names:
            raise ValueError(f"Pilot basis changed at step {step}.")
        coefficients = transformed_coefficients[expected_step]
        basis_context = None
        context_indices = sorted(
            int(name.removeprefix("basis_logq_center_"))
            for name in row
            if name.startswith("basis_logq_center_")
            and name.removeprefix("basis_logq_center_").isdigit()
        )
        if context_indices:
            if context_indices != list(range(len(context_indices))):
                raise ValueError("Basis log-q context indices must be contiguous.")
            basis_context = {
                "relative_logq_center": [
                    finite(row, f"basis_logq_center_{index}")
                    for index in context_indices
                ],
                "relative_logq_scale": [
                    finite(row, f"basis_logq_scale_{index}")
                    for index in context_indices
                ],
            }
        is_directloo = coefficient_prefix == "directloo_lambda_"
        step_payload = {
                "step": step,
                "t": finite(row, "t"),
                "coefficients": coefficients,
                "alpha": (
                    0.0
                    if args.zero
                    else 1.0
                    if coefficient_prefix == "raw_lambda_"
                    else args.coefficient_scale * finite(
                        row, "directloo_alpha" if is_directloo else "alpha", 1.0
                    )
                ),
                "H_hat": finite(row, "directloo_H_hat" if is_directloo else "H_hat"),
                "P_hat": finite(row, "directloo_P_hat" if is_directloo else "P_hat"),
                "empirical_gain": finite(row, "empirical_gain"),
                "loo_residual": finite(
                    row, "directloo_loss_selected" if is_directloo else "loo_residual"
                ),
                "effective_rank": finite(row, "effective_rank"),
                "regression_effective_count": finite(row, "regression_effective_count"),
                "max_leverage": 0.0 if is_directloo else finite(row, "max_leverage"),
                "fallback_event": (
                    0 if args.zero else int(float(row.get(
                        "directloo_fallback_event" if is_directloo else "fallback_event", "0"
                    )))
                ),
                "clip_event": (
                    0 if args.zero else int(float(row.get(
                        "directloo_clip_event" if is_directloo else "clip_event", "0"
                    )))
                ),
            }
        if is_directloo:
            step_payload["loo_quadratic"] = {
                "constant": finite(row, "directloo_quadratic_constant"),
                "linear": finite(row, "directloo_quadratic_linear"),
                "curvature": finite(row, "directloo_quadratic_curvature"),
                "loss_alpha_0": finite(row, "directloo_loss_alpha_0"),
                "loss_alpha_1": finite(row, "directloo_loss_alpha_1"),
                "loss_selected": finite(row, "directloo_loss_selected"),
            }
        if basis_context is not None:
            step_payload["basis_context"] = basis_context
        steps.append(step_payload)

    payload = {
        "schema_version": 1,
        "controller_name": args.controller_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "num_sampling_steps": args.num_sampling_steps,
        "num_sde_steps": len(steps),
        "basis_names": basis_names,
        "pilot": {
            "particles": args.pilot_particles,
            "seed": args.pilot_seed,
            "diagnostics_csv": str(pilot_path),
            "diagnostics_sha256": hashlib.sha256(pilot_path.read_bytes()).hexdigest(),
            "zero_schedule": args.zero,
        },
        "postfit_transform": {
            "coefficient_prefix": coefficient_prefix,
            "coefficient_scale": args.coefficient_scale,
            "ema_beta": args.ema_beta,
            "norm_clip": args.norm_clip,
            "order": ["coefficient_scale", "causal_ema", "l2_norm_clip"],
        },
        "steps": steps,
    }
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"wrote {output_path}")
    print(
        f"controller={args.controller_name} steps={len(steps)} "
        f"basis={len(basis_names)} pilot_N={args.pilot_particles}"
    )


if __name__ == "__main__":
    main()
