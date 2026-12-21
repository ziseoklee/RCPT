#!/usr/bin/env python3
"""Build the frozen schedules used by the scaffold component-risk matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ALPHA_GRID = tuple(index / 8 for index in range(9))


def parse_key_value(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected LABEL=PATH")
    label, raw_path = value.split("=", 1)
    if not re.fullmatch(r"[a-z0-9_]+", label):
        raise argparse.ArgumentTypeError(
            "schedule labels may contain only lowercase letters, digits, and underscores"
        )
    return label, Path(raw_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-core-pilot-csv", type=Path, required=True)
    parser.add_argument("--rank2-pilot-csv", type=Path, required=True)
    parser.add_argument("--stabilized-manifest", type=Path, required=True)
    parser.add_argument("--anchor-schedule", type=Path, required=True)
    parser.add_argument("--reference-vcg-schedule", type=Path, required=True)
    parser.add_argument("--num-sampling-steps", type=int, required=True)
    parser.add_argument(
        "--ridge-schedule",
        action="append",
        default=[],
        type=parse_key_value,
        metavar="LABEL=PATH",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def finite(row: dict[str, str], key: str, default: float = 0.0) -> float:
    raw = row.get(key, "")
    result = default if raw == "" else float(raw)
    if not math.isfinite(result):
        raise ValueError(f"nonfinite {key} at step {row.get('step')}")
    return result


def read_trace(path: Path) -> tuple[list[dict[str, str]], list[str], list[int]]:
    resolved = path.expanduser().resolve()
    with resolved.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty pilot trace: {resolved}")
    indices = sorted(
        int(name.removeprefix("lambda_"))
        for name in rows[0]
        if name.startswith("lambda_")
        and name.removeprefix("lambda_").isdigit()
    )
    if not indices or indices != list(range(len(indices))):
        raise ValueError(f"pilot trace lacks contiguous lambda columns: {resolved}")
    raw_indices = sorted(
        int(name.removeprefix("raw_lambda_"))
        for name in rows[0]
        if name.startswith("raw_lambda_")
        and name.removeprefix("raw_lambda_").isdigit()
    )
    if raw_indices != indices:
        raise ValueError(f"pilot trace lacks matching raw_lambda columns: {resolved}")
    basis = [rows[0][f"basis_{index}_name"] for index in indices]
    for expected, row in enumerate(rows):
        if int(row["step"]) != expected:
            raise ValueError(f"noncontiguous pilot steps: {resolved}")
        if [row[f"basis_{index}_name"] for index in indices] != basis:
            raise ValueError(f"basis changes at step {expected}: {resolved}")
    return rows, basis, indices


def schedule_from_trace(
    *,
    trace_path: Path,
    coefficient_prefix: str,
    controller_name: str,
    num_sampling_steps: int,
) -> dict[str, Any]:
    rows, basis, indices = read_trace(trace_path)
    use_selected = coefficient_prefix == "lambda_"
    steps = []
    for index, row in enumerate(rows):
        coefficients = [
            finite(row, f"{coefficient_prefix}{basis_index}")
            for basis_index in indices
        ]
        steps.append(
            {
                "step": index,
                "t": finite(row, "t"),
                "coefficients": coefficients,
                "alpha": finite(row, "alpha", 1.0) if use_selected else 1.0,
                "H_hat": finite(row, "H_hat"),
                "P_hat": finite(row, "P_hat"),
                "empirical_gain": finite(row, "empirical_gain"),
                "loo_residual": finite(row, "loo_residual"),
                "effective_rank": finite(row, "effective_rank"),
                "regression_effective_count": finite(
                    row, "regression_effective_count"
                ),
                "max_leverage": finite(row, "max_leverage"),
                "fallback_event": int(float(row.get("fallback_event", "0"))),
                "clip_event": int(float(row.get("clip_event", "0"))),
            }
        )
    resolved = trace_path.expanduser().resolve()
    return {
        "schema_version": 1,
        "controller_name": controller_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "num_sampling_steps": num_sampling_steps,
        "num_sde_steps": len(steps),
        "basis_names": basis,
        "component_source": {
            "kind": "pilot_trace",
            "coefficient_prefix": coefficient_prefix,
            "path": str(resolved),
            "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
        },
        "steps": steps,
    }


def load_schedule(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    payload = json.loads(resolved.read_text())
    if not payload.get("steps") or not payload.get("basis_names"):
        raise ValueError(f"invalid frozen schedule: {resolved}")
    payload["component_source"] = {
        "kind": "frozen_schedule",
        "path": str(resolved),
        "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
    }
    return payload


def renamed(payload: dict[str, Any], controller_name: str) -> dict[str, Any]:
    result = json.loads(json.dumps(payload))
    result["controller_name"] = controller_name
    return result


def scaled(
    payload: dict[str, Any], controller_name: str, coefficient_scale: float
) -> dict[str, Any]:
    result = renamed(payload, controller_name)
    for step in result["steps"]:
        step["coefficients"] = [
            coefficient_scale * float(value) for value in step["coefficients"]
        ]
        step["alpha"] = coefficient_scale
    result["component_transform"] = {
        "kind": "fixed_coefficient_scale",
        "scale": coefficient_scale,
    }
    return result


def temporally_pooled_raw_schedule(
    *,
    trace_path: Path,
    controller_name: str,
    num_sampling_steps: int,
    coefficient_window: int,
) -> dict[str, Any]:
    if coefficient_window <= 0 or coefficient_window % 2 == 0:
        raise ValueError("coefficient_window must be a positive odd integer")
    result = schedule_from_trace(
        trace_path=trace_path,
        coefficient_prefix="raw_lambda_",
        controller_name=controller_name,
        num_sampling_steps=num_sampling_steps,
    )
    original = [
        [float(value) for value in step["coefficients"]]
        for step in result["steps"]
    ]
    radius = coefficient_window // 2
    for step_index, step in enumerate(result["steps"]):
        start = step_index - radius
        pooled = []
        for basis_index in range(len(original[0])):
            values = [
                original[min(max(index, 0), len(original) - 1)][basis_index]
                for index in range(start, start + coefficient_window)
            ]
            pooled.append(statistics.median(values))
        step["coefficients"] = pooled
        step["alpha"] = 1.0
        # This is the VCG pooling control: it must not inherit an RCPT
        # numerical/LOO fallback from the trace that supplied raw coefficients.
        step["fallback_event"] = 0
    result["component_transform"] = {
        "kind": "centered_rolling_coefficient_median",
        "window": coefficient_window,
        "inherits_rcpt_fallback": False,
    }
    return result


def gamma_key(value: float) -> str:
    return f"{value:.6g}".replace("-", "m").replace(".", "p")


def main() -> None:
    args = parse_args()
    if args.num_sampling_steps <= 0:
        raise ValueError("num-sampling-steps must be positive")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    stabilized_path = args.stabilized_manifest.expanduser().resolve()
    stabilized = json.loads(stabilized_path.read_text())
    coefficient_window = int(stabilized["coefficient_window"])
    gamma_sources: dict[float, Path] = {}
    for row in stabilized["candidates"]:
        if row.get("candidate_kind") != "rank_restricted_rcpt":
            continue
        gamma_sources[float(row["penalty_scale"])] = Path(row["path"])
    required_gamma = {0.0, 0.125, 0.25, 0.5, 1.0, 2.0}
    if set(gamma_sources) != required_gamma:
        raise ValueError(
            f"stabilized manifest has gamma={sorted(gamma_sources)}, "
            f"expected {sorted(required_gamma)}"
        )

    schedules: dict[str, dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []

    def add(
        candidate_id: str,
        payload: dict[str, Any],
        *,
        family: str,
        value: float | None = None,
    ) -> None:
        if candidate_id in schedules:
            raise ValueError(f"duplicate candidate id: {candidate_id}")
        controller_name = f"frozen_component_{candidate_id}"
        payload = renamed(payload, controller_name)
        path = output_dir / f"{candidate_id}.json"
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        schedules[candidate_id] = payload
        candidates.append(
            {
                "candidate_id": candidate_id,
                "controller_name": controller_name,
                "family": family,
                "value": value,
                "path": str(path),
            }
        )

    add(
        "anchor",
        load_schedule(args.anchor_schedule),
        family="reference",
    )
    add(
        "reference_full_vcg",
        load_schedule(args.reference_vcg_schedule),
        family="reference",
    )
    add(
        "full_rank_vcg",
        schedule_from_trace(
            trace_path=args.full_core_pilot_csv,
            coefficient_prefix="raw_lambda_",
            controller_name="temporary",
            num_sampling_steps=args.num_sampling_steps,
        ),
        family="fixed_component",
    )
    add(
        "full_rank_rcpt",
        schedule_from_trace(
            trace_path=args.full_core_pilot_csv,
            coefficient_prefix="lambda_",
            controller_name="temporary",
            num_sampling_steps=args.num_sampling_steps,
        ),
        family="fixed_component",
    )
    add(
        "rank2_vcg",
        schedule_from_trace(
            trace_path=args.rank2_pilot_csv,
            coefficient_prefix="raw_lambda_",
            controller_name="temporary",
            num_sampling_steps=args.num_sampling_steps,
        ),
        family="fixed_component",
    )
    add(
        "rank2_rcpt",
        schedule_from_trace(
            trace_path=args.rank2_pilot_csv,
            coefficient_prefix="lambda_",
            controller_name="temporary",
            num_sampling_steps=args.num_sampling_steps,
        ),
        family="fixed_component",
    )

    gamma_ids: list[str] = []
    for gamma in sorted(gamma_sources):
        candidate_id = f"srcpt_gamma_{gamma_key(gamma)}"
        payload = load_schedule(gamma_sources[gamma])
        add(candidate_id, payload, family="srcpt_gamma", value=gamma)
        gamma_ids.append(candidate_id)

    add(
        "rank2_pooled_vcg",
        temporally_pooled_raw_schedule(
            trace_path=args.rank2_pilot_csv,
            controller_name="temporary",
            num_sampling_steps=args.num_sampling_steps,
            coefficient_window=coefficient_window,
        ),
        family="fixed_component",
    )

    # Gamma zero has alpha=1 after risk pooling and is therefore pooled rank-2
    # VCG. Gamma one is the canonical pooled RCPT candidate.
    fixed_methods = {
        "anchor": "anchor",
        "full_rank_vcg": "full_rank_vcg",
        "full_rank_rcpt": "full_rank_rcpt",
        "rank2_vcg": "rank2_vcg",
        "rank2_rcpt": "rank2_rcpt",
        "rank2_pooled_vcg": "rank2_pooled_vcg",
        "rank2_pooled_rcpt": f"srcpt_gamma_{gamma_key(1.0)}",
        "reference_full_vcg": "reference_full_vcg",
    }

    alpha_ids: list[str] = []
    pooled_vcg = schedules["rank2_pooled_vcg"]
    for alpha in ALPHA_GRID:
        candidate_id = f"alpha_{gamma_key(alpha)}"
        add(
            candidate_id,
            scaled(pooled_vcg, "temporary", alpha),
            family="direct_cv_alpha",
            value=alpha,
        )
        alpha_ids.append(candidate_id)

    # The default-ridge VCG control is exactly the raw coefficient from the
    # matched full-core pilot above. Keep it in the ridge grid without running
    # a redundant second pilot.
    add(
        "ridge_1e4",
        schedules["full_rank_vcg"],
        family="calibration_selected_ridge",
        value=1e-4,
    )
    ridge_ids: list[str] = ["ridge_1e4"]
    for label, path in args.ridge_schedule:
        if label == "1e4":
            raise ValueError(
                "ridge label 1e4 is reserved for matched full_rank_vcg"
            )
        candidate_id = f"ridge_{label}"
        add(
            candidate_id,
            load_schedule(path),
            family="calibration_selected_ridge",
        )
        ridge_ids.append(candidate_id)
    selectors = {
        "direct_cv_alpha": alpha_ids,
        "calibration_selected_ridge": ridge_ids,
        "srcpt_no_reference": gamma_ids,
        "full_srcpt_select": [*gamma_ids, "anchor", "reference_full_vcg"],
    }
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "definition": "risk-only scaffold component attribution",
        "num_sampling_steps": args.num_sampling_steps,
        "full_core_pilot_csv": str(args.full_core_pilot_csv.expanduser().resolve()),
        "rank2_pilot_csv": str(args.rank2_pilot_csv.expanduser().resolve()),
        "stabilized_manifest": str(stabilized_path),
        "alpha_grid": list(ALPHA_GRID),
        "coefficient_window": coefficient_window,
        "fixed_methods": fixed_methods,
        "selectors": selectors,
        "candidates": candidates,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    (output_dir / "shadow_list.txt").write_text(
        "[" + ",".join(row["path"] for row in candidates) + "]\n"
    )
    print(f"wrote {manifest_path}")
    print(f"wrote {len(candidates)} component candidates")


if __name__ == "__main__":
    main()
