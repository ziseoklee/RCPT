#!/usr/bin/env python3
"""Build rank/pooling/clipping-matched scaffold selector candidates.

Every non-Anchor candidate uses the same rank-2 pilot feature class, centered
rolling-median coefficient pooling, and elementwise coefficient clipping.
The resulting manifest is evaluated on one common calibration population and
one second disjoint holdout population.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ALPHA_GRID = tuple(index / 8 for index in range(9))
NORM_CAP_GRID = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
EXPECTED_GAMMA_GRID = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0)


def labeled_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected LABEL=PATH")
    label, raw_path = value.split("=", 1)
    if not re.fullmatch(r"[a-z0-9_]+", label):
        raise argparse.ArgumentTypeError(
            "labels may contain only lowercase letters, digits, and underscores"
        )
    return label, Path(raw_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--common-vcg-pilot-csv", type=Path, required=True)
    parser.add_argument("--rank2-pilot-csv", type=Path, required=True)
    parser.add_argument("--rcpt-cv-pilot-csv", type=Path, required=True)
    parser.add_argument("--stabilized-manifest", type=Path, required=True)
    parser.add_argument("--anchor-schedule", type=Path, required=True)
    parser.add_argument(
        "--ridge-pilot",
        action="append",
        default=[],
        type=labeled_path,
        metavar="LABEL=PATH",
        help="Native-ridge rank-2 pilot trace, for example 1e3=/path/trace.csv.",
    )
    parser.add_argument("--num-sampling-steps", type=int, required=True)
    parser.add_argument("--coefficient-window", type=int, default=9)
    parser.add_argument("--coefficient-clip", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def key(value: float) -> str:
    return f"{value:.6g}".replace("-", "m").replace(".", "p")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(record: dict[str, str], field: str) -> float:
    try:
        value = float(record[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"missing/non-numeric {field} at step {record.get('step')}"
        ) from error
    if not math.isfinite(value):
        raise ValueError(f"nonfinite {field} at step {record.get('step')}")
    return value


def read_trace(path: Path) -> tuple[Path, list[dict[str, str]], list[str]]:
    resolved = path.expanduser().resolve()
    with resolved.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty pilot trace: {resolved}")
    indices = sorted(
        int(name.removeprefix("raw_lambda_"))
        for name in rows[0]
        if name.startswith("raw_lambda_")
        and name.removeprefix("raw_lambda_").isdigit()
    )
    if not indices or indices != list(range(len(indices))):
        raise ValueError(f"missing contiguous raw_lambda columns: {resolved}")
    selected_indices = sorted(
        int(name.removeprefix("lambda_"))
        for name in rows[0]
        if name.startswith("lambda_")
        and name.removeprefix("lambda_").isdigit()
    )
    if selected_indices != indices:
        raise ValueError(f"missing matching lambda columns: {resolved}")
    basis = [str(rows[0][f"basis_{index}_name"]) for index in indices]
    for expected, row in enumerate(rows):
        if int(row["step"]) != expected:
            raise ValueError(f"noncontiguous steps in {resolved}")
        if [str(row[f"basis_{index}_name"]) for index in indices] != basis:
            raise ValueError(f"basis changed at step {expected}: {resolved}")
    return resolved, rows, basis


def validate_common_anchor_trajectory(
    reference_path: Path,
    reference_rows: list[dict[str, str]],
    candidate_path: Path,
    candidate_rows: list[dict[str, str]],
    *,
    compare_raw_coefficients: bool = False,
) -> None:
    """Reject traces that were not fitted on the same Anchor trajectory."""
    if len(candidate_rows) != len(reference_rows):
        raise ValueError(
            f"pilot length mismatch: {candidate_path} has {len(candidate_rows)} "
            f"rows, expected {len(reference_rows)} from {reference_path}"
        )
    fingerprint_fields = ("t", "var_anchor", "c_ess_anchor")
    for index, (reference, candidate) in enumerate(
        zip(reference_rows, candidate_rows, strict=True)
    ):
        if int(float(reference.get("fit_only_anchor_propagation", "0"))) != 1:
            raise ValueError(
                f"reference pilot is not fit-only at step {index}: "
                f"{reference_path}"
            )
        if int(float(candidate.get("fit_only_anchor_propagation", "0"))) != 1:
            raise ValueError(
                f"candidate pilot is not fit-only at step {index}: "
                f"{candidate_path}"
            )
        for field in fingerprint_fields:
            expected = finite(reference, field)
            actual = finite(candidate, field)
            if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10):
                raise ValueError(
                    f"common Anchor trajectory mismatch in {field} at step "
                    f"{index}: {candidate_path} ({actual}) != "
                    f"{reference_path} ({expected})"
                )
        if compare_raw_coefficients:
            raw_columns = sorted(
                name for name in reference if name.startswith("raw_lambda_")
            )
            for field in raw_columns:
                expected = finite(reference, field)
                actual = finite(candidate, field)
                if not math.isclose(
                    actual, expected, rel_tol=1e-9, abs_tol=1e-10
                ):
                    raise ValueError(
                        f"common rank-2 fit mismatch in {field} at step "
                        f"{index}: {candidate_path} ({actual}) != "
                        f"{reference_path} ({expected})"
                    )


def rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    if window == 1:
        return values.copy()
    radius = window // 2
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    return np.stack(
        [np.median(padded[index : index + window], axis=0) for index in range(len(values))]
    )


def pooled_coefficients(
    path: Path,
    *,
    prefix: str,
    window: int,
) -> tuple[Path, list[dict[str, str]], list[str], np.ndarray]:
    resolved, rows, basis = read_trace(path)
    values = np.asarray(
        [
            [finite(row, f"{prefix}{index}") for index in range(len(basis))]
            for row in rows
        ],
        dtype=float,
    )
    return resolved, rows, basis, rolling_median(values, window)


def schedule_from_coefficients(
    *,
    controller_name: str,
    source_path: Path,
    rows: list[dict[str, str]],
    basis: list[str],
    coefficients: np.ndarray,
    num_sampling_steps: int,
    coefficient_window: int,
    coefficient_clip: float,
    transform: dict[str, Any],
    alpha_values: np.ndarray | None = None,
) -> dict[str, Any]:
    clipped = np.clip(coefficients, -coefficient_clip, coefficient_clip)
    steps = []
    for index, row in enumerate(rows):
        alpha = (
            float(alpha_values[index])
            if alpha_values is not None
            else finite(row, "alpha")
        )
        steps.append(
            {
                "step": index,
                "t": finite(row, "t"),
                "coefficients": clipped[index].tolist(),
                "alpha": alpha,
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
                "clip_event": int(
                    np.any(np.abs(coefficients[index]) > coefficient_clip)
                ),
            }
        )
    return {
        "schema_version": 1,
        "controller_name": controller_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "num_sampling_steps": num_sampling_steps,
        "num_sde_steps": len(steps),
        "basis_names": basis,
        "matched_processing": {
            "rank": 2,
            "coefficient_pooling": "centered_rolling_median",
            "coefficient_window": coefficient_window,
            "elementwise_coefficient_clip": coefficient_clip,
        },
        "source": {
            "pilot_csv": str(source_path),
            "pilot_sha256": sha256(source_path),
            "transform": transform,
        },
        "steps": steps,
    }


def renamed_schedule(path: Path, controller_name: str) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    payload = json.loads(resolved.read_text())
    payload["controller_name"] = controller_name
    payload["source"] = {
        "schedule": str(resolved),
        "schedule_sha256": sha256(resolved),
    }
    return payload


def main() -> None:
    args = parse_args()
    if args.num_sampling_steps <= 0:
        raise ValueError("num-sampling-steps must be positive")
    if args.coefficient_window <= 0 or args.coefficient_window % 2 == 0:
        raise ValueError("coefficient-window must be a positive odd integer")
    if args.coefficient_clip <= 0 or not math.isfinite(args.coefficient_clip):
        raise ValueError("coefficient-clip must be positive and finite")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, Any]] = []
    candidate_ids: set[str] = set()

    def add(
        candidate_id: str,
        payload: dict[str, Any],
        *,
        family: str,
        value: float | None = None,
    ) -> str:
        if candidate_id in candidate_ids:
            raise ValueError(f"duplicate candidate id: {candidate_id}")
        candidate_ids.add(candidate_id)
        controller_name = f"frozen_matched_{candidate_id}"
        payload["controller_name"] = controller_name
        path = output_dir / f"{candidate_id}.json"
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        candidates.append(
            {
                "candidate_id": candidate_id,
                "controller_name": controller_name,
                "family": family,
                "value": value,
                "path": str(path),
            }
        )
        return candidate_id

    common_vcg_path, common_vcg_rows, common_vcg_basis = read_trace(
        args.common_vcg_pilot_csv
    )
    base_path, base_rows, basis, pooled_raw = pooled_coefficients(
        args.rank2_pilot_csv,
        prefix="raw_lambda_",
        window=args.coefficient_window,
    )
    if common_vcg_basis != basis:
        raise ValueError("common VCG and rank-2 RCPT pilot bases differ")
    validate_common_anchor_trajectory(
        common_vcg_path,
        common_vcg_rows,
        base_path,
        base_rows,
        compare_raw_coefficients=True,
    )
    base = schedule_from_coefficients(
        controller_name="temporary",
        source_path=base_path,
        rows=base_rows,
        basis=basis,
        coefficients=pooled_raw,
        num_sampling_steps=args.num_sampling_steps,
        coefficient_window=args.coefficient_window,
        coefficient_clip=args.coefficient_clip,
        transform={"kind": "rank2_pooled_vcg"},
        alpha_values=np.ones(len(base_rows)),
    )

    anchor_id = add(
        "anchor",
        renamed_schedule(args.anchor_schedule, "temporary"),
        family="reference",
        value=0.0,
    )
    pooled_vcg_id = add(
        "rank2_pooled_vcg",
        json.loads(json.dumps(base)),
        family="fixed",
        value=1.0,
    )

    alpha_ids = []
    for alpha in ALPHA_GRID:
        alpha_ids.append(
            add(
                f"alpha_{key(alpha)}",
                schedule_from_coefficients(
                    controller_name="temporary",
                    source_path=base_path,
                    rows=base_rows,
                    basis=basis,
                    coefficients=alpha * pooled_raw,
                    num_sampling_steps=args.num_sampling_steps,
                    coefficient_window=args.coefficient_window,
                    coefficient_clip=args.coefficient_clip,
                    transform={"kind": "fixed_alpha", "alpha": alpha},
                    alpha_values=np.full(len(base_rows), alpha),
                ),
                family="fixed_alpha",
                value=alpha,
            )
        )

    cap_ids = []
    element_clipped_base = np.clip(
        pooled_raw, -args.coefficient_clip, args.coefficient_clip
    )
    for cap in NORM_CAP_GRID:
        norms = np.linalg.norm(element_clipped_base, axis=1)
        scale = np.minimum(1.0, cap / np.maximum(norms, 1e-12))
        capped = element_clipped_base * scale[:, None]
        cap_ids.append(
            add(
                f"cap_{key(cap)}",
                schedule_from_coefficients(
                    controller_name="temporary",
                    source_path=base_path,
                    rows=base_rows,
                    basis=basis,
                    coefficients=capped,
                    num_sampling_steps=args.num_sampling_steps,
                    coefficient_window=args.coefficient_window,
                    coefficient_clip=args.coefficient_clip,
                    transform={"kind": "l2_norm_cap", "cap": cap},
                    alpha_values=scale,
                ),
                family="norm_cap",
                value=cap,
            )
        )

    ridge_sources = {"1e4": base_path}
    for label, path in args.ridge_pilot:
        if label in ridge_sources:
            raise ValueError(f"duplicate ridge label: {label}")
        ridge_sources[label] = path
    expected_ridge_labels = {"1e4", "1e3", "1e2", "1e1"}
    if set(ridge_sources) != expected_ridge_labels:
        raise ValueError(
            f"ridge labels are {sorted(ridge_sources)}, "
            f"expected {sorted(expected_ridge_labels)}"
        )
    ridge_ids = []
    ridge_values = {"1e4": 1e-4, "1e3": 1e-3, "1e2": 1e-2, "1e1": 1e-1}
    for label in ("1e4", "1e3", "1e2", "1e1"):
        ridge_path, ridge_rows, ridge_basis, ridge_coefficients = pooled_coefficients(
            ridge_sources[label],
            prefix="raw_lambda_",
            window=args.coefficient_window,
        )
        if ridge_basis != basis or len(ridge_rows) != len(base_rows):
            raise ValueError(f"ridge pilot does not match base trace: {ridge_path}")
        validate_common_anchor_trajectory(
            common_vcg_path,
            common_vcg_rows,
            ridge_path,
            ridge_rows,
        )
        ridge_ids.append(
            add(
                f"ridge_{label}",
                schedule_from_coefficients(
                    controller_name="temporary",
                    source_path=ridge_path,
                    rows=ridge_rows,
                    basis=ridge_basis,
                    coefficients=ridge_coefficients,
                    num_sampling_steps=args.num_sampling_steps,
                    coefficient_window=args.coefficient_window,
                    coefficient_clip=args.coefficient_clip,
                    transform={
                        "kind": "native_ridge",
                        "ridge": ridge_values[label],
                    },
                    alpha_values=np.ones(len(ridge_rows)),
                ),
                family="native_ridge",
                value=ridge_values[label],
            )
        )

    stabilized_path = args.stabilized_manifest.expanduser().resolve()
    stabilized = json.loads(stabilized_path.read_text())
    gamma_sources: dict[float, Path] = {}
    for row in stabilized["candidates"]:
        if row.get("candidate_kind") == "rank_restricted_rcpt":
            candidate_path = Path(row["path"])
            if not candidate_path.is_file():
                relocated = stabilized_path.parent / candidate_path.name
                if not relocated.is_file():
                    raise FileNotFoundError(
                        f"missing RCPT candidate {candidate_path}; "
                        f"relocated path also missing: {relocated}"
                    )
                candidate_path = relocated
            gamma_sources[float(row["penalty_scale"])] = candidate_path
    if tuple(sorted(gamma_sources)) != EXPECTED_GAMMA_GRID:
        raise ValueError(
            f"RCPT gamma grid is {sorted(gamma_sources)}, "
            f"expected {list(EXPECTED_GAMMA_GRID)}"
        )
    gamma_ids = []
    for gamma in EXPECTED_GAMMA_GRID:
        gamma_ids.append(
            add(
                f"rcpt_a_gamma_{key(gamma)}",
                renamed_schedule(gamma_sources[gamma], "temporary"),
                family="rcpt_a_gamma",
                value=gamma,
            )
        )

    cv_path, cv_rows, cv_basis, pooled_cv = pooled_coefficients(
        args.rcpt_cv_pilot_csv,
        prefix="lambda_",
        window=args.coefficient_window,
    )
    if cv_basis != basis or len(cv_rows) != len(base_rows):
        raise ValueError("RCPT-CV pilot does not match the base rank-2 trace")
    validate_common_anchor_trajectory(
        common_vcg_path,
        common_vcg_rows,
        cv_path,
        cv_rows,
    )
    cv_id = add(
        "rcpt_cv",
        schedule_from_coefficients(
            controller_name="temporary",
            source_path=cv_path,
            rows=cv_rows,
            basis=cv_basis,
            coefficients=pooled_cv,
            num_sampling_steps=args.num_sampling_steps,
            coefficient_window=args.coefficient_window,
            coefficient_clip=args.coefficient_clip,
            transform={"kind": "direct_deletion_cv_then_pool"},
            alpha_values=np.asarray(
                [finite(row, "alpha") for row in cv_rows], dtype=float
            ),
        ),
        family="rcpt_cv",
    )

    selectors = {
        "cal_selected_fixed_alpha": alpha_ids,
        "cal_selected_native_ridge": ridge_ids,
        "cal_selected_norm_cap": cap_ids,
        "hard_anchor_vcg": [anchor_id, pooled_vcg_id],
        "cal_selected_rcpt_a": gamma_ids,
        "matched_rcpt_s": [*gamma_ids, anchor_id, pooled_vcg_id],
    }
    cardinality_matched = {
        "cal_selected_fixed_alpha": [
            f"alpha_{key(value)}" for value in (0.25, 0.5, 0.75, 1.0)
        ],
        "cal_selected_native_ridge": ridge_ids,
        "cal_selected_norm_cap": [
            f"cap_{key(value)}" for value in (0.25, 0.5, 1.0, 2.0)
        ],
        "cal_selected_rcpt_a": [
            f"rcpt_a_gamma_{key(value)}" for value in (0.125, 0.25, 0.5, 1.0)
        ],
    }
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "definition": "rank2_pooling_clipping_matched_selector_audit",
        "common_protocol": {
            "pilot_particles": 8,
            "rank": 2,
            "pilot_state_propagation": "fit_only_anchor",
            "common_trajectory_fingerprint_fields": [
                "t",
                "var_anchor",
                "c_ess_anchor",
            ],
            "coefficient_window": args.coefficient_window,
            "coefficient_pooling": "centered_rolling_median",
            "elementwise_coefficient_clip": args.coefficient_clip,
            "calibration_particles": 16,
            "holdout_particles": 16,
        },
        "grids": {
            "fixed_alpha": list(ALPHA_GRID),
            "native_ridge": [1e-4, 1e-3, 1e-2, 1e-1],
            "norm_cap": list(NORM_CAP_GRID),
            "rcpt_a_gamma": list(EXPECTED_GAMMA_GRID),
        },
        "fixed_methods": {
            "anchor": anchor_id,
            "rank2_pooled_vcg": pooled_vcg_id,
            "rcpt_a_gamma_1": f"rcpt_a_gamma_{key(1.0)}",
            "rcpt_cv": cv_id,
        },
        "selectors": selectors,
        "cardinality_matched_selectors": cardinality_matched,
        "candidates": candidates,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    (output_dir / "shadow_list.txt").write_text(
        "[" + ",".join(str(row["path"]) for row in candidates) + "]\n"
    )
    print(f"wrote {manifest_path}")
    print(f"wrote {len(candidates)} matched candidates")


if __name__ == "__main__":
    main()
