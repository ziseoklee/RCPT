#!/usr/bin/env python3
"""Embed four-field schedules in the nested twelve-field scaffold basis.

The four degree-zero expert velocities are exactly the first four fields of
``component_relative_logq_legendre3``.  This utility validates that the two
fit-only pilots followed the same Anchor states, pads the four-field
coefficients with eight zeros, and gives every schedule a unique shadow name
for one common-state deployment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--basis4-schedule-dir", type=Path, required=True)
    parser.add_argument("--basis12-schedule-dir", type=Path, required=True)
    parser.add_argument("--basis4-pilot-csv", type=Path, required=True)
    parser.add_argument("--basis12-pilot-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text())
    if int(payload.get("schema_version", -1)) != 1:
        raise ValueError(f"unsupported schedule schema: {path}")
    if not isinstance(payload.get("steps"), list) or not payload["steps"]:
        raise ValueError(f"schedule has no steps: {path}")
    return payload


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty pilot diagnostics: {path}")
    return rows


def relative_difference(left: float, right: float) -> float:
    return abs(left - right) / max(abs(left), abs(right), 1e-12)


def validate_pilots(
    basis4_csv: Path,
    basis12_csv: Path,
) -> dict[str, float | int | str]:
    rows4 = read_csv(basis4_csv)
    rows12 = read_csv(basis12_csv)
    if len(rows4) != len(rows12):
        raise ValueError("four- and twelve-field pilots have different step counts")
    maximum = 0.0
    for expected, (row4, row12) in enumerate(zip(rows4, rows12, strict=True)):
        if int(row4["step"]) != expected or int(row12["step"]) != expected:
            raise ValueError("pilot diagnostics are not contiguous from step zero")
        if not math.isclose(float(row4["t"]), float(row12["t"]), abs_tol=1e-10):
            raise ValueError(f"pilot time grids differ at step {expected}")
        if int(float(row4["basis_size"])) != 4:
            raise ValueError(f"basis-4 pilot reports a non-four basis at step {expected}")
        if int(float(row12["basis_size"])) != 12:
            raise ValueError(f"basis-12 pilot reports a non-twelve basis at step {expected}")
        difference = relative_difference(
            float(row4["var_anchor"]), float(row12["var_anchor"])
        )
        maximum = max(maximum, difference)
        if difference > 2e-5:
            raise ValueError(
                "fit-only pilots did not follow matched Anchor states: "
                f"step={expected} relative var_anchor difference={difference:.3e}"
            )
    return {
        "steps": len(rows4),
        "maximum_relative_anchor_variance_difference": maximum,
        "basis4_pilot_csv": str(basis4_csv.resolve()),
        "basis12_pilot_csv": str(basis12_csv.resolve()),
        "basis4_pilot_sha256": sha256(basis4_csv),
        "basis12_pilot_sha256": sha256(basis12_csv),
    }


def validate_schedule_pair(
    basis4: dict[str, object], basis12: dict[str, object]
) -> None:
    expected4 = [f"velocity:expert_{index}" for index in range(4)]
    expected12_prefix = [
        f"velocity:expert_{index}:relative_logq_legendre0"
        for index in range(4)
    ]
    names4 = list(basis4.get("basis_names", []))
    names12 = list(basis12.get("basis_names", []))
    if names4 != expected4:
        raise ValueError(f"unexpected four-field basis ordering: {names4}")
    if len(names12) != 12 or names12[:4] != expected12_prefix:
        raise ValueError(f"unexpected twelve-field basis ordering: {names12}")
    if basis4.get("num_sampling_steps") != basis12.get("num_sampling_steps"):
        raise ValueError("schedule sampling-step counts differ")
    steps4 = basis4["steps"]
    steps12 = basis12["steps"]
    assert isinstance(steps4, list) and isinstance(steps12, list)
    if len(steps4) != len(steps12):
        raise ValueError("schedule SDE-step counts differ")
    for expected, (entry4, entry12) in enumerate(zip(steps4, steps12, strict=True)):
        if not isinstance(entry4, dict) or not isinstance(entry12, dict):
            raise ValueError("schedule entries must be mappings")
        if int(entry4.get("step", -1)) != expected or int(entry12.get("step", -1)) != expected:
            raise ValueError("schedule entries are not contiguous")
        if not math.isclose(
            float(entry4.get("t", math.nan)),
            float(entry12.get("t", math.nan)),
            abs_tol=1e-10,
        ):
            raise ValueError(f"schedule time grids differ at step {expected}")
        if len(entry4.get("coefficients", [])) != 4:
            raise ValueError(f"four-field coefficient size mismatch at step {expected}")
        if len(entry12.get("coefficients", [])) != 12:
            raise ValueError(f"twelve-field coefficient size mismatch at step {expected}")
        context = entry12.get("basis_context")
        if not isinstance(context, dict):
            raise ValueError(f"twelve-field basis context missing at step {expected}")


def relabel(
    payload: dict[str, object],
    *,
    controller_name: str,
    provenance: dict[str, object],
) -> dict[str, object]:
    output = deepcopy(payload)
    output["controller_name"] = controller_name
    output["matched_basis_audit"] = provenance
    return output


def embed_four_in_twelve(
    basis4: dict[str, object],
    basis12_template: dict[str, object],
    *,
    controller_name: str,
    provenance: dict[str, object],
) -> dict[str, object]:
    validate_schedule_pair(basis4, basis12_template)
    output = relabel(
        basis12_template,
        controller_name=controller_name,
        provenance=provenance,
    )
    output["pilot"] = deepcopy(basis4.get("pilot", {}))
    output["postfit_transform"] = deepcopy(basis4.get("postfit_transform", {}))
    steps4 = basis4["steps"]
    steps_out = output["steps"]
    assert isinstance(steps4, list) and isinstance(steps_out, list)
    for entry4, entry_out in zip(steps4, steps_out, strict=True):
        assert isinstance(entry4, dict) and isinstance(entry_out, dict)
        coefficients = [float(value) for value in entry4["coefficients"]]
        entry_out["coefficients"] = coefficients + [0.0] * 8
        for key in (
            "alpha",
            "H_hat",
            "P_hat",
            "empirical_gain",
            "loo_residual",
            "effective_rank",
            "regression_effective_count",
            "max_leverage",
            "fallback_event",
            "clip_event",
        ):
            if key in entry4:
                entry_out[key] = entry4[key]
    return output


def main() -> None:
    args = parse_args()
    basis4_dir = args.basis4_schedule_dir.resolve()
    basis12_dir = args.basis12_schedule_dir.resolve()
    output_dir = args.output_dir.resolve()
    source_paths = {
        "basis4_vcg": basis4_dir / "vcg.json",
        "basis4_rcpt": basis4_dir / "rcpt.json",
        "basis12_anchor": basis12_dir / "anchor.json",
        "basis12_vcg": basis12_dir / "vcg.json",
        "basis12_rcpt": basis12_dir / "rcpt.json",
    }
    for path in source_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    schedules = {name: read_json(path) for name, path in source_paths.items()}
    pilot_audit = validate_pilots(
        args.basis4_pilot_csv.resolve(), args.basis12_pilot_csv.resolve()
    )
    provenance: dict[str, object] = {
        "design": "matched four-versus-twelve-field common-state audit",
        "four_field_class": "component_velocities",
        "twelve_field_class": "component_relative_logq_legendre3",
        "four_field_embedding": "degree-zero coefficients followed by eight exact zeros",
        "pilot_match": pilot_audit,
        "source_schedule_sha256": {
            name: sha256(path) for name, path in source_paths.items()
        },
    }
    validate_schedule_pair(
        schedules["basis4_vcg"], schedules["basis12_vcg"]
    )
    validate_schedule_pair(
        schedules["basis4_rcpt"], schedules["basis12_rcpt"]
    )
    prepared = {
        "anchor12.json": relabel(
            schedules["basis12_anchor"],
            controller_name="frozen_anchor12",
            provenance=provenance,
        ),
        "vcg4.json": embed_four_in_twelve(
            schedules["basis4_vcg"],
            schedules["basis12_anchor"],
            controller_name="frozen_vcg4",
            provenance=provenance,
        ),
        "rcpt4.json": embed_four_in_twelve(
            schedules["basis4_rcpt"],
            schedules["basis12_anchor"],
            controller_name="frozen_rcpt4",
            provenance=provenance,
        ),
        "vcg12.json": relabel(
            schedules["basis12_vcg"],
            controller_name="frozen_vcg12",
            provenance=provenance,
        ),
        "rcpt12.json": relabel(
            schedules["basis12_rcpt"],
            controller_name="frozen_rcpt12",
            provenance=provenance,
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in prepared.items():
        (output_dir / name).write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n"
        )
    manifest = {
        "schema_version": 1,
        "provenance": provenance,
        "outputs": sorted(prepared),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    print(
        "prepared matched schedules: "
        + ", ".join(str(output_dir / name) for name in sorted(prepared))
    )


if __name__ == "__main__":
    main()
