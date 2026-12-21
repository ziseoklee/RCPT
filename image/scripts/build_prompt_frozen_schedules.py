#!/usr/bin/env python3
"""Build prompt-indexed frozen image controllers from an N-particle pilot."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


PILOT_FIELDS = (
    "alpha",
    "H_hat",
    "P_hat",
    "loo_residual",
    "effective_rank",
    "regression_effective_count",
    "max_leverage",
    "coefficients_clipped",
    "fallback_event",
    "loo_method",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-diagnostics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--controller", choices=("anchor", "vcg", "rcpt"), required=True)
    parser.add_argument(
        "--zero-coefficients",
        action="store_true",
        help="Write the Anchor controller while retaining prompt/step coverage.",
    )
    return parser.parse_args()


def require_finite(value: Any, *, field: str, sample_index: int, step: int) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(
            f"non-finite {field} for sample {sample_index}, step {step}: {value!r}"
        )
    return parsed


def main() -> None:
    args = parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    if args.zero_coefficients != (args.controller == "anchor"):
        raise ValueError(
            "--zero-coefficients must be used exactly when --controller=anchor"
        )
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with args.pilot_diagnostics.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            try:
                sample_index = int(record["sample_index"])
                int(record["step"])
                coefficients = record["coefficients"]
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid pilot diagnostic at line {line_number}"
                ) from error
            if not isinstance(coefficients, list) or not coefficients:
                raise ValueError(
                    f"sample {sample_index} has no fitted coefficient vector "
                    f"at line {line_number}"
                )
            grouped[sample_index].append(record)
    if not grouped:
        raise ValueError(f"no pilot diagnostics found in {args.pilot_diagnostics}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "protocol_version": 1,
        "controller": args.controller,
        "source": str(args.pilot_diagnostics.resolve()),
        "steps": args.steps,
        "sample_indices": [],
    }
    for sample_index, records in sorted(grouped.items()):
        records.sort(key=lambda record: int(record["step"]))
        observed_steps = [int(record["step"]) for record in records]
        if observed_steps != list(range(args.steps)):
            raise ValueError(
                f"sample {sample_index} has steps {observed_steps}; "
                f"expected exactly 0..{args.steps - 1}"
            )
        schedule_steps: list[dict[str, Any]] = []
        basis_size: int | None = None
        for record in records:
            step = int(record["step"])
            coefficients = [
                require_finite(
                    value,
                    field="coefficient",
                    sample_index=sample_index,
                    step=step,
                )
                for value in record["coefficients"]
            ]
            if basis_size is None:
                basis_size = len(coefficients)
            elif basis_size != len(coefficients):
                raise ValueError(
                    f"basis size changed within sample {sample_index}: "
                    f"{basis_size} to {len(coefficients)}"
                )
            if args.zero_coefficients:
                coefficients = [0.0] * len(coefficients)
            entry: dict[str, Any] = {
                "step": step,
                "coefficients": coefficients,
            }
            for field in PILOT_FIELDS:
                if field not in record:
                    continue
                value = record[field]
                if field in {"loo_method"}:
                    entry[field] = str(value)
                elif field in {"coefficients_clipped", "fallback_event"}:
                    entry[field] = int(value)
                else:
                    entry[field] = require_finite(
                        value,
                        field=field,
                        sample_index=sample_index,
                        step=step,
                    )
            if args.zero_coefficients:
                entry.update(
                    {
                        "alpha": 0.0,
                        "coefficients_clipped": 0,
                        "fallback_event": 0,
                        "loo_method": "anchor_zero_schedule",
                    }
                )
            schedule_steps.append(entry)
        payload = {
            "protocol_version": 1,
            "controller": args.controller,
            "source_pilot_diagnostics": str(args.pilot_diagnostics.resolve()),
            "sample_index": sample_index,
            "basis_size": basis_size,
            "steps": schedule_steps,
        }
        output_path = args.output_dir / f"sample_{sample_index}.json"
        output_path.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        manifest["sample_indices"].append(sample_index)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {len(grouped)} prompt-specific {args.controller} schedules "
        f"to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
