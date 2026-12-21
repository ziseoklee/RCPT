#!/usr/bin/env python3
"""Select one frozen RCPT candidate on a disjoint calibration trajectory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--calibration-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--calibration-particles", type=int, required=True)
    parser.add_argument("--calibration-seed", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = args.candidate_manifest.expanduser().resolve()
    calibration_path = args.calibration_csv.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text())
    with calibration_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty calibration trace: {calibration_path}")

    results = []
    for candidate in manifest["candidates"]:
        name = str(candidate["controller_name"]).removeprefix("frozen_")
        key = f"shadow_var_{name}"
        values = [float(row[key]) for row in rows]
        if not values or any(not math.isfinite(value) for value in values):
            raise ValueError(f"Missing/nonfinite calibration risk for {name}")
        results.append(
            {
                **candidate,
                "shadow_name": name,
                "integrated_same_state_risk": float(sum(values)),
            }
        )
    selected = min(
        results,
        key=lambda row: (
            float(row["integrated_same_state_risk"]),
            row.get("penalty_scale") is None,
            float(row["penalty_scale"])
            if row.get("penalty_scale") is not None
            else float("inf"),
        ),
    )
    selected_payload = json.loads(Path(selected["path"]).read_text())
    selected_payload["controller_name"] = "frozen_rcpt"
    stabilization = selected_payload.setdefault("stabilization", {})
    stabilization["selected_on_disjoint_calibration"] = True
    stabilization["selection"] = {
        "calibration_particles": args.calibration_particles,
        "calibration_seed": args.calibration_seed,
        "calibration_csv": str(calibration_path),
        "calibration_sha256": hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        "candidate_manifest": str(manifest_path),
        "candidate_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "endpoint": "integrated_same_state_transport_risk",
        "selected_penalty_scale": selected["penalty_scale"],
        "selected_candidate_kind": selected["candidate_kind"],
        "selected_candidate": selected["controller_name"],
    }
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(selected_payload, indent=2, allow_nan=False) + "\n"
    )

    best_risk = float(selected["integrated_same_state_risk"])
    for row in results:
        row["risk_ratio_to_selected"] = (
            float(row["integrated_same_state_risk"]) / max(best_risk, 1e-12)
        )
        row["selected"] = row["controller_name"] == selected["controller_name"]
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_particles": args.calibration_particles,
        "calibration_seed": args.calibration_seed,
        "calibration_csv": str(calibration_path),
        "selection_endpoint": "integrated_same_state_transport_risk",
        "selected_penalty_scale": selected["penalty_scale"],
        "selected_candidate": selected["controller_name"],
        "candidates": results,
    }
    report_path = args.report.expanduser().resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        f"selected kind={selected['candidate_kind']} "
        f"gamma={selected['penalty_scale']}"
    )
    print(f"wrote {output_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
