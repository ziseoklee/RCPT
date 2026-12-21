#!/usr/bin/env python3
"""Build outcome-independent simple controls from a fitted VCG-12 schedule."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_schedule(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if payload.get("schema_version") != 1 or not payload.get("steps"):
        raise ValueError(f"invalid controller schedule: {path}")
    if len(payload.get("basis_names", [])) != 12:
        raise ValueError(f"expected the frozen twelve-field class: {path}")
    return payload


def transform(source: dict, name: str, *, scale=1.0, ema=0.0, clip=None) -> dict:
    output = deepcopy(source)
    output["controller_name"] = name
    previous = None
    clipped = 0
    for entry in output["steps"]:
        coefficient = np.asarray(entry["coefficients"], dtype=np.float64) * scale
        if previous is not None and ema > 0.0:
            coefficient = ema * previous + (1.0 - ema) * coefficient
        norm = float(np.linalg.norm(coefficient))
        if clip is not None and norm > clip:
            coefficient *= clip / norm
            clipped += 1
        previous = coefficient.copy()
        entry["coefficients"] = coefficient.tolist()
        entry["simple_baseline_transform"] = {
            "coefficient_scale": scale,
            "causal_ema_beta": ema,
            "l2_norm_clip": clip,
        }
    output["postfit_transform"] = {
        "source": "frozen_vcg12",
        "coefficient_scale": scale,
        "causal_ema_beta": ema,
        "l2_norm_clip": clip,
        "clipped_steps": clipped,
        "order": ["coefficient_scale", "causal_ema", "l2_norm_clip"],
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    matched = args.matched_dir.resolve()
    output = args.output_dir.resolve()
    sources = {name: matched / f"{name}.json" for name in ("anchor12", "vcg12", "rcpt12")}
    schedules = {name: read_schedule(path) for name, path in sources.items()}
    prepared = {
        "anchor.json": deepcopy(schedules["anchor12"]),
        "vcg.json": deepcopy(schedules["vcg12"]),
        "rcpt_loo.json": deepcopy(schedules["rcpt12"]),
        "fixed_alpha_025.json": transform(schedules["vcg12"], "fixed_alpha_025", scale=0.25),
        "fixed_alpha_050.json": transform(schedules["vcg12"], "fixed_alpha_050", scale=0.50),
        "fixed_alpha_075.json": transform(schedules["vcg12"], "fixed_alpha_075", scale=0.75),
        "ridge_1e4.json": deepcopy(schedules["vcg12"]),
        "ema_09.json": transform(schedules["vcg12"], "ema_09", ema=0.9),
        "norm_clip_025.json": transform(schedules["vcg12"], "norm_clip_025", clip=0.25),
    }
    prepared["anchor.json"]["controller_name"] = "anchor"
    prepared["vcg.json"]["controller_name"] = "vcg12"
    prepared["rcpt_loo.json"]["controller_name"] = "rcpt_loo12"
    prepared["ridge_1e4.json"]["controller_name"] = "ridge_1e4"
    output.mkdir(parents=True, exist_ok=True)
    for filename, payload in prepared.items():
        (output / filename).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    manifest = {
        "schema_version": 1,
        "design": "fit16 twelve-field deletion-LOO simple-baseline rerun",
        "source_sha256": {name: sha256(path) for name, path in sources.items()},
        "outcome_independent_transforms": {
            "fixed_alpha": [0.25, 0.50, 0.75],
            "causal_ema_beta": 0.9,
            "coefficient_norm_cap": 0.25,
            "ridge_1e4": "identical to the primary VCG fit and retained as a numerical control",
        },
        "outputs": sorted(prepared),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
