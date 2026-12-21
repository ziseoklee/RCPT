#!/usr/bin/env python3
"""Certify completeness and protocol integrity of proposal-only 2-D suites."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

METHODS = ("anchor_proposal", "vcg_proposal", "rcpt_proposal")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--domain", choices=("checker", "gmm"), required=True)
    parser.add_argument("--particle-count", type=int, default=8)
    parser.add_argument("--require-runs", type=int, default=100)
    parser.add_argument("--settings", nargs="*", default=["CFG:1.5", "POE:3.0"])
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument(
        "--expected-anchor-mode",
        choices=("composed", "expert1", "expert2"),
        help="When set, require every saved run config to use this anchor mode.",
    )
    return parser.parse_args()


def complete_record(
    record_path: Path,
    particle_count: int,
    expected_anchor_mode: str | None = None,
) -> tuple[int, dict]:
    record = json.loads(record_path.read_text())
    if record.get("status") != "complete":
        raise RuntimeError(f"Incomplete run record: {record_path}")
    if record.get("correction_policy") != "none":
        raise RuntimeError(f"Correction was enabled in proposal suite: {record_path}")
    if int(record.get("particle_count", -1)) != particle_count:
        raise RuntimeError(f"Particle-count mismatch: {record_path}")
    if expected_anchor_mode is not None:
        config_path = record_path.parent / "config.json"
        config = json.loads(config_path.read_text())
        if config.get("anchor_mode") != expected_anchor_mode:
            raise RuntimeError(
                f"Anchor-mode mismatch in {config_path}: "
                f"{config.get('anchor_mode')!r} != {expected_anchor_mode!r}"
            )
    metrics_path = record_path.parent / "metrics.json"
    sample_path = record_path.parent / "samples" / "terminal_samples.npz"
    if not metrics_path.is_file() or not sample_path.is_file():
        raise FileNotFoundError(f"Incomplete outputs beside {record_path}")
    metrics = json.loads(metrics_path.read_text())
    if float(metrics.get("active_correction_fraction", 0.0)) != 0.0:
        raise RuntimeError(f"Active correction found in {metrics_path}")
    if int(metrics.get("resampling_count", metrics.get("resamples", 0))) != 0:
        raise RuntimeError(f"Resampling found in {metrics_path}")
    minimum_ess = metrics.get("minimum_ess", metrics.get("final_ess"))
    if minimum_ess is not None and not math.isclose(
        float(minimum_ess), particle_count, rel_tol=1e-5, abs_tol=1e-5
    ):
        raise RuntimeError(f"Nonuniform proposal weights in {metrics_path}")
    return int(record["seed"]), metrics


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    settings: list[tuple[str, float] | None]
    if args.domain == "checker":
        settings = [None]
    else:
        settings = []
        for value in args.settings:
            mode, strength = value.split(":", maxsplit=1)
            settings.append((mode.lower(), float(strength)))

    counts: dict[str, dict[str, int]] = {}
    paired_by_setting: dict[str, list[int]] = {}
    for setting in settings:
        label = "checker" if setting is None else f"{setting[0]}:{setting[1]:g}"
        seeds_by_method: dict[str, set[int]] = {}
        counts[label] = {}
        for method in METHODS:
            base = root / ("checker" if setting is None else "gmm2d") / method / f"n_{args.particle_count}"
            pattern = (
                "seed_*/run_record.json"
                if setting is None
                else f"seed_*/{setting[0]}/strength_{setting[1]:g}/run_record.json"
            )
            seeds = {
                complete_record(
                    path,
                    args.particle_count,
                    expected_anchor_mode=args.expected_anchor_mode,
                )[0]
                for path in sorted(base.glob(pattern))
            }
            seeds_by_method[method] = seeds
            counts[label][method] = len(seeds)
        paired = sorted(set.intersection(*seeds_by_method.values()))
        if len(paired) < args.require_runs:
            raise RuntimeError(
                f"{label}: need {args.require_runs} paired proposal systems; "
                f"found {len(paired)}, counts={counts[label]}"
            )
        paired_by_setting[label] = paired

    required_analysis = (
        "ensemble_point_metrics.csv",
        "ensemble_cluster_bootstrap.csv",
        "paired_method_contrasts.csv",
        "paired_run_tail_summary.csv",
        "ensemble_terminal_samples.npz",
    )
    missing = [
        name for name in required_analysis if not (args.analysis_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing proposal analysis outputs: {missing}")
    certificate = {
        "status": "complete",
        "domain": args.domain,
        "methods": list(METHODS),
        "particle_count": args.particle_count,
        "required_independent_systems": args.require_runs,
        "counts": counts,
        "paired_seeds": paired_by_setting,
        "correction_disabled": True,
        "resampling_disabled": True,
        "statistical_unit": "independent closed-loop N=8 proposal system",
        "anchor_mode": args.expected_anchor_mode,
        "analysis_outputs": list(required_analysis),
    }
    args.analysis_dir.mkdir(parents=True, exist_ok=True)
    output = args.analysis_dir / "protocol_certificate.json"
    output.write_text(json.dumps(certificate, indent=2, allow_nan=False) + "\n")
    print(f"Certified proposal-only suite: {output}")


if __name__ == "__main__":
    main()
