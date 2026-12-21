"""Compare one fit-8/evaluate-large checker law with pooled closed-loop N=8 laws.

The top row is conditional on one fitted eight-particle coefficient path and
contains one large propagated system.  The bottom row pools terminal draws
from independent, fully closed-loop N=8 systems.  Every displayed cloud has
the same number of equally weighted points.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ace_lib.sample_data import ground_truth_hcg
from ace_lib.utils import set_seed
from rcpt.methods import METHOD_REGISTRY


DEFAULT_METHODS = (
    "vcg_smc",
    "rcpt_smc",
    "vcg_smc_gate",
    "rcpt_smc_gate",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-root", type=Path, required=True)
    parser.add_argument("--closed-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fit-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--closed-start-seed", type=int, default=0)
    parser.add_argument("--closed-run-count", type=int, default=1250)
    parser.add_argument("--particle-count", type=int, default=8)
    parser.add_argument("--target-seed", type=int, default=9_100_027)
    parser.add_argument("--display-seed", type=int, default=20_270_723)
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    return parser.parse_args()


def deterministic_subset(
    values: np.ndarray, count: int, *, seed: int
) -> np.ndarray:
    if len(values) < count:
        raise ValueError(f"Need {count} samples, found only {len(values)}")
    if len(values) == count:
        return values
    rng = np.random.default_rng(seed)
    return values[np.sort(rng.choice(len(values), size=count, replace=False))]


def load_fit_cloud(
    fit_root: Path,
    method: str,
    seed: int,
    count: int,
    display_seed: int,
) -> np.ndarray:
    path = fit_root / "terminal_samples" / f"{method}_seed_{seed}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing fit8/eval-large terminal cloud: {path}")
    archive = np.load(path)
    if "samples" not in archive:
        raise KeyError(f"{path} does not contain 'samples'")
    samples = np.asarray(archive["samples"], dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 2 or not np.isfinite(samples).all():
        raise ValueError(f"Invalid terminal samples in {path}: {samples.shape}")
    method_offset = DEFAULT_METHODS.index(method) if method in DEFAULT_METHODS else 0
    return deterministic_subset(
        samples,
        count,
        seed=display_seed + 10_000 * seed + method_offset,
    )


def load_closed_cloud(
    closed_root: Path,
    method: str,
    seeds: list[int],
    particle_count: int,
) -> np.ndarray:
    systems: list[np.ndarray] = []
    for seed in seeds:
        run_dir = (
            closed_root
            / "checker"
            / method
            / f"n_{particle_count}"
            / f"seed_{seed}"
        )
        record_path = run_dir / "run_record.json"
        sample_path = run_dir / "samples" / "terminal_samples.npz"
        if not record_path.exists() or not sample_path.exists():
            raise FileNotFoundError(
                f"Missing closed-loop {method}, seed {seed}: {run_dir}"
            )
        record = json.loads(record_path.read_text())
        if record.get("status") != "complete":
            raise RuntimeError(
                f"Closed-loop {method}, seed {seed} is not complete: {run_dir}"
            )
        archive = np.load(sample_path)
        key = "resampled_samples" if "resampled_samples" in archive else "samples"
        samples = np.asarray(archive[key], dtype=np.float64)
        expected = (particle_count, 2)
        if samples.shape != expected or not np.isfinite(samples).all():
            raise ValueError(
                f"Invalid {key} for {method}, seed {seed}: "
                f"expected {expected}, found {samples.shape}"
            )
        systems.append(samples)
    return np.concatenate(systems, axis=0)


def draw_panel(
    *,
    target: np.ndarray,
    fit_clouds: dict[str, np.ndarray],
    closed_clouds: dict[str, np.ndarray],
    fit_seed: int,
    run_count: int,
    particle_count: int,
    output: Path,
) -> None:
    methods = list(fit_clouds)
    figure, axes = plt.subplots(
        2,
        len(methods) + 1,
        figsize=(2.45 * (len(methods) + 1), 5.0),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    rows = [
        ("Fit 8 / propagate 10k", fit_clouds),
        (f"{run_count} independent N={particle_count}", closed_clouds),
    ]
    for row_index, (row_label, clouds) in enumerate(rows):
        axes[row_index, 0].scatter(
            target[:, 0],
            target[:, 1],
            s=3,
            alpha=0.16,
            color="#222222",
            rasterized=True,
        )
        axes[row_index, 0].set_title("Target", fontsize=9)
        axes[row_index, 0].set_ylabel(row_label, fontsize=9)
        for column, method in enumerate(methods, start=1):
            spec = METHOD_REGISTRY[method]
            values = clouds[method]
            axes[row_index, column].scatter(
                values[:, 0],
                values[:, 1],
                s=3,
                alpha=0.16,
                color=spec.color,
                rasterized=True,
            )
            axes[row_index, column].set_title(spec.display_name, fontsize=9)
    for axis in axes.reshape(-1):
        axis.set_xlim(-4.5, 4.5)
        axis.set_ylim(-4.5, 4.5)
        axis.set_aspect("equal")
        axis.tick_params(labelsize=7)
    point_count = len(target)
    figure.suptitle(
        "Checker terminal laws: "
        f"{point_count:,} equally weighted points per panel "
        f"(fit-path seed {fit_seed})",
        fontsize=11,
    )
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.closed_run_count <= 0 or args.particle_count <= 0:
        raise ValueError("closed-run-count and particle-count must be positive")
    unknown = [method for method in args.methods if method not in METHOD_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    seeds = list(
        range(
            args.closed_start_seed,
            args.closed_start_seed + args.closed_run_count,
        )
    )
    point_count = args.closed_run_count * args.particle_count
    set_seed(args.target_seed)
    target = (
        ground_truth_hcg(point_count, cond_A=1, cond_B=1)
        .numpy()
        .astype(np.float64)
    )
    closed_clouds = {
        method: load_closed_cloud(
            args.closed_root,
            method,
            seeds,
            args.particle_count,
        )
        for method in args.methods
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fit_seed in args.fit_seeds:
        fit_clouds = {
            method: load_fit_cloud(
                args.fit_root,
                method,
                fit_seed,
                point_count,
                args.display_seed,
            )
            for method in args.methods
        }
        stem = args.output_dir / f"fit8_eval10k_vs_closed_n8_seed_{fit_seed}"
        draw_panel(
            target=target,
            fit_clouds=fit_clouds,
            closed_clouds=closed_clouds,
            fit_seed=fit_seed,
            run_count=args.closed_run_count,
            particle_count=args.particle_count,
            output=stem,
        )
        np.savez_compressed(
            stem.with_name(stem.name + "_clouds.npz"),
            target=target.astype(np.float32),
            closed_seeds=np.asarray(seeds, dtype=np.int64),
            **{
                f"fit8_eval10k_{method}": values.astype(np.float32)
                for method, values in fit_clouds.items()
            },
            **{
                f"closed_n8_{method}": values.astype(np.float32)
                for method, values in closed_clouds.items()
            },
        )
        print(f"Wrote {stem.with_suffix('.pdf')}")
        print(f"Wrote {stem.with_suffix('.png')}")

    manifest = {
        "fit_root": str(args.fit_root.resolve()),
        "closed_root": str(args.closed_root.resolve()),
        "fit_seeds": args.fit_seeds,
        "closed_seeds": [seeds[0], seeds[-1]],
        "closed_run_count": args.closed_run_count,
        "particle_count_per_closed_run": args.particle_count,
        "points_per_cloud": point_count,
        "methods": args.methods,
        "target_seed": args.target_seed,
        "semantics": {
            "fit8_eval10k": (
                "one large propagated terminal law conditional on one "
                "eight-particle coefficient path"
            ),
            "closed_n8": (
                "equal-weight pool of systematic terminal draws from "
                "independent fully closed-loop N=8 systems"
            ),
        },
    }
    (args.output_dir / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
