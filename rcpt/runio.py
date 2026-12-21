"""Canonical result paths and failure-safe machine-readable run records."""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import time
import traceback
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .methods import get_method


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def canonical_run_dir(root: str | Path, task: str, method_slug: str, particle_count: int, seed: int, ensemble_id: str | int | None = None) -> Path:
    path = Path(root) / task / method_slug / f"n_{particle_count}" / f"seed_{seed}"
    return path / f"ensemble_{ensemble_id}" if ensemble_id is not None else path


@dataclass
class RunRecord:
    run_id: str
    timestamp: str
    git_commit: str
    task: str
    subtask: str
    method_slug: str
    method_display_name: str
    seed: int
    particle_count: int
    ensemble_id: str | int | None
    model: str
    checkpoint: str
    device: str
    dtype: str
    num_steps: int
    target_strength: float | str | None
    target_path: str
    proposal_engine: str
    risk_controller: str
    correction_policy: str
    gate_tolerance: float | None
    gate_step: int | None
    ridge: float
    coefficient_clip: float | None
    runtime_seconds: float | None = None
    peak_memory_mb: float | None = None
    status: str = "running"

    @classmethod
    def create(cls, *, task: str, subtask: str, method_slug: str, seed: int, particle_count: int, num_steps: int, model: str = "analytic", checkpoint: str = "", device: str = "cpu", dtype: str = "float32", ensemble_id=None, target_strength=None, target_path="", gate_tolerance=None, gate_step=None, ridge=1e-4, coefficient_clip=None):
        spec = get_method(method_slug)
        now = datetime.now(timezone.utc)
        return cls(
            run_id=f"{task}-{method_slug}-n{particle_count}-s{seed}-{now.strftime('%Y%m%dT%H%M%SZ')}",
            timestamp=now.isoformat(), git_commit=git_commit(), task=task, subtask=subtask,
            method_slug=spec.slug, method_display_name=spec.display_name, seed=seed,
            particle_count=particle_count, ensemble_id=ensemble_id, model=model, checkpoint=checkpoint,
            device=device, dtype=dtype, num_steps=num_steps, target_strength=target_strength,
            target_path=target_path, proposal_engine=spec.proposal_engine,
            risk_controller=spec.risk_controller, correction_policy=spec.correction_policy,
            gate_tolerance=gate_tolerance, gate_step=gate_step, ridge=ridge,
            coefficient_clip=coefficient_clip,
        )


class RunWriter(AbstractContextManager):
    def __init__(self, path: str | Path, record: RunRecord, config: dict[str, Any] | None = None):
        self.path = Path(path)
        self.record = record
        self.config = config or {}
        self.steps: list[dict[str, Any]] = []
        self.started = 0.0

    def _write_record(self):
        (self.path / "run_record.json").write_text(json.dumps(asdict(self.record), indent=2, allow_nan=False) + "\n")
        (self.path / "status.json").write_text(json.dumps({"status": self.record.status, "run_id": self.record.run_id}, indent=2) + "\n")

    def __enter__(self):
        self.path.mkdir(parents=True, exist_ok=True)
        # A retry reuses the canonical seed directory; do not leave a stale
        # failure traceback beside a subsequently complete run record.
        (self.path / "error.txt").unlink(missing_ok=True)
        (self.path / "samples").mkdir(exist_ok=True)
        (self.path / "figures").mkdir(exist_ok=True)
        config_text = json.dumps(self.config, indent=2, default=str) + "\n"
        (self.path / "config.json").write_text(config_text)
        # JSON is valid YAML 1.2 and avoids adding a runtime YAML dependency.
        (self.path / "config.yaml").write_text(config_text)
        (self.path / "stdout.log").touch()
        self.started = time.perf_counter()
        self._write_record()
        return self

    def log_step(self, row: dict[str, Any]):
        self.steps.append(dict(row))

    def write_metrics(self, metrics: dict[str, Any]):
        (self.path / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")

    def __exit__(self, exc_type, exc, tb):
        self.record.runtime_seconds = time.perf_counter() - self.started
        if torch.cuda.is_available() and str(self.record.device).startswith("cuda"):
            self.record.peak_memory_mb = torch.cuda.max_memory_allocated() / 2**20
        if self.steps:
            fields = list(dict.fromkeys(key for row in self.steps for key in row))
            with (self.path / "step_metrics.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader(); writer.writerows(self.steps)
        if exc is None:
            self.record.status = "complete"
        else:
            self.record.status = "failed"
            (self.path / "error.txt").write_text("".join(traceback.format_exception(exc_type, exc, tb)))
        self._write_record()
        return False
