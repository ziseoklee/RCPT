"""Composable correction policies, including the independent-pilot gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


def remaining_residual_budget(variances, time_grid) -> np.ndarray:
    variances = np.asarray(variances, dtype=float)
    grid = np.asarray(time_grid, dtype=float)
    if grid.size != variances.size + 1:
        raise ValueError("time_grid must contain one more boundary than residual values")
    increments = 0.5 * np.diff(grid) * np.sqrt(np.maximum(variances, 0.0))
    return np.cumsum(increments[::-1])[::-1]


def select_gate_step(variances, time_grid, epsilon_gate: float) -> int:
    budget = remaining_residual_budget(variances, time_grid)
    eligible = np.flatnonzero(budget <= float(epsilon_gate))
    return int(eligible[0]) if eligible.size else len(budget)


class CorrectionPolicy(Protocol):
    def correction_active(self, step: int) -> bool: ...
    def final_resample_due(self, step: int) -> bool: ...


@dataclass(frozen=True)
class NoCorrection:
    name: str = "none"
    def correction_active(self, step: int) -> bool: return False
    def final_resample_due(self, step: int) -> bool: return False


@dataclass(frozen=True)
class FullSMC:
    name: str = "full_smc"
    def correction_active(self, step: int) -> bool: return True
    def final_resample_due(self, step: int) -> bool: return False


@dataclass
class PilotResidualGate:
    gate_step: int
    name: str = "pilot_residual_gate"
    _resampled: bool = False

    def correction_active(self, step: int) -> bool:
        return step < self.gate_step

    def final_resample_due(self, step: int) -> bool:
        if step == self.gate_step and not self._resampled:
            self._resampled = True
            return True
        return False
