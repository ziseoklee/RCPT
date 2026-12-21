"""Final launcher using exact nearest-native-node frozen schedule replay."""

from __future__ import annotations

import torch

import run_checker_schedule_vcg_rcpt as experiment
import run_checker_schedule_vcg_rcpt_final as finalized  # installs analysis fixes


def exact_frozen_anchor(base_anchor, schedule: torch.Tensor, steps: int):
    """Replay coefficient k at native time t_k=k/steps without float-floor drift."""
    def controlled(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        native_index = torch.round(t.reshape(-1)[0] * steps).to(torch.long)
        step = int(torch.clamp(native_index, 0, steps - 1).item())
        coefficient = schedule[step].to(x)
        return base_anchor(x, t) + experiment.polynomial_delta_velocity(
            x, coefficient, degree=2
        )
    return controlled


experiment.frozen_anchor = exact_frozen_anchor
experiment.terminal_metrics = finalized.fixes.terminal_metrics
experiment.analyze = finalized.analyze


if __name__ == "__main__":
    experiment.main()
