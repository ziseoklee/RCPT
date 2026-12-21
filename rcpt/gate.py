"""Select a deterministic correction gate from separate pilot diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .correction import remaining_residual_budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-csv", type=Path, nargs="+", required=True)
    parser.add_argument("--variance-column", default="var_selected")
    parser.add_argument("--step-column", default="step")
    parser.add_argument("--num-steps", type=int, required=True)
    parser.add_argument("--tolerance", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values_by_step = [[] for _ in range(args.num_steps)]
    for path in args.pilot_csv:
        with path.open() as handle:
            if path.suffix == ".jsonl":
                rows = [json.loads(line) for line in handle if line.strip()]
            else:
                rows = list(csv.DictReader(handle))
        for row in rows:
            step = int(row[args.step_column])
            if 0 <= step < args.num_steps:
                values_by_step[step].append(float(row[args.variance_column]))
    values = np.asarray([np.median(items) if items else np.nan for items in values_by_step])
    if np.isnan(values).any():
        missing = np.flatnonzero(np.isnan(values)).tolist()
        raise ValueError(f"pilot profile is missing steps: {missing[:20]}")
    budgets = remaining_residual_budget(values, np.linspace(0.0, 1.0, args.num_steps + 1))
    eligible = np.flatnonzero(budgets <= args.tolerance)
    gate_step = int(eligible[0]) if eligible.size else args.num_steps
    payload = {
        "protocol": "separate_pilot_median_residual_profile", "pilot_csv": [str(p) for p in args.pilot_csv],
        "variance_column": args.variance_column, "num_steps": args.num_steps,
        "tolerance": args.tolerance, "gate_step": gate_step,
        "gate_time": gate_step / args.num_steps, "residual_profile": values.tolist(),
        "remaining_budget": budgets.tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(gate_step)


if __name__ == "__main__": main()
