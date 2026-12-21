#!/usr/bin/env bash
set -Eeuo pipefail

# Two-GPU ACE-versus-ACE+ benchmark using backward-free divergence and
# normalized-ESS-triggered resampling. Evaluation and comparison run
# automatically after both inference jobs finish.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export DIVERGENCE_METHOD=velocitytrick
export RESAMPLING_STRATEGY=ess_threshold
export RESAMPLING_ESS_THRESHOLD="${RESAMPLING_ESS_THRESHOLD:-0.7}"
export RESAMPLING_DIAGNOSTICS=true
export RUN_NAME="${RUN_NAME:-ace_vs_ace_plus_velocitytrick_ess0p7_$(date +%Y-%m-%d_%H-%M-%S)}"

exec bash scripts/run_ace_vs_ace_plus_crossdocked.sh "$@"
