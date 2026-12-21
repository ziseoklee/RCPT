#!/usr/bin/env bash
set -Eeuo pipefail

# Two-GPU ACE-versus-ACE+ benchmark with:
# - Hutchinson divergence for both methods;
# - ACE+'s Hutchinson divergences refreshed every 10 SDE steps and held between;
# - ESS-triggered resampling checked independently at every SDE step.
# Evaluation and comparison run automatically after inference.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export DIVERGENCE_METHOD=hutchinson
export ACE_PLUS_DIVERGENCE_INTERVAL="${ACE_PLUS_DIVERGENCE_INTERVAL:-10}"
export RESAMPLING_STRATEGY=ess_threshold
export RESAMPLING_ESS_THRESHOLD="${RESAMPLING_ESS_THRESHOLD:-0.7}"
export RESAMPLING_DIAGNOSTICS=true
export RUN_NAME="${RUN_NAME:-ace_vs_ace_plus_hutchinson_ess0p7_interval10_$(date +%Y-%m-%d_%H-%M-%S)}"

exec bash scripts/run_ace_vs_ace_plus_crossdocked.sh "$@"
