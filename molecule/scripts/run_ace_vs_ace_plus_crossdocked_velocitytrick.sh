#!/usr/bin/env bash
set -Eeuo pipefail

# Run the same two-GPU ACE-versus-ACE+ benchmark with the backward-free
# adjacent-velocity divergence estimator. All other defaults are inherited
# from run_ace_vs_ace_plus_crossdocked.sh.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export DIVERGENCE_METHOD=velocitytrick
export RUN_NAME="${RUN_NAME:-ace_vs_ace_plus_velocitytrick_$(date +%Y-%m-%d_%H-%M-%S)}"

exec bash scripts/run_ace_vs_ace_plus_crossdocked.sh "$@"
