#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

source "${REPO_ROOT}/ace_env/bin/activate"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/2d_synthetic${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/ace-plus-mplconfig}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/results/theory_validation/closed_loop_n8}"
DEVICE="${DEVICE:-cuda}"
SEEDS="${SEEDS:-$(seq -s ' ' 0 49)}"
N_STEPS="${N_STEPS:-200}"
TARGET_PARTICLES="${TARGET_PARTICLES:-4096}"
PILOT_PARTICLES="${PILOT_PARTICLES:-4096}"
PILOT_STEPS="${PILOT_STEPS:-400}"
BOOTSTRAP_DRAWS="${BOOTSTRAP_DRAWS:-200}"
REQUIRE_RUNS="${REQUIRE_RUNS:-50}"

read -r -a SEED_ARGS <<< "${SEEDS}"

python "${REPO_ROOT}/2d_synthetic/run_rcpt_suite.py" \
  --particle-counts 8 \
  --seeds "${SEED_ARGS[@]}" \
  --num-steps "${N_STEPS}" \
  --target-particles "${TARGET_PARTICLES}" \
  --pilot-particles "${PILOT_PARTICLES}" \
  --pilot-steps "${PILOT_STEPS}" \
  --gate-tolerance 0.4 \
  --ess-threshold 0.7 \
  --ridge 1e-4 \
  --basis-degree 2 \
  --device "${DEVICE}" \
  --rcpt-loo-method deletion \
  --output-root "${OUTPUT_ROOT}" \
  "$@"

python "${REPO_ROOT}/2d_synthetic/analyze_closed_loop_n8.py" \
  --run-root "${OUTPUT_ROOT}" \
  --particle-count 8 \
  --bootstrap-draws "${BOOTSTRAP_DRAWS}" \
  --require-runs "${REQUIRE_RUNS}" \
  --output-dir "${OUTPUT_ROOT}/checker/ensemble_n8"

echo "Closed-loop N=8 outputs: ${OUTPUT_ROOT}/checker/ensemble_n8"
echo "Inspect ensemble_point_metrics.csv, ensemble_cluster_bootstrap.csv,"
echo "paired_run_tail_summary.csv, and closed_loop_n8_ensemble.pdf."
