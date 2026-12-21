#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

source "${REPO_ROOT}/ace_env/bin/activate"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/2d_synthetic${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/ace-plus-mplconfig}"

OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/results/theory_validation/frozen_holdout}"
DEVICE="${DEVICE:-cuda}"
PARTICLE_COUNTS="${PARTICLE_COUNTS:-8 12 16 24 32 64 128 256}"
SEEDS="${SEEDS:-0 1 2 3 4}"
REFERENCE_PARTICLES="${REFERENCE_PARTICLES:-2048}"
HOLDOUT_PARTICLES="${HOLDOUT_PARTICLES:-512}"
N_STEPS="${N_STEPS:-80}"
TORCH_THREADS="${TORCH_THREADS:-4}"

read -r -a PARTICLE_COUNT_ARGS <<< "${PARTICLE_COUNTS}"
read -r -a SEED_ARGS <<< "${SEEDS}"

python "${REPO_ROOT}/2d_synthetic/run_finite_particle_analysis.py" \
  --device "${DEVICE}" \
  --particle-counts "${PARTICLE_COUNT_ARGS[@]}" \
  --reference-particles "${REFERENCE_PARTICLES}" \
  --holdout-particles "${HOLDOUT_PARTICLES}" \
  --seeds "${SEED_ARGS[@]}" \
  --n-steps "${N_STEPS}" \
  --basis-degree 2 \
  --ridge 1e-4 \
  --ess-threshold 0.7 \
  --output-dir "${OUTPUT_DIR}" \
  --risk-figure-path "${OUTPUT_DIR}/finite_particle_risk_calibrated.pdf" \
  --torch-threads "${TORCH_THREADS}" \
  "$@"

echo "Frozen-time theory outputs: ${OUTPUT_DIR}"
echo "Inspect finite_particle_summary.csv and theory_diagnostics.json."
