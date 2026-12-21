#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

source "${REPO_ROOT}/ace_env/bin/activate"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/2d_synthetic${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/ace-plus-mplconfig}"

OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/results/theory_validation/fit8_eval10000}"
DEVICE="${DEVICE:-cuda}"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
FIT_PARTICLES="${FIT_PARTICLES:-8}"
EVAL_PARTICLES="${EVAL_PARTICLES:-10000}"
EVAL_STEPS="${EVAL_STEPS:-200}"
PILOT_PARTICLES="${PILOT_PARTICLES:-4096}"
PILOT_STEPS="${PILOT_STEPS:-400}"
TORCH_THREADS="${TORCH_THREADS:-4}"
RESUME="${RESUME:-1}"

read -r -a SEED_ARGS <<< "${SEEDS}"
RESUME_ARGS=()
if [[ "${RESUME}" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi

python "${REPO_ROOT}/2d_synthetic/run_ablation_synergy.py" \
  --device "${DEVICE}" \
  --pilot-seed 271828 \
  --pilot-particles "${PILOT_PARTICLES}" \
  --pilot-steps "${PILOT_STEPS}" \
  --fit-particles "${FIT_PARTICLES}" \
  --eval-particles "${EVAL_PARTICLES}" \
  --eval-steps "${EVAL_STEPS}" \
  --seeds "${SEED_ARGS[@]}" \
  --tolerance 0.4 \
  --smooth-window 11 \
  --ess-threshold 0.7 \
  --bump 30 \
  --ramp 2 \
  --basis-degree 2 \
  --ridge 1e-4 \
  --rcpt-loo-method deletion \
  --output-dir "${OUTPUT_DIR}" \
  --figure-path "${OUTPUT_DIR}/fit8_eval10000.pdf" \
  --torch-threads "${TORCH_THREADS}" \
  "${RESUME_ARGS[@]}" \
  "$@"

echo "8-fit / large-propagation outputs: ${OUTPUT_DIR}"
echo "Inspect ablation_summary.csv, ablation_raw.csv, and terminal_samples/."
