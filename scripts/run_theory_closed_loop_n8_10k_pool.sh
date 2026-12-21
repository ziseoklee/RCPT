#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

source "${REPO_ROOT}/ace_env/bin/activate"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/2d_synthetic${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/ace-plus-mplconfig}"

CLOSED_ROOT="${CLOSED_ROOT:-${REPO_ROOT}/results/theory_validation/closed_loop_n8}"
FIT_ROOT="${FIT_ROOT:-${REPO_ROOT}/results/theory_validation/fit8_eval10000}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/results/theory_validation/matched_10k_comparison}"
DEVICE="${DEVICE:-cuda}"
START_SEED="${START_SEED:-0}"
RUN_COUNT="${RUN_COUNT:-1250}"
N_STEPS="${N_STEPS:-200}"
TARGET_PARTICLES="${TARGET_PARTICLES:-4096}"
PILOT_PARTICLES="${PILOT_PARTICLES:-4096}"
PILOT_STEPS="${PILOT_STEPS:-400}"
METHODS="${METHODS:-vcg_smc rcpt_smc vcg_smc_gate rcpt_smc_gate}"
FIT_SEEDS="${FIT_SEEDS:-0}"
RUN_SAMPLING="${RUN_SAMPLING:-1}"

END_SEED=$((START_SEED + RUN_COUNT - 1))
SEEDS="$(seq -s ' ' "${START_SEED}" "${END_SEED}")"
read -r -a SEED_ARGS <<< "${SEEDS}"
read -r -a METHOD_ARGS <<< "${METHODS}"
read -r -a FIT_SEED_ARGS <<< "${FIT_SEEDS}"

if [[ "${RUN_SAMPLING}" == "1" ]]; then
  python "${REPO_ROOT}/2d_synthetic/run_rcpt_suite.py" \
    --particle-counts 8 \
    --seeds "${SEED_ARGS[@]}" \
    --methods "${METHOD_ARGS[@]}" \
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
    --output-root "${CLOSED_ROOT}" \
    --resume \
    --skip-per-seed-figures \
    "$@"
fi

python "${REPO_ROOT}/2d_synthetic/visualize_fit8_vs_closed_loop.py" \
  --fit-root "${FIT_ROOT}" \
  --closed-root "${CLOSED_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --fit-seeds "${FIT_SEED_ARGS[@]}" \
  --closed-start-seed "${START_SEED}" \
  --closed-run-count "${RUN_COUNT}" \
  --particle-count 8 \
  --methods "${METHOD_ARGS[@]}"

echo "Matched checker comparison: ${OUTPUT_DIR}"
echo "Each panel contains exactly $((RUN_COUNT * 8)) equally weighted points."
echo "Inspect fit8_eval10k_vs_closed_n8_seed_<seed>.pdf and .png."
