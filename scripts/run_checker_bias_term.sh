#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

source "${REPO_ROOT}/ace_env/bin/activate"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/2d_synthetic${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/ace-plus-mplconfig}"

OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/results/theory_validation/bias_term_checker}"
DEVICE="${DEVICE:-cuda:0}"
PARTICLE_COUNTS="${PARTICLE_COUNTS:-8 16 32 64}"
REFERENCE_PARTICLES="${REFERENCE_PARTICLES:-4096}"
REPETITIONS="${REPETITIONS:-2000}"
N_STEPS="${N_STEPS:-40}"
TORCH_THREADS="${TORCH_THREADS:-4}"
FIT_RIDGE="${FIT_RIDGE:-1e-4}"
POPULATION_RIDGE="${POPULATION_RIDGE:-0}"
TRAJECTORY_SEED="${TRAJECTORY_SEED:-271828}"
RESAMPLE_SEED="${RESAMPLE_SEED:-314159}"

read -r -a PARTICLE_COUNT_ARGS <<<"${PARTICLE_COUNTS}"

python "${REPO_ROOT}/2d_synthetic/run_bias_term_analysis.py" \
    --device "${DEVICE}" \
    --particle-counts "${PARTICLE_COUNT_ARGS[@]}" \
    --reference-particles "${REFERENCE_PARTICLES}" \
    --repetitions "${REPETITIONS}" \
    --n-steps "${N_STEPS}" \
    --basis-degree 2 \
    --fit-ridge "${FIT_RIDGE}" \
    --population-ridge "${POPULATION_RIDGE}" \
    --ess-threshold 0.7 \
    --trajectory-seed "${TRAJECTORY_SEED}" \
    --resample-seed "${RESAMPLE_SEED}" \
    --output-dir "${OUTPUT_DIR}" \
    --torch-threads "${TORCH_THREADS}" \
    "$@"

printf 'Checker bias-term audit: %s\n' "${OUTPUT_DIR}"
