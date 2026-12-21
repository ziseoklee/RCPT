#!/usr/bin/env bash
set -euo pipefail

# Matched proposal-only extension for the one numerically fragile fit count.
# These runs retain the original, unclipped controller specification.  They
# extend the denominator; they do not overwrite or replace seeds 0--9.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
source "${REPO_ROOT}/ace_env/bin/activate"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/2d_synthetic${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/ace-plus-mplconfig}"

GPU0="${GPU0:-0}"
GPU1="${GPU1:-1}"
SEEDS_GPU0="${SEEDS_GPU0:-10 12 14 16 18 20 22 24 26 28}"
SEEDS_GPU1="${SEEDS_GPU1:-11 13 15 17 19 21 23 25 27 29}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-${REPO_ROOT}/results/checker_fitn_eval10k_six_baselines}"
RUN_ROOT="${EXPERIMENT_ROOT}/runs"
FIGURE_ROOT="${EXPERIMENT_ROOT}/figures"
LOG_ROOT="${EXPERIMENT_ROOT}/logs"
mkdir -p "${RUN_ROOT}" "${FIGURE_ROOT}" "${LOG_ROOT}"

run_shard() {
  local gpu="$1"
  local shard="$2"
  local seed_string="$3"
  local -a seed_args
  read -r -a seed_args <<<"${seed_string}"
  CUDA_VISIBLE_DEVICES="${gpu}" python -u \
    "${REPO_ROOT}/2d_synthetic/run_ablation_synergy.py" \
    --device cuda:0 \
    --methods anchor_proposal vcg_proposal rcpt_proposal \
    --seeds "${seed_args[@]}" \
    --fit-particles 16 \
    --eval-particles 10000 \
    --eval-steps 200 \
    --ess-threshold 0.7 \
    --basis-degree 2 \
    --ridge 1e-4 \
    --rcpt-loo-method deletion \
    --save-step-diagnostics \
    --output-dir "${RUN_ROOT}/${shard}/n_16" \
    --resume >"${LOG_ROOT}/${shard}.log" 2>&1
}

printf 'Extending unclipped checker N_fit=16 on GPUs %s and %s\n' "${GPU0}" "${GPU1}"
run_shard "${GPU0}" n16_extension_gpu0 "${SEEDS_GPU0}" &
pid0=$!
run_shard "${GPU1}" n16_extension_gpu1 "${SEEDS_GPU1}" &
pid1=$!

status=0
wait "${pid0}" || status=1
wait "${pid1}" || status=1
if [[ "${status}" != "0" ]]; then
  printf 'N=16 extension failed. Inspect %s/n16_extension_gpu*.log\n' "${LOG_ROOT}" >&2
  exit 1
fi

python "${REPO_ROOT}/scripts/merge_plot_checker_fitn_sweep.py" \
  --run-root "${RUN_ROOT}" \
  --output-dir "${FIGURE_ROOT}"

printf 'N=16 extension complete; combined summaries refreshed in %s\n' "${FIGURE_ROOT}"
