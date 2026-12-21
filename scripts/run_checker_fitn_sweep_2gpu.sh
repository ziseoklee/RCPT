#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
source "${REPO_ROOT}/ace_env/bin/activate"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/2d_synthetic${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/ace-plus-mplconfig}"

GPU0="${GPU0:-0}"
GPU1="${GPU1:-1}"
FIT_NS="${FIT_NS:-4 8 16 32 64 128 256}"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-${REPO_ROOT}/results/checker_fitn_eval10k_six_baselines}"
RUN_ROOT="${EXPERIMENT_ROOT}/runs"
FIGURE_ROOT="${EXPERIMENT_ROOT}/figures"
LOG_ROOT="${EXPERIMENT_ROOT}/logs"
read -r -a FIT_N_ARGS <<<"${FIT_NS}"
read -r -a SEED_ARGS <<<"${SEEDS}"
mkdir -p "${RUN_ROOT}" "${FIGURE_ROOT}" "${LOG_ROOT}"

run_method() {
  local method="$1"
  local gpu="$2"
  local fit_n
  for fit_n in "${FIT_N_ARGS[@]}"; do
    CUDA_VISIBLE_DEVICES="${gpu}" python -u \
      "${REPO_ROOT}/2d_synthetic/run_ablation_synergy.py" \
      --device cuda:0 \
      --methods "${method}" \
      --seeds "${SEED_ARGS[@]}" \
      --fit-particles "${fit_n}" \
      --eval-particles 10000 \
      --eval-steps 200 \
      --ess-threshold 0.7 \
      --basis-degree 2 \
      --ridge 1e-4 \
      --rcpt-loo-method deletion \
      --output-dir "${RUN_ROOT}/${method}/n_${fit_n}" \
      --resume >"${LOG_ROOT}/${method}_n${fit_n}.log" 2>&1
  done
}

for family in anchor vcg rcpt; do
  proposal="${family}_proposal"
  smc="${family}_smc"
  printf 'Starting checker fit-N pair: %s / %s\n' "${proposal}" "${smc}"
  run_method "${proposal}" "${GPU0}" &
  pid0=$!
  run_method "${smc}" "${GPU1}" &
  pid1=$!
  status=0
  wait "${pid0}" || status=1
  wait "${pid1}" || status=1
  if [[ "${status}" != "0" ]]; then
    printf 'Pair failed. Inspect %s\n' "${LOG_ROOT}" >&2
    exit 1
  fi
  python "${REPO_ROOT}/scripts/merge_plot_checker_fitn_sweep.py" \
    --run-root "${RUN_ROOT}" \
    --output-dir "${FIGURE_ROOT}"
done

printf 'Checker fit-N sweep complete: %s\n' "${EXPERIMENT_ROOT}"
