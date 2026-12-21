#!/usr/bin/env bash
set -euo pipefail

if (($# != 2)); then
  printf 'Usage: %s METHOD GPU\n' "$0" >&2
  exit 2
fi

METHOD="$1"
GPU="$2"
case "${METHOD}" in
  fixed_alpha_025|fixed_alpha_050|fixed_alpha_075|hard_selector) ;;
  *)
    printf 'Unsupported method: %s\n' "${METHOD}" >&2
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
VENV_ACTIVATE="${VENV_ACTIVATE:-${REPO_ROOT}/ace_env/bin/activate}"
if [[ ! -f "${VENV_ACTIVATE}" ]]; then
  printf 'Python environment activation script not found: %s\n' "${VENV_ACTIVATE}" >&2
  exit 2
fi
source "${VENV_ACTIVATE}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/2d_synthetic${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/ace-plus-mplconfig}"

FIT_NS="${FIT_NS:-4 8 16 32 64 128 256}"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
EVAL_PARTICLES="${EVAL_PARTICLES:-10000}"
EVAL_STEPS="${EVAL_STEPS:-200}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-${REPO_ROOT}/results/checker_fixed_fitn_eval10k}"
RUN_ROOT="${EXPERIMENT_ROOT}/runs"
LOG_ROOT="${EXPERIMENT_ROOT}/logs"
read -r -a FIT_N_ARGS <<<"${FIT_NS}"
read -r -a SEED_ARGS <<<"${SEEDS}"
mkdir -p "${RUN_ROOT}" "${LOG_ROOT}"

printf 'method=%s gpu=%s fit_ns=%s seeds=%s eval_particles=%s eval_steps=%s\n' \
  "${METHOD}" "${GPU}" "${FIT_NS}" "${SEEDS}" "${EVAL_PARTICLES}" "${EVAL_STEPS}"

for fit_n in "${FIT_N_ARGS[@]}"; do
  run_dir="${RUN_ROOT}/${METHOD}/n_${fit_n}"
  log_path="${LOG_ROOT}/${METHOD}_n${fit_n}.log"
  printf '[%s] Starting %s with N_fit=%s\n' "$(date --iso-8601=seconds)" "${METHOD}" "${fit_n}"
  CUDA_VISIBLE_DEVICES="${GPU}" python -u \
    "${REPO_ROOT}/2d_synthetic/run_ablation_synergy.py" \
    --device cuda:0 \
    --methods "${METHOD}" \
    --seeds "${SEED_ARGS[@]}" \
    --fit-particles "${fit_n}" \
    --eval-particles "${EVAL_PARTICLES}" \
    --eval-steps "${EVAL_STEPS}" \
    --ess-threshold 0.7 \
    --basis-degree 2 \
    --ridge 1e-4 \
    --rcpt-loo-method deletion \
    --save-step-diagnostics \
    --output-dir "${run_dir}" \
    --resume 2>&1 | tee "${log_path}"
  printf '[%s] Finished %s with N_fit=%s\n' "$(date --iso-8601=seconds)" "${METHOD}" "${fit_n}"
done

printf '[%s] Worker complete: %s\n' "$(date --iso-8601=seconds)" "${METHOD}"
