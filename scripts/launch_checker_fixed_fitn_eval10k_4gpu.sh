#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SESSION_PREFIX="${SESSION_PREFIX:-checker_fixed10k}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-${REPO_ROOT}/results/checker_fixed_fitn_eval10k}"
VENV_ACTIVATE="${VENV_ACTIVATE:-${REPO_ROOT}/ace_env/bin/activate}"
mkdir -p "${EXPERIMENT_ROOT}/tmux_logs"

methods=(fixed_alpha_025 fixed_alpha_050 fixed_alpha_075 hard_selector)
gpus=(0 1 2 3)

for index in "${!methods[@]}"; do
  method="${methods[index]}"
  gpu="${gpus[index]}"
  session="${SESSION_PREFIX}_${method}"
  session_log="${EXPERIMENT_ROOT}/tmux_logs/${session}.log"
  if tmux has-session -t "${session}" 2>/dev/null; then
    printf 'Session already exists; leaving it untouched: %s\n' "${session}" >&2
    continue
  fi
  command="cd '${REPO_ROOT}' && VENV_ACTIVATE='${VENV_ACTIVATE}' EXPERIMENT_ROOT='${EXPERIMENT_ROOT}' bash scripts/run_checker_fixed_fitn_eval10k_worker.sh '${method}' '${gpu}' 2>&1 | tee -a '${session_log}'"
  tmux new-session -d -s "${session}" "bash -lc \"${command}\""
  printf 'Started %-42s GPU %s log %s\n' "${session}" "${gpu}" "${session_log}"
done

printf '\nMonitor with:\n'
printf '  tmux ls\n'
printf '  tail -f %s/tmux_logs/%s_fixed_alpha_025.log\n' "${EXPERIMENT_ROOT}" "${SESSION_PREFIX}"
printf '  nvidia-smi\n'
