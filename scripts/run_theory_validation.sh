#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
VALIDATION_ROOT="${VALIDATION_ROOT:-${REPO_ROOT}/results/theory_validation}"

OUTPUT_DIR="${VALIDATION_ROOT}/frozen_holdout" \
  bash "${SCRIPT_DIR}/run_theory_frozen_holdout.sh"

OUTPUT_DIR="${VALIDATION_ROOT}/fit8_eval10000" \
  bash "${SCRIPT_DIR}/run_theory_fit8_eval10k.sh"

OUTPUT_ROOT="${VALIDATION_ROOT}/closed_loop_n8" \
  bash "${SCRIPT_DIR}/run_theory_closed_loop_n8.sh"

source "${REPO_ROOT}/ace_env/bin/activate"
PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/2d_synthetic${PYTHONPATH:+:${PYTHONPATH}}" \
  python "${SCRIPT_DIR}/check_theory_validation.py" --root "${VALIDATION_ROOT}"
