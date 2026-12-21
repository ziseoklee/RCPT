#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
source "${REPO_ROOT}/ace_env/bin/activate"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/2d_synthetic${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/ace-plus-mplconfig}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/results/proposal_only_2d/checker}"
DEVICE="${DEVICE:-cuda:0}"
SEEDS="${SEEDS:-$(seq -s ' ' 0 99)}"
N_STEPS="${N_STEPS:-200}"
TARGET_PARTICLES="${TARGET_PARTICLES:-4096}"
BOOTSTRAP_DRAWS="${BOOTSTRAP_DRAWS:-200}"
REQUIRE_RUNS="${REQUIRE_RUNS:-100}"
read -r -a SEED_ARGS <<<"${SEEDS}"

python "${REPO_ROOT}/2d_synthetic/run_rcpt_suite.py" \
  --proposal-only --resume --skip-per-seed-figures \
  --particle-counts 8 --seeds "${SEED_ARGS[@]}" \
  --num-steps "${N_STEPS}" --target-particles "${TARGET_PARTICLES}" \
  --ess-threshold 0.7 --ridge 1e-4 --basis-degree 2 \
  --rcpt-loo-method deletion --device "${DEVICE}" \
  --output-root "${OUTPUT_ROOT}"

ANALYSIS_DIR="${OUTPUT_ROOT}/checker/proposal_ensemble_n8"
python "${REPO_ROOT}/2d_synthetic/analyze_closed_loop_n8.py" \
  --run-root "${OUTPUT_ROOT}" --particle-count 8 \
  --methods anchor_proposal vcg_proposal rcpt_proposal \
  --require-runs "${REQUIRE_RUNS}" --bootstrap-draws "${BOOTSTRAP_DRAWS}" \
  --output-dir "${ANALYSIS_DIR}"
python "${REPO_ROOT}/scripts/check_proposal_only_2d.py" \
  --root "${OUTPUT_ROOT}" --domain checker --particle-count 8 \
  --require-runs "${REQUIRE_RUNS}" --analysis-dir "${ANALYSIS_DIR}"

printf 'Checker proposal-only analysis: %s\n' "${ANALYSIS_DIR}"
