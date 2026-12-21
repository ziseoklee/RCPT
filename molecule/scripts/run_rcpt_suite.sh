#!/usr/bin/env bash
set -Eeuo pipefail

# Five canonical molecule cells. GATE_STEP must come from a separate pilot via
# `python -m rcpt.gate`; this script never selects a gate on evaluation data.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}/molecule"

GATE_STEP="${GATE_STEP:?Set GATE_STEP from an independent pilot residual profile}"
SUITE_NAME="${SUITE_NAME:-rcpt_molecule_$(date +%Y-%m-%d_%H-%M-%S)}"
SUITE_ROOT="${SUITE_ROOT:-${PROJECT_ROOT}/results/rcpt_main/scaffold_decoration/${SUITE_NAME}}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export MAX_TASKS="${MAX_TASKS:-null}"
export NUM_TRIALS="${NUM_TRIALS:-1}"
export NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS:-500}"
export DIVERGENCE_METHOD="${DIVERGENCE_METHOD:-hutchinson}"

run_pair() {
  local name="$1"; shift
  RUN_NAME="${SUITE_NAME}_${name}" OUTPUT_ROOT="${SUITE_ROOT}/${name}" \
    bash scripts/run_ace_vs_ace_plus_crossdocked.sh "$@"
}

run_optimized() {
  local name="$1"; shift
  RUN_ACE=0 RUN_ACE_PLUS=1 \
    RUN_NAME="${SUITE_NAME}_${name}" OUTPUT_ROOT="${SUITE_ROOT}/${name}" \
    bash scripts/run_ace_vs_ace_plus_crossdocked.sh "$@"
}

# First pair yields Anchor-SMC and VCG-SMC.
run_pair anchor_vcg sampler.risk_controller=none sampler.correction_gate_step=null
# Remaining cells reuse that anchor scientifically and do not regenerate it.
run_optimized rcpt_smc sampler.risk_controller=rcpt sampler.correction_gate_step=null
# Gated optimized cells. At GATE_STEP the sampler performs one common-ancestry
# resampling, resets weights, and continues proposal propagation.
run_optimized vcg_smc_gate sampler.risk_controller=none sampler.correction_gate_step="${GATE_STEP}"
run_optimized rcpt_smc_gate sampler.risk_controller=rcpt sampler.correction_gate_step="${GATE_STEP}"

printf 'Completed canonical molecule suite under %s\n' "${SUITE_ROOT}"
