#!/usr/bin/env bash
set -Eeuo pipefail

# One full-pocket risk-only unit for the twelve-field scaffold stress.  A
# single N=16 Anchor-path pilot fits RCPT and also supplies the raw VCG
# coefficients, ensuring both schedules see exactly the same particles.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_ID="${TASK_ID:?Set TASK_ID to one processed CrossDocked task.}"
PILOT_SEED="${PILOT_SEED:-271828}"
HOLDOUT_SEED="${HOLDOUT_SEED:?Set an independent HOLDOUT_SEED.}"
PILOT_PARTICLES="${PILOT_PARTICLES:-16}"
HOLDOUT_PARTICLES="${HOLDOUT_PARTICLES:-16}"
NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS:-500}"
DEVICE="${DEVICE:-cuda:0}"
STUDY_ROOT="${STUDY_ROOT:-${PROJECT_ROOT}/results/scaffold_basis12_stress_260820}"
UNIT_ROOT="${STUDY_ROOT}/task_${TASK_ID}/seed_${PILOT_SEED}"
RUNNER="${PROJECT_ROOT}/scripts/run_scaffold_pilot_deployment.sh"
BASIS="component_relative_logq_legendre3"

# A long sweep can request a clean pause without discarding a partial unit.
# The marker is checked only when a new unit process starts, so the currently
# running pocket always reaches its own completion marker first.
if [[ -f "${STUDY_ROOT}/status/pause_requested" ]]; then
    date --iso-8601=seconds >"${STUDY_ROOT}/status/paused_at_boundary.txt"
    touch "${STUDY_ROOT}/status/paused_at_boundary"
    printf 'Pausing before scaffold task %s at a completed-unit boundary.\n' \
        "${TASK_ID}"
    exit 75
fi

if [[ ! "${TASK_ID}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'TASK_ID must be a positive integer; got %q\n' "${TASK_ID}" >&2
    exit 2
fi
if [[ "${PILOT_SEED}" == "${HOLDOUT_SEED}" ]]; then
    printf 'Pilot and holdout seeds must be disjoint.\n' >&2
    exit 2
fi
if [[ ! -f "${PROJECT_ROOT}/molecule/data/crossdocked/processed/${TASK_ID}.pt" ]]; then
    printf 'Missing processed task %s.pt\n' "${TASK_ID}" >&2
    exit 2
fi

mkdir -p "${UNIT_ROOT}"
printf 'Starting basis-12 scaffold task=%s fit_seed=%s holdout_seed=%s\n' \
    "${TASK_ID}" "${PILOT_SEED}" "${HOLDOUT_SEED}"

env \
    TASK_ID="${TASK_ID}" \
    EXPERIMENT_ROOT="${UNIT_ROOT}/run" \
    EXPERIMENT_MODE=proposal_only \
    PILOT_PARTICLES="${PILOT_PARTICLES}" \
    PILOT_SEED="${PILOT_SEED}" \
    DEPLOY_PARTICLES="${HOLDOUT_PARTICLES}" \
    DEPLOY_TRIALS=1 \
    DEPLOY_SEED="${HOLDOUT_SEED}" \
    DEVICE="${DEVICE}" \
    NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS}" \
    ACE_PLUS_BASIS="${BASIS}" \
    ACE_PLUS_RIDGE=1e-4 \
    FIT_ONLY_PILOT=1 \
    BUILD_RCPT=1 \
    STABILIZED_RCPT=0 \
    VCG_FROM_RCPT_RAW=1 \
    DEPLOY_ARMS=anchor \
    SKIP_COST_MATCHING_ANCHOR_PILOT=1 \
    DEPLOY_EVALUATION=0 \
    DECODE_MOLECULES=0 \
    RUN_ANALYSIS=0 \
    RUN_DOCKING=0 \
    bash "${RUNNER}"

touch "${UNIT_ROOT}/complete"
printf 'Completed basis-12 scaffold task=%s\n' "${TASK_ID}"
