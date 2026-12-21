#!/usr/bin/env bash
set -Eeuo pipefail

# One pocket of the matched four-versus-twelve-field Scaffold risk audit.
# Both fit-only pilots propagate the same Anchor states. One independent
# Anchor deployment evaluates all schedules as common-state shadows.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_ID="${TASK_ID:?Set TASK_ID to one processed CrossDocked task.}"
FIT_PARTICLES="${FIT_PARTICLES:?Set FIT_PARTICLES.}"
HOLDOUT_PARTICLES="${HOLDOUT_PARTICLES:-64}"
FIT_SEED="${FIT_SEED:-424242}"
HOLDOUT_SEED="${HOLDOUT_SEED:?Set an independent HOLDOUT_SEED.}"
NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS:-500}"
DEVICE="${DEVICE:-cuda:0}"
STUDY_ROOT="${STUDY_ROOT:-${PROJECT_ROOT}/results/scaffold_basis4_vs12_fitn_260820}"
UNIT_ROOT="${STUDY_ROOT}/n${FIT_PARTICLES}/task_${TASK_ID}/seed_${FIT_SEED}"
RUNNER="${PROJECT_ROOT}/scripts/run_scaffold_pilot_deployment.sh"
PREPARER="${PROJECT_ROOT}/molecule/scripts/prepare_matched_scaffold_schedules.py"
MOLECULE_PYTHON="${PROJECT_ROOT}/molecule/.venv/bin/python"
export PATH="${PROJECT_ROOT}/.portable/bin:${PATH}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/molecule/src:${PROJECT_ROOT}/molecule/src/pretrained_models/DiffSBDD:${PROJECT_ROOT}/molecule/src/pretrained_models/GeoDiff:${PROJECT_ROOT}/molecule/src/pretrained_models/e3_diffusion_for_molecules${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -f "${UNIT_ROOT}/complete" ]]; then
    printf 'Skipping completed matched unit N=%s task=%s\n' \
        "${FIT_PARTICLES}" "${TASK_ID}"
    exit 0
fi
if [[ ! "${TASK_ID}" =~ ^[1-9][0-9]*$ ]] || \
   [[ ! "${FIT_PARTICLES}" =~ ^[1-9][0-9]*$ ]] || \
   [[ ! "${HOLDOUT_PARTICLES}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Task and particle counts must be positive integers.\n' >&2
    exit 2
fi
if [[ "${FIT_SEED}" == "${HOLDOUT_SEED}" ]]; then
    printf 'Fit and holdout seeds must be disjoint.\n' >&2
    exit 2
fi
if [[ ! -f "${PROJECT_ROOT}/molecule/data/crossdocked/processed/${TASK_ID}.pt" ]]; then
    printf 'Missing processed CrossDocked task %s.\n' "${TASK_ID}" >&2
    exit 2
fi

mkdir -p "${UNIT_ROOT}/logs" "${UNIT_ROOT}/matched_schedules"
printf 'Starting matched Scaffold unit N=%s task=%s fit_seed=%s holdout_seed=%s\n' \
    "${FIT_PARTICLES}" "${TASK_ID}" "${FIT_SEED}" "${HOLDOUT_SEED}"

run_fit_only() {
    local basis_label="$1"
    local basis_spec="$2"
    local experiment_root="${UNIT_ROOT}/${basis_label}"
    TASK_ID="${TASK_ID}" \
    EXPERIMENT_ROOT="${experiment_root}" \
    EXPERIMENT_MODE=proposal_only \
    PILOT_PARTICLES="${FIT_PARTICLES}" \
    PILOT_SEED="${FIT_SEED}" \
    DEPLOY_PARTICLES="${HOLDOUT_PARTICLES}" \
    DEPLOY_TRIALS=1 \
    DEPLOY_SEED="${HOLDOUT_SEED}" \
    DEVICE="${DEVICE}" \
    NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS}" \
    ACE_ENV_ACTIVATE="${PROJECT_ROOT}/.portable/no_activate" \
    ACE_DIRECT_PYTHON="${MOLECULE_PYTHON}" \
    ACE_PLUS_BASIS="${basis_spec}" \
    ACE_PLUS_RIDGE=1e-4 \
    FIT_ONLY_PILOT=1 \
    BUILD_RCPT=1 \
    STABILIZED_RCPT=0 \
    VCG_FROM_RCPT_RAW=1 \
    SKIP_COST_MATCHING_ANCHOR_PILOT=1 \
    STOP_AFTER_SCHEDULES=1 \
    DEPLOY_EVALUATION=0 \
    DECODE_MOLECULES=0 \
    RUN_ANALYSIS=0 \
    RUN_DOCKING=0 \
    bash "${RUNNER}" \
        2>&1 | tee -a "${UNIT_ROOT}/logs/${basis_label}.log"
}

run_fit_only basis4 component_velocities
run_fit_only basis12 component_relative_logq_legendre3

pilot_csv() {
    local basis_label="$1"
    local pointer="${UNIT_ROOT}/${basis_label}/pilot/rcpt/status/ace_plus.run_dir"
    local run_dir
    run_dir="$(<"${pointer}")"
    printf '%s/inference/%s/trial_000_diagnostics/ace_plus_diagnostics.csv\n' \
        "${run_dir}" "${TASK_ID}"
}

"${MOLECULE_PYTHON}" "${PREPARER}" \
    --basis4-schedule-dir "${UNIT_ROOT}/basis4/schedules" \
    --basis12-schedule-dir "${UNIT_ROOT}/basis12/schedules" \
    --basis4-pilot-csv "$(pilot_csv basis4)" \
    --basis12-pilot-csv "$(pilot_csv basis12)" \
    --output-dir "${UNIT_ROOT}/matched_schedules" \
    2>&1 | tee -a "${UNIT_ROOT}/logs/prepare.log"

shadow_schedules="[${UNIT_ROOT}/matched_schedules/anchor12.json,${UNIT_ROOT}/matched_schedules/vcg4.json,${UNIT_ROOT}/matched_schedules/rcpt4.json,${UNIT_ROOT}/matched_schedules/vcg12.json,${UNIT_ROOT}/matched_schedules/rcpt12.json]"
TASK_ID="${TASK_ID}" \
EXPERIMENT_ROOT="${UNIT_ROOT}/basis12" \
EXPERIMENT_MODE=proposal_only \
PILOT_PARTICLES="${FIT_PARTICLES}" \
PILOT_SEED="${FIT_SEED}" \
DEPLOY_PARTICLES="${HOLDOUT_PARTICLES}" \
DEPLOY_TRIALS=1 \
DEPLOY_SEED="${HOLDOUT_SEED}" \
DEVICE="${DEVICE}" \
NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS}" \
ACE_ENV_ACTIVATE="${PROJECT_ROOT}/.portable/no_activate" \
ACE_DIRECT_PYTHON="${MOLECULE_PYTHON}" \
ACE_PLUS_BASIS=component_relative_logq_legendre3 \
ACE_PLUS_RIDGE=1e-4 \
FIT_ONLY_PILOT=1 \
BUILD_RCPT=1 \
STABILIZED_RCPT=0 \
VCG_FROM_RCPT_RAW=1 \
SKIP_COST_MATCHING_ANCHOR_PILOT=1 \
DEPLOY_ARMS=anchor \
SHADOW_SCHEDULE_PATHS_OVERRIDE="${shadow_schedules}" \
DEPLOY_EVALUATION=0 \
DECODE_MOLECULES=0 \
RUN_ANALYSIS=0 \
RUN_DOCKING=0 \
bash "${RUNNER}" \
    2>&1 | tee -a "${UNIT_ROOT}/logs/holdout.log"

touch "${UNIT_ROOT}/complete"
printf 'Completed matched Scaffold unit N=%s task=%s\n' \
    "${FIT_PARTICLES}" "${TASK_ID}"
