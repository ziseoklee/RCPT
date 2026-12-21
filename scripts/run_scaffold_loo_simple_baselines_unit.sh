#!/usr/bin/env bash
set -Eeuo pipefail

# One pocket from the matched ten-pocket simple-control rerun.  Primary
# Anchor/VCG/RCPT results are reused from the existing full-76 study; this unit
# fits only ridge controls, deploys the outcome-independent controls, and runs
# one common-Anchor-state shadow-risk audit over every schedule.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_ID="${TASK_ID:?Set TASK_ID.}"
DEVICE="${DEVICE:-cuda:0}"
MATCHED_ROOT="${MATCHED_ROOT:-${PROJECT_ROOT}/results/scaffold_basis4_vs12_fitn_260820}"
STUDY_ROOT="${STUDY_ROOT:-${PROJECT_ROOT}/results/scaffold_loo_simple_baselines_260829}"
FIT_SEED="${FIT_SEED:-424242}"
DEPLOY_SEED="${DEPLOY_SEED:?Set the deployment seed used by the full-76 study.}"
FIT_PARTICLES=16
DEPLOY_PARTICLES=16
NUM_SAMPLING_STEPS=500
UNIT_ROOT="${STUDY_ROOT}/task_${TASK_ID}/deploy_seed_${DEPLOY_SEED}"
SCHEDULE_ROOT="${UNIT_ROOT}/schedules"
RUNNER="${PROJECT_ROOT}/scripts/run_scaffold_pilot_deployment.sh"
PYTHON_BIN="${PROJECT_ROOT}/molecule/.venv/bin/python"
MATCHED_DIR="${MATCHED_ROOT}/n16/task_${TASK_ID}/seed_${FIT_SEED}/matched_schedules"
PILOT_POINTER="${MATCHED_ROOT}/n16/task_${TASK_ID}/seed_${FIT_SEED}/basis12/pilot/rcpt/status/ace_plus.run_dir"
PILOT_CSV_OVERRIDE="${PILOT_CSV_OVERRIDE:-}"

if [[ -f "${UNIT_ROOT}/complete" ]]; then
    echo "Skipping complete task ${TASK_ID}"
    exit 0
fi
[[ -f "${MATCHED_DIR}/manifest.json" ]] || { echo "Missing ${MATCHED_DIR}/manifest.json" >&2; exit 2; }
if [[ -n "${PILOT_CSV_OVERRIDE}" ]]; then
    pilot_csv="${PILOT_CSV_OVERRIDE}"
else
    [[ -f "${PILOT_POINTER}" ]] || { echo "Missing ${PILOT_POINTER}" >&2; exit 2; }
    pilot_run="$(<"${PILOT_POINTER}")"
    pilot_csv="${pilot_run}/inference/${TASK_ID}/trial_000_diagnostics/ace_plus_diagnostics.csv"
fi
[[ -f "${pilot_csv}" ]] || { echo "Missing ${pilot_csv}" >&2; exit 2; }
mkdir -p "${UNIT_ROOT}/logs" "${SCHEDULE_ROOT}"

"${PYTHON_BIN}" "${PROJECT_ROOT}/molecule/scripts/build_scaffold_loo_simple_schedules.py" \
    --matched-dir "${MATCHED_DIR}" --output-dir "${SCHEDULE_ROOT}"

for ridge_spec in "ridge_1e3:1e-3" "ridge_1e2:1e-2" "ridge_1e1:1e-1"; do
    label="${ridge_spec%%:*}"
    ridge="${ridge_spec#*:}"
    fit_root="${UNIT_ROOT}/fit_${label}"
    if [[ ! -f "${SCHEDULE_ROOT}/${label}.json" ]]; then
        TASK_ID="${TASK_ID}" EXPERIMENT_ROOT="${fit_root}" \
        EXPERIMENT_MODE=proposal_only PILOT_PARTICLES=16 PILOT_SEED="${FIT_SEED}" \
        DEPLOY_PARTICLES=16 DEPLOY_TRIALS=1 DEPLOY_SEED="${DEPLOY_SEED}" \
        DEVICE="${DEVICE}" NUM_SAMPLING_STEPS=500 ACE_PLUS_BASIS=component_relative_logq_legendre3 \
        ACE_DIRECT_PYTHON="${PYTHON_BIN}" ACE_ENV_ACTIVATE="${PROJECT_ROOT}/.portable/no_activate" \
        ACE_PLUS_RIDGE="${ridge}" FIT_ONLY_PILOT=1 BUILD_RCPT=1 STABILIZED_RCPT=0 \
        VCG_FROM_RCPT_RAW=1 SKIP_COST_MATCHING_ANCHOR_PILOT=1 STOP_AFTER_SCHEDULES=1 \
        DEPLOY_EVALUATION=0 DECODE_MOLECULES=0 RUN_ANALYSIS=0 RUN_DOCKING=0 \
        bash "${RUNNER}" 2>&1 | tee -a "${UNIT_ROOT}/logs/${label}_fit.log"
        cp "${fit_root}/schedules/vcg.json" "${SCHEDULE_ROOT}/${label}.json"
    fi
done

deploy_one() {
    local label="$1"
    local schedule="${SCHEDULE_ROOT}/${label}.json"
    local root="${UNIT_ROOT}/deploy_${label}"
    if [[ -f "${root}/complete" ]]; then return; fi
    mkdir -p "${root}/schedules"
    cp "${schedule}" "${root}/schedules/vcg.json"
    TASK_ID="${TASK_ID}" EXPERIMENT_ROOT="${root}" EXPERIMENT_MODE=proposal_only \
    PILOT_PARTICLES=16 PILOT_SEED="${FIT_SEED}" DEPLOY_PARTICLES=16 DEPLOY_TRIALS=1 \
    DEPLOY_SEED="${DEPLOY_SEED}" DEVICE="${DEVICE}" NUM_SAMPLING_STEPS=500 \
    ACE_DIRECT_PYTHON="${PYTHON_BIN}" ACE_ENV_ACTIVATE="${PROJECT_ROOT}/.portable/no_activate" \
    ACE_PLUS_BASIS=component_relative_logq_legendre3 ACE_PLUS_RIDGE=1e-4 \
    VCG_PILOT_CSV_OVERRIDE="${pilot_csv}" BUILD_RCPT=0 SKIP_COST_MATCHING_ANCHOR_PILOT=1 \
    DEPLOY_ARMS=vcg RUN_ANALYSIS=0 RUN_DOCKING=1 DECODE_MOLECULES=1 \
    bash "${RUNNER}" 2>&1 | tee -a "${UNIT_ROOT}/logs/${label}_deploy.log"
    touch "${root}/complete"
}

for label in fixed_alpha_025 fixed_alpha_050 fixed_alpha_075 ridge_1e3 ridge_1e2 ridge_1e1 ema_09 norm_clip_025; do
    deploy_one "${label}"
done

shadow_list="[${SCHEDULE_ROOT}/anchor.json,${SCHEDULE_ROOT}/vcg.json,${SCHEDULE_ROOT}/rcpt_loo.json,${SCHEDULE_ROOT}/fixed_alpha_025.json,${SCHEDULE_ROOT}/fixed_alpha_050.json,${SCHEDULE_ROOT}/fixed_alpha_075.json,${SCHEDULE_ROOT}/ridge_1e4.json,${SCHEDULE_ROOT}/ridge_1e3.json,${SCHEDULE_ROOT}/ridge_1e2.json,${SCHEDULE_ROOT}/ridge_1e1.json,${SCHEDULE_ROOT}/ema_09.json,${SCHEDULE_ROOT}/norm_clip_025.json]"
risk_root="${UNIT_ROOT}/risk_common_anchor"
if [[ ! -f "${risk_root}/complete" ]]; then
    mkdir -p "${risk_root}/schedules"
    cp "${SCHEDULE_ROOT}/anchor.json" "${risk_root}/schedules/vcg.json"
    TASK_ID="${TASK_ID}" EXPERIMENT_ROOT="${risk_root}" EXPERIMENT_MODE=proposal_only \
    PILOT_PARTICLES=16 PILOT_SEED="${FIT_SEED}" DEPLOY_PARTICLES=16 DEPLOY_TRIALS=1 \
    DEPLOY_SEED="${DEPLOY_SEED}" DEVICE="${DEVICE}" NUM_SAMPLING_STEPS=500 \
    ACE_DIRECT_PYTHON="${PYTHON_BIN}" ACE_ENV_ACTIVATE="${PROJECT_ROOT}/.portable/no_activate" \
    ACE_PLUS_BASIS=component_relative_logq_legendre3 ACE_PLUS_RIDGE=1e-4 \
    VCG_PILOT_CSV_OVERRIDE="${pilot_csv}" BUILD_RCPT=0 SKIP_COST_MATCHING_ANCHOR_PILOT=1 \
    DEPLOY_ARMS=vcg RUN_ANALYSIS=0 RUN_DOCKING=0 DECODE_MOLECULES=0 DEPLOY_EVALUATION=0 \
    SHADOW_SCHEDULE_PATHS_OVERRIDE="${shadow_list}" \
    bash "${RUNNER}" 2>&1 | tee -a "${UNIT_ROOT}/logs/risk_common_anchor.log"
    touch "${risk_root}/complete"
fi

date --iso-8601=seconds > "${UNIT_ROOT}/completed_at.txt"
touch "${UNIT_ROOT}/complete"
echo "Completed simple-control task ${TASK_ID}"
