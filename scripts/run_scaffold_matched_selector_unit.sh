#!/usr/bin/env bash
set -Eeuo pipefail

# One 76-pocket matched-selector risk unit. The completed source study supplies
# only the locked task inventory. Every candidate is fitted on a fresh N=8,
# rank-2, fit-only Anchor trajectory and scored on disjoint Ncal=16 and
# Nholdout=16 Anchor populations.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_ID="${TASK_ID:?Set TASK_ID to one processed CrossDocked task.}"
PILOT_SEED="${PILOT_SEED:-2016153973}"
CALIBRATION_SEED="${CALIBRATION_SEED:-30330033}"
HOLDOUT_SEED="${HOLDOUT_SEED:-40330039}"
PILOT_PARTICLES="${PILOT_PARTICLES:-8}"
CALIBRATION_PARTICLES="${CALIBRATION_PARTICLES:-16}"
HOLDOUT_PARTICLES="${HOLDOUT_PARTICLES:-16}"
NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS:-500}"
DEVICE="${DEVICE:-cuda:0}"
SOURCE_STUDY_ROOT="${SOURCE_STUDY_ROOT:?Set SOURCE_STUDY_ROOT to the completed stabilized N=8 study.}"
STUDY_ROOT="${STUDY_ROOT:-${PROJECT_ROOT}/results/rcpt_main/scaffold_matched_selector_audit}"
UNIT_ROOT="${STUDY_ROOT}/task_${TASK_ID}/seed_${PILOT_SEED}"
SOURCE_UNIT="${SOURCE_STUDY_ROOT}/task_${TASK_ID}/pilot_${PILOT_SEED}"
SOURCE_BASE="${UNIT_ROOT}/common_fitonly"
RUNNER="${PROJECT_ROOT}/scripts/run_scaffold_pilot_deployment.sh"
BUILDER="${PROJECT_ROOT}/molecule/scripts/build_scaffold_matched_selector_schedules.py"
ACE_ENV_ACTIVATE="${ACE_ENV_ACTIVATE:-${PROJECT_ROOT}/ace_env/bin/activate}"
if [[ ! -f "${ACE_ENV_ACTIVATE}" && \
      -f "${PROJECT_ROOT}/molecule/.venv/bin/activate" ]]; then
    ACE_ENV_ACTIVATE="${PROJECT_ROOT}/molecule/.venv/bin/activate"
fi

if [[ ! "${TASK_ID}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'TASK_ID must be a positive integer; got %q\n' "${TASK_ID}" >&2
    exit 2
fi
if [[ ! -f "${PROJECT_ROOT}/molecule/data/crossdocked/processed/${TASK_ID}.pt" ]]; then
    printf 'Missing processed task %s.pt\n' "${TASK_ID}" >&2
    exit 2
fi
if [[ ! -d "${SOURCE_UNIT}" ]]; then
    printf 'Missing source-study task unit: %s\n' "${SOURCE_UNIT}" >&2
    exit 2
fi
if [[ "${PILOT_SEED}" == "${CALIBRATION_SEED}" || \
      "${PILOT_SEED}" == "${HOLDOUT_SEED}" || \
      "${CALIBRATION_SEED}" == "${HOLDOUT_SEED}" ]]; then
    printf 'Pilot, calibration, and holdout seeds must be pairwise disjoint.\n' >&2
    exit 2
fi
mkdir -p "${UNIT_ROOT}"

diagnostic_csv() {
    local experiment_root="$1"
    local arm="$2"
    local pointer="${experiment_root}/pilot/${arm}/status/ace_plus.run_dir"
    local run_dir=""
    if [[ -s "${pointer}" ]]; then
        IFS= read -r run_dir <"${pointer}"
    fi
    if [[ -n "${run_dir}" && \
          -s "${run_dir}/inference/${TASK_ID}/trial_000_diagnostics/ace_plus_diagnostics.csv" ]]; then
        printf '%s\n' \
            "${run_dir}/inference/${TASK_ID}/trial_000_diagnostics/ace_plus_diagnostics.csv"
        return
    fi
    local -a candidates=()
    mapfile -t candidates < <(
        find "${experiment_root}/pilot/${arm}" \
            -path "*/inference/${TASK_ID}/trial_000_diagnostics/ace_plus_diagnostics.csv" \
            -type f -size +0c | sort
    )
    if [[ "${#candidates[@]}" -ne 1 ]]; then
        printf 'Expected one nonempty pilot diagnostic for %s/%s, found %s\n' \
            "${experiment_root}" "${arm}" "${#candidates[@]}" >&2
        return 1
    fi
    printf '%s\n' "${candidates[0]}"
}

common=(
    TASK_ID="${TASK_ID}"
    EXPERIMENT_MODE=proposal_only
    PILOT_PARTICLES="${PILOT_PARTICLES}"
    PILOT_SEED="${PILOT_SEED}"
    DEVICE="${DEVICE}"
    RUN_DOCKING=0
    NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS}"
    RUN_ANALYSIS=0
    DEPLOY_EVALUATION=0
    DECODE_MOLECULES=0
    SKIP_COST_MATCHING_ANCHOR_PILOT=1
    ACE_ENV_ACTIVATE="${ACE_ENV_ACTIVATE}"
)

printf 'Preparing common-state rank-2 VCG/RCPT-A pilot for task %s\n' \
    "${TASK_ID}"
env "${common[@]}" \
    EXPERIMENT_ROOT="${SOURCE_BASE}" \
    BUILD_RCPT=1 \
    STABILIZED_RCPT=1 \
    RCPT_MAX_RANK=2 \
    VCG_MAX_RANK=2 \
    FIT_ONLY_PILOT=1 \
    DEPLOY_ARMS="anchor vcg rcpt" \
    CALIBRATION_PARTICLES="${CALIBRATION_PARTICLES}" \
    CALIBRATION_SEED="${CALIBRATION_SEED}" \
    STABILIZED_PENALTY_SCALES="0 0.125 0.25 0.5 1 2" \
    STABILIZED_RISK_WINDOW=21 \
    STABILIZED_COEFFICIENT_WINDOW=9 \
    STABILIZED_BUILD_CANDIDATES_ONLY=1 \
    STOP_AFTER_SCHEDULES=1 \
    bash "${RUNNER}"

common_vcg_pilot_csv="$(diagnostic_csv "${SOURCE_BASE}" vcg)"
rank2_pilot_csv="$(diagnostic_csv "${SOURCE_BASE}" rcpt)"
stabilized_manifest="${SOURCE_BASE}/schedules/stabilized_candidates/manifest.json"
anchor_schedule="${SOURCE_BASE}/schedules/anchor.json"
for required in \
    "${common_vcg_pilot_csv}" "${rank2_pilot_csv}" \
    "${stabilized_manifest}" "${anchor_schedule}"; do
    if [[ ! -f "${required}" ]]; then
        printf 'Required common-pilot artifact is missing: %s\n' \
            "${required}" >&2
        exit 1
    fi
done

ridge_builder_args=()
for ridge_spec in "1e3:1e-3" "1e2:1e-2" "1e1:1e-1"; do
    label="${ridge_spec%%:*}"
    ridge="${ridge_spec#*:}"
    ridge_root="${UNIT_ROOT}/ridge_fitonly_${label}"
    printf 'Preparing matched rank-2 native ridge %s for task %s\n' \
        "${ridge}" "${TASK_ID}"
    env "${common[@]}" \
        EXPERIMENT_ROOT="${ridge_root}" \
        BUILD_RCPT=0 \
        STABILIZED_RCPT=0 \
        DEPLOY_ARMS="anchor vcg" \
        VCG_MAX_RANK=2 \
        FIT_ONLY_PILOT=1 \
        ACE_PLUS_RIDGE="${ridge}" \
        STOP_AFTER_SCHEDULES=1 \
        bash "${RUNNER}"
    ridge_csv="$(diagnostic_csv "${ridge_root}" vcg)"
    ridge_builder_args+=(--ridge-pilot "${label}=${ridge_csv}")
done

cv_root=""
for candidate in \
    "${UNIT_ROOT}/rcpt_cv_fitonly" \
    "${UNIT_ROOT}"/rcpt_cv_fitonly_retry_*; do
    [[ -d "${candidate}" ]] || continue
    if diagnostic_csv "${candidate}" rcpt >/dev/null 2>&1; then
        cv_root="${candidate}"
        break
    fi
done
if [[ -z "${cv_root}" ]]; then
    cv_root="${UNIT_ROOT}/rcpt_cv_fitonly"
    retry_index=1
    while [[ -e "${cv_root}" && \
             -d "${cv_root}/pilot/rcpt/ace_plus/runs" ]]; do
        cv_root="${UNIT_ROOT}/rcpt_cv_fitonly_retry_${retry_index}"
        retry_index=$((retry_index + 1))
    done
    printf 'Preparing matched rank-2 direct deletion-CV RCPT for task %s\n' \
        "${TASK_ID}"
    env "${common[@]}" \
        EXPERIMENT_ROOT="${cv_root}" \
        BUILD_RCPT=1 \
        STABILIZED_RCPT=0 \
        DEPLOY_ARMS="anchor vcg rcpt" \
        RCPT_CONTROLLER_NAME=direct_cv \
        RCPT_PILOT_MAX_RANK_OVERRIDE=2 \
        FIT_ONLY_PILOT=1 \
        VCG_PILOT_CSV_OVERRIDE="${rank2_pilot_csv}" \
        STOP_AFTER_SCHEDULES=1 \
        bash "${RUNNER}"
fi
rcpt_cv_csv="$(diagnostic_csv "${cv_root}" rcpt)"

matched_root="${UNIT_ROOT}/matched_schedules"
source "${ACE_ENV_ACTIVATE}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/molecule/src${PYTHONPATH:+:${PYTHONPATH}}"
python "${BUILDER}" \
    --common-vcg-pilot-csv "${common_vcg_pilot_csv}" \
    --rank2-pilot-csv "${rank2_pilot_csv}" \
    --rcpt-cv-pilot-csv "${rcpt_cv_csv}" \
    --stabilized-manifest "${stabilized_manifest}" \
    --anchor-schedule "${anchor_schedule}" \
    "${ridge_builder_args[@]}" \
    --num-sampling-steps "${NUM_SAMPLING_STEPS}" \
    --coefficient-window 9 \
    --coefficient-clip 1.0 \
    --output-dir "${matched_root}"
shadow_schedules="$(<"${matched_root}/shadow_list.txt")"

run_shadow_population() {
    local name="$1"
    local particles="$2"
    local seed="$3"
    printf 'Running %s common-Anchor-state shadow population: N=%s seed=%s\n' \
        "${name}" "${particles}" "${seed}"
    env "${common[@]}" \
        EXPERIMENT_ROOT="${UNIT_ROOT}/${name}" \
        BUILD_RCPT=0 \
        STABILIZED_RCPT=0 \
        VCG_PILOT_CSV_OVERRIDE="${rank2_pilot_csv}" \
        DEPLOY_PARTICLES="${particles}" \
        DEPLOY_TRIALS=1 \
        DEPLOY_SEED="${seed}" \
        DEPLOY_ARMS=anchor \
        SHADOW_SCHEDULE_PATHS_OVERRIDE="${shadow_schedules}" \
        bash "${RUNNER}"
}

run_shadow_population \
    calibration "${CALIBRATION_PARTICLES}" "${CALIBRATION_SEED}"
run_shadow_population holdout "${HOLDOUT_PARTICLES}" "${HOLDOUT_SEED}"

printf 'Completed matched selector unit: %s\n' "${UNIT_ROOT}"
