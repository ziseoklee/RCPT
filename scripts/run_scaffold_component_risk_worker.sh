#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOB_FILE="${JOB_FILE:?Set JOB_FILE.}"
WORKER_INDEX="${WORKER_INDEX:?Set WORKER_INDEX.}"
WORKER_COUNT="${WORKER_COUNT:?Set WORKER_COUNT.}"
GPU_DEVICE="${GPU_DEVICE:?Set GPU_DEVICE.}"
STUDY_ROOT="${STUDY_ROOT:?Set STUDY_ROOT.}"
PILOT_PARTICLES="${PILOT_PARTICLES:-8}"
CALIBRATION_PARTICLES="${CALIBRATION_PARTICLES:-16}"
HOLDOUT_PARTICLES="${HOLDOUT_PARTICLES:-16}"
NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS:-500}"
RIDGE_VALUES="${RIDGE_VALUES:-1e-4 1e-2}"
SOURCE_SIMPLE_STUDY_ROOT="${SOURCE_SIMPLE_STUDY_ROOT:-}"
STATUS_DIR="${STUDY_ROOT}/status"
mkdir -p "${STATUS_DIR}"

worker_status() {
    local exit_code=$?
    if [[ "${exit_code}" -ne 0 ]]; then
        printf 'worker=%s gpu=%s exit_code=%s\n' \
            "${WORKER_INDEX}" "${GPU_DEVICE}" "${exit_code}" \
            >"${STATUS_DIR}/worker_${WORKER_INDEX}.failed"
    fi
}
trap worker_status EXIT

job_index=0
while IFS=$'\t' read -r \
    task_id replicate pilot_seed calibration_seed holdout_seed; do
    if [[ "${task_id}" == "task_id" ]]; then
        continue
    fi
    if (( job_index % WORKER_COUNT == WORKER_INDEX )); then
        TASK_ID="${task_id}" \
        REPLICATE="${replicate}" \
        PILOT_SEED="${pilot_seed}" \
        CALIBRATION_SEED="${calibration_seed}" \
        HOLDOUT_SEED="${holdout_seed}" \
        PILOT_PARTICLES="${PILOT_PARTICLES}" \
        CALIBRATION_PARTICLES="${CALIBRATION_PARTICLES}" \
        HOLDOUT_PARTICLES="${HOLDOUT_PARTICLES}" \
        NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS}" \
        DEVICE="cuda:${GPU_DEVICE}" \
        RIDGE_VALUES="${RIDGE_VALUES}" \
        SOURCE_SIMPLE_STUDY_ROOT="${SOURCE_SIMPLE_STUDY_ROOT}" \
        STUDY_ROOT="${STUDY_ROOT}" \
        bash "${PROJECT_ROOT}/scripts/run_scaffold_component_risk_unit.sh"
    fi
    job_index=$((job_index + 1))
done <"${JOB_FILE}"

touch "${STATUS_DIR}/worker_${WORKER_INDEX}.done"
