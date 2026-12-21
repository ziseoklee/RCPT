#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOB_FILE="${JOB_FILE:?Set JOB_FILE.}"
WORKER_INDEX="${WORKER_INDEX:?Set WORKER_INDEX.}"
WORKER_COUNT="${WORKER_COUNT:?Set WORKER_COUNT.}"
GPU_DEVICE="${GPU_DEVICE:?Set GPU_DEVICE.}"
STUDY_ROOT="${STUDY_ROOT:?Set STUDY_ROOT.}"
BASELINE_CONFIGS="${BASELINE_CONFIGS:-alpha050 ridge1e2 rank2 ema09 clip025}"
RUN_DOCKING="${RUN_DOCKING:-1}"
PILOT_PARTICLES="${PILOT_PARTICLES:-8}"
DEPLOY_PARTICLES="${DEPLOY_PARTICLES:-64}"
DEPLOY_TRIALS="${DEPLOY_TRIALS:-1}"
NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS:-500}"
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
while IFS=$'\t' read -r task_id replicate pilot_seed calibration_seed deploy_seed; do
    if [[ "${task_id}" == "task_id" ]]; then
        continue
    fi
    if (( job_index % WORKER_COUNT == WORKER_INDEX )); then
        TASK_ID="${task_id}" \
        REPLICATE="${replicate}" \
        PILOT_SEED="${pilot_seed}" \
        CALIBRATION_SEED="${calibration_seed}" \
        DEPLOY_SEED="${deploy_seed}" \
        PILOT_PARTICLES="${PILOT_PARTICLES}" \
        DEPLOY_PARTICLES="${DEPLOY_PARTICLES}" \
        DEPLOY_TRIALS="${DEPLOY_TRIALS}" \
        NUM_SAMPLING_STEPS="${NUM_SAMPLING_STEPS}" \
        DEVICE="cuda:${GPU_DEVICE}" \
        RUN_DOCKING="${RUN_DOCKING}" \
        BASELINE_CONFIGS="${BASELINE_CONFIGS}" \
        STUDY_ROOT="${STUDY_ROOT}" \
        bash "${PROJECT_ROOT}/scripts/run_scaffold_simple_baseline_unit.sh"
    fi
    job_index=$((job_index + 1))
done <"${JOB_FILE}"

touch "${STATUS_DIR}/worker_${WORKER_INDEX}.done"
