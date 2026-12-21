#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STUDY_ROOT="${STUDY_ROOT:?Set STUDY_ROOT.}"
SOURCE_STUDY_ROOT="${SOURCE_STUDY_ROOT:?Set SOURCE_STUDY_ROOT.}"
JOBS_FILE="${JOBS_FILE:?Set JOBS_FILE.}"
SHARD_INDEX="${SHARD_INDEX:?Set SHARD_INDEX.}"
NUM_SHARDS="${NUM_SHARDS:?Set NUM_SHARDS.}"
GPU_DEVICE="${GPU_DEVICE:?Set GPU_DEVICE.}"
PILOT_SEED="${PILOT_SEED:-2016153973}"
CALIBRATION_SEED="${CALIBRATION_SEED:-30330033}"
HOLDOUT_SEED="${HOLDOUT_SEED:-40330039}"
STATUS_ROOT="${STUDY_ROOT}/status"
STATUS_FILE="${STATUS_ROOT}/worker_${SHARD_INDEX}.tsv"
DONE_FILE="${STATUS_ROOT}/worker_${SHARD_INDEX}.done"
SUCCESS_FILE="${STATUS_ROOT}/worker_${SHARD_INDEX}.success"
UNIT_RUNNER="${PROJECT_ROOT}/scripts/run_scaffold_matched_selector_unit.sh"

mkdir -p "${STATUS_ROOT}"
printf 'task_id\tstatus\texit_code\n' >"${STATUS_FILE}"
completed=0
failed=0
job_index=0
while IFS=$'\t' read -r task_id; do
    [[ -n "${task_id}" ]] || continue
    if (( job_index % NUM_SHARDS != SHARD_INDEX )); then
        job_index=$((job_index + 1))
        continue
    fi
    printf '[worker %s gpu %s] task=%s\n' \
        "${SHARD_INDEX}" "${GPU_DEVICE}" "${task_id}"
    if env \
        TASK_ID="${task_id}" \
        PILOT_SEED="${PILOT_SEED}" \
        CALIBRATION_SEED="${CALIBRATION_SEED}" \
        HOLDOUT_SEED="${HOLDOUT_SEED}" \
        DEVICE="cuda:${GPU_DEVICE}" \
        SOURCE_STUDY_ROOT="${SOURCE_STUDY_ROOT}" \
        STUDY_ROOT="${STUDY_ROOT}" \
        bash "${UNIT_RUNNER}"; then
        printf '%s\tcomplete\t0\n' "${task_id}" >>"${STATUS_FILE}"
        completed=$((completed + 1))
    else
        exit_code=$?
        printf '%s\tfailed\t%s\n' "${task_id}" "${exit_code}" >>"${STATUS_FILE}"
        failed=$((failed + 1))
    fi
    job_index=$((job_index + 1))
done <"${JOBS_FILE}"

printf 'completed=%s failed=%s\n' "${completed}" "${failed}" >"${DONE_FILE}"
if [[ "${failed}" -eq 0 ]]; then
    : >"${SUCCESS_FILE}"
else
    exit 1
fi
