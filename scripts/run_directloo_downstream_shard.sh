#!/usr/bin/env bash
set -Eeuo pipefail

GPU_ID="${GPU_ID:?Set GPU_ID.}"
STUDY_ROOT="${STUDY_ROOT:?Set STUDY_ROOT.}"
TASKS="${TASKS:?Set TASKS.}"
mkdir -p "${STUDY_ROOT}/logs"

for task_id in ${TASKS}; do
    log="${STUDY_ROOT}/logs/task_${task_id}.log"
    printf '[%s] gpu=%s task=%s\n' "$(date --iso-8601=seconds)" \
        "${GPU_ID}" "${task_id}" | tee -a "${log}"
    TASK_ID="${task_id}" GPU_ID="${GPU_ID}" \
        bash scripts/run_directloo_downstream_task.sh 2>&1 | tee -a "${log}"
done

touch "${STUDY_ROOT}/logs/shard_gpu${GPU_ID}.complete"
