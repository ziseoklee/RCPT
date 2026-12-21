#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_ID="${GPU_ID:?Set GPU_ID.}"
DEPLOY_SEED="${DEPLOY_SEED:?Set DEPLOY_SEED.}"
STUDY_ROOT="${STUDY_ROOT:?Set STUDY_ROOT.}"
SCHEDULE_BUNDLE="${SCHEDULE_BUNDLE:?Set SCHEDULE_BUNDLE.}"
mkdir -p "${STUDY_ROOT}/logs"

mapfile -t task_dirs < <(find "${SCHEDULE_BUNDLE}" -mindepth 1 -maxdepth 1 -type d -name 'task_*' | sort -V)
[[ "${#task_dirs[@]}" -eq 76 ]] || {
    printf 'Expected 76 task directories, found %s\n' "${#task_dirs[@]}" >&2
    exit 2
}

for task_dir in "${task_dirs[@]}"; do
    task_id="${task_dir##*/task_}"
    log="${STUDY_ROOT}/logs/task_${task_id}.log"
    printf '[%s] gpu=%s seed=%s task=%s\n' "$(date --iso-8601=seconds)" \
        "${GPU_ID}" "${DEPLOY_SEED}" "${task_id}" | tee -a "${log}"
    TASK_ID="${task_id}" \
    GPU_ID="${GPU_ID}" \
    DEPLOY_SEED="${DEPLOY_SEED}" \
    STUDY_ROOT="${STUDY_ROOT}" \
    SCHEDULE_BUNDLE="${SCHEDULE_BUNDLE}" \
    DEPLOY_PARTICLES="${DEPLOY_PARTICLES:-16}" \
    RUN_DOCKING="${RUN_DOCKING:-1}" \
    DOCKING_EXHAUSTIVENESS="${DOCKING_EXHAUSTIVENESS:-8}" \
        bash "${PROJECT_ROOT}/scripts/run_directloo_downstream_confirmation_task.sh" \
        2>&1 | tee -a "${log}"
done

touch "${STUDY_ROOT}/logs/seed_${DEPLOY_SEED}_gpu${GPU_ID}.complete"
