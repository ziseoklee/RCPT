#!/usr/bin/env bash
set -Eeuo pipefail

GPU_ID="${GPU_ID:?Set GPU_ID to the physical CUDA device.}"
STUDY_ROOT="${STUDY_ROOT:?Set STUDY_ROOT.}"
shifted_tasks="${TASKS:?Set TASKS to a space-separated list of task IDs.}"

mkdir -p "${STUDY_ROOT}/logs"
for task_id in ${shifted_tasks}; do
    holdout_seed=$((88000019 + task_id * 10000))
    log_path="${STUDY_ROOT}/logs/task_${task_id}.log"
    printf '[%s] gpu=%s starting task=%s holdout_seed=%s\n' \
        "$(date --iso-8601=seconds)" "${GPU_ID}" "${task_id}" "${holdout_seed}" \
        | tee -a "${log_path}"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" \
        TASK_ID="${task_id}" \
        PILOT_SEED=271828 \
        HOLDOUT_SEED="${holdout_seed}" \
        PILOT_PARTICLES=16 \
        HOLDOUT_PARTICLES=16 \
        NUM_SAMPLING_STEPS=500 \
        DEVICE=cuda:0 \
        STUDY_ROOT="${STUDY_ROOT}" \
        BUILD_DIRECTLOO=1 \
        RECORD_DIRECT_CV=1 \
        bash scripts/run_scaffold_basis12_stress_unit.sh \
        2>&1 | tee -a "${log_path}"
done

printf '[%s] gpu=%s shard complete\n' "$(date --iso-8601=seconds)" "${GPU_ID}" \
    | tee -a "${STUDY_ROOT}/logs/shard_gpu${GPU_ID}.complete.log"
