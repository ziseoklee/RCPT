#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_ID="${GPU_ID:?Set physical GPU_ID.}"
TASK_IDS="${TASK_IDS:?Set space-separated TASK_IDS.}"
MATCHED_ROOT="${MATCHED_ROOT:?Set MATCHED_ROOT.}"
DOWNSTREAM_ROOT="${DOWNSTREAM_ROOT:?Set DOWNSTREAM_ROOT.}"
DEPLOY_PARTICLES="${DEPLOY_PARTICLES:-16}"
DEPLOY_BATCH_SIZE="${DEPLOY_BATCH_SIZE:-${DEPLOY_PARTICLES}}"
DEPLOY_NUM_TRIALS="${DEPLOY_NUM_TRIALS:-1}"
FIT_SEED="${FIT_SEED:-424242}"
DEPLOY_SEED_BASE="${DEPLOY_SEED_BASE:-122000000}"
DEPLOY_SEED_STRIDE="${DEPLOY_SEED_STRIDE:-1000}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
mkdir -p "${DOWNSTREAM_ROOT}/logs" "${DOWNSTREAM_ROOT}/status"
printf 'physical_gpu=%s tasks=%s deploy_particles=%s batch_size=%s trials=%s\n' \
    "${GPU_ID}" "${TASK_IDS}" "${DEPLOY_PARTICLES}" \
    "${DEPLOY_BATCH_SIZE}" "${DEPLOY_NUM_TRIALS}" \
    > "${DOWNSTREAM_ROOT}/logs/worker_gpu${GPU_ID}.binding"

read -r -a tasks <<< "${TASK_IDS//,/ }"
for task in "${tasks[@]}"; do
    deploy_seed=$((DEPLOY_SEED_BASE + task * DEPLOY_SEED_STRIDE))
    TASK_ID="${task}" \
    MATCHED_ROOT="${MATCHED_ROOT}" \
    DOWNSTREAM_ROOT="${DOWNSTREAM_ROOT}" \
    DEPLOY_PARTICLES="${DEPLOY_PARTICLES}" \
    DEPLOY_BATCH_SIZE="${DEPLOY_BATCH_SIZE}" \
    DEPLOY_NUM_TRIALS="${DEPLOY_NUM_TRIALS}" \
    FIT_SEED="${FIT_SEED}" \
    DEPLOY_SEED="${deploy_seed}" \
    DEVICE=cuda:0 \
    bash "${PROJECT_ROOT}/scripts/run_scaffold_basis4_vs12_downstream_unit.sh"
done

date --iso-8601=seconds > "${DOWNSTREAM_ROOT}/status/worker_gpu${GPU_ID}.complete"
printf 'Completed downstream worker physical GPU %s\n' "${GPU_ID}"
