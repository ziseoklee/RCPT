#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_ID="${GPU_ID:?Set physical GPU_ID.}"
TASK_IDS="${TASK_IDS:?Set space-separated TASK_IDS.}"
FIT_COUNTS="${FIT_COUNTS:-16 32 64}"
HOLDOUT_PARTICLES="${HOLDOUT_PARTICLES:-64}"
FIT_SEED="${FIT_SEED:-424242}"
HOLDOUT_SEED_BASE="${HOLDOUT_SEED_BASE:-121000000}"
HOLDOUT_SEED_STRIDE="${HOLDOUT_SEED_STRIDE:-1000}"
STUDY_ROOT="${STUDY_ROOT:-${PROJECT_ROOT}/results/scaffold_basis4_vs12_fitn_260820}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
mkdir -p "${STUDY_ROOT}/logs" "${STUDY_ROOT}/status"
printf 'physical_gpu=%s visible=%s tasks=%s fit_counts=%s\n' \
    "${GPU_ID}" "${CUDA_VISIBLE_DEVICES}" "${TASK_IDS}" "${FIT_COUNTS}" \
    >"${STUDY_ROOT}/logs/worker_gpu${GPU_ID}.binding"

read -r -a tasks <<<"${TASK_IDS//,/ }"
read -r -a fit_counts <<<"${FIT_COUNTS//,/ }"
for task in "${tasks[@]}"; do
    holdout_seed=$((HOLDOUT_SEED_BASE + task * HOLDOUT_SEED_STRIDE))
    for fit_particles in "${fit_counts[@]}"; do
        TASK_ID="${task}" \
        FIT_PARTICLES="${fit_particles}" \
        HOLDOUT_PARTICLES="${HOLDOUT_PARTICLES}" \
        FIT_SEED="${FIT_SEED}" \
        HOLDOUT_SEED="${holdout_seed}" \
        DEVICE=cuda:0 \
        STUDY_ROOT="${STUDY_ROOT}" \
        bash "${PROJECT_ROOT}/scripts/run_scaffold_basis4_vs12_unit.sh"
    done
done

date --iso-8601=seconds >"${STUDY_ROOT}/status/worker_gpu${GPU_ID}.complete"
printf 'Completed matched Scaffold worker physical GPU %s\n' "${GPU_ID}"
