#!/usr/bin/env bash
set -Eeuo pipefail

# Frozen four-arm downstream deployment for one scaffold pocket. All schedules
# are precomputed from the same N=16 fit; this script performs no controller fit.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_ID="${TASK_ID:?Set TASK_ID.}"
GPU_ID="${GPU_ID:?Set physical GPU_ID.}"
STUDY_ROOT="${STUDY_ROOT:?Set STUDY_ROOT.}"
SCHEDULE_BUNDLE="${SCHEDULE_BUNDLE:?Set SCHEDULE_BUNDLE.}"
DEPLOY_PARTICLES="${DEPLOY_PARTICLES:-16}"
DEPLOY_SEED="${DEPLOY_SEED:-314159}"
RUN_DOCKING="${RUN_DOCKING:-1}"
DOCKING_EXHAUSTIVENESS="${DOCKING_EXHAUSTIVENESS:-8}"
RUNNER="${PROJECT_ROOT}/molecule/scripts/run_ace_vs_ace_plus_crossdocked.sh"
SOURCE_DIR="${SCHEDULE_BUNDLE}/task_${TASK_ID}"

for schedule in anchor vcg rcpt directloo; do
    [[ -f "${SOURCE_DIR}/${schedule}.json" ]] || {
        printf 'Missing %s schedule for task %s in %s\n' \
            "${schedule}" "${TASK_ID}" "${SOURCE_DIR}" >&2
        exit 2
    }
done

metrics=druglikeness
if [[ "${RUN_DOCKING}" == "1" ]]; then
    metrics=druglikeness,docking
fi

for arm in anchor vcg rcpt directloo; do
    stage_root="${STUDY_ROOT}/task_${TASK_ID}/${arm}"
    complete_marker="${stage_root}/complete"
    if [[ -f "${complete_marker}" ]]; then
        printf 'Skipping completed task=%s arm=%s\n' "${TASK_ID}" "${arm}"
        continue
    fi
    if [[ -d "${stage_root}" ]]; then
        printf 'Partial stage exists: %s\n' "${stage_root}" >&2
        exit 1
    fi
    mkdir -p "${stage_root}"
    schedule_path="${SOURCE_DIR}/${arm}.json"
    RUN_NAME="${arm}" \
    OUTPUT_ROOT="${stage_root}/run" \
    RUN_ACE=0 \
    RUN_ACE_PLUS=1 \
    RUN_EVALUATION=1 \
    ACE_PLUS_DEVICE=cuda:0 \
    ACE_DIRECT_PYTHON="${PROJECT_ROOT}/molecule/.venv/bin/python" \
    BATCH_SIZE="${DEPLOY_PARTICLES}" \
    NUM_TRIALS=1 \
    MAX_TASKS=null \
    SEED="${DEPLOY_SEED}" \
    NUM_SAMPLING_STEPS=500 \
    ODE_START_T=0.98 \
    DIVERGENCE_METHOD=hutchinson \
    RESAMPLING_STRATEGY=ess_threshold \
    RESAMPLING_STEP_INTERVAL=10 \
    RESAMPLING_ESS_THRESHOLD=0.5 \
    RESAMPLING_DIAGNOSTICS=true \
    PROFILE_RUNTIME=true \
    DECODE_MOLECULES=true \
    EVALUATION_METRICS="${metrics}" \
    EXPECTED_NUM_SAMPLES="${DEPLOY_PARTICLES}" \
    DOCKING_EXHAUSTIVENESS="${DOCKING_EXHAUSTIVENESS}" \
    DOCKING_SEED="${DEPLOY_SEED}" \
    CUDA_VISIBLE_DEVICES="${GPU_ID}" \
    bash "${RUNNER}" \
        "benchmark.task_ids=[${TASK_ID}]" \
        sampler.apply_feynman_kac_correction=false \
        sampler.final_resample=false \
        sampler.risk_controller=none \
        sampler.ace_plus_basis=component_relative_logq_legendre3 \
        sampler.ace_plus_ridge=1e-4 \
        "sampler.ace_plus_controller_schedule_path=${schedule_path}"
    touch "${complete_marker}"
done

touch "${STUDY_ROOT}/task_${TASK_ID}/complete"
