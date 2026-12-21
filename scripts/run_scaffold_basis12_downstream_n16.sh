#!/usr/bin/env bash
set -Eeuo pipefail

# Decode and cheaply evaluate the missing active-path VCG/RCPT deployments for
# the completed N=16 twelve-basis scaffold study.  Existing pilots, schedules,
# and common-state Anchor deployment are reused without refitting.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_ROOT="${SOURCE_ROOT:-${PROJECT_ROOT}/results/scaffold_basis12_stress_260820}"
PAUSED_N32_ROOT="${PAUSED_N32_ROOT:-${PROJECT_ROOT}/results/scaffold_basis12_n32_overnight_260820}"
N32_SESSION="scaffold_basis12_n32_gpu1"
STUDY_ROOT="${STUDY_ROOT:-${PROJECT_ROOT}/results/scaffold_basis12_downstream_n16_260820}"
TASK_IDS="${TASK_IDS:-2 3 4 6 8 9 12 13 14 15 16 17 18 19 20 21 23 24 25 27 28 29 30 31 32 33 34 35 38 39 40 41 42 43 44 45 46 47 50 52 53 54 55 56 57 58 59 60 61 62 64 65 66 67 68 69 74 75 77 78 79 82 84 85 86 87 88 89 90 91 94 95 96 97 98 99}"
PILOT_SEED=271828
HOLDOUT_SEED_BASE=88000019
SEED_STRIDE=10000
RUNNER="${PROJECT_ROOT}/scripts/run_scaffold_pilot_deployment.sh"

mkdir -p "${STUDY_ROOT}/logs" "${STUDY_ROOT}/status" \
    "${STUDY_ROOT}/units"
date --iso-8601=seconds >"${STUDY_ROOT}/status/queued_at.txt"
touch "${STUDY_ROOT}/status/queued"

# Do not contend with the N=32 sampler. Its unit launcher writes this marker
# only before starting a new pocket, after preserving the prior unit.
while [[ ! -f "${PAUSED_N32_ROOT}/status/paused_at_boundary" ]]; do
    if ! tmux has-session -t "${N32_SESSION}" 2>/dev/null; then
        printf 'N=32 session ended without the requested boundary marker.\n' >&2
        touch "${STUDY_ROOT}/status/dependency_failed"
        exit 1
    fi
    sleep 10
done

date --iso-8601=seconds >"${STUDY_ROOT}/status/started_at.txt"
touch "${STUDY_ROOT}/status/running"
export CUDA_VISIBLE_DEVICES=1
printf 'physical_gpu=1\nCUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES}" \
    >"${STUDY_ROOT}/gpu_binding.txt"

read -r -a tasks <<<"${TASK_IDS//,/ }"
for task in "${tasks[@]}"; do
    holdout_seed=$((HOLDOUT_SEED_BASE + task * SEED_STRIDE))
    experiment_root="${SOURCE_ROOT}/task_${task}/seed_${PILOT_SEED}/run"
    for arm in vcg rcpt; do
        marker="${STUDY_ROOT}/units/task_${task}_${arm}.complete"
        if [[ -f "${marker}" ]]; then
            continue
        fi
        printf 'Starting decoded N=16 deployment: task=%s arm=%s\n' \
            "${task}" "${arm}"
        if env \
            TASK_ID="${task}" \
            EXPERIMENT_ROOT="${experiment_root}" \
            EXPERIMENT_MODE=proposal_only \
            PILOT_PARTICLES=16 \
            PILOT_SEED="${PILOT_SEED}" \
            DEPLOY_PARTICLES=16 \
            DEPLOY_TRIALS=1 \
            DEPLOY_SEED="${holdout_seed}" \
            DEVICE=cuda:0 \
            NUM_SAMPLING_STEPS=500 \
            ACE_PLUS_BASIS=component_relative_logq_legendre3 \
            ACE_PLUS_RIDGE=1e-4 \
            FIT_ONLY_PILOT=1 \
            BUILD_RCPT=1 \
            STABILIZED_RCPT=0 \
            VCG_FROM_RCPT_RAW=1 \
            DEPLOY_ARMS="${arm}" \
            SKIP_COST_MATCHING_ANCHOR_PILOT=1 \
            DEPLOY_EVALUATION=1 \
            DECODE_MOLECULES=1 \
            RUN_ANALYSIS=0 \
            RUN_DOCKING=0 \
            bash "${RUNNER}"; then
            touch "${marker}"
        else
            printf 'task=%s arm=%s failed; continuing to preserve coverage.\n' \
                "${task}" "${arm}" \
                | tee -a "${STUDY_ROOT}/logs/failed_units.log"
        fi
    done
done

"${PROJECT_ROOT}/molecule/.venv/bin/python" \
    "${PROJECT_ROOT}/scripts/analyze_scaffold_basis12_downstream.py" \
    --source-root "${SOURCE_ROOT}" \
    --output-root "${STUDY_ROOT}" \
    2>&1 | tee "${STUDY_ROOT}/logs/analysis.log"

date --iso-8601=seconds >"${STUDY_ROOT}/status/completed_at.txt"
touch "${STUDY_ROOT}/status/complete"
printf 'Completed N=16 twelve-basis downstream evaluation: %s\n' \
    "${STUDY_ROOT}"
