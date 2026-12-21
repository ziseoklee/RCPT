#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STUDY_ROOT="${STUDY_ROOT:-${PROJECT_ROOT}/results/scaffold_basis12_stress_260820}"
TASK_IDS="${TASK_IDS:-2 3 4 6 8 9 12 13 14 15 16 17 18 19 20 21 23 24 25 27 28 29 30 31 32 33 34 35 38 39 40 41 42 43 44 45 46 47 50 52 53 54 55 56 57 58 59 60 61 62 64 65 66 67 68 69 74 75 77 78 79 82 84 85 86 87 88 89 90 91 94 95 96 97 98 99}"
PILOT_SEED="${PILOT_SEED:-271828}"
HOLDOUT_SEED_BASE="${HOLDOUT_SEED_BASE:-88000019}"
SEED_STRIDE="${SEED_STRIDE:-10000}"

# Physical GPU 1 is the only authorized device.  It is remapped to cuda:0
# inside the process so accidental cuda:1 use fails instead of spilling to GPU 0.
export CUDA_VISIBLE_DEVICES=1
mkdir -p "${STUDY_ROOT}/logs" "${STUDY_ROOT}/status"
printf 'physical_gpu=1\nCUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES}" \
    >"${STUDY_ROOT}/gpu_binding.txt"

read -r -a tasks <<<"${TASK_IDS//,/ }"
for task in "${tasks[@]}"; do
    holdout_seed=$((HOLDOUT_SEED_BASE + task * SEED_STRIDE))
    TASK_ID="${task}" \
    PILOT_SEED="${PILOT_SEED}" \
    HOLDOUT_SEED="${holdout_seed}" \
    PILOT_PARTICLES=16 \
    HOLDOUT_PARTICLES=16 \
    NUM_SAMPLING_STEPS=500 \
    DEVICE=cuda:0 \
    STUDY_ROOT="${STUDY_ROOT}" \
    bash "${PROJECT_ROOT}/scripts/run_scaffold_basis12_stress_unit.sh"
done

source "${PROJECT_ROOT}/ace_env/bin/activate"
python "${PROJECT_ROOT}/scripts/analyze_scaffold_basis12_stress.py" \
    --study-root "${STUDY_ROOT}" \
    2>&1 | tee "${STUDY_ROOT}/logs/analysis.log"
touch "${STUDY_ROOT}/status/complete"
printf 'Completed scaffold basis-12 stress: %s\n' "${STUDY_ROOT}"
