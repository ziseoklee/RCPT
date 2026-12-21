#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:?Set the workspace root containing third_party/EEGSDE and rcpt.}"
PYTHON_BIN="${PYTHON_BIN:?Set the tested Python interpreter.}"
JOBS_FILE="${JOBS_FILE:?Set a whitespace-separated method/fit-seed/deploy-seed file.}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set a fresh output root.}"
PHYSICAL_GPU="${PHYSICAL_GPU:?Set the physical GPU index.}"
EXTRA_PYTHONPATH="${EXTRA_PYTHONPATH:-}"
SHARD_INDEX="${SHARD_INDEX:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
WAIT_FOR_FILE="${WAIT_FOR_FILE:-}"

if [[ -n "${WAIT_FOR_FILE}" ]]; then
    echo "Waiting for prerequisite: ${WAIT_FOR_FILE}"
    while [[ ! -f "${WAIT_FOR_FILE}" ]]; do sleep 30; done
fi

cd "${PROJECT_ROOT}/third_party/EEGSDE"
export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU}"
export PYTHONPATH="${EXTRA_PYTHONPATH:+${EXTRA_PYTHONPATH}:}${PROJECT_ROOT}"
export MPLCONFIGDIR="${OUTPUT_ROOT}/.mpl_gpu${PHYSICAL_GPU}"
mkdir -p "${OUTPUT_ROOT}" "${MPLCONFIGDIR}"

job_index=0
while read -r method fit_seed deploy_seed; do
    [[ -n "${method}" ]] || continue
    [[ "${method}" != \#* ]] || continue
    if (( job_index % NUM_SHARDS != SHARD_INDEX )); then
        job_index=$((job_index + 1))
        continue
    fi
    job_index=$((job_index + 1))
    run_dir="${OUTPUT_ROOT}/seed_${fit_seed}/${method}"
    mkdir -p "${run_dir}"
    if [[ -f "${run_dir}/summary.json" ]]; then
        echo "Skipping complete method=${method} seed=${fit_seed}"
        continue
    fi
    echo "Starting method=${method} fit_seed=${fit_seed} deploy_seed=${deploy_seed} GPU=${PHYSICAL_GPU}"
    "${PYTHON_BIN}" run_reward_tilted_rcpt_multi.py \
        --methods "${method}" \
        --fit-particles 16 \
        --deploy-particles 16 \
        --deploy-batches 8 \
        --diffusion-steps 1000 \
        --fit-seed "${fit_seed}" \
        --deploy-seed "${deploy_seed}" \
        --anchor-scale 0.25 \
        --reward-basis-order 6 \
        --reward-basis-family legendre \
        --normalize-basis-rms \
        --weight-mode smc \
        --output-dir "${run_dir}" \
        2>&1 | tee "${run_dir}/run.log"
done < "${JOBS_FILE}"

date --iso-8601=seconds > "${OUTPUT_ROOT}/worker_gpu${PHYSICAL_GPU}_completed_at.txt"
