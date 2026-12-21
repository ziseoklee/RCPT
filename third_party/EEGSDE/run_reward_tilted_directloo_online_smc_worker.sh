#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
output_root="${OUTPUT_ROOT:?Set OUTPUT_ROOT.}"
gpu_id="${GPU_ID:?Set physical GPU_ID.}"
seed_specs="${SEED_SPECS:?Set FIT:DEPLOY seed pairs.}"

export CUDA_VISIBLE_DEVICES="${gpu_id}"
mkdir -p "${output_root}/logs" "${output_root}/status"
printf 'host=%s physical_gpu=%s seed_specs=%s\n' \
    "${HOSTNAME:-unknown}" "${gpu_id}" "${seed_specs}" \
    > "${output_root}/logs/worker_gpu${gpu_id}.binding"

read -r -a specs <<< "${seed_specs//,/ }"
for spec in "${specs[@]}"; do
    fit_seed="${spec%%:*}"
    deploy_seed="${spec##*:}"
    FIT_SEED="${fit_seed}" \
    DEPLOY_SEED="${deploy_seed}" \
    OUTPUT_ROOT="${output_root}" \
    ONLINE_PARTICLES=144 \
    DIFFUSION_STEPS=1000 \
    DEVICE_LABEL="${gpu_id}" \
    bash "${project_dir}/run_reward_tilted_directloo_online_smc_unit.sh"
done

date --iso-8601=seconds > "${output_root}/status/worker_gpu${gpu_id}.complete"
printf 'Completed online Reward SMC + Direct LOO worker GPU=%s\n' "${gpu_id}"
