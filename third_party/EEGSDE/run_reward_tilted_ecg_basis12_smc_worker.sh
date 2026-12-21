#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${project_dir}"

python_bin="${PYTHON_BIN:?Set PYTHON_BIN to the EEGSDE Python executable.}"
gpu_id="${GPU_ID:?Set GPU_ID.}"
seed_text="${FIT_SEEDS:?Set FIT_SEEDS.}"
output_root="${OUTPUT_ROOT:-${project_dir}/../../results/reward_ecg_basis12_smc_fit16_20260922}"
base_fit_seed=271828
base_deploy_seed=314159
read -r -a fit_seeds <<< "${seed_text}"

export CUDA_VISIBLE_DEVICES="${gpu_id}"
mkdir -p "${output_root}/logs" "${output_root}/status"

if [[ -n "${WAIT_FOR_TMUX_SESSION:-}" ]]; then
    while tmux has-session -t "${WAIT_FOR_TMUX_SESSION}" 2>/dev/null; do
        sleep 30
    done
fi
if [[ -n "${REQUIRE_SMOKE_SUMMARY:-}" && ! -f "${REQUIRE_SMOKE_SUMMARY}" ]]; then
    printf 'Required full-step ECG smoke did not complete: %s\n' \
        "${REQUIRE_SMOKE_SUMMARY}" >&2
    exit 1
fi

for fit_seed in "${fit_seeds[@]}"; do
    fit_index=$((fit_seed - base_fit_seed))
    deploy_seed=$((base_deploy_seed + fit_index * 100))
    run_dir="${output_root}/seed_${fit_seed}/smc"
    log_path="${output_root}/logs/seed_${fit_seed}.log"
    if [[ -f "${run_dir}/complete" ]]; then
        printf 'Skipping complete ECG seed=%s\n' "${fit_seed}"
        continue
    fi
    if [[ -e "${run_dir}/summary.json" ]]; then
        printf 'Refusing to overwrite partial ECG result: %s\n' "${run_dir}" >&2
        exit 1
    fi
    mkdir -p "${run_dir}"
    {
        printf 'method=ECG\n'
        printf 'physical_gpu=%s\n' "${gpu_id}"
        printf 'fit_seed=%s\n' "${fit_seed}"
        printf 'deploy_seed=%s\n' "${deploy_seed}"
        printf 'fit_particles=16\n'
        printf 'deploy_particles=16\n'
        printf 'deploy_batches=8\n'
        printf 'diffusion_steps=1000\n'
        printf 'basis=two_reward_legendre_order6_12_fields\n'
        printf 'weight_mode=smc\n'
        printf 'coefficient_clip=2.0\n'
    } > "${run_dir}/protocol.env"
    printf 'Starting Reward-SMC ECG seed=%s on physical GPU %s\n' \
        "${fit_seed}" "${gpu_id}"
    "${python_bin}" run_reward_tilted_ecg_multi_v2.py \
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
        --coefficient-clip 2.0 \
        --output-dir "${run_dir}" \
        2>&1 | tee "${log_path}"
    date --iso-8601=seconds > "${run_dir}/completed_at.txt"
    touch "${run_dir}/complete"
done

date --iso-8601=seconds > "${output_root}/status/worker_gpu${gpu_id}_complete.txt"
