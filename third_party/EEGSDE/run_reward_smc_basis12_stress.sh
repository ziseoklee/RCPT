#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

output_root="${OUTPUT_ROOT:-$project_dir/outputs/reward_smc_basis12_stress_260819}"
python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
fit_seed_text="${FIT_SEEDS:-271828 271829 271830 271831 271832 271833 271834 271835}"
base_deploy_seed="${BASE_DEPLOY_SEED:-314159}"
deploy_seed_stride="${DEPLOY_SEED_STRIDE:-100}"
read -r -a fit_seeds <<< "$fit_seed_text"

export CUDA_VISIBLE_DEVICES=1
mkdir -p "$output_root/logs"
printf 'physical_gpu=1\nCUDA_VISIBLE_DEVICES=%s\n' "$CUDA_VISIBLE_DEVICES" \
    > "$output_root/gpu_binding.txt"

run_cell() {
    local basis_order="$1"
    local fit_seed="$2"
    local deploy_seed="$3"
    local run_dir="$output_root/basis${basis_order}/seed_${fit_seed}"
    local log_path="$output_root/logs/basis${basis_order}_seed${fit_seed}.log"
    mkdir -p "$run_dir"
    if [[ -f "$run_dir/summary.json" ]]; then
        echo "Skipping complete basis=$basis_order seed=$fit_seed"
        return
    fi
    local methods=(vcg_proposal rcpt_proposal)
    if [[ "$basis_order" == "1" ]]; then
        methods=(anchor_proposal vcg_proposal rcpt_proposal)
    fi
    echo "Starting basis=$basis_order fit_seed=$fit_seed deploy_seed=$deploy_seed on physical GPU 1"
    "$python_bin" run_reward_tilted_rcpt_pilot.py \
        --protocol fit_deploy \
        --particles 16 \
        --fit-seed "$fit_seed" \
        --deploy-particles 16 \
        --deploy-batches 2 \
        --deploy-seed "$deploy_seed" \
        --n-nodes 19 \
        --conditioning-quantile 0.5 \
        --reward-quantile 0.8 \
        --reward-beta 1.0 \
        --anchor-scale 0.5 \
        --weight-mode smc \
        --resample-ess-fraction 0.5 \
        --ridge 1e-8 \
        --coefficient-clip 2.0 \
        --hutchinson-samples 1 \
        --loo-method deletion \
        --basis-order "$basis_order" \
        --basis-family legendre \
        --normalize-basis-rms \
        --methods "${methods[@]}" \
        --output-dir "$run_dir" \
        2>&1 | tee "$log_path"
}

for fit_index in "${!fit_seeds[@]}"; do
    fit_seed="${fit_seeds[$fit_index]}"
    deploy_seed=$((base_deploy_seed + fit_index * deploy_seed_stride))
    run_cell 1 "$fit_seed" "$deploy_seed"
    run_cell 12 "$fit_seed" "$deploy_seed"
done

date -Is > "$output_root/COMPLETE"
"$python_bin" "$project_dir/../../scripts/analyze_reward_smc_basis12_stress.py" \
    --run-root "$output_root" \
    --output-dir "$project_dir/../../results/reward_smc_basis12_stress_260819" \
    2>&1 | tee "$output_root/analysis.log"
echo "Completed reward-SMC basis stress: $output_root"
