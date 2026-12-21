#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
output_root="${OUTPUT_ROOT:-$project_dir/outputs/reward_tilted_rcpt_paper_smc_fit16}"
fit_particles="${FIT_PARTICLES:-16}"
deploy_particles="${DEPLOY_PARTICLES:-16}"
deploy_batches="${DEPLOY_BATCHES:-8}"
diffusion_steps="${DIFFUSION_STEPS:-1000}"
anchor_scale="${ANCHOR_SCALE:-0.25}"
base_deploy_seed="${BASE_DEPLOY_SEED:-314159}"
deploy_seed_stride="${DEPLOY_SEED_STRIDE:-100}"
fit_seed_text="${FIT_SEEDS:-271828 271829 271830 271831 271832}"
force="${FORCE:-0}"
read -r -a fit_seeds <<< "$fit_seed_text"

for fit_index in "${!fit_seeds[@]}"; do
    fit_seed="${fit_seeds[$fit_index]}"
    deploy_seed=$((base_deploy_seed + fit_index * deploy_seed_stride))
    run_dir="$output_root/seed_${fit_seed}/smc"
    mkdir -p "$run_dir"
    if [[ -f "$run_dir/summary.json" && "$force" != "1" ]]; then
        echo "Skipping existing $run_dir/summary.json"
        continue
    fi
    echo "Paper SMC seed=$fit_seed deploy_seed=$deploy_seed fit=$fit_particles deploy=${deploy_particles}x${deploy_batches} steps=$diffusion_steps anchor_scale=$anchor_scale"
    "$python_bin" run_reward_tilted_rcpt_multi.py \
        --fit-particles "$fit_particles" \
        --deploy-particles "$deploy_particles" \
        --deploy-batches "$deploy_batches" \
        --diffusion-steps "$diffusion_steps" \
        --fit-seed "$fit_seed" \
        --deploy-seed "$deploy_seed" \
        --anchor-scale "$anchor_scale" \
        --include-base-drift-basis \
        --normalize-basis-rms \
        --weight-mode smc \
        --output-dir "$run_dir" \
        2>&1 | tee "$run_dir/run.log"
done

"$python_bin" analyze_reward_tilted_rcpt_replicates.py "$output_root" \
    2>&1 | tee "$output_root/analysis.log"
"$python_bin" visualize_reward_tilted_rcpt_replicates.py "$output_root"
"$python_bin" analyze_reward_tilted_rcpt_unique_hits.py "$output_root" \
    2>&1 | tee "$output_root/unique_hit_analysis.log"
"$python_bin" visualize_reward_tilted_rcpt_unique_hits.py "$output_root"

echo "Paper report: $output_root/analysis/replicate_report.md"
echo "Overview: $output_root/analysis/replicate_overview.png"
echo "Reward-hacking diagnostic: $output_root/analysis/replicate_reward_hacking.png"
echo "Unique-hit report: $output_root/analysis/unique_hit_report.md"
echo "Unique-hit figure: $output_root/analysis/unique_hit_yield.png"
