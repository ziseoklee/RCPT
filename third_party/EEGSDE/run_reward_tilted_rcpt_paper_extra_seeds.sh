#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
output_root="${OUTPUT_ROOT:-$project_dir/outputs/reward_tilted_rcpt_paper_smc_fit16}"
fit_seed_text="${FIT_SEEDS:-271833 271834 271835}"
base_deploy_seed="${BASE_DEPLOY_SEED:-314659}"
deploy_seed_stride="${DEPLOY_SEED_STRIDE:-100}"
force="${FORCE:-0}"
read -r -a fit_seeds <<< "$fit_seed_text"

echo "Extra paper-protocol queue: seeds=${fit_seeds[*]} output=$output_root"
echo "Runtime measurements from this queue are resource-contended and must not be used for speed comparisons."
for fit_index in "${!fit_seeds[@]}"; do
    fit_seed="${fit_seeds[$fit_index]}"
    deploy_seed=$((base_deploy_seed + fit_index * deploy_seed_stride))
    run_dir="$output_root/seed_${fit_seed}/smc"
    mkdir -p "$run_dir"
    if [[ -f "$run_dir/summary.json" && "$force" != "1" ]]; then
        echo "Skipping existing $run_dir/summary.json"
        continue
    fi
    echo "Extra seed=$fit_seed deploy_seed=$deploy_seed fit=16 deploy=16x8 steps=1000"
    "$python_bin" run_reward_tilted_rcpt_multi.py \
        --fit-particles 16 \
        --deploy-particles 16 \
        --deploy-batches 8 \
        --diffusion-steps 1000 \
        --fit-seed "$fit_seed" \
        --deploy-seed "$deploy_seed" \
        --anchor-scale 0.25 \
        --include-base-drift-basis \
        --normalize-basis-rms \
        --weight-mode smc \
        --output-dir "$run_dir" \
        2>&1 | tee "$run_dir/run.log"
done

"$python_bin" analyze_reward_tilted_rcpt_replicates.py "$output_root" \
    2>&1 | tee "$output_root/extra_analysis.log"
"$python_bin" visualize_reward_tilted_rcpt_replicates.py "$output_root"
"$python_bin" analyze_reward_tilted_rcpt_unique_hits.py "$output_root" \
    2>&1 | tee "$output_root/unique_hit_analysis.log"
"$python_bin" visualize_reward_tilted_rcpt_unique_hits.py "$output_root"

echo "Extra seed queue complete."
echo "Report: $output_root/analysis/replicate_report.md"
echo "Unique-hit report: $output_root/analysis/unique_hit_report.md"
