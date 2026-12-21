#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
output_root="${OUTPUT_ROOT:-$project_dir/outputs/reward_tilted_rcpt_paper_basis12_smc_fit16}"
fit_seed_text="${FIT_SEEDS:-271828 271829 271830 271831 271832 271833 271834 271835}"
base_deploy_seed="${BASE_DEPLOY_SEED:-314159}"
deploy_seed_stride="${DEPLOY_SEED_STRIDE:-100}"
read -r -a fit_seeds <<< "$fit_seed_text"

# The run is intentionally pinned to physical GPU 1.  It reproduces the
# paper's alpha+gap target, 1,000-step SMC, N_fit=16 and 8x16 deployment.  Each
# of the two scientific reward fields receives Legendre gates P_0,...,P_5,
# giving exactly twelve selectable fields.  The conditional base drift remains
# fixed, matching the method description in the paper.
export CUDA_VISIBLE_DEVICES=1
mkdir -p "$output_root/logs" "$output_root/status"
printf 'physical_gpu=1\nCUDA_VISIBLE_DEVICES=%s\n' "$CUDA_VISIBLE_DEVICES" \
    > "$output_root/gpu_binding.txt"
cat > "$output_root/protocol.md" <<'EOF'
# Paper-protocol two-reward twelve-field EEGSDE SMC

- Target/application: the paper's mu-conditioned QM9 alpha+gap benchmark.
- Controller fit: 16 particles; deployment: eight independent batches of 16.
- Reverse chain: 1,000 steps; SMC ESS threshold: 0.5; Anchor scale: 0.25.
- Seeds: fit 271828--271835 with deployment seeds 314159 + 100 * seed index.
- Dictionary: alpha and gap reward-gradient fields, each multiplied by
  Legendre gates P_0,...,P_5 of tanh(normalized target error), for 12 fields.
- Each field's pilot RMS scale is frozen for deployment.
- The conditional base drift is fixed and is not a selectable basis element.
- Methods: Anchor, VCG, and RCPT-LOO. No endpoint selects seeds or settings.
EOF

for fit_index in "${!fit_seeds[@]}"; do
    fit_seed="${fit_seeds[$fit_index]}"
    deploy_seed=$((base_deploy_seed + fit_index * deploy_seed_stride))
    run_dir="$output_root/seed_${fit_seed}/smc"
    log_path="$output_root/logs/seed_${fit_seed}.log"
    mkdir -p "$run_dir"
    if [[ -f "$run_dir/summary.json" ]]; then
        echo "Skipping complete seed=$fit_seed"
        continue
    fi
    echo "Starting paper-basis12 SMC seed=$fit_seed deploy_seed=$deploy_seed on physical GPU 1"
    "$python_bin" run_reward_tilted_rcpt_multi.py \
        --fit-particles 16 \
        --deploy-particles 16 \
        --deploy-batches 8 \
        --diffusion-steps 1000 \
        --fit-seed "$fit_seed" \
        --deploy-seed "$deploy_seed" \
        --anchor-scale 0.25 \
        --reward-basis-order 6 \
        --reward-basis-family legendre \
        --normalize-basis-rms \
        --weight-mode smc \
        --output-dir "$run_dir" \
        2>&1 | tee "$log_path"
done

"$python_bin" analyze_reward_tilted_rcpt_replicates.py "$output_root" \
    2>&1 | tee "$output_root/analysis.log"
"$python_bin" visualize_reward_tilted_rcpt_replicates.py "$output_root"
"$python_bin" analyze_reward_tilted_rcpt_unique_hits.py "$output_root" \
    2>&1 | tee "$output_root/unique_hit_analysis.log"
"$python_bin" visualize_reward_tilted_rcpt_unique_hits.py "$output_root"
date --iso-8601=seconds > "$output_root/status/completed_at.txt"
touch "$output_root/status/complete"
echo "Completed paper-protocol reward basis-12 SMC: $output_root"
