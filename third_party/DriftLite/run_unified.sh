#!/bin/bash

# Example 1: GMM
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python "$SCRIPT_DIR/run_unified.py" \
    --example_type gmm \
    --n_steps 2000 \
    --n_particles 8192 \
    --n_samples 16384 \
    --use_guidance \
    --use_variance_control_guidance \
    --use_smc \
    --ess_threshold 0.9

# Example 2: Lennard-Jones (LJ)
# EXAMPLE_TYPE=lj
# CONFIG_PATH_TIME= <TIME>

# if [[ -z "$CONFIG_PATH_TIME" ]]; then
#     echo "[run_unified.sh] Skipping LJ example: set CONFIG_PATH_TIME to a checkpoint timestamp (e.g. 20250813_181720)."
# else
#     python "$SCRIPT_DIR/run_unified.py" \
#         --example_type "$EXAMPLE_TYPE" \
#         --config_path_time "$CONFIG_PATH_TIME" \
#         --gamma 2.0 \
#         --n_steps 1000 \
#         --n_samples 32768 \
#         --n_particles 32768 \
#         --eval_batch_size 32768 \
#         --use_variance_control_guidance \
#         --use_guidance \
#         --use_smc \
#         --resampling_mode periodic \
#         --resampling_period 100 \
#         --ess_threshold 0.9 \
#         --use_trained_score \
#         --use_negative_time_descent \
#         --negative_time_descent_steps 500 \
#         --save_results
# fi