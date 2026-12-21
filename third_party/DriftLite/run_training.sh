#!/bin/bash

EXAMPLE_TYPE=dw

python train_score_network.py \
    --example_type "$EXAMPLE_TYPE" \
    --schedule_type 'edm' \
    --network_type 'egnn' \
    --learning_rate 1e-3 \
    --batch_size 1024 \
    --num_epochs 200000 \
    --training_mode 'batch' \
    --batch_mode_sample_size 200000 \
    --batch_mode_epochs_per_batch 200000 \
    --seed 1 \
    --enable_periodic_eval \
    --save_periodic_models