#!/usr/bin/env bash
# Stage 2: prototype extraction (topic-decorrelated PCA) and authentic reference C_ref.
set -e
python scripts/train_stage2.py \
    --stage1_ckpt ./checkpoints/stage1/best.pt \
    --data_root ./DGM4 \
    --save_dir ./checkpoints/stage2 \
    --batch_size 64 --num_workers 4 --seed 42
