#!/usr/bin/env bash
# Stage 1: LoRA-adapted CLIP ViT-L/14 + fusion warm-up. Run from the repository root.
set -e
python scripts/train_stage1.py \
    --data_root ./DGM4 \
    --save_dir ./checkpoints/stage1 \
    --epochs 5 --batch_size 32 --lr 1e-3 --num_workers 4 --seed 42
