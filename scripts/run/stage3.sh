#!/usr/bin/env bash
# Stage 3: full HiProNet (Level-1/Level-2 prototypes, PROCA, CLAAM). Effective batch 256.
set -e
python scripts/train_stage3.py \
    --stage1_ckpt ./checkpoints/stage1/best.pt \
    --stage2_dir ./checkpoints/stage2 \
    --data_root ./DGM4 \
    --save_dir ./checkpoints/stage3_claam_v19 \
    --epochs 50 --batch_size 32 --accum_steps 8 --num_workers 4 \
    --warmup_ratio 0.15 --early_stop_patience 8 --seed 42
