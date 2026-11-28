#!/usr/bin/env bash
# Evaluate the released checkpoint on the DGM4 test split (reproduces Table 1).
set -e
python scripts/evaluate.py \
    --checkpoint ./checkpoints/stage3_claam_v19/ep19_auc9646_acc9026_map8914_best.pt \
    --stage2_dir ./checkpoints/stage2 \
    --data_root ./DGM4 \
    --save_dir ./results/eval
