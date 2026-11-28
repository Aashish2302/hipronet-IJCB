#!/usr/bin/env bash
# Component ablations of Table 3 (each a full Stage-3 retrain, 25 epochs), then test evaluation.
#   A_FROZEN  : w/o LoRA
#   A3        : w/o CLAAM
#   A_NoPROCA : w/o PROCA
#   A2        : w/o topic-decorrelated prototypes (random prototype init, Stage 2 skipped)
# Also available: A1 (w/o Level-2 correlation), A8 (w/o C_ref anomaly subtraction).
set -e
for A in A_FROZEN A3 A_NoPROCA A2; do
    SAVE=./checkpoints/ablation_${A}
    [ "$A" = "A_FROZEN" ] && SAVE=./checkpoints/ablation_A_FROZEN_direct
    python scripts/ablation/train_stage3_ablation.py --ablation "$A" --epochs 25 \
        --data_root ./DGM4 --stage1_ckpt ./checkpoints/stage1/best.pt --stage2_dir ./checkpoints/stage2 \
        --save_dir "$SAVE" --batch_size 32 --accum_steps 8 --num_workers 4
    python scripts/ablation/run_test_eval_ablation.py --ablation "$A" \
        --data_root ./DGM4 --stage2_dir ./checkpoints/stage2 --batch_size 64 --num_workers 4
done
# Loss ablations (supplementary): no_token, no_patch, no_novel
# python scripts/ablation/train_stage3_loss_ablation.py --loss_ablation no_novel \
#     --stage1_ckpt ./checkpoints/stage1/best.pt --stage2_dir ./checkpoints/stage2 --data_root ./DGM4 \
#     --epochs 25 --batch_size 32 --accum_steps 8 --warmup_ratio 0.15 --early_stop_patience 8 --seed 42
