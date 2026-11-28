"""
HiProNet Training Pipeline — 3-Stage Training Protocol
=======================================================

Stage 1: Projection Training (5 epochs)
  - Freeze CLIP entirely
  - Train: g_img MLP, g_txt MLP, binary classifier
  - Loss: L_BIC only
  - Purpose: learn forensic projections that separate real/fake in 256-dim space

Stage 2: Prototype Extraction (no gradients)
  - Extract projected features for all training samples
  - Group by manipulation type (4 groups per modality)
  - Image: standard PCA per group
  - Text: topic-decorrelated PCA per group (remove semantic variance)
  - Compute reference correlation matrix C_ref from orig samples

Stage 3: Full Fine-tuning (20 epochs)
  - LoRA on both CLIP encoders (r=16)
  - Train: LoRA, prototype matching, correlation module, all 4 task heads,
    adaptive gating, prototype banks (tiny LR)
  - Loss: L_BIC + L_MLC + L_IMG + L_TMG + 0.1*L_MAPCL + 0.01*L_sparse + 0.05*L_corr
  - 3 learning rate groups: task heads (1e-4), LoRA (5e-5), prototypes (1e-6)
"""

import os
import sys
import time
import json
import random
import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
import numpy as np

from hipronet.config import HiProNetConfig, get_default_config
from hipronet.model import HiProNet, build_hipronet
from hipronet.losses import HiProNetLoss
from hipronet.dataset import DGM4Dataset, collate_fn, build_dataloaders
from hipronet.prototype_extraction import run_stage2, load_stage2_artifacts


# ============================================================================
# Logging Setup
# ============================================================================

def setup_logging(save_dir: str) -> logging.Logger:
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger("hipronet")
    logger.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(os.path.join(save_dir, "train.log"))
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


# ============================================================================
# Seed Everything
# ============================================================================

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# Metrics
# ============================================================================

class MetricsAccumulator:
    """Accumulates metrics across batches for epoch-level reporting."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.counts = {}
        self.sums = {}

    def update(self, metrics: Dict[str, float], n: int = 1):
        for k, v in metrics.items():
            if k not in self.sums:
                self.sums[k] = 0.0
                self.counts[k] = 0
            if isinstance(v, torch.Tensor):
                v = v.item()
            self.sums[k] += v * n
            self.counts[k] += n

    def compute(self) -> Dict[str, float]:
        return {k: self.sums[k] / max(self.counts[k], 1) for k in self.sums}


@torch.no_grad()
def compute_evaluation_metrics(model_output: Dict[str, torch.Tensor],
                               targets: Dict[str, torch.Tensor]
                               ) -> Dict[str, float]:
    """Compute task-specific evaluation metrics for a single batch.

    Returns:
        Dictionary with:
          binary_acc: binary detection accuracy
          mlc_f1: multi-label F1 score (per-class averaged)
          bbox_iou: mean IoU for image grounding (masked to image-manip samples)
          token_f1: token-level F1 for text grounding (masked to text-manip tokens)
    """
    metrics = {}

    # Binary accuracy
    binary_preds = model_output["binary_logits"].argmax(dim=-1)
    binary_correct = (binary_preds == targets["binary_labels"]).float().mean()
    metrics["binary_acc"] = binary_correct.item()

    # Multi-label F1 (per-class, then average)
    mlc_preds = (model_output["mlc_logits"].sigmoid() > 0.5).float()
    mlc_labels = targets["mlc_labels"]
    tp = (mlc_preds * mlc_labels).sum(dim=0)
    fp = (mlc_preds * (1 - mlc_labels)).sum(dim=0)
    fn = ((1 - mlc_preds) * mlc_labels).sum(dim=0)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    metrics["mlc_f1"] = f1.mean().item()

    # Bbox IoU (only for image-manipulated samples)
    has_img = targets["has_image_manip"].bool()
    if has_img.any():
        pred_bbox = model_output["bbox"][has_img]
        gt_bbox = targets["bbox"][has_img]
        # Simple IoU
        inter_x1 = torch.max(pred_bbox[:, 0], gt_bbox[:, 0])
        inter_y1 = torch.max(pred_bbox[:, 1], gt_bbox[:, 1])
        inter_x2 = torch.min(pred_bbox[:, 2], gt_bbox[:, 2])
        inter_y2 = torch.min(pred_bbox[:, 3], gt_bbox[:, 3])
        inter = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
        area1 = (pred_bbox[:, 2] - pred_bbox[:, 0]) * (pred_bbox[:, 3] - pred_bbox[:, 1])
        area2 = (gt_bbox[:, 2] - gt_bbox[:, 0]) * (gt_bbox[:, 3] - gt_bbox[:, 1])
        union = area1 + area2 - inter
        iou = (inter / (union + 1e-8)).mean()
        metrics["bbox_iou"] = iou.item()
    else:
        metrics["bbox_iou"] = 0.0

    # Token F1 (excluding padding = -100)
    token_preds = model_output["token_logits"].argmax(dim=-1)  # [B, S]
    token_labels = targets["token_labels"]  # [B, S]
    valid = (token_labels != -100)
    if valid.any():
        tp_tok = ((token_preds == 1) & (token_labels == 1) & valid).float().sum()
        fp_tok = ((token_preds == 1) & (token_labels == 0) & valid).float().sum()
        fn_tok = ((token_preds == 0) & (token_labels == 1) & valid).float().sum()
        prec_tok = tp_tok / (tp_tok + fp_tok + 1e-8)
        rec_tok = tp_tok / (tp_tok + fn_tok + 1e-8)
        f1_tok = 2 * prec_tok * rec_tok / (prec_tok + rec_tok + 1e-8)
        metrics["token_f1"] = f1_tok.item()
    else:
        metrics["token_f1"] = 0.0

    return metrics


# ============================================================================
# Training Functions
# ============================================================================

def train_one_epoch(
    model: HiProNet,
    loader: DataLoader,
    loss_fn: HiProNetLoss,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[GradScaler],
    device: str,
    stage: int,
    cfg: HiProNetConfig,
    logger: logging.Logger,
    epoch: int,
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()
    metrics_acc = MetricsAccumulator()
    accum_steps = cfg.training.gradient_accumulation_steps

    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        # Move to device
        images = batch["image"].to(device)
        text_ids = batch["text_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        targets = {
            "binary_labels": batch["binary_label"].to(device),
            "mlc_labels": batch["mlc_label"].to(device),
            "bbox": batch["bbox"].to(device),
            "has_image_manip": batch["has_image_manip"].to(device),
            "token_labels": batch["token_labels"].to(device),
            "is_orig": batch["is_orig"].to(device),
        }

        # Forward pass (with mixed precision if enabled)
        with autocast(enabled=cfg.training.fp16):
            model_output = model(
                images, text_ids, attention_mask,
                return_intermediates=(stage >= 3)
            )

            # Get prototypes for MAPCL
            img_protos = getattr(model.level1, "img_prototypes", None)
            txt_protos = getattr(model.level1, "txt_prototypes", None)

            losses = loss_fn(
                model_output, targets,
                img_prototypes=img_protos,
                txt_prototypes=txt_protos,
                stage=stage,
            )

        # EMA update C_ref for correlation regularization (Stage 3 only)
        if stage >= 3 and "C" in model_output:
            model.level2.update_c_ref_ema(
                model_output["C"], targets["is_orig"],
                momentum=0.99,
            )

        loss = losses["total_loss"] / accum_steps

        # Backward
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Optimizer step (every accum_steps)
        if (step + 1) % accum_steps == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.training.gradient_clip_norm
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.training.gradient_clip_norm
                )
                optimizer.step()
            optimizer.zero_grad()

        # Metrics
        batch_metrics = {k: v.item() if isinstance(v, torch.Tensor) else v
                         for k, v in losses.items()}
        eval_metrics = compute_evaluation_metrics(model_output, targets)
        batch_metrics.update(eval_metrics)
        metrics_acc.update(batch_metrics, n=images.shape[0])

        # Logging
        if (step + 1) % cfg.training.log_interval == 0:
            avg = metrics_acc.compute()
            logger.info(
                f"  [Stage {stage}] Epoch {epoch} Step {step+1}/{len(loader)} | "
                f"loss={avg.get('total_loss', 0):.4f} "
                f"bic={avg.get('L_BIC', 0):.4f} "
                f"acc={avg.get('binary_acc', 0):.4f}"
            )

    return metrics_acc.compute()


@torch.no_grad()
def evaluate(
    model: HiProNet,
    loader: DataLoader,
    loss_fn: HiProNetLoss,
    device: str,
    stage: int,
) -> Dict[str, float]:
    """Evaluate on validation/test set."""
    model.eval()
    metrics_acc = MetricsAccumulator()

    for batch in loader:
        images = batch["image"].to(device)
        text_ids = batch["text_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        targets = {
            "binary_labels": batch["binary_label"].to(device),
            "mlc_labels": batch["mlc_label"].to(device),
            "bbox": batch["bbox"].to(device),
            "has_image_manip": batch["has_image_manip"].to(device),
            "token_labels": batch["token_labels"].to(device),
            "is_orig": batch["is_orig"].to(device),
        }

        with autocast(enabled=False):  # no AMP during eval for determinism
            model_output = model(
                images, text_ids, attention_mask,
                return_intermediates=(stage >= 3)
            )

            img_protos = getattr(model.level1, "img_prototypes", None)
            txt_protos = getattr(model.level1, "txt_prototypes", None)

            losses = loss_fn(
                model_output, targets,
                img_prototypes=img_protos,
                txt_prototypes=txt_protos,
                stage=stage,
            )

        batch_metrics = {k: v.item() if isinstance(v, torch.Tensor) else v
                         for k, v in losses.items()}
        eval_metrics = compute_evaluation_metrics(model_output, targets)
        batch_metrics.update(eval_metrics)
        metrics_acc.update(batch_metrics, n=images.shape[0])

    return metrics_acc.compute()


# ============================================================================
# Scheduler Builder
# ============================================================================

def build_scheduler(optimizer: torch.optim.Optimizer, cfg: HiProNetConfig,
                    num_training_steps: int) -> torch.optim.lr_scheduler._LRScheduler:
    """Build learning rate scheduler with warmup."""
    num_warmup = int(num_training_steps * cfg.training.stage3_warmup_ratio)

    warmup = LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=num_warmup
    )
    cosine = CosineAnnealingLR(
        optimizer, T_max=num_training_steps - num_warmup, eta_min=1e-7
    )
    scheduler = SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[num_warmup]
    )
    return scheduler


# ============================================================================
# Main Training Pipeline
# ============================================================================

def train_hipronet(cfg: Optional[HiProNetConfig] = None,
                   resume_from: Optional[str] = None):
    """Full 3-stage training pipeline for HiProNet.

    Args:
        cfg: Configuration. Uses defaults if None.
        resume_from: path to checkpoint to resume from.
    """
    if cfg is None:
        cfg = get_default_config()

    seed_everything(cfg.training.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir = cfg.training.save_dir
    logger = setup_logging(save_dir)

    logger.info("=" * 70)
    logger.info("HiProNet: Hierarchical Prototype Reasoning Network")
    logger.info("=" * 70)
    logger.info(f"Device: {device}")
    logger.info(f"Save dir: {save_dir}")

    # ----------------------------------------------------------------
    # Build model
    # ----------------------------------------------------------------
    logger.info("\nBuilding model...")

    # Load CLIP
    try:
        import open_clip
        clip_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai"
        )
        tokenizer = open_clip.get_tokenizer("ViT-L-14")
        clip_type = "open_clip"
        logger.info("Loaded CLIP ViT-L/14 via open_clip")
    except ImportError:
        logger.warning("open_clip not available, building model without CLIP")
        clip_model = None
        preprocess_train = None
        preprocess_val = None
        tokenizer = None
        clip_type = "open_clip"

    model = build_hipronet(cfg, clip_model, clip_type)
    model = model.to(device)

    # Count parameters
    counts = model.count_parameters()
    logger.info("Parameter counts:")
    for comp, c in counts.items():
        if c["trainable"] > 0 or c["frozen"] > 0:
            logger.info(f"  {comp}: {c['trainable']:,} trainable, {c['frozen']:,} frozen")

    # Loss function
    loss_fn = HiProNetLoss(cfg.loss, cfg.prototype)

    # Build data loaders
    logger.info("\nBuilding data loaders...")
    loaders = build_dataloaders(cfg, preprocess_train, tokenizer)

    # ================================================================
    # STAGE 1: Projection Training
    # ================================================================
    logger.info("\n" + "=" * 70)
    logger.info("STAGE 1: Projection Training")
    logger.info("=" * 70)

    # Freeze everything except projections and binary head
    for name, param in model.named_parameters():
        param.requires_grad = False
    for param in model.level1.img_projection.parameters():
        param.requires_grad = True
    for param in model.level1.txt_projection.parameters():
        param.requires_grad = True
    for param in model.binary_head.parameters():
        param.requires_grad = True

    trainable_s1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Stage 1 trainable parameters: {trainable_s1:,}")

    optimizer_s1 = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.training.stage1_lr,
        weight_decay=cfg.training.stage1_weight_decay,
    )
    scaler_s1 = GradScaler() if cfg.training.fp16 and device == "cuda" else None

    best_val_acc = 0.0
    for epoch in range(1, cfg.training.stage1_epochs + 1):
        logger.info(f"\n--- Stage 1, Epoch {epoch}/{cfg.training.stage1_epochs} ---")

        train_metrics = train_one_epoch(
            model, loaders["train"], loss_fn, optimizer_s1, scaler_s1,
            device, stage=1, cfg=cfg, logger=logger, epoch=epoch,
        )
        logger.info(f"  Train: loss={train_metrics['total_loss']:.4f}, "
                     f"acc={train_metrics['binary_acc']:.4f}")

        if epoch % cfg.training.eval_interval == 0:
            val_metrics = evaluate(model, loaders["val"], loss_fn, device, stage=1)
            logger.info(f"  Val:   loss={val_metrics['total_loss']:.4f}, "
                         f"acc={val_metrics['binary_acc']:.4f}")

            if val_metrics["binary_acc"] > best_val_acc:
                best_val_acc = val_metrics["binary_acc"]
                torch.save(model.state_dict(),
                           os.path.join(save_dir, "stage1_best.pt"))
                logger.info(f"  Saved best Stage 1 model (acc={best_val_acc:.4f})")

    # ================================================================
    # STAGE 2: Prototype Extraction
    # ================================================================
    logger.info("\n" + "=" * 70)
    logger.info("STAGE 2: Prototype Extraction")
    logger.info("=" * 70)

    # Load best Stage 1 model
    model.load_state_dict(torch.load(os.path.join(save_dir, "stage1_best.pt")))

    stage2_dir = os.path.join(save_dir, "stage2")
    artifacts = run_stage2(
        model, loaders["train"].dataset, cfg,
        save_dir=stage2_dir, device=device,
    )

    # Load artifacts into model
    load_stage2_artifacts(model, stage2_dir)

    # ================================================================
    # STAGE 3: Full Fine-tuning
    # ================================================================
    logger.info("\n" + "=" * 70)
    logger.info("STAGE 3: Full Fine-tuning")
    logger.info("=" * 70)

    # Inject LoRA into CLIP encoders
    model.inject_lora()

    # Enable prototype gradients for MAPCL
    model.level1.enable_prototype_gradients()

    # Unfreeze all trainable components
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.requires_grad = True
        elif "original_linear" in name:
            param.requires_grad = False  # keep original CLIP frozen
        elif "clip_image_encoder" in name or "clip_text_encoder" in name:
            # Frozen CLIP (except LoRA)
            if "lora_" not in name:
                param.requires_grad = False
        else:
            param.requires_grad = True

    # Parameter groups with different LRs
    param_groups = model.get_parameter_groups()
    trainable_s3 = sum(p.numel() for g in param_groups for p in g["params"])
    logger.info(f"Stage 3 trainable parameters: {trainable_s3:,}")
    for i, g in enumerate(param_groups):
        n_params = sum(p.numel() for p in g["params"])
        logger.info(f"  Group {i}: {n_params:,} params, lr={g['lr']}")

    optimizer_s3 = AdamW(param_groups, weight_decay=cfg.training.stage3_weight_decay)

    num_steps = len(loaders["train"]) * cfg.training.stage3_epochs
    scheduler_s3 = build_scheduler(optimizer_s3, cfg, num_steps)
    scaler_s3 = GradScaler() if cfg.training.fp16 and device == "cuda" else None

    best_val_f1 = 0.0
    for epoch in range(1, cfg.training.stage3_epochs + 1):
        logger.info(f"\n--- Stage 3, Epoch {epoch}/{cfg.training.stage3_epochs} ---")

        train_metrics = train_one_epoch(
            model, loaders["train"], loss_fn, optimizer_s3, scaler_s3,
            device, stage=3, cfg=cfg, logger=logger, epoch=epoch,
        )

        # Step scheduler per epoch
        scheduler_s3.step()

        lr_current = optimizer_s3.param_groups[0]["lr"]
        logger.info(
            f"  Train: total_loss={train_metrics['total_loss']:.4f}, "
            f"bic={train_metrics.get('L_BIC', 0):.4f}, "
            f"mlc={train_metrics.get('L_MLC', 0):.4f}, "
            f"img={train_metrics.get('L_IMG', 0):.4f}, "
            f"tmg={train_metrics.get('L_TMG', 0):.4f} | "
            f"acc={train_metrics['binary_acc']:.4f}, "
            f"mlc_f1={train_metrics.get('mlc_f1', 0):.4f}, "
            f"iou={train_metrics.get('bbox_iou', 0):.4f}, "
            f"tok_f1={train_metrics.get('token_f1', 0):.4f} | "
            f"lr={lr_current:.2e}"
        )

        if epoch % cfg.training.eval_interval == 0:
            val_metrics = evaluate(model, loaders["val"], loss_fn, device, stage=3)
            logger.info(
                f"  Val:   total_loss={val_metrics['total_loss']:.4f} | "
                f"acc={val_metrics['binary_acc']:.4f}, "
                f"mlc_f1={val_metrics.get('mlc_f1', 0):.4f}, "
                f"iou={val_metrics.get('bbox_iou', 0):.4f}, "
                f"tok_f1={val_metrics.get('token_f1', 0):.4f}"
            )

            # Save best based on composite metric
            composite = (
                val_metrics["binary_acc"]
                + val_metrics.get("mlc_f1", 0)
                + val_metrics.get("bbox_iou", 0)
                + val_metrics.get("token_f1", 0)
            ) / 4.0

            if composite > best_val_f1:
                best_val_f1 = composite
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer_s3.state_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "cfg": cfg,
                }, os.path.join(save_dir, "stage3_best.pt"))
                logger.info(f"  Saved best Stage 3 model (composite={composite:.4f})")

        # Save periodic checkpoint
        if epoch % 5 == 0:
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer_s3.state_dict(),
                "epoch": epoch,
            }, os.path.join(save_dir, f"stage3_epoch{epoch}.pt"))

    # ================================================================
    # Final Evaluation on Test Set
    # ================================================================
    logger.info("\n" + "=" * 70)
    logger.info("FINAL EVALUATION ON TEST SET")
    logger.info("=" * 70)

    best_ckpt = torch.load(os.path.join(save_dir, "stage3_best.pt"))
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_metrics = evaluate(model, loaders["test"], loss_fn, device, stage=3)
    logger.info(f"Test Results:")
    logger.info(f"  Binary Accuracy: {test_metrics['binary_acc']:.4f}")
    logger.info(f"  MLC F1:          {test_metrics.get('mlc_f1', 0):.4f}")
    logger.info(f"  Bbox IoU:        {test_metrics.get('bbox_iou', 0):.4f}")
    logger.info(f"  Token F1:        {test_metrics.get('token_f1', 0):.4f}")

    # Save test results
    with open(os.path.join(save_dir, "test_results.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)

    logger.info("\nTraining complete!")
    return test_metrics


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train HiProNet")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--stage3_epochs", type=int, default=None)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--no_fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = get_default_config()

    if args.batch_size:
        cfg.training.batch_size = args.batch_size
    if args.stage3_epochs:
        cfg.training.stage3_epochs = args.stage3_epochs
    if args.save_dir:
        cfg.training.save_dir = args.save_dir
    if args.no_fp16:
        cfg.training.fp16 = False
    cfg.training.seed = args.seed

    train_hipronet(cfg)
