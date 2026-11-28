#!/usr/bin/env python3
"""
HiProNet Stage 1: Forensic Projection Training
================================================

Standalone training script for Stage 1 of the HiProNet 3-stage pipeline.

Trains ONLY the forensic projection MLPs and the binary detection head:
  - img_projection:  1024 -> 512 -> 256
  - txt_projection:  768 -> 512 -> 256
  - binary_head:     640 -> 256 -> 2

Everything else (CLIP encoders, prototype matching, gating, correlation
module, grounding heads) is frozen. Loss is BIC (binary cross-entropy) only.

Usage:
    python scripts/train_stage1.py \\
        --data_root ./DGM4 \\
        --save_dir ./checkpoints/stage1 \\
        --epochs 5 --batch_size 32 --lr 1e-3 \\
        --num_workers 4 --seed 42
"""

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

# ---- Add project root to path so hipronet is importable ----
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from hipronet.config import HiProNetConfig, get_default_config
from hipronet.model import (
    HiProNet,
    CLIPImageEncoderWrapper,
    CLIPTextEncoderWrapper,
    build_hipronet,
)
from hipronet.losses import HiProNetLoss
from hipronet.dataset import DGM4Dataset, collate_fn
from hipronet.evaluation import DGM4Evaluator

try:
    from tqdm import tqdm
except ImportError:
    # Fallback: simple progress wrapper
    def tqdm(iterable, **kwargs):
        desc = kwargs.get("desc", "")
        total = kwargs.get("total", None)
        for i, item in enumerate(iterable):
            if total and (i % max(1, total // 20) == 0 or i == total - 1):
                print(f"  {desc} [{i+1}/{total}]", flush=True)
            yield item


# ============================================================================
# Logging
# ============================================================================

def setup_logging(save_dir: str, log_file: str = "stage1.log") -> logging.Logger:
    """Configure logger to write to both console and file."""
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger("stage1")
    logger.setLevel(logging.INFO)
    # Prevent duplicate handlers on re-runs
    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File
    fh = logging.FileHandler(os.path.join(save_dir, log_file))
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


# ============================================================================
# Seed
# ============================================================================

def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# CLIP Loading
# ============================================================================

def load_clip_huggingface(device: torch.device, logger: logging.Logger):
    """Load CLIP ViT-L/14 from HuggingFace cache (local_files_only=True).

    Returns:
        clip_model: The full CLIPModel
        processor: CLIPProcessor (for image transforms)
        tokenizer: CLIPTokenizer (for text tokenization)
    """
    from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer

    model_name = "openai/clip-vit-large-patch14"
    logger.info(f"Loading CLIP from HuggingFace cache: {model_name}")

    clip_model = CLIPModel.from_pretrained(model_name, local_files_only=True)
    processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
    tokenizer = CLIPTokenizer.from_pretrained(model_name, local_files_only=True)

    clip_model = clip_model.to(device)
    clip_model.eval()
    logger.info("CLIP ViT-L/14 loaded successfully")

    return clip_model, processor, tokenizer


# ============================================================================
# Freeze Logic
# ============================================================================

def freeze_for_stage1(model: HiProNet, logger: logging.Logger):
    """Freeze everything except: img_foren_proj, txt_foren_proj, binary_head.

    In the HiProNet model hierarchy:
      - level1.img_projection  (ForensicProjectionMLP) -- TRAIN
      - level1.txt_projection  (ForensicProjectionMLP) -- TRAIN
      - binary_head            (BinaryDetectionHead)   -- TRAIN
      - Everything else        -- FREEZE

    Note: CLIP encoders are already frozen by set_clip_encoders().
    """
    # First freeze everything
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze the three target modules
    trainable_modules = {
        "level1.img_projection": model.level1.img_projection,
        "level1.txt_projection": model.level1.txt_projection,
        "binary_head": model.binary_head,
    }

    total_trainable = 0
    for name, module in trainable_modules.items():
        for param in module.parameters():
            param.requires_grad = True
            total_trainable += param.numel()
        logger.info(f"  Unfrozen: {name} ({sum(p.numel() for p in module.parameters()):,} params)")

    total_params = sum(p.numel() for p in model.parameters())
    total_frozen = total_params - total_trainable

    logger.info(f"Stage 1 freeze summary:")
    logger.info(f"  Trainable:  {total_trainable:,}")
    logger.info(f"  Frozen:     {total_frozen:,}")
    logger.info(f"  Total:      {total_params:,}")

    return total_trainable


# ============================================================================
# Warmup + Cosine Scheduler
# ============================================================================

class WarmupCosineScheduler:
    """Linear warmup followed by cosine annealing.

    Wraps torch.optim.lr_scheduler functionality in a step-level scheduler
    since PyTorch's SequentialLR can be tricky with warmup fractions.
    """

    def __init__(self, optimizer, warmup_steps: int, total_steps: int,
                 min_lr: float = 1e-7):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self._step = 0

    def step(self):
        self._step += 1
        lr_scale = self._get_lr_scale()
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = max(base_lr * lr_scale, self.min_lr)

    def _get_lr_scale(self) -> float:
        if self._step <= self.warmup_steps:
            # Linear warmup from 0 to 1
            return self._step / max(1, self.warmup_steps)
        else:
            # Cosine decay from 1 to ~0
            progress = (self._step - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            return 0.5 * (1.0 + math.cos(math.pi * progress))

    def get_last_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]


# ============================================================================
# Training Loop
# ============================================================================

def train_one_epoch(
    model: HiProNet,
    train_loader: DataLoader,
    loss_fn: HiProNetLoss,
    optimizer: AdamW,
    scheduler: WarmupCosineScheduler,
    scaler: Optional[GradScaler],
    device: torch.device,
    epoch: int,
    logger: logging.Logger,
    log_interval: int = 50,
    max_norm: float = 1.0,
) -> float:
    """Train for one epoch. Returns average training loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]",
                total=len(train_loader))

    for batch_idx, batch in enumerate(pbar):
        # Move data to device
        images = batch["image"].to(device, non_blocking=True)
        text_ids = batch["text_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        # Targets
        targets = {
            "binary_labels": batch["binary_label"].to(device, non_blocking=True),
        }

        optimizer.zero_grad(set_to_none=True)

        # Forward pass (with AMP if available)
        use_amp = scaler is not None and device.type == "cuda"

        if use_amp:
            with autocast():
                model_output = model(
                    images=images,
                    text_ids=text_ids,
                    attention_mask=attention_mask,
                    return_intermediates=False,
                )
                losses = loss_fn(model_output, targets, stage=1)
                loss = losses["total_loss"]
        else:
            model_output = model(
                images=images,
                text_ids=text_ids,
                attention_mask=attention_mask,
                return_intermediates=False,
            )
            losses = loss_fn(model_output, targets, stage=1)
            loss = losses["total_loss"]

        # Backward
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=max_norm,
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=max_norm,
            )
            optimizer.step()

        scheduler.step()

        batch_loss = loss.item()
        total_loss += batch_loss
        num_batches += 1

        # Progress bar update
        current_lr = scheduler.get_last_lr()[0]
        pbar.set_postfix({
            "loss": f"{batch_loss:.4f}",
            "lr": f"{current_lr:.2e}",
        })

        # Periodic logging
        if (batch_idx + 1) % log_interval == 0:
            avg_loss = total_loss / num_batches
            logger.info(
                f"  Epoch {epoch} | Step {batch_idx+1}/{len(train_loader)} | "
                f"Loss: {batch_loss:.4f} | Avg Loss: {avg_loss:.4f} | "
                f"LR: {current_lr:.2e}"
            )

    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss


# ============================================================================
# Validation Loop
# ============================================================================

@torch.no_grad()
def validate(
    model: HiProNet,
    val_loader: DataLoader,
    loss_fn: HiProNetLoss,
    device: torch.device,
    epoch: int,
    logger: logging.Logger,
) -> Dict[str, float]:
    """Validate on the val set. Returns dict with val_loss, ACC, AUC."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    evaluator = DGM4Evaluator()

    pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]",
                total=len(val_loader))

    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        text_ids = batch["text_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        targets = {
            "binary_labels": batch["binary_label"].to(device, non_blocking=True),
        }

        # Forward
        model_output = model(
            images=images,
            text_ids=text_ids,
            attention_mask=attention_mask,
            return_intermediates=False,
        )

        # Loss
        losses = loss_fn(model_output, targets, stage=1)
        total_loss += losses["total_loss"].item()
        num_batches += 1

        # For DGM4Evaluator, we need dummy mlc_logits, bbox, token_logits
        # since Stage 1 only trains binary head. The evaluator still computes
        # binary ACC/AUC which is what we care about.
        B = images.shape[0]
        seq_len = text_ids.shape[1]
        eval_output = {
            "binary_logits": model_output["binary_logits"],
            "mlc_logits": model_output["mlc_logits"],
            "bbox": model_output["bbox"],
            "token_logits": model_output["token_logits"],
        }
        eval_targets = {
            "binary_labels": targets["binary_labels"],
            "mlc_labels": batch["mlc_label"].to(device, non_blocking=True),
            "bbox": batch["bbox"].to(device, non_blocking=True),
            "token_labels": batch["token_labels"].to(device, non_blocking=True),
        }
        evaluator.update(eval_output, eval_targets)

        pbar.set_postfix({"loss": f"{losses['total_loss'].item():.4f}"})

    avg_loss = total_loss / max(num_batches, 1)
    metrics = evaluator.compute()

    results = {
        "val_loss": avg_loss,
        "val_ACC": metrics["ACC"],
        "val_AUC": metrics["AUC"],
    }
    return results


# ============================================================================
# Save Utilities
# ============================================================================

def save_checkpoint(model: HiProNet, optimizer, scheduler, scaler,
                    epoch: int, val_metrics: Dict, save_dir: str,
                    is_best: bool, logger: logging.Logger):
    """Save model checkpoint and optionally projection weights separately."""
    os.makedirs(save_dir, exist_ok=True)

    # Full checkpoint
    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_step": scheduler._step,
        "val_metrics": val_metrics,
    }
    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()

    # Always save latest
    torch.save(ckpt, os.path.join(save_dir, "latest.pt"))

    if is_best:
        torch.save(ckpt, os.path.join(save_dir, "best.pt"))
        logger.info(f"  Saved new best model (ACC={val_metrics['val_ACC']:.2f}%)")

        # Save projection weights separately for Stage 2
        img_proj_state = model.level1.img_projection.state_dict()
        txt_proj_state = model.level1.txt_projection.state_dict()
        torch.save(img_proj_state, os.path.join(save_dir, "img_proj.pt"))
        torch.save(txt_proj_state, os.path.join(save_dir, "txt_proj.pt"))
        logger.info("  Saved projection weights: img_proj.pt, txt_proj.pt")


# ============================================================================
# CLIP Image Transform Adapter
# ============================================================================

class CLIPImageTransform:
    """Adapter to use HuggingFace CLIPProcessor as a torchvision-style transform.

    DGM4Dataset calls image_transform(PIL.Image) and expects a [3, H, W] tensor.
    CLIPProcessor.image_processor returns a dict with 'pixel_values'.
    """

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image):
        # processor expects a list, returns BatchFeature with pixel_values
        inputs = self.processor(images=image, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0)  # [3, 224, 224]


# ============================================================================
# CLIP Tokenizer Adapter
# ============================================================================

class CLIPTokenizerAdapter:
    """Adapter so DGM4Dataset can call tokenizer(text) and get token IDs.

    DGM4Dataset expects tokenizer(text) -> tensor of shape [seq_len].
    HuggingFace CLIPTokenizer returns a dict with 'input_ids'.
    """

    def __init__(self, tokenizer, max_length: int = 77):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, text: str) -> torch.Tensor:
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return encoded["input_ids"].squeeze(0)  # [seq_len]

    def encode(self, text: str):
        """For _create_token_labels which calls tokenizer.encode()."""
        return self.tokenizer.encode(text)

    @property
    def bos_token_id(self):
        return self.tokenizer.bos_token_id

    @property
    def eos_token_id(self):
        return self.tokenizer.eos_token_id


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="HiProNet Stage 1: Forensic Projection Training")
    parser.add_argument("--data_root", type=str, default="./DGM4",
                        help="Path to DGM4 dataset root")
    parser.add_argument("--save_dir", type=str, default="./checkpoints/stage1",
                        help="Directory to save checkpoints and logs")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_interval", type=int, default=50,
                        help="Log every N batches")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.10,
                        help="Fraction of total steps for linear warmup")
    parser.add_argument("--max_samples_train", type=int, default=None,
                        help="Limit training samples (for debugging)")
    parser.add_argument("--max_samples_val", type=int, default=None,
                        help="Limit validation samples (for debugging)")
    args = parser.parse_args()

    # ---- Setup ----
    set_seed(args.seed)
    logger = setup_logging(args.save_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("=" * 70)
    logger.info("HiProNet Stage 1: Forensic Projection Training")
    logger.info("=" * 70)
    logger.info(f"Device:      {device}")
    if device.type == "cuda":
        logger.info(f"GPU:         {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory:  {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    logger.info(f"Data root:   {os.path.abspath(args.data_root)}")
    logger.info(f"Save dir:    {os.path.abspath(args.save_dir)}")
    logger.info(f"Epochs:      {args.epochs}")
    logger.info(f"Batch size:  {args.batch_size}")
    logger.info(f"LR:          {args.lr}")
    logger.info(f"Seed:        {args.seed}")

    # ---- Load CLIP ----
    clip_model, processor, tokenizer = load_clip_huggingface(device, logger)

    # ---- Build HiProNet ----
    cfg = get_default_config(use_fusion=False)
    cfg.training.data_root = os.path.abspath(args.data_root)
    cfg.training.metadata_dir = os.path.join(cfg.training.data_root, "metadata")
    cfg.training.batch_size = args.batch_size
    cfg.training.num_workers = args.num_workers

    logger.info("Building HiProNet model...")
    model = build_hipronet(cfg, clip_model=clip_model, clip_type="huggingface")
    model = model.to(device)

    # ---- Freeze for Stage 1 ----
    logger.info("Freezing model for Stage 1...")
    freeze_for_stage1(model, logger)

    # ---- Loss Function ----
    loss_fn = HiProNetLoss(cfg.loss, cfg.prototype)

    # ---- Dataset and DataLoaders ----
    logger.info("Building datasets...")
    image_transform = CLIPImageTransform(processor)
    tokenizer_adapter = CLIPTokenizerAdapter(tokenizer, max_length=cfg.clip.max_text_len)

    train_dataset = DGM4Dataset(
        split="train",
        cfg=cfg,
        image_transform=image_transform,
        tokenizer=tokenizer_adapter,
        max_samples=args.max_samples_train,
    )
    val_dataset = DGM4Dataset(
        split="val",
        cfg=cfg,
        image_transform=image_transform,
        tokenizer=tokenizer_adapter,
        max_samples=args.max_samples_val,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
        drop_last=False,
    )

    logger.info(f"Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    logger.info(f"Val:   {len(val_dataset)} samples, {len(val_loader)} batches")

    # ---- Optimizer ----
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    # ---- Scheduler: Linear Warmup + Cosine Annealing ----
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = WarmupCosineScheduler(
        optimizer, warmup_steps=warmup_steps, total_steps=total_steps
    )
    logger.info(f"Total steps: {total_steps}, Warmup steps: {warmup_steps}")

    # ---- AMP GradScaler ----
    scaler = GradScaler() if device.type == "cuda" else None

    # ---- Training Loop ----
    best_val_acc = 0.0
    history = []

    logger.info("")
    logger.info("Starting training...")
    logger.info("-" * 70)

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        # Train
        train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            epoch=epoch,
            logger=logger,
            log_interval=args.log_interval,
            max_norm=args.max_grad_norm,
        )

        # Validate
        val_metrics = validate(
            model=model,
            val_loader=val_loader,
            loss_fn=loss_fn,
            device=device,
            epoch=epoch,
            logger=logger,
        )

        epoch_time = time.time() - epoch_start

        # Check if best
        is_best = val_metrics["val_ACC"] > best_val_acc
        if is_best:
            best_val_acc = val_metrics["val_ACC"]

        # Save
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            val_metrics=val_metrics,
            save_dir=args.save_dir,
            is_best=is_best,
            logger=logger,
        )

        # Log epoch summary
        logger.info(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['val_loss']:.4f} | "
            f"Val ACC: {val_metrics['val_ACC']:.2f}% | "
            f"Val AUC: {val_metrics['val_AUC']:.2f}% | "
            f"Best ACC: {best_val_acc:.2f}% | "
            f"Time: {epoch_time:.1f}s"
        )
        logger.info("-" * 70)

        # Record history
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["val_loss"],
            "val_ACC": val_metrics["val_ACC"],
            "val_AUC": val_metrics["val_AUC"],
            "is_best": is_best,
            "time_sec": epoch_time,
        })

    # ---- Save training history ----
    history_path = os.path.join(args.save_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Training history saved to {history_path}")

    # ---- Final Summary ----
    logger.info("")
    logger.info("=" * 70)
    logger.info("Stage 1 Training Complete")
    logger.info("=" * 70)
    logger.info(f"Best Val ACC: {best_val_acc:.2f}%")
    logger.info(f"Best model:   {os.path.join(args.save_dir, 'best.pt')}")
    logger.info(f"Img proj:     {os.path.join(args.save_dir, 'img_proj.pt')}")
    logger.info(f"Txt proj:     {os.path.join(args.save_dir, 'txt_proj.pt')}")

    for ep_info in history:
        logger.info(
            f"  Epoch {ep_info['epoch']}: "
            f"train_loss={ep_info['train_loss']:.4f}, "
            f"val_loss={ep_info['val_loss']:.4f}, "
            f"val_ACC={ep_info['val_ACC']:.2f}%, "
            f"val_AUC={ep_info['val_AUC']:.2f}%"
            f"{' (best)' if ep_info['is_best'] else ''}"
        )


if __name__ == "__main__":
    main()
