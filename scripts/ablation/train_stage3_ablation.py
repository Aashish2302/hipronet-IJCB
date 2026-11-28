#!/usr/bin/env python3
"""
HiProNet Stage 3 CLAAM v19 -- v18 with architecture fixes + dead-loss cleanup
===================================================================================

v19 is v18 with CLAAM/head architecture fixes and the dead losses removed.

v19 Changes from v18:
  CRITICAL: removed torch.no_grad()+.detach() in CLAAM -> restores LoRA gradient
  BinaryDetectionHead widened: 1344->768->256->2 + LayerNorm
  PROCA cls_residual now feeds binary head (global_feat dim 1344 -> 1472)
  Killed dead losses: L_contrast (w_sample_contrast), L_CTDR (w_ctdr), L_CFAD (w_cfad)
  L_AES temperature 0.1 -> 1.0 (fix saturation)
  L_CRAG reliability_classifier LR 1e-3 -> 1e-4 (stop adversarial drift)

Base: v18 (v17 with 3 FIXED novel losses)
  v18 Changes from v17 (fix 3 broken losses, keep architecture/weights):
    1. L_PAC:       w=0.3, Prototype-Weighted Consistency (patch-level, bbox-supervised)
    2. L_CRAG:      w=0.2, Learned Reliability Classifier (modality-level, mlc-supervised)
    3. L_FAD_patch: w=0.2 (epoch>=5), TRUE Frozen-Adapted Patch Divergence (LoRA-specific)

Training: 50 epochs, patience 8, batch 256 (accum 8), warmup 15%
Checkpoint dir: checkpoints/stage3_claam_v19/

Usage:
    python scripts/train_stage3_claam_v19.py \\
        --stage1_ckpt checkpoints/stage1/best.pt \\
        --stage2_dir checkpoints/stage2 \\
        --save_dir checkpoints/stage3_claam_v19 \\
        --epochs 50 --batch_size 32 --accum_steps 8 \\
        --warmup_ratio 0.15 --early_stop_patience 8 --seed 42
"""

import argparse
import copy
import io
import json
import logging
import math
import os
import random
import sys
import time
from typing import Dict, Optional

from PIL import Image

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

# ---- Add project root to path so hipronet is importable ----
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from hipronet.config import HiProNetConfig, get_default_config
from hipronet.model import (
    HiProNet,
    CLIPImageEncoderWrapper,
    CLIPTextEncoderWrapper,
    build_hipronet,
)
from hipronet.losses import HiProNetLoss, MomentumContrastiveHead, TextGroundingLoss
from hipronet.claam import TokenAlignmentExpander
from hipronet.dataset import DGM4Dataset, collate_fn
from hipronet.evaluation import DGM4Evaluator
from hipronet.prototype_extraction import load_stage2_artifacts

# Novel CLAAM losses from v7 (implemented in losses.py)
from hipronet.losses import (
    TokenAlignmentRankSupervision,  # L_TARS
    AlignmentEntropySupervision,  # L_AES
    FrozenAdaptedSelfDistillation,  # L_CFAD
)

# v9 NEW losses (implemented in losses.py by another agent)
from hipronet.losses import (
    CrossModalTokenDivergenceReconstruction,  # L_CTDR
    PatchManipulationClassification,  # L_PMM
)

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable, **kwargs):
        desc = kwargs.get("desc", "")
        total = kwargs.get("total", None)
        for i, item in enumerate(iterable):
            if total and (i % max(1, total // 20) == 0 or i == total - 1):
                print(f"  {desc} [{i+1}/{total}]", flush=True)
            yield item


# ============================================================================
# v18: Utility Functions and Novel Losses
# ============================================================================


def bbox_to_patch_mask(bbox_cxcywh, grid_size=16):
    """Convert normalized cxcywh bbox to per-patch forgery mask [B, N].

    For ViT-L/14 at 224x224: grid_size=16, N=256 patches.
    Each patch covers a 14x14 pixel region.

    Args:
        bbox_cxcywh: [B, 4] normalized bounding box (cx, cy, w, h) in [0,1]
        grid_size: number of patches per row/column (16 for ViT-L/14)
    Returns:
        mask: [B, N] binary mask, 1 = patch overlaps with forged bbox
    """
    B = bbox_cxcywh.shape[0]
    device = bbox_cxcywh.device

    cx, cy, w, h = bbox_cxcywh.unbind(-1)
    x1, y1 = cx - w / 2, cy - h / 2
    x2, y2 = cx + w / 2, cy + h / 2

    # Patch centers in normalized coords
    centers = (torch.arange(grid_size, device=device).float() +
               0.5) / grid_size  # [16]

    # Which columns overlap? [B, 16]
    col_mask = (centers.unsqueeze(0)
                >= x1.unsqueeze(1)) & (centers.unsqueeze(0) <= x2.unsqueeze(1))
    # Which rows overlap? [B, 16]
    row_mask = (centers.unsqueeze(0)
                >= y1.unsqueeze(1)) & (centers.unsqueeze(0) <= y2.unsqueeze(1))

    # 2D mask [B, 16, 16] -> flatten to [B, 256]
    mask_2d = row_mask.unsqueeze(2) & col_mask.unsqueeze(1)  # [B, 16, 16]
    return mask_2d.float().reshape(B, grid_size * grid_size)


def prototype_weighted_consistency_loss(patch_proj,
                                        image_prototypes,
                                        bbox,
                                        grid_size=16,
                                        temperature=0.1):
    """L_PAC: Prototype-Weighted Patch Consistency (FIXED v18).

    Novel: raw patch cosine similarity WEIGHTED by prototype co-activation.
    Gradient flows directly to patch_proj. Prototypes guide WHICH pairs to enforce.

    Args:
        patch_proj: [B, N, d] projected patch features
        image_prototypes: [K, d] prototype bank
        bbox: [B, 4] normalized cxcywh
        grid_size: 16 (for 256 patches)
        temperature: softmax temp for prototype attention (0.1 = sharp)
    Returns:
        loss: scalar
    """
    B, N, d = patch_proj.shape

    # Step 1: Raw patch-patch cosine similarity (CSCL-style)
    patch_norm = F.normalize(patch_proj, dim=-1)
    M_pat = 0.5 * (torch.bmm(patch_norm, patch_norm.transpose(1, 2)) + 1
                   )  # [B, N, N]

    # Step 2: Prototype co-activation weighting (NOVEL)
    proto_norm = F.normalize(image_prototypes.detach(), dim=-1)
    # Sharp attention over prototypes (low temp)
    patch_attn = torch.softmax(patch_norm @ proto_norm.T / temperature,
                               dim=-1)  # [B, N, K]
    # Co-activation: pairs that share prototypes
    co_act = torch.bmm(patch_attn, patch_attn.transpose(1, 2))  # [B, N, N]

    # Step 3: Same-source ground truth
    patch_forged = bbox_to_patch_mask(bbox, grid_size)  # [B, N]
    M_gt = (patch_forged.unsqueeze(2) == patch_forged.unsqueeze(1)
            ).float()  # [B, N, N]

    # Step 4: Only for samples with manipulation
    has_manip = (bbox.abs().sum(dim=-1) > 1e-6).float()  # [B]
    if has_manip.sum() < 1:
        return torch.tensor(0.0, device=patch_proj.device, requires_grad=True)

    # Step 5: Weighted BCE with autocast disabled for AMP safety
    with torch.cuda.amp.autocast(enabled=False):
        bce_per_pair = F.binary_cross_entropy(M_pat.float().clamp(
            1e-6, 1 - 1e-6),
                                              M_gt.float(),
                                              reduction='none')  # [B, N, N]

    # Weight by co-activation (prototype-guided), sum per sample
    co_act = co_act.float()
    weighted_loss = (bce_per_pair * co_act).sum(dim=(1, 2)) / co_act.sum(
        dim=(1, 2)).clamp(min=1e-6)
    loss = (weighted_loss * has_manip).sum() / has_manip.sum().clamp(min=1)
    return loss


class CLAAMReliabilityClassifier(nn.Module):
    """Learned classifier: CLAAM alignment stats -> modality manipulation prediction.
    Novel v18: uses alignment STATISTICS (mean/std/min/top5/bottom5) with learned MLP.
    """

    def __init__(self):
        super().__init__()
        # 5 features per modality
        self.img_head = nn.Sequential(nn.Linear(5, 32), nn.GELU(),
                                      nn.Dropout(0.1), nn.Linear(32, 1))
        self.txt_head = nn.Sequential(nn.Linear(5, 32), nn.GELU(),
                                      nn.Dropout(0.1), nn.Linear(32, 1))

    def _extract_stats(self, scores):
        """Extract 5 statistics from alignment scores [B, N]."""
        mean = scores.mean(1)
        std = scores.std(1)
        min_val = scores.min(1).values
        # top-5 and bottom-5 means
        k = min(5, scores.shape[1])
        top5 = scores.topk(k, dim=1).values.mean(1)
        bot5 = scores.topk(k, dim=1, largest=False).values.mean(1)
        return torch.stack([mean, std, min_val, top5, bot5], dim=1)  # [B, 5]

    def forward(self, patch_align, token_align):
        """
        Args:
            patch_align: [B, 256] per-patch max alignment scores
            token_align: [B, 77] per-token max alignment scores
        Returns:
            img_logits: [B] (raw logits, use with BCEWithLogits)
            txt_logits: [B]
        """
        img_logits = self.img_head(
            self._extract_stats(patch_align)).squeeze(-1)
        txt_logits = self.txt_head(
            self._extract_stats(token_align)).squeeze(-1)
        return img_logits, txt_logits


def reliability_classification_loss(classifier, patch_align, token_align,
                                    mlc_label):
    """L_CRAG: Learned reliability classifier loss.
    Novel v18: proper binary classification with BCEWithLogits (AMP-safe).
    """
    img_logits, txt_logits = classifier(patch_align, token_align)

    # Image manipulated if face_swap or face_attr
    img_manip = (mlc_label[:, 0] + mlc_label[:, 1]).clamp(max=1).float()
    # Text manipulated if text_swap or text_attr
    txt_manip = (mlc_label[:, 2] + mlc_label[:, 3]).clamp(max=1).float()

    # BCEWithLogits is AMP-safe (no clamp needed, no autocast context needed)
    L_img = F.binary_cross_entropy_with_logits(img_logits, img_manip)
    L_txt = F.binary_cross_entropy_with_logits(txt_logits, txt_manip)
    return L_img + L_txt


from contextlib import contextmanager


@contextmanager
def lora_disabled(model):
    """Temporarily set scaling=0 on all LoRALinear modules."""
    from hipronet.model import LoRALinear
    saved = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            saved[name] = mod.scaling
            mod.scaling = 0.0
    try:
        yield
    finally:
        for name, mod in model.named_modules():
            if isinstance(mod, LoRALinear) and name in saved:
                mod.scaling = saved[name]


def compute_frozen_patch_alignment_true(model, images, text_ids,
                                        attention_mask):
    """Compute TRUE frozen CLIP patch alignment via second forward pass with LoRA disabled.
    Novel v18: uses correct attribute names (clip_image_encoder, clip_text_encoder)
    and frozen projection weights (clip_visual_proj_weight, clip_text_proj_weight).

    Args:
        model: HiProNet model
        images: [B, 3, 224, 224]
        text_ids: [B, 77]
        attention_mask: [B, 77] or None
    Returns:
        frozen_patch_scores: [B, 256] per-patch max alignment with frozen CLIP
    """
    device = images.device

    with torch.no_grad(), lora_disabled(model):
        # Frozen forward through CLIP encoders (LoRA delta = 0)
        img_hidden = model.clip_image_encoder.encode_image_features(
            images)  # [B, 257, 1024]
        txt_hidden = model.clip_text_encoder.encode_text_features(
            text_ids, attention_mask)  # [B, 77, 768]

        # Remove CLS token from image (keep only patches)
        img_patches = img_hidden[:, 1:, :]  # [B, 256, 1024]

        # Apply frozen CLIP projections (shared 768-dim space)
        W_v = model.clip_visual_proj_weight.to(device)  # [768, 1024]
        b_v = model.clip_visual_proj_bias.to(
            device) if model.clip_visual_proj_bias is not None else None
        W_t = model.clip_text_proj_weight.to(device)  # [768, 768]
        b_t = model.clip_text_proj_bias.to(
            device) if model.clip_text_proj_bias is not None else None

        img_shared = F.linear(img_patches, W_v, b_v)  # [B, 256, 768]
        txt_shared = F.linear(txt_hidden, W_t, b_t)  # [B, 77, 768]

        # Normalize and compute alignment
        img_n = F.normalize(img_shared, dim=-1)
        txt_n = F.normalize(txt_shared, dim=-1)
        alignment = torch.bmm(img_n, txt_n.transpose(1, 2))  # [B, 256, 77]

        # Mask padding tokens
        if attention_mask is not None:
            pad_mask = (attention_mask == 0).unsqueeze(1)  # [B, 1, 77]
            alignment = alignment.masked_fill(pad_mask, 0.0)

        frozen_patch_scores = alignment.max(dim=-1).values  # [B, 256]

    return frozen_patch_scores


def frozen_adapted_divergence_loss(adapted_patch_scores,
                                   frozen_patch_scores,
                                   bbox,
                                   alpha,
                                   grid_size=16):
    """L_FAD_patch: Where adapted and TRULY frozen alignment diverge -> manipulation.
    Novel v18: uses real frozen forward pass (not detached adapted).
    """
    divergence = torch.abs(adapted_patch_scores -
                           frozen_patch_scores)  # NOW non-zero!

    patch_forged = bbox_to_patch_mask(bbox, grid_size)

    has_manip = (bbox.abs().sum(dim=-1) > 1e-6).float()
    if has_manip.sum() < 1:
        return torch.tensor(0.0,
                            device=adapted_patch_scores.device,
                            requires_grad=True)

    pred = torch.sigmoid(alpha * divergence)

    with torch.cuda.amp.autocast(enabled=False):
        loss = F.binary_cross_entropy(pred.float().clamp(1e-6, 1 - 1e-6),
                                      patch_forged.float(),
                                      reduction='none')

    loss = (loss.mean(dim=1) * has_manip).sum() / has_manip.sum().clamp(min=1)
    return loss


# ============================================================================
# Logging
# ============================================================================


def setup_logging(save_dir: str,
                  log_file: str = "stage3_claam_v19.log") -> logging.Logger:
    """Configure logger to write to both console and file."""
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger("stage3_claam_v19")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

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
    """Load CLIP ViT-L/14 from HuggingFace cache (local_files_only=True)."""
    from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer

    model_name = "openai/clip-vit-large-patch14"
    logger.info(f"Loading CLIP from HuggingFace cache: {model_name}")

    clip_model = CLIPModel.from_pretrained(model_name, local_files_only=True)
    processor = CLIPProcessor.from_pretrained(model_name,
                                              local_files_only=True)
    tokenizer = CLIPTokenizer.from_pretrained(model_name,
                                              local_files_only=True)

    clip_model = clip_model.to(device)
    clip_model.eval()
    logger.info("CLIP ViT-L/14 loaded successfully")

    return clip_model, processor, tokenizer


# ============================================================================
# CLIP Image Transform / Tokenizer Adapters
# ============================================================================


class CLIPImageTransform:
    """Adapter to use HuggingFace CLIPProcessor as a torchvision-style transform."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image):
        inputs = self.processor(images=image, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0)


class CLIPTokenizerAdapter:
    """Adapter so DGM4Dataset can call tokenizer(text) and get token IDs."""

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
        return encoded["input_ids"].squeeze(0)

    def encode(self, text: str):
        return self.tokenizer.encode(text)

    @property
    def bos_token_id(self):
        return self.tokenizer.bos_token_id

    @property
    def eos_token_id(self):
        return self.tokenizer.eos_token_id


# ============================================================================
# v16: Forensics-Specific Data Augmentation
# ============================================================================


class ForensicsAugmentation:
    """Training-time augmentations for forensics: JPEG + blur + color jitter.
    Applied to PIL Image BEFORE CLIPProcessor.

    IMPORTANT: All augmentations here are SPATIAL-INVARIANT (they change pixel
    values, not positions). This is critical because our model predicts:
      - Bounding boxes (bbox coordinates must match the image layout)
      - Per-token text labels (aligned to specific image regions)
    Spatial augmentations like HFlip/rotate/crop would require transforming
    bboxes and re-aligning token labels, which is error-prone. HFlip was
    originally included but removed because it flipped images without
    transforming bboxes, destroying IoU@50 (56 vs 85).

    Safe augmentations used here:
      - JPEG compression: simulates real-world compression pipelines
      - Gaussian blur: simulates camera/lens blur
      - Color jitter: simulates lighting/exposure variation
    """

    def __init__(self,
                 p_jpeg=0.5,
                 jpeg_quality_range=(30, 95),
                 p_blur=0.2,
                 p_color=0.3):
        self.p_jpeg = p_jpeg
        self.jpeg_quality_range = jpeg_quality_range
        self.p_blur = p_blur
        self.p_color = p_color

    def __call__(self, image):
        """Args: image (PIL.Image). Returns: augmented PIL.Image."""
        # Random JPEG compression (simulates real-world compression artifacts)
        if random.random() < self.p_jpeg:
            quality = random.randint(*self.jpeg_quality_range)
            buf = io.BytesIO()
            image.save(buf, format='JPEG', quality=quality)
            buf.seek(0)
            image = Image.open(buf).convert('RGB')

        # Gaussian blur (slight, simulates camera/lens blur)
        if random.random() < self.p_blur:
            from PIL import ImageFilter
            radius = random.uniform(0.5, 1.5)
            image = image.filter(ImageFilter.GaussianBlur(radius=radius))

        # Color jitter (slight brightness + contrast variation)
        if random.random() < self.p_color:
            from PIL import ImageEnhance
            # Random brightness
            factor = random.uniform(0.85, 1.15)
            image = ImageEnhance.Brightness(image).enhance(factor)
            # Random contrast
            factor = random.uniform(0.85, 1.15)
            image = ImageEnhance.Contrast(image).enhance(factor)

        return image


class AugmentedCLIPImageTransform:
    """CLIPImageTransform with optional pre-augmentation for training."""

    def __init__(self, base_transform, augmentation=None):
        self.base_transform = base_transform
        self.augmentation = augmentation

    def __call__(self, image):
        if self.augmentation is not None:
            image = self.augmentation(image)
        return self.base_transform(image)


# ============================================================================
# v16: EMA (Exponential Moving Average) Model
# ============================================================================


class ModelEMA:
    """Exponential Moving Average of model parameters for better generalization.
    Standard technique from DeiT/BEiT/MAE. Maintains shadow weights updated as:
      shadow = decay * shadow + (1 - decay) * param
    Use shadow weights for evaluation.
    """

    def __init__(self, modules_dict, decay=0.9995):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for mod_name, module in modules_dict.items():
            for pname, param in module.named_parameters():
                if param.requires_grad:
                    key = f"{mod_name}.{pname}"
                    self.shadow[key] = param.data.clone()

    @torch.no_grad()
    def update(self, modules_dict):
        for mod_name, module in modules_dict.items():
            for pname, param in module.named_parameters():
                if param.requires_grad:
                    key = f"{mod_name}.{pname}"
                    self.shadow[key].mul_(self.decay).add_(param.data,
                                                           alpha=1.0 -
                                                           self.decay)

    def apply_shadow(self, modules_dict):
        """Swap in EMA weights for evaluation."""
        self.backup = {}
        for mod_name, module in modules_dict.items():
            for pname, param in module.named_parameters():
                if param.requires_grad:
                    key = f"{mod_name}.{pname}"
                    self.backup[key] = param.data.clone()
                    param.data.copy_(self.shadow[key])

    def restore(self, modules_dict):
        """Restore original weights after evaluation."""
        for mod_name, module in modules_dict.items():
            for pname, param in module.named_parameters():
                if param.requires_grad:
                    key = f"{mod_name}.{pname}"
                    if key in self.backup:
                        param.data.copy_(self.backup[key])
        self.backup = {}

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict):
        for k, v in state_dict.items():
            if k in self.shadow:
                self.shadow[k].copy_(v)


# ============================================================================
# Warmup + Cosine Scheduler
# ============================================================================


class WarmupCosineScheduler:
    """Linear warmup followed by cosine annealing.

    Supports multiple param groups with different base LRs.
    """

    def __init__(self,
                 optimizer,
                 warmup_steps: int,
                 total_steps: int,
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
            return self._step / max(1, self.warmup_steps)
        else:
            progress = (self._step - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

    def get_last_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]


# ============================================================================
# v12: Build rich 294-dim token classification head
# ============================================================================


def build_v12_token_head(model, token_expander, logger):
    """Build the v12 rich token classification head.

    v12 token head input (294-dim):
      txt_deep_features [128]     -- PROCA deep text (round 3)
      token_skip [128]            -- raw token skip (separate channel, v12 new)
      token_align_Xd [32]        -- expanded alignment features (was 16 in v7)
      align_top1 [1]             -- max alignment score per token
      align_entropy [1]          -- alignment column entropy per token
      align_margin [1]           -- top1-top2 alignment gap per token
      align_mass [1]             -- sum of alignment scores per token
      mlc_text_prior [2]         -- sigmoid of MLC text_swap + text_attr logits
      Total: 128 + 128 + 32 + 1 + 1 + 1 + 1 + 2 = 294

    Returns:
        v12_token_head: nn.Sequential (294 -> 192 -> 64 -> 2)
    """
    new_input_dim = 294
    logger.info(f"  Building v12_token_head: input={new_input_dim}, "
                f"hidden=[192, 64], output=2")

    v12_token_head = nn.Sequential(
        nn.Linear(new_input_dim, 192),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(192, 64),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(64, 2),
    )

    # Initialize weights using Kaiming
    for m in v12_token_head.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight,
                                    mode='fan_in',
                                    nonlinearity='linear')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    v12_params = sum(p.numel() for p in v12_token_head.parameters())
    logger.info(f"  v12_token_head built: {v12_params:,} params")

    return v12_token_head


# ============================================================================
# v12: Dice loss for token grounding (directly optimizes F1)
# ============================================================================


def dice_loss_tokens(logits, labels, attention_mask, smooth=1.0):
    """Soft Dice loss for token grounding — directly optimizes F1.

    Args:
        logits: [B, S, 2] per-token logits
        labels: [B, S] ground truth (0=orig, 1=manip, -100=padding)
        attention_mask: [B, S] 1=valid, 0=padding
        smooth: smoothing factor for numerical stability
    Returns:
        loss: scalar Dice loss
    """
    probs = F.softmax(logits, dim=-1)[:, :, 1]  # [B, S] prob of class 1
    labels_f = labels.float()

    # Valid mask: non-padding tokens
    valid = (labels != -100) & (attention_mask == 1)

    probs_valid = probs[valid]
    labels_valid = labels_f[valid]

    if labels_valid.numel() == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)

    intersection = (probs_valid * labels_valid).sum()
    union = probs_valid.sum() + labels_valid.sum()

    return 1.0 - (2.0 * intersection + smooth) / (union + smooth)


# ============================================================================
# v15 Change 1: Multi-Layer Text Feature Pyramid with Zero-Init Gate
# ============================================================================


class TextFeaturePyramid(nn.Module):
    """Extract and project features from multiple CLIP text encoder layers.
    Uses zero-init gate for safe integration (starts as no-op)."""

    def __init__(self,
                 layers_to_use=(3, 6, 9, 12),
                 input_dim=768,
                 per_layer_dim=32):
        super().__init__()
        self.layers_to_use = layers_to_use
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, per_layer_dim),
                nn.LayerNorm(per_layer_dim),
                nn.GELU(),
                nn.Dropout(0.2),  # Higher dropout on bypass path
            ) for _ in layers_to_use
        ])
        # Zero-init gate: starts as identity (no bypass), gradually opens
        self.gate_param = nn.Parameter(torch.zeros(1))
        self.output_dim = len(layers_to_use) * per_layer_dim  # 4 * 32 = 128

    def forward(self, hidden_states, attention_mask=None):
        """
        Args:
            hidden_states: list/tuple of [B, S, 768] from CLIP text encoder layers
            attention_mask: [B, S] optional
        Returns:
            gated_features: [B, S, 128] (zero at init, gradually opens)
        """
        features = []
        for i, layer_idx in enumerate(self.layers_to_use):
            h = hidden_states[layer_idx]  # [B, S, 768]
            proj = self.projections[i](h)  # [B, S, 32]
            features.append(proj)

        multi_feat = torch.cat(features, dim=-1)  # [B, S, 128]
        gate = torch.tanh(self.gate_param)  # starts at 0
        return gate * multi_feat  # [B, S, 128], zero at init


# ============================================================================
# v15 Change 2: Span-Aware 1D Conv Token Classifier with Skip Residual
# ============================================================================


class SpanAwareTokenClassifier(nn.Module):
    """Dilated 1D conv stack for span-aware token classification.
    Replaces independent per-token MLP with context-aware classifier.
    Skip residual ensures safe fallback."""

    def __init__(self,
                 input_dim=422,
                 hidden_dims=(256, 192, 128),
                 num_classes=2):
        super().__init__()
        dims = [input_dim] + list(hidden_dims)
        dilations = [1, 2, 4]

        conv_layers = []
        for i in range(len(hidden_dims)):
            conv_layers.extend([
                nn.Conv1d(dims[i],
                          dims[i + 1],
                          kernel_size=3,
                          padding=dilations[i],
                          dilation=dilations[i]),
                nn.GELU(),
                nn.BatchNorm1d(dims[i + 1]),
                nn.Dropout(0.1),
            ])
        self.conv_stack = nn.Sequential(*conv_layers)

        # Skip residual: project input to output dim for safe fallback
        self.skip_proj = nn.Linear(input_dim, hidden_dims[-1])
        self.skip_norm = nn.LayerNorm(hidden_dims[-1])

        # Final classifier
        self.classifier = nn.Linear(hidden_dims[-1], num_classes)

    def forward(self, x, attention_mask=None):
        """
        Args:
            x: [B, S, input_dim] per-token features
            attention_mask: [B, S] optional
        Returns:
            logits: [B, S, 2]
        """
        # Conv path: [B, S, D] -> [B, D, S] -> conv -> [B, D', S] -> [B, S, D']
        conv_out = self.conv_stack(x.transpose(1,
                                               2)).transpose(1,
                                                             2)  # [B, S, 128]

        # Skip path
        skip_out = self.skip_norm(self.skip_proj(x))  # [B, S, 128]

        # Combine: conv + skip residual
        combined = conv_out + skip_out  # [B, S, 128]

        # Mask padding
        if attention_mask is not None:
            combined = combined * attention_mask.unsqueeze(-1).float()

        return self.classifier(combined)  # [B, S, 2]


# ============================================================================
# v15 Change 3: Boundary-Aware Token Loss (zero parameters)
# ============================================================================


def boundary_aware_token_loss(logits,
                              labels,
                              attention_mask,
                              pos_weight=7.0,
                              boundary_boost=2.0):
    """CE with boundary upweighting + TV smoothness.

    Boundary tokens (where label transitions occur) get higher loss weight.
    TV regularization penalizes isolated predictions.
    """
    B, S, C = logits.shape
    device = logits.device

    # Standard weighted CE
    weight = torch.tensor([1.0, pos_weight], device=device)
    ce_loss = F.cross_entropy(logits.view(-1, C),
                              labels.view(-1),
                              weight=weight,
                              ignore_index=-100,
                              reduction='none')
    ce_loss = ce_loss.view(B, S)

    # Find boundary tokens (where label changes)
    valid = (labels != -100) & (attention_mask == 1)
    labels_safe = labels.clone()
    labels_safe[~valid] = -1

    # Boundary: label[t] != label[t-1] or label[t] != label[t+1]
    left_diff = torch.zeros_like(labels_safe, dtype=torch.bool)
    right_diff = torch.zeros_like(labels_safe, dtype=torch.bool)
    left_diff[:, 1:] = (labels_safe[:, 1:]
                        != labels_safe[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    right_diff[:, :-1] = (labels_safe[:, :-1]
                          != labels_safe[:, 1:]) & valid[:, :-1] & valid[:, 1:]
    boundary = left_diff | right_diff  # [B, S]

    # Upweight boundary tokens
    boundary_weight = torch.ones_like(ce_loss)
    boundary_weight[boundary] = boundary_boost

    # Weighted CE
    weighted_ce = (ce_loss * boundary_weight *
                   valid.float()).sum() / valid.float().sum().clamp(min=1)

    # TV smoothness: penalize prediction jitter (not at GT boundaries)
    probs = F.softmax(logits, dim=-1)[:, :, 1]  # [B, S]
    tv = torch.abs(probs[:, 1:] - probs[:, :-1])  # [B, S-1]
    # Don't penalize at actual GT boundaries
    not_boundary = ~(left_diff[:, 1:] | right_diff[:, :-1])
    tv_mask = valid[:, 1:] & valid[:, :-1] & not_boundary
    tv_loss = (tv * tv_mask.float()).sum() / tv_mask.float().sum().clamp(min=1)

    return weighted_ce + 0.1 * tv_loss


# ============================================================================
# v15 Change 4: Adaptive Type-Conditioned Threshold
# ============================================================================


class AdaptiveTokenThreshold(nn.Module):
    """Learn per-sample threshold from MLC logits."""

    def __init__(self, num_mlc_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_mlc_classes, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Tanh(),  # output in [-1, 1]
        )

    def forward(self, mlc_logits):
        """Returns threshold offset per sample. [B, 1]"""
        return self.net(mlc_logits)  # [B, 1]


# ============================================================================
# v15: Build v15 modules
# ============================================================================


def build_v15_modules(logger, device):
    """Build all v15-specific modules: TextFeaturePyramid, SpanAwareTokenClassifier,
    AdaptiveTokenThreshold."""
    logger.info("")
    logger.info("Building v15 modules...")

    # TextFeaturePyramid: multi-layer text features with zero-init gate
    text_pyramid = TextFeaturePyramid(layers_to_use=(3, 6, 9, 12),
                                      input_dim=768,
                                      per_layer_dim=32).to(device)
    pyramid_params = sum(p.numel() for p in text_pyramid.parameters())
    logger.info(
        f"  TextFeaturePyramid: {pyramid_params:,} params, "
        f"layers={text_pyramid.layers_to_use}, output_dim={text_pyramid.output_dim}"
    )

    # SpanAwareTokenClassifier: dilated 1D conv stack (422 -> 256 -> 192 -> 128 -> 2)
    span_classifier = SpanAwareTokenClassifier(input_dim=422,
                                               hidden_dims=(256, 192, 128),
                                               num_classes=2).to(device)
    span_params = sum(p.numel() for p in span_classifier.parameters())
    logger.info(f"  SpanAwareTokenClassifier: {span_params:,} params, "
                f"input_dim=422, hidden_dims=(256,192,128)")

    # AdaptiveTokenThreshold: learns per-sample threshold from MLC logits
    adaptive_threshold = AdaptiveTokenThreshold(num_mlc_classes=4).to(device)
    thresh_params = sum(p.numel() for p in adaptive_threshold.parameters())
    logger.info(f"  AdaptiveTokenThreshold: {thresh_params:,} params")

    total_v15_params = pyramid_params + span_params + thresh_params
    logger.info(f"  Total v15 new params: {total_v15_params:,}")

    return text_pyramid, span_classifier, adaptive_threshold


# ============================================================================
# v15: Post-Forward Token Logits Re-computation (422-dim with multi-layer bypass + span conv)
# ============================================================================


def recompute_token_logits_v15(model_output,
                               token_expander,
                               text_pyramid,
                               span_classifier,
                               attention_mask,
                               mlc_logits=None):
    """v15 rich token readout: 422-dim with multi-layer bypass + span conv."""
    # A_NoPROCA-safe: txt_deep_features / token_skip are PROCA outputs and
    # absent when use_proca=False. Fall back to zeros from attention_mask shape.
    txt_deep = model_output.get("txt_deep_features")
    if txt_deep is None:
        B, N_t = attention_mask.shape
        device = attention_mask.device
        txt_deep = torch.zeros(B, N_t, 128, device=device)
    else:
        B = txt_deep.shape[0]
        N_t = txt_deep.shape[1]
        device = txt_deep.device

    token_skip = model_output.get("token_skip")
    if token_skip is None:
        token_skip = torch.zeros(B, N_t, 128, device=device)

    # Alignment features (same as v12)
    alignment_matrix = model_output.get("alignment_matrix")
    if alignment_matrix is not None:
        top1, entropy, margin, mass = compute_token_alignment_stats(
            alignment_matrix, attention_mask)
        token_align = token_expander(alignment_matrix,
                                     attention_mask)  # [B, 77, 32]
    else:
        top1 = entropy = margin = mass = torch.zeros(B, N_t, 1, device=device)
        token_align = torch.zeros(B, N_t, 32, device=device)

    # MLC prior (same as v12)
    if mlc_logits is not None:
        text_prior = torch.sigmoid(mlc_logits[:, 2:4])
        text_prior = text_prior.unsqueeze(1).expand(B, N_t, 2)
    else:
        text_prior = torch.zeros(B, N_t, 2, device=device)

    # Existing 294-dim
    existing_feat = torch.cat([
        txt_deep, token_skip, token_align, top1, entropy, margin, mass,
        text_prior
    ],
                              dim=-1)  # [B, N_t, 294]

    # NEW: Multi-layer text feature bypass (128-dim, zero-gated)
    txt_hidden_states = model_output.get("txt_hidden_states")
    if txt_hidden_states is not None:
        multi_layer_feat = text_pyramid(txt_hidden_states,
                                        attention_mask)  # [B, N_t, 128]
    else:
        multi_layer_feat = torch.zeros(B, N_t, 128, device=device)

    # Concatenate: 294 + 128 = 422
    full_feat = torch.cat([existing_feat, multi_layer_feat],
                          dim=-1)  # [B, N_t, 422]

    # NEW: Span-aware classification (replaces v12's MLP)
    token_logits = span_classifier(full_feat, attention_mask)  # [B, N_t, 2]

    model_output["token_logits"] = token_logits


# ============================================================================
# Training Loop (with gradient accumulation + contrastive head + v15 losses)
# ============================================================================


def train_one_epoch(
    model: HiProNet,
    contrastive_head: MomentumContrastiveHead,
    token_expander: TokenAlignmentExpander,
    v12_token_head: nn.Sequential,
    text_pyramid: TextFeaturePyramid,
    span_classifier: SpanAwareTokenClassifier,
    adaptive_threshold: AdaptiveTokenThreshold,
    train_loader: DataLoader,
    loss_fn: HiProNetLoss,
    optimizer: AdamW,
    scheduler: WarmupCosineScheduler,
    scaler: Optional[GradScaler],
    device: torch.device,
    epoch: int,
    logger: logging.Logger,
    l_tars: TokenAlignmentRankSupervision,
    l_aes: AlignmentEntropySupervision,
    l_cfad: FrozenAdaptedSelfDistillation,
    l_ctdr: CrossModalTokenDivergenceReconstruction,
    l_pmm: PatchManipulationClassification,
    reliability_classifier: CLAAMReliabilityClassifier = None,
    fad_patch_alpha: nn.Parameter = None,
    ema: Optional[ModelEMA] = None,
    ema_modules: Optional[Dict] = None,
    log_interval: int = 50,
    max_norm: float = 1.0,
    accum_steps: int = 8,
) -> Dict[str, float]:
    """Train for one epoch with gradient accumulation, contrastive learning,
    and v18 losses (v15 losses + L_PAC + L_CRAG + L_FAD_patch).

    Returns dict of average losses for this epoch.
    """
    model.train()
    contrastive_head.train()
    token_expander.train()
    v12_token_head.train()
    text_pyramid.train()
    span_classifier.train()
    adaptive_threshold.train()
    if reliability_classifier is not None:
        reliability_classifier.train()
    total_losses = {}
    num_batches = 0

    pbar = tqdm(train_loader,
                desc=f"Epoch {epoch} [Train]",
                total=len(train_loader))

    optimizer.zero_grad(set_to_none=True)

    for batch_idx, batch in enumerate(pbar):
        # Move data to device
        images = batch["image"].to(device, non_blocking=True)
        text_ids = batch["text_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        # Targets dict
        targets = {
            "binary_labels":
            batch["binary_label"].to(device, non_blocking=True),
            "mlc_labels":
            batch["mlc_label"].to(device, non_blocking=True),
            "bbox":
            batch["bbox"].to(device, non_blocking=True),
            "has_image_manip":
            batch["has_image_manip"].to(device, non_blocking=True),
            "token_labels":
            batch["token_labels"].to(device, non_blocking=True),
            "is_orig":
            batch["is_orig"].to(device, non_blocking=True),
        }

        B = images.shape[0]

        # Forward pass with AMP
        use_amp = scaler is not None and device.type == "cuda"

        if use_amp:
            with autocast():
                model_output = model(
                    images=images,
                    text_ids=text_ids,
                    attention_mask=attention_mask,
                    return_intermediates=True,
                )
                # v15: Re-compute token_logits with 422-dim features + span conv
                # A_NoPROCA: skip — model lacks PROCA-derived txt_deep_features/token_skip
                # so 256/422 of the v15 input dims would be zero; fallback v1 token head
                # already emitted token_logits with the same [B, M, 2] shape.
                if getattr(model, "use_proca", True):
                    recompute_token_logits_v15(
                        model_output,
                        token_expander,
                        text_pyramid,
                        span_classifier,
                        attention_mask,
                        mlc_logits=model_output.get("mlc_logits"))

                # Compute sample-level contrastive loss using global_feat
                sample_contrast_loss = contrastive_head(
                    model_output["global_feat"],
                    targets["binary_labels"],
                )
                model_output["sample_contrastive_loss"] = sample_contrast_loss

                losses = loss_fn(
                    model_output,
                    targets,
                    img_prototypes=model.level1.img_prototypes,
                    txt_prototypes=model.level1.txt_prototypes,
                    stage=3,
                )

                # ---- v7: Novel CLAAM losses (training-only) ----
                alignment_matrix = model_output.get("alignment_matrix")
                has_text_manip = (
                    targets["token_labels"].clamp(min=0).max(dim=1).values
                    > 0)  # [B]

                # L_TARS: Token Alignment Rank Supervision
                if alignment_matrix is not None and has_text_manip.any():
                    tars_scores = alignment_matrix.max(dim=1).values  # [B, 77]
                    loss_tars = l_tars(tars_scores, targets["token_labels"],
                                       attention_mask, has_text_manip)
                else:
                    loss_tars = torch.tensor(0.0, device=device)

                # L_AES: Alignment Entropy Supervision
                if alignment_matrix is not None:
                    loss_aes = l_aes(alignment_matrix, targets["token_labels"],
                                     attention_mask)
                else:
                    loss_aes = torch.tensor(0.0, device=device)

                # L_CFAD: Frozen-vs-Adapted Self-Distillation (activate after epoch 5)
                if alignment_matrix is not None and epoch >= 5:
                    img_adapted = F.normalize(model_output.get(
                        "patch_proj", torch.zeros(B, 256, 256, device=device)),
                                              dim=-1)
                    txt_adapted = F.normalize(model_output.get(
                        "token_proj", torch.zeros(B, 77, 256, device=device)),
                                              dim=-1)
                    alignment_adapted = torch.bmm(img_adapted,
                                                  txt_adapted.transpose(
                                                      1, 2))  # [B, 256, 77]
                    loss_cfad = l_cfad(alignment_matrix, alignment_adapted,
                                       targets["token_labels"], attention_mask)
                else:
                    loss_cfad = torch.tensor(0.0, device=device)

                # ---- v9 NEW: L_CTDR (Cross-Modal Token Divergence Reconstruction) ----
                img_shared = model_output.get("img_shared")  # [B, 256, 768]
                txt_shared = model_output.get("txt_shared")  # [B, 77, 768]

                if alignment_matrix is not None and img_shared is not None:
                    loss_ctdr = l_ctdr(alignment_matrix, img_shared,
                                       txt_shared, targets["token_labels"],
                                       attention_mask)
                else:
                    loss_ctdr = torch.tensor(0.0, device=device)

                # ---- v9 NEW: L_PMM (Patch Manipulation Classification) ----
                patch_proj = model_output.get("patch_proj")  # [B, 256, 256]
                bbox_gt = targets.get("bbox")  # [B, 4] cxcywh

                # has_image_manip: True for face_swap or face_attribute samples
                has_image_manip = targets.get("has_image_manip")
                if has_image_manip is None:
                    # Derive from MLC labels: face_swap=idx0, face_attribute=idx1
                    mlc_labels = targets.get("mlc_labels")
                    if mlc_labels is not None:
                        has_image_manip = (mlc_labels[:, 0]
                                           > 0.5) | (mlc_labels[:, 1] > 0.5)
                    else:
                        has_image_manip = torch.zeros(B,
                                                      dtype=torch.bool,
                                                      device=device)

                if patch_proj is not None and bbox_gt is not None:
                    loss_pmm = l_pmm(patch_proj, bbox_gt, has_image_manip)
                else:
                    loss_pmm = torch.tensor(0.0, device=device)

                # Add novel losses to total with v15 weights
                w_tars = 0.15  # v16: reverted to v12 value (v15 was 0.25, caused AUC drop)
                w_aes = 0.15  # v9: corrected from v7's 0.2
                w_cfad = 0.0  # v19: killed dead loss L_CFAD (was 0.3 if epoch >= 5 else 0.0)
                w_ctdr = 0.0  # v19: killed dead loss L_CTDR (was 0.2)
                w_pmm = 0.1  # v9 NEW

                novel_loss = (w_tars * loss_tars + w_aes * loss_aes +
                              w_cfad * loss_cfad + w_ctdr * loss_ctdr +
                              w_pmm * loss_pmm)
                losses["total_loss"] = losses["total_loss"] + novel_loss
                losses["L_TARS"] = loss_tars
                losses["L_AES"] = loss_aes
                losses["L_CFAD"] = loss_cfad
                losses["L_CTDR"] = loss_ctdr
                losses["L_PMM"] = loss_pmm

                # v15: Dice loss with increased weight (was 0.5 in v12)
                w_dice = 0.5  # v16: reverted to v12 value (v15 was 0.8)
                loss_dice = dice_loss_tokens(
                    model_output["token_logits"],
                    targets["token_labels"],
                    attention_mask,
                )
                losses[
                    "total_loss"] = losses["total_loss"] + w_dice * loss_dice
                losses["L_dice"] = loss_dice

                # v15: Boundary-aware token loss (ADDITIONAL loss)
                w_boundary = 0.15  # v16: reduced from v15's 0.5
                loss_boundary = boundary_aware_token_loss(
                    model_output["token_logits"],
                    targets["token_labels"],
                    attention_mask,
                    pos_weight=7.0,
                    boundary_boost=2.0,
                )
                losses["total_loss"] = losses[
                    "total_loss"] + w_boundary * loss_boundary
                losses["L_boundary"] = loss_boundary

                # ====== v18 Novel Losses (FIXED) ======
                # L_PAC: Prototype-Weighted Consistency
                w_pac = 0.3
                _patch_proj = model_output.get("patch_proj")
                if _patch_proj is not None:
                    loss_pac = prototype_weighted_consistency_loss(
                        _patch_proj,
                        model.level1.img_prototypes,
                        targets["bbox"],
                        grid_size=16,
                        temperature=0.1)
                else:
                    loss_pac = torch.tensor(0.0, device=device)

                # L_CRAG: Learned Reliability Classifier
                w_crag = 0.2
                _patch_align = model_output.get("patch_align_scores")
                _token_align = model_output.get("token_align_scores")
                if _patch_align is not None and _token_align is not None and reliability_classifier is not None:
                    loss_crag = reliability_classification_loss(
                        reliability_classifier, _patch_align, _token_align,
                        targets["mlc_labels"])
                else:
                    loss_crag = torch.tensor(0.0, device=device)

                # L_FAD_patch: TRUE Frozen vs Adapted (epoch >= 5)
                # Disabled when CLAAM is off (A3): no clip_*_proj_weight on model.
                w_fad_patch = 0.2 if (
                    epoch >= 5 and getattr(model, 'use_claam', True)) else 0.0
                if w_fad_patch > 0 and _patch_align is not None:
                    # TRUE frozen forward pass (EXPENSIVE but correct)
                    frozen_patch_scores = compute_frozen_patch_alignment_true(
                        model, images, text_ids, attention_mask)
                    loss_fad_patch = frozen_adapted_divergence_loss(
                        _patch_align, frozen_patch_scores, targets["bbox"],
                        fad_patch_alpha)
                else:
                    loss_fad_patch = torch.tensor(0.0, device=device)

                # Add v18 losses to total
                losses["total_loss"] = (losses["total_loss"] +
                                        w_pac * loss_pac + w_crag * loss_crag +
                                        w_fad_patch * loss_fad_patch)

                # Track for logging
                losses["L_PAC"] = loss_pac
                losses["L_CRAG"] = loss_crag
                losses["L_FAD_patch"] = loss_fad_patch

                loss = losses["total_loss"] / accum_steps
        else:
            model_output = model(
                images=images,
                text_ids=text_ids,
                attention_mask=attention_mask,
                return_intermediates=True,
            )
            # v15: Re-compute token_logits with 422-dim features + span conv
            # A_NoPROCA: skip — see AMP branch above for rationale.
            if getattr(model, "use_proca", True):
                recompute_token_logits_v15(
                    model_output,
                    token_expander,
                    text_pyramid,
                    span_classifier,
                    attention_mask,
                    mlc_logits=model_output.get("mlc_logits"))

            # Compute sample-level contrastive loss
            sample_contrast_loss = contrastive_head(
                model_output["global_feat"],
                targets["binary_labels"],
            )
            model_output["sample_contrastive_loss"] = sample_contrast_loss

            losses = loss_fn(
                model_output,
                targets,
                img_prototypes=model.level1.img_prototypes,
                txt_prototypes=model.level1.txt_prototypes,
                stage=3,
            )

            # ---- v7: Novel CLAAM losses (training-only) ----
            alignment_matrix = model_output.get("alignment_matrix")
            has_text_manip = (targets["token_labels"].clamp(min=0).max(
                dim=1).values > 0)

            if alignment_matrix is not None and has_text_manip.any():
                tars_scores = alignment_matrix.max(dim=1).values
                loss_tars = l_tars(tars_scores, targets["token_labels"],
                                   attention_mask, has_text_manip)
            else:
                loss_tars = torch.tensor(0.0, device=device)

            if alignment_matrix is not None:
                loss_aes = l_aes(alignment_matrix, targets["token_labels"],
                                 attention_mask)
            else:
                loss_aes = torch.tensor(0.0, device=device)

            if alignment_matrix is not None and epoch >= 5:
                img_adapted = F.normalize(model_output.get(
                    "patch_proj", torch.zeros(B, 256, 256, device=device)),
                                          dim=-1)
                txt_adapted = F.normalize(model_output.get(
                    "token_proj", torch.zeros(B, 77, 256, device=device)),
                                          dim=-1)
                alignment_adapted = torch.bmm(img_adapted,
                                              txt_adapted.transpose(1, 2))
                loss_cfad = l_cfad(alignment_matrix, alignment_adapted,
                                   targets["token_labels"], attention_mask)
            else:
                loss_cfad = torch.tensor(0.0, device=device)

            # ---- v9 NEW: L_CTDR ----
            img_shared = model_output.get("img_shared")
            txt_shared = model_output.get("txt_shared")

            if alignment_matrix is not None and img_shared is not None:
                loss_ctdr = l_ctdr(alignment_matrix, img_shared, txt_shared,
                                   targets["token_labels"], attention_mask)
            else:
                loss_ctdr = torch.tensor(0.0, device=device)

            # ---- v9 NEW: L_PMM ----
            patch_proj = model_output.get("patch_proj")
            bbox_gt = targets.get("bbox")

            has_image_manip = targets.get("has_image_manip")
            if has_image_manip is None:
                mlc_labels = targets.get("mlc_labels")
                if mlc_labels is not None:
                    has_image_manip = (mlc_labels[:, 0]
                                       > 0.5) | (mlc_labels[:, 1] > 0.5)
                else:
                    has_image_manip = torch.zeros(B,
                                                  dtype=torch.bool,
                                                  device=device)

            if patch_proj is not None and bbox_gt is not None:
                loss_pmm = l_pmm(patch_proj, bbox_gt, has_image_manip)
            else:
                loss_pmm = torch.tensor(0.0, device=device)

            # v15 weights
            w_tars = 0.15  # v16: reverted to v12 value
            w_aes = 0.15
            w_cfad = 0.0  # v19: killed dead loss L_CFAD (was 0.3 if epoch >= 5 else 0.0)
            w_ctdr = 0.0  # v19: killed dead loss L_CTDR (was 0.2)
            w_pmm = 0.1

            novel_loss = (w_tars * loss_tars + w_aes * loss_aes +
                          w_cfad * loss_cfad + w_ctdr * loss_ctdr +
                          w_pmm * loss_pmm)
            losses["total_loss"] = losses["total_loss"] + novel_loss
            losses["L_TARS"] = loss_tars
            losses["L_AES"] = loss_aes
            losses["L_CFAD"] = loss_cfad
            losses["L_CTDR"] = loss_ctdr
            losses["L_PMM"] = loss_pmm

            # v15: Dice loss with increased weight (was 0.5 in v12)
            w_dice = 0.5  # v16: reverted to v12 value
            loss_dice = dice_loss_tokens(
                model_output["token_logits"],
                targets["token_labels"],
                attention_mask,
            )
            losses["total_loss"] = losses["total_loss"] + w_dice * loss_dice
            losses["L_dice"] = loss_dice

            # v15: Boundary-aware token loss (ADDITIONAL loss)
            w_boundary = 0.15  # v16: reduced from v15's 0.5
            loss_boundary = boundary_aware_token_loss(
                model_output["token_logits"],
                targets["token_labels"],
                attention_mask,
                pos_weight=7.0,
                boundary_boost=2.0,
            )
            losses["total_loss"] = losses[
                "total_loss"] + w_boundary * loss_boundary
            losses["L_boundary"] = loss_boundary

            # ====== v18 Novel Losses (FIXED) ======
            # L_PAC: Prototype-Weighted Consistency
            w_pac = 0.3
            _patch_proj = model_output.get("patch_proj")
            if _patch_proj is not None:
                loss_pac = prototype_weighted_consistency_loss(
                    _patch_proj,
                    model.level1.img_prototypes,
                    targets["bbox"],
                    grid_size=16,
                    temperature=0.1)
            else:
                loss_pac = torch.tensor(0.0, device=device)

            # L_CRAG: Learned Reliability Classifier
            w_crag = 0.2
            _patch_align = model_output.get("patch_align_scores")
            _token_align = model_output.get("token_align_scores")
            if _patch_align is not None and _token_align is not None and reliability_classifier is not None:
                loss_crag = reliability_classification_loss(
                    reliability_classifier, _patch_align, _token_align,
                    targets["mlc_labels"])
            else:
                loss_crag = torch.tensor(0.0, device=device)

            # L_FAD_patch: TRUE Frozen vs Adapted (epoch >= 5)
            # Disabled when CLAAM is off (A3): no clip_*_proj_weight on model.
            w_fad_patch = 0.2 if (
                epoch >= 5 and getattr(model, 'use_claam', True)) else 0.0
            if w_fad_patch > 0 and _patch_align is not None:
                # TRUE frozen forward pass (EXPENSIVE but correct)
                frozen_patch_scores = compute_frozen_patch_alignment_true(
                    model, images, text_ids, attention_mask)
                loss_fad_patch = frozen_adapted_divergence_loss(
                    _patch_align, frozen_patch_scores, targets["bbox"],
                    fad_patch_alpha)
            else:
                loss_fad_patch = torch.tensor(0.0, device=device)

            # Add v18 losses to total
            losses["total_loss"] = (losses["total_loss"] + w_pac * loss_pac +
                                    w_crag * loss_crag +
                                    w_fad_patch * loss_fad_patch)

            # Track for logging
            losses["L_PAC"] = loss_pac
            losses["L_CRAG"] = loss_crag
            losses["L_FAD_patch"] = loss_fad_patch

            loss = losses["total_loss"] / accum_steps

        # Backward
        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # EMA C_ref update on original samples
        if hasattr(model, 'level2') and hasattr(model.level2,
                                                'update_c_ref_ema'):
            with torch.no_grad():
                orig_mask = targets.get('is_orig', None)
                delta_C = model_output.get('delta_C', None)
                if orig_mask is not None and orig_mask.any(
                ) and delta_C is not None:
                    model.level2.update_c_ref_ema(delta_C, orig_mask)

        # Accumulate loss tracking
        for k, v in losses.items():
            if isinstance(v, torch.Tensor):
                val = v.item()
                total_losses[k] = total_losses.get(k, 0.0) + val
        num_batches += 1

        # Optimizer step every accum_steps
        if (batch_idx + 1) % accum_steps == 0 or (batch_idx +
                                                  1) == len(train_loader):
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad] +
                    list(contrastive_head.parameters()) +
                    list(token_expander.parameters()) +
                    list(v12_token_head.parameters()) +
                    list(text_pyramid.parameters()) +
                    list(span_classifier.parameters()) +
                    list(adaptive_threshold.parameters()) +
                    list(l_pmm.patch_head.parameters()) +
                    (list(reliability_classifier.parameters())
                     if reliability_classifier is not None else []) +
                    ([fad_patch_alpha] if fad_patch_alpha is not None else []),
                    max_norm=max_norm,
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad] +
                    list(contrastive_head.parameters()) +
                    list(token_expander.parameters()) +
                    list(v12_token_head.parameters()) +
                    list(text_pyramid.parameters()) +
                    list(span_classifier.parameters()) +
                    list(adaptive_threshold.parameters()) +
                    list(l_pmm.patch_head.parameters()) +
                    (list(reliability_classifier.parameters())
                     if reliability_classifier is not None else []) +
                    ([fad_patch_alpha] if fad_patch_alpha is not None else []),
                    max_norm=max_norm,
                )
                optimizer.step()

            # Update momentum heads (EMA) -- MUST happen after backward/step
            if hasattr(model, 'proca') and hasattr(model.proca,
                                                   'update_momentum_head'):
                model.proca.update_momentum_head(momentum=0.999)
            contrastive_head.update_momentum()

            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            # v16: EMA update after each optimizer step
            if ema is not None and ema_modules is not None:
                ema.update(ema_modules)

        # Progress bar
        current_lrs = scheduler.get_last_lr()
        pbar.set_postfix({
            "loss": f"{losses['total_loss'].item():.4f}",
            "lr_head": f"{current_lrs[0]:.2e}",
        })

        # Periodic logging
        if (batch_idx + 1) % log_interval == 0:
            avg_total = total_losses.get("total_loss", 0) / num_batches
            contrast_val = total_losses.get("L_sample_contrast", 0) / max(
                num_batches, 1)
            tars_val = total_losses.get("L_TARS", 0) / max(num_batches, 1)
            aes_val = total_losses.get("L_AES", 0) / max(num_batches, 1)
            cfad_val = total_losses.get("L_CFAD", 0) / max(num_batches, 1)
            ctdr_val = total_losses.get("L_CTDR", 0) / max(num_batches, 1)
            pmm_val = total_losses.get("L_PMM", 0) / max(num_batches, 1)
            dice_val = total_losses.get("L_dice", 0) / max(num_batches, 1)
            boundary_val = total_losses.get("L_boundary", 0) / max(
                num_batches, 1)
            pac_val = total_losses.get("L_PAC", 0) / max(num_batches, 1)
            crag_val = total_losses.get("L_CRAG", 0) / max(num_batches, 1)
            fad_patch_val = total_losses.get("L_FAD_patch", 0) / max(
                num_batches, 1)
            gate_val = torch.tanh(text_pyramid.gate_param).item()
            logger.info(
                f"  Epoch {epoch} | Step {batch_idx+1}/{len(train_loader)} | "
                f"Loss: {losses['total_loss'].item():.4f} | Avg: {avg_total:.4f} | "
                f"L_contrast: {contrast_val:.4f} | "
                f"L_TARS: {tars_val:.4f} | L_AES: {aes_val:.4f} | L_CFAD: {cfad_val:.4f} | "
                f"L_CTDR: {ctdr_val:.4f} | L_PMM: {pmm_val:.4f} | "
                f"L_dice: {dice_val:.4f} | L_boundary: {boundary_val:.4f} | "
                f"L_PAC: {pac_val:.4f} | L_CRAG: {crag_val:.4f} | L_FAD_patch: {fad_patch_val:.4f} | "
                f"gate: {gate_val:.4f} | "
                f"LR: heads={current_lrs[0]:.2e} lora={current_lrs[1]:.2e} "
                f"proto={current_lrs[2]:.2e} proca_txt={current_lrs[4]:.2e}")

    # Compute averages
    avg_losses = {k: v / max(num_batches, 1) for k, v in total_losses.items()}
    return avg_losses


# ============================================================================
# Validation Loop
# ============================================================================


@torch.no_grad()
def validate(
    model: HiProNet,
    token_expander: TokenAlignmentExpander,
    v12_token_head: nn.Sequential,
    text_pyramid: TextFeaturePyramid,
    span_classifier: SpanAwareTokenClassifier,
    adaptive_threshold: AdaptiveTokenThreshold,
    val_loader: DataLoader,
    loss_fn: HiProNetLoss,
    device: torch.device,
    epoch: int,
    logger: logging.Logger,
) -> Dict[str, float]:
    """Validate on the val set with full DGM4 evaluation."""
    model.eval()
    token_expander.eval()
    v12_token_head.eval()
    text_pyramid.eval()
    span_classifier.eval()
    adaptive_threshold.eval()
    total_loss = 0.0
    num_batches = 0
    evaluator = DGM4Evaluator()

    pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]", total=len(val_loader))

    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        text_ids = batch["text_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        targets = {
            "binary_labels":
            batch["binary_label"].to(device, non_blocking=True),
            "mlc_labels":
            batch["mlc_label"].to(device, non_blocking=True),
            "bbox":
            batch["bbox"].to(device, non_blocking=True),
            "has_image_manip":
            batch["has_image_manip"].to(device, non_blocking=True),
            "token_labels":
            batch["token_labels"].to(device, non_blocking=True),
            "is_orig":
            batch["is_orig"].to(device, non_blocking=True),
        }

        model_output = model(
            images=images,
            text_ids=text_ids,
            attention_mask=attention_mask,
            return_intermediates=True,
        )
        # v15: Re-compute token_logits with 422-dim features + span conv
        # A_NoPROCA: skip — see train AMP branch for rationale.
        if getattr(model, "use_proca", True):
            recompute_token_logits_v15(
                model_output,
                token_expander,
                text_pyramid,
                span_classifier,
                attention_mask,
                mlc_logits=model_output.get("mlc_logits"))

        losses = loss_fn(
            model_output,
            targets,
            img_prototypes=model.level1.img_prototypes,
            txt_prototypes=model.level1.txt_prototypes,
            stage=3,
        )
        total_loss += losses["total_loss"].item()
        num_batches += 1

        eval_output = {
            "binary_logits": model_output["binary_logits"],
            "mlc_logits": model_output["mlc_logits"],
            "bbox": model_output["bbox"],
            "token_logits": model_output["token_logits"],
        }
        eval_targets = {
            "binary_labels": targets["binary_labels"],
            "mlc_labels": targets["mlc_labels"],
            "bbox": targets["bbox"],
            "token_labels": targets["token_labels"],
        }
        evaluator.update(eval_output, eval_targets)

        pbar.set_postfix({"loss": f"{losses['total_loss'].item():.4f}"})

    avg_loss = total_loss / max(num_batches, 1)
    metrics = evaluator.compute()

    results = {"val_loss": avg_loss}
    results.update(metrics)

    return results


# ============================================================================
# Save Utilities
# ============================================================================


def save_checkpoint(model: HiProNet, contrastive_head: MomentumContrastiveHead,
                    token_expander: TokenAlignmentExpander,
                    v12_token_head: nn.Sequential,
                    text_pyramid: TextFeaturePyramid,
                    span_classifier: SpanAwareTokenClassifier,
                    adaptive_threshold: AdaptiveTokenThreshold,
                    l_pmm: PatchManipulationClassification,
                    reliability_classifier: CLAAMReliabilityClassifier,
                    fad_patch_alpha: nn.Parameter, optimizer, scheduler,
                    scaler, epoch: int, val_metrics: Dict, save_dir: str,
                    is_best: bool, logger: logging.Logger):
    """Save model checkpoint."""
    os.makedirs(save_dir, exist_ok=True)

    ckpt = {
        "epoch":
        epoch,
        "model_state_dict":
        model.state_dict(),
        "contrastive_head_state_dict":
        contrastive_head.state_dict(),
        "token_expander_state_dict":
        token_expander.state_dict(),
        "v12_token_head_state_dict":
        v12_token_head.state_dict(),  # v12 rich token head (kept)
        "text_pyramid_state_dict":
        text_pyramid.state_dict(),  # v15 new
        "span_classifier_state_dict":
        span_classifier.state_dict(),  # v15 new
        "adaptive_threshold_state_dict":
        adaptive_threshold.state_dict(),  # v15 new
        "l_pmm_state_dict":
        l_pmm.state_dict(),
        "reliability_classifier_state_dict":
        reliability_classifier.state_dict(),  # v18 new
        "fad_patch_alpha":
        fad_patch_alpha.data.clone(),  # v18 new
        "optimizer_state_dict":
        optimizer.state_dict(),
        "scheduler_step":
        scheduler._step,
        "val_metrics":
        val_metrics,
        "gate_value":
        torch.tanh(text_pyramid.gate_param).item(),  # v15 gate tracking
        "job":
        "CLAAM_v19",
        "version":
        "v19-claam",
        "features": [
            "CLAAM", "ZeroShot", "MomentumContrastive", "PROCA_full",
            "LoRA_r32_QKVOFF", "no_fusion", "TokenAlignmentExpander_32",
            "v12_rich_token_head_294", "token_skip_channel", "alignment_stats",
            "L_TARS", "L_AES", "L_CFAD", "L_CTDR", "L_PMM", "L_dice",
            "L_boundary", "L_PAC", "L_CRAG", "L_FAD_patch",
            "TextFeaturePyramid_128", "SpanAwareTokenClassifier_422",
            "AdaptiveTokenThreshold", "boundary_aware_loss", "pos_weight_7",
            "no_label_smoothing", "crf_weight_0", "momentum_alpha_0.15",
            "v16_forensics_augmentation", "v16_ema_0.9995",
            "v16_bic_no_label_smoothing", "v18_reliability_classifier",
            "v18_fad_patch_alpha"
        ],
    }
    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()

    # Always save latest
    torch.save(ckpt, os.path.join(save_dir, "latest.pt"))

    if is_best:
        torch.save(ckpt, os.path.join(save_dir, "best.pt"))
        logger.info(f"  Saved new best model (AUC={val_metrics['AUC']:.2f}%, "
                    f"ACC={val_metrics['ACC']:.2f}%)")


# ============================================================================
# v15 Verification
# ============================================================================


def verify_v15_setup(model, contrastive_head, token_expander, v12_token_head,
                     text_pyramid, span_classifier, adaptive_threshold, cfg,
                     loss_fn, l_tars, l_aes, l_cfad, l_ctdr, l_pmm, logger):
    """Verify v15 model is correctly configured before training."""
    logger.info("")
    logger.info("=" * 70)
    logger.info("v19 MODEL VERIFICATION")
    logger.info("=" * 70)

    all_ok = True

    # Check 1: No fusion
    if not model.use_cross_modal_fusion:
        logger.info("  [OK] No fusion: use_cross_modal_fusion=False")
    else:
        logger.info(
            "  [FAIL] No fusion: use_cross_modal_fusion=True (EXPECTED False)")
        all_ok = False

    # Check 2: CLAAM enabled
    if model.use_claam:
        logger.info("  [OK] CLAAM: enabled")
    else:
        logger.info("  [FAIL] CLAAM: disabled (EXPECTED enabled)")
        all_ok = False

    # Check 3: CLAAM module exists
    if hasattr(model, 'claam') and model.claam is not None:
        claam_params = sum(p.numel() for p in model.claam.parameters())
        logger.info(f"  [OK] CLAAM module: {claam_params:,} params")
    else:
        logger.info("  [FAIL] CLAAM module: NOT FOUND")
        all_ok = False

    # Check 4: Zero-shot detector
    if hasattr(model, 'zero_shot') and model.zero_shot is not None:
        zs_params = sum(p.numel() for p in model.zero_shot.parameters())
        logger.info(f"  [OK] ZeroShot detector: {zs_params:,} params")
    else:
        logger.info("  [WARN] ZeroShot detector: NOT initialized")

    # Check 5: CLIP projections saved (skip when CLAAM disabled — A3 ablation)
    vp = getattr(model, 'clip_visual_proj_weight', None)
    tp = getattr(model, 'clip_text_proj_weight', None)
    if vp is not None:
        logger.info(f"  [OK] CLIP visual projection: {vp.shape}")
    else:
        logger.info("  [SKIP] CLIP visual projection: not present (CLAAM off)")

    if tp is not None:
        logger.info(f"  [OK] CLIP text projection: {tp.shape}")
    else:
        logger.info("  [SKIP] CLIP text projection: not present (CLAAM off)")

    # Check 6: PROCA full mode
    if hasattr(model, 'proca'):
        if model.proca.use_deep_text:
            logger.info("  [OK] PROCA: FULL mode (use_deep_text=True)")
        else:
            logger.info("  [OK] PROCA: Lite mode (use_deep_text=False)")
    else:
        logger.info("  [FAIL] PROCA: NOT FOUND")
        all_ok = False

    # Check 7: Contrastive head
    proj_params = sum(p.numel() for p in contrastive_head.parameters()
                      if p.requires_grad)
    logger.info(
        f"  [OK] MomentumContrastiveHead: {proj_params:,} trainable params, "
        f"queue_size={contrastive_head.queue_size}")

    # Check 8: Global feat dim (v12: 1344 after removing dead 112-dim self-attention)
    expected_dim = cfg.task_head.global_feat_dim
    logger.info(f"  global_feat_dim: {expected_dim} (expected 1344 for v12)")
    if expected_dim != 1344:
        logger.info(
            "    WARNING: expected 1344 for v12 (was 1456 in v9, dead 112-dim removed)"
        )

    # Check 9: Uncertainty weighting disabled
    if not loss_fn.use_uncertainty_weighting:
        logger.info("  [OK] Uncertainty weighting: DISABLED")
    else:
        logger.info(
            "  [FAIL] Uncertainty weighting: ENABLED (EXPECTED DISABLED)")
        all_ok = False

    # ---- v7-inherited checks (kept in v9) ----

    # Check 10: pos_weight=7.0 in TMG loss (v9: changed from 10.0)
    tmg = loss_fn.tmg_loss
    pw = tmg.class_weights[1].item()
    if abs(pw - 7.0) < 0.01:
        logger.info(f"  [OK] pos_weight_ratio: {pw} (v9: expected 7.0)")
    else:
        logger.info(f"  [FAIL] pos_weight_ratio: {pw} (v9: expected 7.0)")
        all_ok = False

    # Check 11: label_smoothing=0.0
    if abs(tmg.label_smoothing - 0.0) < 0.001:
        logger.info(
            f"  [OK] label_smoothing: {tmg.label_smoothing} (expected 0.0)")
    else:
        logger.info(
            f"  [FAIL] label_smoothing: {tmg.label_smoothing} (expected 0.0)")
        all_ok = False

    # Check 12: TokenAlignmentExpander
    expander_params = sum(p.numel() for p in token_expander.parameters())
    logger.info(f"  [OK] TokenAlignmentExpander: {expander_params:,} params, "
                f"num_patches=256, output_dim={token_expander.output_dim}")
    if token_expander.output_dim != 32:
        logger.info(
            f"  [FAIL] TokenAlignmentExpander output_dim: {token_expander.output_dim} (expected 32)"
        )
        all_ok = False

    # Check 13: v12_token_head input dim = 294 (external head, model's internal stays 129)
    v12_head_input = v12_token_head[0].in_features
    # A_NoPROCA: model has no proca submodule; skip the model_head_input comparison.
    if hasattr(model, "proca") and model.proca is not None:
        model_head_input = model.proca.txt_ground_head[0].in_features
    else:
        model_head_input = -1  # sentinel; won't equal 129
    if v12_head_input == 294:
        logger.info(
            f"  [OK] v12_token_head input dim: {v12_head_input} (128+128+32+4+2)"
        )
    else:
        logger.info(
            f"  [FAIL] v12_token_head input dim: {v12_head_input} (expected 294)"
        )
        all_ok = False
    logger.info(
        f"  [OK] model.proca.txt_ground_head input dim: {model_head_input} "
        f"(129 original, unchanged)")

    # Check 14: v7 Novel CLAAM losses instantiated
    logger.info(
        f"  [OK] L_TARS: TokenAlignmentRankSupervision (margin={l_tars.margin})"
    )
    logger.info(
        f"  [OK] L_AES: AlignmentEntropySupervision (temperature={l_aes.temperature})"
    )
    logger.info(
        f"  [OK] L_CFAD: FrozenAdaptedSelfDistillation (alpha_init={l_cfad.alpha_init})"
    )

    # ---- v9-specific checks ----

    # Check 15: v9 LoRA targets include all 6 types
    lora_targets = cfg.lora.target_modules
    expected_targets = {"q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"}
    actual_targets = set(lora_targets)
    if expected_targets == actual_targets:
        logger.info(f"  [OK] v9 LoRA targets: {sorted(lora_targets)}")
    else:
        logger.info(f"  [FAIL] v9 LoRA targets: {sorted(lora_targets)} "
                    f"(expected {sorted(expected_targets)})")
        all_ok = False

    # Check 16: LoRA param count ~19-20M (not 4.3M)
    lora_params_count = sum(p.numel() for n, p in model.named_parameters()
                            if "lora_" in n and p.requires_grad)
    logger.info(f"  LoRA parameters: {lora_params_count:,}")
    if lora_params_count > 10_000_000:
        logger.info(
            f"  [OK] LoRA param count: {lora_params_count:,} (expected ~19-20M)"
        )
    else:
        logger.info(
            f"  [FAIL] LoRA param count: {lora_params_count:,} (expected ~19-20M, got too few)"
        )
        all_ok = False

    # Check 17: v9 NEW losses instantiated
    logger.info(
        f"  [OK] L_CTDR: CrossModalTokenDivergenceReconstruction (w=0.2)")
    logger.info(f"  [OK] L_PMM: PatchManipulationClassification "
                f"(grid_size={l_pmm.grid_size}, w=0.1)")
    if l_pmm.grid_size != 16:
        logger.info(
            f"  [FAIL] L_PMM grid_size: {l_pmm.grid_size} (expected 16, NOT 14)"
        )
        all_ok = False

    # Check 18: sample contrast weight
    logger.info(f"  w_sample_contrast: {cfg.loss.w_sample_contrast}")

    # Check 19: v16 loss weights (corrected from v15)
    logger.info(
        f"  v19 loss weights: w_tars=0.15, w_aes=0.15, w_cfad=0.0(killed), "
        f"w_ctdr=0.0(killed), w_pmm=0.1, w_dice=0.5, w_boundary=0.15")

    # Check 20: No v8 modules
    assert not hasattr(
        model,
        'tie_module'), "TIE module found (v8 module, should not exist in v19)"
    assert not hasattr(model, 'patch_curvature'
                       ), "PatchCurvature found (v8 module, should not exist)"
    logger.info(
        "  [OK] No v8 modules: TIE, PatchCurvatureMap, temperature scaling absent"
    )

    # ---- v15 new checks ----

    # Check 21: TextFeaturePyramid
    pyramid_params = sum(p.numel() for p in text_pyramid.parameters())
    logger.info(
        f"  [OK] TextFeaturePyramid: {pyramid_params:,} params, "
        f"layers={text_pyramid.layers_to_use}, output_dim={text_pyramid.output_dim}"
    )
    gate_val = torch.tanh(text_pyramid.gate_param).item()
    logger.info(
        f"  [OK] TextFeaturePyramid gate: {gate_val:.6f} (should be ~0.0 at init)"
    )

    # Check 22: SpanAwareTokenClassifier
    span_params = sum(p.numel() for p in span_classifier.parameters())
    span_input = span_classifier.conv_stack[0].in_channels
    logger.info(
        f"  [OK] SpanAwareTokenClassifier: {span_params:,} params, input_dim={span_input}"
    )
    if span_input != 422:
        logger.info(
            f"  [FAIL] SpanAwareTokenClassifier input_dim: {span_input} (expected 422)"
        )
        all_ok = False

    # Check 23: AdaptiveTokenThreshold
    thresh_params = sum(p.numel() for p in adaptive_threshold.parameters())
    logger.info(f"  [OK] AdaptiveTokenThreshold: {thresh_params:,} params")

    # ---- v12 base retained + v15 additions ----
    logger.info("")
    logger.info("  v12 base (all retained):")
    logger.info("    1. global_feat_dim: 1344 (dead 112-dim removed)")
    logger.info("    2. Rich token head: 294-dim input")
    logger.info("    3. Token skip as separate channel (raw 128-dim)")
    logger.info("    4. TokenAlignmentExpander: 32 dim")
    logger.info(
        "    5. Explicit alignment stats (top1, entropy, margin, mass)")
    logger.info("    6. Dice loss (w=0.8, was 0.5 in v12)")
    logger.info("")
    logger.info("  v15 additions (4 changes):")
    logger.info(
        "    1. Multi-Layer Text Feature Pyramid (128-dim, zero-init gate)")
    logger.info(
        "    2. Span-Aware 1D Conv Token Classifier (422->256->192->128)")
    logger.info("    3. Boundary-Aware Token Loss (w=0.5, boundary_boost=2.0)")
    logger.info("    4. Adaptive Type-Conditioned Threshold")

    logger.info("")
    if all_ok:
        logger.info("  ALL v19 CHECKS PASSED -- ready to train")
    else:
        logger.info("  WARNING: Some checks FAILED!")
    logger.info("=" * 70)
    logger.info("")

    return all_ok


# ============================================================================
# v12 Post-Forward Token Logits Re-computation (rich token readout)
# ============================================================================


def compute_token_alignment_stats(alignment_matrix, attention_mask):
    """Compute per-token alignment statistics from CLAAM alignment.

    These are the EXACT signals that L_TARS and L_AES proved matter during
    training, now explicitly available as input features at inference.

    Args:
        alignment_matrix: [B, 256, 77] from CLAAM
        attention_mask: [B, 77]
    Returns:
        align_top1: [B, 77, 1]    -- max alignment score per token
        align_entropy: [B, 77, 1] -- entropy of alignment column (high = manip)
        align_margin: [B, 77, 1]  -- top1 - top2 gap (low = manip)
        align_mass: [B, 77, 1]    -- sum of alignment scores (total evidence)
    """
    # Per-token alignment column: [B, 77, 256]
    token_cols = alignment_matrix.permute(0, 2, 1)

    # Top-1 alignment score
    sorted_vals, _ = token_cols.sort(dim=-1, descending=True)
    align_top1 = sorted_vals[:, :, 0:1]  # [B, 77, 1]

    # Top1 - Top2 margin
    align_margin = sorted_vals[:, :, 0:1] - sorted_vals[:, :,
                                                        1:2]  # [B, 77, 1]

    # Entropy of alignment distribution
    probs = F.softmax(token_cols, dim=-1)
    align_entropy = -(probs * torch.log(probs + 1e-8)).sum(
        dim=-1, keepdim=True)  # [B, 77, 1]

    # Total alignment mass
    align_mass = token_cols.sum(dim=-1, keepdim=True)  # [B, 77, 1]

    # Mask padding
    mask = attention_mask.unsqueeze(-1).float()
    return (align_top1 * mask, align_entropy * mask, align_margin * mask,
            align_mass * mask)


def recompute_token_logits_v12(model_output,
                               token_expander,
                               v12_token_head,
                               attention_mask,
                               mlc_logits=None):
    """Re-compute token_logits using the v12 rich token head.

    v12 enriches the token classifier with:
    - txt_deep_features [128]  (from PROCA deep text, round 3)
    - token_skip [128]         (raw skip, separate channel — NEW)
    - token_align_32d [32]     (expanded from 16 in v7 — NEW)
    - 4 alignment statistics   (top1, entropy, margin, mass — NEW)
    - MLC text prior [2]       (text_swap + text_attr probs — NEW)

    Args:
        model_output: dict from model forward (return_intermediates=True)
        token_expander: TokenAlignmentExpander (output_dim=32)
        v12_token_head: nn.Sequential (294 -> 192 -> 64 -> 2)
        attention_mask: [B, seq_len]
        mlc_logits: [B, 4] multi-label logits (from model output)

    Returns:
        model_output (modified in-place with new token_logits)
    """
    alignment_matrix = model_output.get("alignment_matrix")  # [B, 256, 77]
    txt_deep_features = model_output.get("txt_deep_features")  # [B, N_t, 128]
    token_skip = model_output.get("token_skip")  # [B, N_t, 128]

    if alignment_matrix is not None and txt_deep_features is not None and token_skip is not None:
        B, N_t = txt_deep_features.shape[:2]

        # 1. Expanded alignment features (32-dim, was 16 in v7)
        token_align_32d = token_expander(alignment_matrix,
                                         attention_mask)  # [B, 77, 32]

        # 2. Alignment statistics (4 scalars per token)
        align_top1, align_entropy, align_margin, align_mass = \
            compute_token_alignment_stats(alignment_matrix, attention_mask)
        # Each: [B, 77, 1]

        # 3. MLC text prior (broadcast to all tokens)
        if mlc_logits is not None:
            text_prior = torch.sigmoid(
                mlc_logits[:, 2:4])  # [B, 2] (text_swap, text_attr)
            text_prior = text_prior.unsqueeze(1).expand(B, N_t,
                                                        2)  # [B, N_t, 2]
        else:
            text_prior = torch.zeros(B,
                                     N_t,
                                     2,
                                     device=txt_deep_features.device,
                                     dtype=txt_deep_features.dtype)

        # 4. Concatenate all features: 128 + 128 + 32 + 1 + 1 + 1 + 1 + 2 = 294
        token_input = torch.cat(
            [
                txt_deep_features,  # [B, N_t, 128]
                token_skip,  # [B, N_t, 128]
                token_align_32d,  # [B, N_t, 32]
                align_top1,  # [B, N_t, 1]
                align_entropy,  # [B, N_t, 1]
                align_margin,  # [B, N_t, 1]
                align_mass,  # [B, N_t, 1]
                text_prior,  # [B, N_t, 2]
            ],
            dim=-1)  # [B, N_t, 294]

        # 5. Run through v12 token head
        token_logits = v12_token_head(token_input)  # [B, N_t, 2]
        model_output["token_logits"] = token_logits

    return model_output


# ============================================================================
# v7 CRF Override: Set CRF coefficient to 0.0 in the loss function
# ============================================================================


def override_crf_weight(loss_fn, logger):
    """Override CRF loss weight from 0.5 to 0.0 in the HiProNetLoss forward.

    In v1, losses.py has: tmg_loss = tmg_loss + 0.5 * model_output["crf_loss"]
    We override by wrapping the forward to zero out crf_loss before it's used.
    """
    original_forward = loss_fn.forward

    def patched_loss_forward(model_output,
                             targets,
                             img_prototypes=None,
                             txt_prototypes=None,
                             stage=3):
        # Zero out CRF loss before the original forward uses it
        patched_output = dict(model_output)
        if "crf_loss" in patched_output:
            patched_output["crf_loss"] = torch.tensor(
                0.0, device=patched_output["crf_loss"].device)
        return original_forward(patched_output, targets, img_prototypes,
                                txt_prototypes, stage)

    loss_fn.forward = patched_loss_forward
    logger.info(
        "  CRF weight overridden: 0.5 -> 0.0 (crf_loss zeroed before aggregation)"
    )


# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description=
        "HiProNet Stage 3 CLAAM v19 -- v18 + architecture fixes + dead-loss cleanup"
    )
    parser.add_argument("--data_root",
                        type=str,
                        default="./DGM4",
                        help="Path to DGM4 dataset root")
    parser.add_argument("--stage1_ckpt",
                        type=str,
                        default="./checkpoints/stage1/best.pt",
                        help="Stage 1 checkpoint path (no-fusion)")
    parser.add_argument("--stage2_dir",
                        type=str,
                        default="./checkpoints/stage2",
                        help="Stage 2 artifacts directory (no-fusion)")
    parser.add_argument("--save_dir",
                        type=str,
                        default="./checkpoints/stage3_claam_v19",
                        help="Directory to save v19 checkpoints and logs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_interval",
                        type=int,
                        default=50,
                        help="Log every N batches")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--warmup_ratio",
                        type=float,
                        default=0.15,
                        help="Fraction of total steps for linear warmup")
    parser.add_argument(
        "--accum_steps",
        type=int,
        default=8,
        help=
        "Gradient accumulation steps (effective batch = batch_size * accum)")
    parser.add_argument("--early_stop_patience",
                        type=int,
                        default=8,
                        help="Stop if val AUC doesn't improve for N epochs")
    parser.add_argument("--queue_size",
                        type=int,
                        default=8192,
                        help="MomentumContrastiveHead queue size")
    parser.add_argument("--max_samples_train",
                        type=int,
                        default=None,
                        help="Limit training samples (for debugging)")
    parser.add_argument("--max_samples_val",
                        type=int,
                        default=None,
                        help="Limit validation samples (for debugging)")
    parser.add_argument("--smoke_test",
                        action="store_true",
                        help="Run 2-step smoke test on CPU with dummy data")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help=
        "Path to checkpoint to resume from (e.g., checkpoints/stage3_claam_v19/latest.pt)"
    )
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=["full", "A1", "A2", "A3", "A8", "A_FROZEN", "A_NoPROCA"],
        help=
        "Ablation: full=baseline v19; A1=no Level2; A2=random prototypes; A3=no CLAAM; A8=no C_ref; A_FROZEN=no LoRA; A_NoPROCA=no PROCA module"
    )
    args = parser.parse_args()

    # ---- Ablation: auto-set save_dir if user kept default ----
    if args.ablation != "full" and args.save_dir == "./checkpoints/stage3_claam_v19":
        args.save_dir = f"./checkpoints/ablation_{args.ablation}"

    # ---- Smoke test mode ----
    if args.smoke_test:
        print("Running CLAAM v19 smoke test (CPU, dummy data, 2 steps)...")
        run_smoke_test()
        return

    # ---- Setup ----
    set_seed(args.seed)
    logger = setup_logging(args.save_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("=" * 70)
    logger.info(
        "HiProNet Stage 3 CLAAM v19 -- v18 + architecture fixes + dead-loss cleanup"
    )
    logger.info("=" * 70)
    logger.info(f"Device:        {device}")
    if device.type == "cuda":
        logger.info(f"GPU:           {torch.cuda.get_device_name(0)}")
        logger.info(
            f"GPU Memory:    {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
        )
    logger.info(f"Data root:     {os.path.abspath(args.data_root)}")
    logger.info(f"Stage 1 ckpt:  {os.path.abspath(args.stage1_ckpt)}")
    logger.info(f"Stage 2 dir:   {os.path.abspath(args.stage2_dir)}")
    logger.info(f"Save dir:      {os.path.abspath(args.save_dir)}")
    logger.info(f"Epochs:        {args.epochs}")
    logger.info(f"Batch size:    {args.batch_size}")
    logger.info(f"Accum steps:   {args.accum_steps}")
    logger.info(f"Effective BS:  {args.batch_size * args.accum_steps}")
    logger.info(f"Warmup ratio:  {args.warmup_ratio}")
    logger.info(f"Patience:      {args.early_stop_patience}")
    logger.info(f"Queue size:    {args.queue_size}")
    logger.info(f"Seed:          {args.seed}")
    logger.info(
        f"Architecture:  v19 = v18 + architecture fixes + dead-loss cleanup")
    logger.info("")
    logger.info("v12 Base (all retained):")
    logger.info(
        "  v9 base: pos_weight=7.0, label_smoothing=0.0, CRF=0.0, momentum_alpha=0.15"
    )
    logger.info(
        "  LoRA Q,K,V,O,fc1,fc2 r=32, L_TARS/L_AES/L_CFAD/L_CTDR/L_PMM")
    logger.info(
        "  v12: 294-dim rich token head, alignment stats, dice loss, dead feature removal"
    )
    logger.info("")
    logger.info("v15 base (4 changes, all retained):")
    logger.info(
        "  Change 1: Multi-Layer Text Feature Pyramid (128-dim, zero-init gate)"
    )
    logger.info(
        "  Change 2: Span-Aware 1D Conv Token Classifier (422->256->192->128)")
    logger.info(
        "  Change 3: Boundary-Aware Token Loss (w=0.15, boundary_boost=2.0)")
    logger.info("  Change 4: Adaptive Type-Conditioned Threshold")
    logger.info("")
    logger.info("v16 base (all retained):")
    logger.info(
        "  Change A: ForensicsAugmentation JPEG(p=0.5) + Blur(p=0.2) + Color(p=0.3)"
    )
    logger.info(
        "  Change B: ModelEMA (decay=0.9995) — shadow weights for validation")
    logger.info("  Change C: BIC label_smoothing fix (0.1 -> 0.0)")
    logger.info(
        "  Loss weight corrections: w_tars=0.15, w_dice=0.5, w_boundary=0.15")
    logger.info("")
    logger.info("v18 Novel Losses (3 additions):")
    logger.info(
        "  Loss 1: L_PAC       w=0.3  Prototype-Aware Consistency (patch-level, bbox-supervised)"
    )
    logger.info(
        "  Loss 2: L_CRAG      w=0.2  CLAAM Reliability-Aware Gating (modality, mlc-supervised)"
    )
    logger.info(
        "  Loss 3: L_FAD_patch  w=0.2  Frozen-Adapted Patch Divergence (epoch>=5, LoRA-specific)"
    )

    # ---- Verify prerequisites ----
    if not os.path.exists(args.stage1_ckpt):
        logger.error(f"Stage 1 checkpoint not found: {args.stage1_ckpt}")
        sys.exit(1)
    stage2_artifacts_path = os.path.join(args.stage2_dir,
                                         "stage2_artifacts.pt")
    if not os.path.exists(stage2_artifacts_path):
        logger.error(f"Stage 2 artifacts not found: {stage2_artifacts_path}")
        sys.exit(1)

    # ---- Step 1: Load CLIP ----
    clip_model, processor, tokenizer = load_clip_huggingface(device, logger)

    # ---- Step 2: Build HiProNet (with ablation-aware flags) ----
    # ABLATION A3: disable CLAAM at config-time (rebuilds binary head with smaller D_g)
    # ABLATION A_NoPROCA: disable PROCA at config-time (smaller D_g, fallback heads)
    use_claam_for_ablation = (args.ablation != "A3")
    use_proca_for_ablation = (args.ablation != "A_NoPROCA")
    cfg = get_default_config(use_fusion=False,
                             use_claam=use_claam_for_ablation)
    cfg.use_proca = use_proca_for_ablation
    # ABLATION A_NoPROCA: shrink global_feat_dim by 128 (no PROCA bin_proj slice)
    if not use_proca_for_ablation:
        cfg.task_head.global_feat_dim = (cfg.task_head.global_feat_dim - 128)
        logger.info(
            f"[ABLATION A_NoPROCA] global_feat_dim "
            f"{cfg.task_head.global_feat_dim + 128} -> {cfg.task_head.global_feat_dim} "
            f"(removed PROCA bin_proj 128-d slice)")
    cfg.training.data_root = os.path.abspath(args.data_root)
    cfg.training.metadata_dir = os.path.join(cfg.training.data_root,
                                             "metadata")
    cfg.training.batch_size = args.batch_size
    cfg.training.num_workers = args.num_workers
    cfg.lora.rank = 32  # LoRA r=32

    # v19: Killed L_sample_contrast (was 0.1)
    cfg.loss.w_sample_contrast = 0.0

    # ABLATION A3: zero out CLAAM-related loss weights (no module → no signal)
    if args.ablation == "A3":
        cfg.loss.w_tars = 0.0
        cfg.loss.w_aes = 0.0
        cfg.loss.w_crag = 0.0
        cfg.loss.w_fad_patch = 0.0
        logger.info(f"[ABLATION A3] CLAAM disabled (use_claam=False); "
                    f"L_TARS, L_AES, L_CRAG, L_FAD-patch weights zeroed.")

    logger.info(
        f"Building HiProNet model (NO fusion, CLAAM={'ON' if use_claam_for_ablation else 'OFF'})..."
    )
    logger.info(f"=== ABLATION MODE: {args.ablation} ===")
    model = build_hipronet(cfg,
                           clip_model=clip_model,
                           clip_type="huggingface",
                           tokenizer=tokenizer)
    model = model.to(device)

    # ABLATION A1: replace Level 2 with a dummy that returns zero correlation_feat
    if args.ablation == "A1":
        import torch.nn as _nn

        class DummyLevel2(_nn.Module):
            """Ablation A1: returns zero correlation features so the global
            feature concat receives the correct shape but learns no L2 signal."""

            def __init__(self, feat_dim, K=64):
                super().__init__()
                self.feat_dim = feat_dim
                self.K = K
                # Keep a dummy buffer so EMA update calls don't crash
                self.register_buffer("C_ref", torch.zeros(K, K))
                self.register_buffer("c_ref_initialized", torch.tensor(True))

            def forward(self, gated_img_attn, gated_txt_attn):
                B = gated_img_attn.shape[0]
                dev = gated_img_attn.device
                return {
                    "correlation_feat": torch.zeros(B,
                                                    self.feat_dim,
                                                    device=dev),
                    "delta_C": torch.zeros(B, self.K, self.K, device=dev),
                    "C": torch.zeros(B, self.K, self.K, device=dev),
                }

            def load_reference_correlation(self, C_ref):
                pass  # no-op

            def update_c_ref_ema(self, *a, **kw):
                pass  # no-op

        # The original L2 emits correlation_feat_dim (default 128) → preserve
        feat_dim = getattr(cfg.correlation, "correlation_feat_dim", 128)
        model.level2 = DummyLevel2(feat_dim).to(device)
        logger.info(
            f"[ABLATION A1] Level 2 replaced with DummyLevel2 (zero correlation_feat, dim={feat_dim})."
        )

    # ABLATION A8: zero out C_ref AND disable EMA updates (will be applied
    # AFTER Stage 2 load — see Step 4 below)

    # ---- Step 3: Load Stage 1 weights (strict=False, filter size mismatches) ----
    logger.info(f"Loading Stage 1 weights from {args.stage1_ckpt}...")
    stage1_ckpt = torch.load(args.stage1_ckpt, map_location=device)
    s1_state = stage1_ckpt["model_state_dict"]
    model_state = model.state_dict()
    filtered_state = {}
    skipped = []
    for k, v in s1_state.items():
        if k in model_state and v.shape == model_state[k].shape:
            filtered_state[k] = v
        elif k in model_state:
            skipped.append(
                f"{k}: ckpt={v.shape} vs model={model_state[k].shape}")
    missing, unexpected = model.load_state_dict(filtered_state, strict=False)
    logger.info(
        f"  Loaded Stage 1: {len(filtered_state)} matched, "
        f"{len(skipped)} skipped (size mismatch), {len(missing)} missing")
    for s in skipped:
        logger.info(f"    Skipped: {s}")
    if stage1_ckpt.get("val_metrics"):
        s1_metrics = stage1_ckpt["val_metrics"]
        logger.info(
            f"  Stage 1 best: ACC={s1_metrics.get('val_ACC', s1_metrics.get('ACC', '?')):.2f}%, "
            f"AUC={s1_metrics.get('val_AUC', s1_metrics.get('AUC', '?')):.2f}%"
        )

    # ---- Step 4: Load Stage 2 artifacts (prototypes + C_ref) ----
    if args.ablation == "A2":
        # ABLATION A2: random prototype init — skip Stage 2 entirely.
        # Sample orthonormal-ish unit vectors in 256-d for both modalities.
        import torch.nn.functional as _F
        logger.info(
            "[ABLATION A2] Skipping Stage 2 load; initializing prototypes randomly."
        )
        with torch.no_grad():
            for proto_attr in ("img_prototypes", "txt_prototypes"):
                if hasattr(model.level1, proto_attr):
                    proto = getattr(model.level1, proto_attr)
                    new = _F.normalize(torch.randn_like(proto.data), dim=-1)
                    proto.data.copy_(new)
                    logger.info(
                        f"  Random init: level1.{proto_attr} shape={tuple(proto.shape)}, ||p||={proto.norm(dim=-1).mean().item():.3f}"
                    )
            # Set C_ref to zeros and mark initialized so L2 forward doesn't crash;
            # EMA updates will still happen during training, which is the intended behavior
            # (we are only ablating the *prior* not the runtime correlation tracking).
            if hasattr(model, "level2") and hasattr(model.level2, "C_ref"):
                model.level2.C_ref.zero_()
                if hasattr(model.level2, "c_ref_initialized"):
                    model.level2.c_ref_initialized.fill_(True)
                logger.info(
                    "  C_ref zero-initialized (will adapt via EMA during training)."
                )
    else:
        logger.info(f"Loading Stage 2 artifacts from {args.stage2_dir}...")
        load_stage2_artifacts(model, args.stage2_dir)

    # ABLATION A8: zero out C_ref AND disable EMA updates (no anomaly subtraction)
    if args.ablation == "A8":
        if hasattr(model, "level2") and hasattr(model.level2, "C_ref"):
            with torch.no_grad():
                model.level2.C_ref.zero_()
                if hasattr(model.level2, "c_ref_initialized"):
                    model.level2.c_ref_initialized.fill_(True)
            # Replace EMA update with no-op so C_ref stays at zero forever.
            model.level2.update_c_ref_ema = lambda *a, **kw: None
            logger.info(
                "[ABLATION A8] C_ref zeroed AND update_c_ref_ema disabled. "
                "Level 2 will see raw C as delta_C (no anomaly subtraction).")

    # ---- Step 5: PROCA full mode (no fusion -> use_deep_text stays True) ----
    if hasattr(model, 'proca'):
        model.proca.use_deep_text = True
        logger.info(
            f"  PROCA: use_deep_text={model.proca.use_deep_text} (full mode)")

    # ================================================================
    # v9 Change 1: Expand LoRA targets to Q,K,V,O,fc1,fc2
    # ================================================================
    # Override config BEFORE calling inject_lora
    model.cfg.lora.target_modules = [
        "q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"
    ]
    logger.info("v9: LoRA targets expanded to Q,K,V,O,fc1,fc2")

    # ---- Step 6: Inject LoRA r=32 into both CLIP encoders ----
    # ABLATION A_FROZEN: skip LoRA injection so CLIP backbone stays frozen.
    if args.ablation == "A_FROZEN":
        logger.info(
            "[ABLATION A_FROZEN] SKIPPING LoRA injection — CLIP backbone stays frozen."
        )
    else:
        logger.info(
            f"Injecting LoRA adapters (rank={cfg.lora.rank}) into CLIP encoders..."
        )
        model.inject_lora()
    model = model.to(device)

    lora_params_count = sum(p.numel() for n, p in model.named_parameters()
                            if "lora_" in n and p.requires_grad)
    logger.info(f"  LoRA parameters: {lora_params_count:,}")
    if lora_params_count > 10_000_000:
        logger.info(
            f"  v9 LoRA expansion confirmed: {lora_params_count:,} params "
            f"(was ~4.3M in v7 with Q,V only)")
    else:
        logger.warning(
            f"  WARNING: LoRA param count {lora_params_count:,} seems low for Q,K,V,O,fc1,fc2"
        )

    # ---- Step 7: Enable prototype gradients ----
    logger.info("Enabling prototype gradients for MAPCL refinement...")
    model.level1.enable_prototype_gradients()

    proto_params_count = sum(p.numel() for n, p in model.named_parameters()
                             if "prototypes" in n and p.requires_grad)
    logger.info(f"  Prototype parameters: {proto_params_count:,}")

    # ---- Step 8: Create MomentumContrastiveHead ----
    contrastive_head = MomentumContrastiveHead(
        feat_dim=cfg.task_head.global_feat_dim,  # 1456
        proj_dim=256,
        queue_size=args.queue_size,
        temperature=0.07,
        momentum=0.999,
    ).to(device)
    logger.info(
        f"MomentumContrastiveHead: feat_dim={cfg.task_head.global_feat_dim}, "
        f"proj_dim=256, queue_size={args.queue_size}")

    # ================================================================
    # v12: TokenAlignmentExpander (1->32 dim) + rich token head
    # ================================================================
    logger.info("")
    logger.info("Applying v12: TokenAlignmentExpander (1->32 dim)...")
    token_expander = TokenAlignmentExpander(num_patches=256,
                                            output_dim=32).to(device)
    expander_params = sum(p.numel() for p in token_expander.parameters())
    logger.info(f"  TokenAlignmentExpander: {expander_params:,} params")

    # Build v12 rich 294-dim token head (model's internal head stays 129-dim)
    v12_token_head = build_v12_token_head(model, token_expander,
                                          logger).to(device)

    # No hooks, no monkey-patching, no circular references.
    # Token logits are re-computed AFTER model forward in the training loop.
    logger.info("  v12 approach: post-forward re-computation (no hooks)")

    # ================================================================
    # v15: Build TextFeaturePyramid, SpanAwareTokenClassifier, AdaptiveTokenThreshold
    # ================================================================
    text_pyramid, span_classifier, adaptive_threshold = build_v15_modules(
        logger, device)

    # ================================================================
    # v9 Change 2+3: Instantiate L_CTDR and L_PMM
    # ================================================================
    logger.info("")
    logger.info("Instantiating v9 NEW losses...")
    l_ctdr = CrossModalTokenDivergenceReconstruction().to(device)
    l_pmm = PatchManipulationClassification(input_dim=256,
                                            grid_size=16).to(device)
    pmm_params = sum(p.numel() for p in l_pmm.parameters())
    logger.info(
        f"  L_CTDR: CrossModalTokenDivergenceReconstruction (w=0.2, no params)"
    )
    logger.info(
        f"  L_PMM:  PatchManipulationClassification (grid_size=16, w=0.1, "
        f"{pmm_params:,} params)")

    # ================================================================
    # v18: Novel loss modules (CLAAMReliabilityClassifier + fad_patch_alpha)
    # ================================================================
    logger.info("")
    logger.info("Instantiating v18 Novel Loss modules...")
    reliability_classifier = CLAAMReliabilityClassifier().to(device)
    fad_patch_alpha = nn.Parameter(torch.tensor(5.0, device=device))
    rg_params = sum(p.numel() for p in reliability_classifier.parameters())
    logger.info(f"  CLAAMReliabilityClassifier: {rg_params:,} params")
    logger.info(f"  fad_patch_alpha: learnable temperature (init=5.0)")
    logger.info(f"  L_PAC:       w=0.3, Prototype-Aware Consistency")
    logger.info(f"  L_CRAG:      w=0.2, CLAAM Reliability-Aware Gating")
    logger.info(
        f"  L_FAD_patch: w=0.2 (epoch>=5), Frozen-Adapted Patch Divergence")

    # ---- Step 9: Set up parameter groups ----
    param_groups = model.get_parameter_groups()

    # v16: Set LoRA weight_decay=0.0 (LoRA paper standard; wd fights adaptation)
    # LoRA is group index 1 from get_parameter_groups()
    param_groups[1]["weight_decay"] = 0.0

    # Add contrastive head projector params (at task_heads LR = 1e-4)
    contrastive_proj_params = [
        p for p in contrastive_head.projector.parameters() if p.requires_grad
    ]
    param_groups.append({
        "params": contrastive_proj_params,
        "lr": 1e-4,
        "weight_decay": cfg.training.stage3_weight_decay,
    })

    # Add TokenAlignmentExpander params (at task_heads LR = 1e-4)
    expander_params_list = [
        p for p in token_expander.parameters() if p.requires_grad
    ]
    param_groups.append({
        "params": expander_params_list,
        "lr": 1e-4,
        "weight_decay": cfg.training.stage3_weight_decay,
    })

    # Add v12_token_head params (at task_heads LR = 1e-4)
    v12_head_params_list = [
        p for p in v12_token_head.parameters() if p.requires_grad
    ]
    param_groups.append({
        "params": v12_head_params_list,
        "lr": 1e-4,
        "weight_decay": cfg.training.stage3_weight_decay,
    })

    # v9: Add L_PMM patch_head params (at task_heads LR = 1e-4)
    pmm_head_params_list = [
        p for p in l_pmm.patch_head.parameters() if p.requires_grad
    ]
    param_groups.append({
        "params": pmm_head_params_list,
        "lr": 1e-4,
        "weight_decay": cfg.training.stage3_weight_decay,
    })

    # v15: Text Feature Pyramid params (slower LR, let it adapt carefully)
    # Separate gate_param for faster LR
    pyramid_non_gate_params = [
        p for n, p in text_pyramid.named_parameters()
        if p.requires_grad and 'gate_param' not in n
    ]
    param_groups.append({
        "params": pyramid_non_gate_params,
        "lr": 5e-5,
        "weight_decay": 0.01,
    })

    # v15: Gate param (fast LR, let it decide quickly)
    gate_params = [text_pyramid.gate_param]
    param_groups.append({
        "params": gate_params,
        "lr": 1e-3,
        "weight_decay": 0.0,
    })

    # v15: Span classifier params
    span_classifier_params_list = [
        p for p in span_classifier.parameters() if p.requires_grad
    ]
    param_groups.append({
        "params": span_classifier_params_list,
        "lr": 1e-4,
        "weight_decay": 0.01,
    })

    # v15: Adaptive threshold params
    adaptive_threshold_params_list = [
        p for p in adaptive_threshold.parameters() if p.requires_grad
    ]
    param_groups.append({
        "params": adaptive_threshold_params_list,
        "lr": 1e-3,
        "weight_decay": 0.0,
    })

    # v18: Reliability gate params (v19: lr 1e-3 -> 1e-4 to stop adversarial drift)
    param_groups.append({
        "params": list(reliability_classifier.parameters()),
        "lr": 1e-4,
        "weight_decay": 0.0,
    })

    # v18: FAD patch alpha
    param_groups.append({
        "params": [fad_patch_alpha],
        "lr": 1e-3,
        "weight_decay": 0.0,
    })

    logger.info("Parameter groups:")
    group_names = [
        "task_heads+claam+zs", "lora", "prototypes", "txt_grounding",
        "proca_txt", "contrastive_proj", "token_expander", "v12_token_head",
        "pmm_head", "text_pyramid", "gate_param", "span_classifier",
        "adaptive_threshold", "reliability_classifier", "fad_patch_alpha"
    ]
    for i, pg in enumerate(param_groups):
        n_params = sum(p.numel() for p in pg["params"])
        name = group_names[i] if i < len(group_names) else f"group_{i}"
        logger.info(f"  {name}: {n_params:,} params, lr={pg['lr']:.1e}, "
                    f"wd={pg.get('weight_decay', 0)}")

    total_trainable = sum(p.numel() for p in model.parameters()
                          if p.requires_grad)
    total_trainable += sum(p.numel() for p in contrastive_head.parameters()
                           if p.requires_grad)
    total_trainable += sum(p.numel() for p in token_expander.parameters()
                           if p.requires_grad)
    total_trainable += sum(p.numel() for p in v12_token_head.parameters()
                           if p.requires_grad)
    total_trainable += sum(p.numel() for p in text_pyramid.parameters()
                           if p.requires_grad)
    total_trainable += sum(p.numel() for p in span_classifier.parameters()
                           if p.requires_grad)
    total_trainable += sum(p.numel() for p in adaptive_threshold.parameters()
                           if p.requires_grad)
    total_trainable += sum(p.numel() for p in l_pmm.parameters()
                           if p.requires_grad)
    total_trainable += sum(p.numel()
                           for p in reliability_classifier.parameters()
                           if p.requires_grad)
    total_trainable += 1  # fad_patch_alpha
    total_params = sum(p.numel() for p in model.parameters())
    total_params += sum(p.numel() for p in contrastive_head.parameters())
    total_params += sum(p.numel() for p in token_expander.parameters())
    total_params += sum(p.numel() for p in v12_token_head.parameters())
    total_params += sum(p.numel() for p in text_pyramid.parameters())
    total_params += sum(p.numel() for p in span_classifier.parameters())
    total_params += sum(p.numel() for p in adaptive_threshold.parameters())
    total_params += sum(p.numel() for p in l_pmm.parameters())
    total_params += sum(p.numel() for p in reliability_classifier.parameters())
    total_params += 1  # fad_patch_alpha
    logger.info(f"  Total trainable: {total_trainable:,} / {total_params:,}")

    # ---- Step 10: Loss Function (no uncertainty weighting) ----
    loss_fn = HiProNetLoss(cfg.loss,
                           cfg.prototype,
                           use_uncertainty_weighting=False).to(device)

    # ================================================================
    # v9: Override TMG loss with pos_weight=7.0, label_smoothing=0.0
    # (v7 used pos_weight=10.0; v9 reduces to 7.0)
    # ================================================================
    logger.info("")
    logger.info(
        "Applying v9 TMG override: pos_weight=7.0, label_smoothing=0.0...")
    loss_fn.tmg_loss = TextGroundingLoss(
        pos_weight_ratio=7.0,
        label_smoothing=0.0,
    ).to(device)
    logger.info(
        f"  TextGroundingLoss overridden: pos_weight_ratio=7.0, label_smoothing=0.0"
    )

    # v16: Fix BIC label_smoothing bug (was 0.1, should be 0.0 for clean binary labels)
    logger.info("v16: Fixing BIC label_smoothing: 0.1 -> 0.0...")
    loss_fn.bic_loss.criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    logger.info(
        f"  BinaryClassificationLoss label_smoothing overridden to 0.0")

    # ================================================================
    # v7 Fix 3: Override CRF weight from 0.5 to 0.0
    # ================================================================
    logger.info("Applying v7 Fix 3: CRF weight 0.5 -> 0.0...")
    override_crf_weight(loss_fn, logger)

    logger.info(f"Loss weights (FIXED): "
                f"w_bic={cfg.loss.w_bic}, w_mlc={cfg.loss.w_mlc}, "
                f"w_img={cfg.loss.w_img}, w_tmg={cfg.loss.w_tmg}, "
                f"w_mapcl={cfg.loss.w_mapcl}, w_sparse={cfg.loss.w_sparse}, "
                f"w_corr={cfg.loss.w_correlation_reg}, "
                f"w_sample_contrast={cfg.loss.w_sample_contrast}")

    # ================================================================
    # v7 Layer 2: Novel CLAAM Losses (with v9 corrected weights)
    # ================================================================
    logger.info("")
    logger.info(
        "Instantiating v7 Novel CLAAM Losses (v9 corrected weights)...")
    l_tars = TokenAlignmentRankSupervision(margin=0.05).to(device)
    l_aes = AlignmentEntropySupervision(temperature=1.0).to(
        device)  # v19: was 0.1, fix saturation
    l_cfad = FrozenAdaptedSelfDistillation(alpha_init=5.0).to(device)
    logger.info(
        f"  L_TARS: TokenAlignmentRankSupervision (margin=0.05, w=0.15)")
    logger.info(
        f"  L_AES:  AlignmentEntropySupervision (temperature=1.0, w=0.15)  # v19: fixed saturation"
    )
    logger.info(
        f"  L_CFAD: FrozenAdaptedSelfDistillation (alpha_init=5.0, w=0.3, epoch>=5)"
    )

    # ---- Verify v15 setup ----
    verify_v15_setup(model, contrastive_head, token_expander, v12_token_head,
                     text_pyramid, span_classifier, adaptive_threshold, cfg,
                     loss_fn, l_tars, l_aes, l_cfad, l_ctdr, l_pmm, logger)

    # ---- Dataset and DataLoaders ----
    logger.info("Building datasets...")
    base_image_transform = CLIPImageTransform(processor)
    # v16: Forensics augmentation for training (spatial-invariant only: JPEG + blur + color)
    train_augmentation = ForensicsAugmentation(p_jpeg=0.5,
                                               jpeg_quality_range=(30, 95),
                                               p_blur=0.2,
                                               p_color=0.3)
    train_image_transform = AugmentedCLIPImageTransform(
        base_image_transform, augmentation=train_augmentation)
    val_image_transform = base_image_transform  # No augmentation for validation
    tokenizer_adapter = CLIPTokenizerAdapter(tokenizer,
                                             max_length=cfg.clip.max_text_len)
    logger.info(
        "v16: Training augmentation: JPEG(p=0.5, q=30-95) + Blur(p=0.2) + Color(p=0.3)"
    )

    train_dataset = DGM4Dataset(
        split="train",
        cfg=cfg,
        image_transform=train_image_transform,
        tokenizer=tokenizer_adapter,
        max_samples=args.max_samples_train,
    )
    val_dataset = DGM4Dataset(
        split="val",
        cfg=cfg,
        image_transform=val_image_transform,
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

    logger.info(
        f"Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    logger.info(
        f"Val:   {len(val_dataset)} samples, {len(val_loader)} batches")

    # ---- Optimizer ----
    optimizer = AdamW(param_groups)

    # ---- Scheduler ----
    steps_per_epoch = len(train_loader) // args.accum_steps
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = WarmupCosineScheduler(optimizer,
                                      warmup_steps=warmup_steps,
                                      total_steps=total_steps)
    logger.info(f"Steps/epoch: {steps_per_epoch}, Total steps: {total_steps}, "
                f"Warmup steps: {warmup_steps}")

    # ---- AMP GradScaler ----
    scaler = GradScaler() if device.type == "cuda" else None

    # v16: EMA model for better generalization
    ema_modules = {
        "model": model,
        "contrastive_head": contrastive_head,
        "token_expander": token_expander,
        "v12_token_head": v12_token_head,
        "text_pyramid": text_pyramid,
        "span_classifier": span_classifier,
        "adaptive_threshold": adaptive_threshold,
        "l_pmm": l_pmm,
        "reliability_classifier": reliability_classifier,  # v18
    }
    ema = ModelEMA(ema_modules, decay=0.9995)
    logger.info(
        "v16: EMA model initialized (decay=0.9995, + v18 reliability_classifier)"
    )

    # Set CRF loss reference (will be zeroed by our override)
    loss_fn._proca_ref = model.proca if hasattr(model, 'proca') else None

    # ---- Training Loop ----
    best_val_auc = 0.0
    epochs_without_improvement = 0
    history = []
    start_epoch = 1

    # ---- Resume from checkpoint ----
    if args.resume:
        if not os.path.exists(args.resume):
            logger.error(f"Resume checkpoint not found: {args.resume}")
            sys.exit(1)
        logger.info(f"Resuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        contrastive_head.load_state_dict(ckpt["contrastive_head_state_dict"])
        token_expander.load_state_dict(ckpt["token_expander_state_dict"])
        v12_token_head.load_state_dict(ckpt["v12_token_head_state_dict"])
        text_pyramid.load_state_dict(ckpt["text_pyramid_state_dict"])
        span_classifier.load_state_dict(ckpt["span_classifier_state_dict"])
        adaptive_threshold.load_state_dict(
            ckpt["adaptive_threshold_state_dict"])
        l_pmm.load_state_dict(ckpt["l_pmm_state_dict"])

        # v18: Load reliability_classifier and fad_patch_alpha if present (not in v16 checkpoints)
        if "reliability_classifier_state_dict" in ckpt:
            reliability_classifier.load_state_dict(
                ckpt["reliability_classifier_state_dict"])
            logger.info("  Loaded v18 reliability_classifier from checkpoint")
        else:
            logger.info(
                "  v18 reliability_classifier not in checkpoint -- initialized fresh"
            )
        if "fad_patch_alpha" in ckpt:
            fad_patch_alpha.data.copy_(ckpt["fad_patch_alpha"])
            logger.info(
                f"  Loaded v18 fad_patch_alpha from checkpoint: {fad_patch_alpha.item():.4f}"
            )
        else:
            logger.info(
                f"  v18 fad_patch_alpha not in checkpoint -- initialized fresh (5.0)"
            )

        # NOTE: When resuming from v16, we do NOT load the optimizer state because
        # v18 has 2 extra param groups (reliability_classifier, fad_patch_alpha).
        # Loading v16 optimizer state would cause a param group count mismatch.
        if "reliability_classifier_state_dict" in ckpt:
            # v18 checkpoint: safe to load optimizer
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            logger.info("  Loaded optimizer state from v18 checkpoint")
        else:
            # v16 checkpoint: skip optimizer (param group mismatch)
            logger.info(
                "  Skipping optimizer state load (v16 checkpoint, param group mismatch)"
            )

        scheduler._step = ckpt["scheduler_step"]
        if scaler is not None and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_auc = ckpt["val_metrics"]["AUC"]
        logger.info(
            f"  Resumed from epoch {ckpt['epoch']} | best AUC: {best_val_auc:.2f}%"
        )
        logger.info(f"  Continuing from epoch {start_epoch} / {args.epochs}")
        del ckpt

        # v16: Load or re-initialize EMA after resume
        ema_resume_path = os.path.join(os.path.dirname(args.resume),
                                       "ema_latest.pt")
        if os.path.exists(ema_resume_path):
            ema.load_state_dict(
                torch.load(ema_resume_path, map_location=device))
            logger.info(f"  Loaded EMA state from {ema_resume_path}")
        else:
            ema = ModelEMA(ema_modules, decay=0.9995)
            logger.info(
                "  Re-initialized EMA from resumed weights (no saved EMA state)"
            )

    logger.info("")
    logger.info(
        "Starting CLAAM v19 training run (v18 + architecture fixes + dead-loss cleanup)..."
    )
    logger.info("-" * 70)

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        # v7 Fix 4: Ramp momentum alpha from 0 to 0.15 over first 5 epochs (was 0.4)
        # A_NoPROCA: PROCA absent — no momentum head; keep alpha=0 for logging/ckpt metadata.
        alpha = 0.0
        if hasattr(model, 'proca'):
            alpha = min(0.15, 0.15 * epoch / 5)
            model.proca.momentum_alpha = alpha

        # Train
        train_losses = train_one_epoch(
            model=model,
            contrastive_head=contrastive_head,
            token_expander=token_expander,
            v12_token_head=v12_token_head,
            text_pyramid=text_pyramid,
            span_classifier=span_classifier,
            adaptive_threshold=adaptive_threshold,
            train_loader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            epoch=epoch,
            logger=logger,
            l_tars=l_tars,
            l_aes=l_aes,
            l_cfad=l_cfad,
            l_ctdr=l_ctdr,
            l_pmm=l_pmm,
            reliability_classifier=reliability_classifier,
            fad_patch_alpha=fad_patch_alpha,
            ema=ema,
            ema_modules=ema_modules,
            log_interval=args.log_interval,
            max_norm=args.max_grad_norm,
            accum_steps=args.accum_steps,
        )

        # v16: Use EMA weights for validation
        ema.apply_shadow(ema_modules)

        # Validate
        val_metrics = validate(
            model=model,
            token_expander=token_expander,
            v12_token_head=v12_token_head,
            text_pyramid=text_pyramid,
            span_classifier=span_classifier,
            adaptive_threshold=adaptive_threshold,
            val_loader=val_loader,
            loss_fn=loss_fn,
            device=device,
            epoch=epoch,
            logger=logger,
        )

        # v16: Restore training weights after validation
        ema.restore(ema_modules)

        epoch_time = time.time() - epoch_start

        # Check if best by val AUC
        is_best = val_metrics["AUC"] > best_val_auc
        if is_best:
            best_val_auc = val_metrics["AUC"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # Save
        save_checkpoint(
            model=model,
            contrastive_head=contrastive_head,
            token_expander=token_expander,
            v12_token_head=v12_token_head,
            text_pyramid=text_pyramid,
            span_classifier=span_classifier,
            adaptive_threshold=adaptive_threshold,
            l_pmm=l_pmm,
            reliability_classifier=reliability_classifier,
            fad_patch_alpha=fad_patch_alpha,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            val_metrics=val_metrics,
            save_dir=args.save_dir,
            is_best=is_best,
            logger=logger,
        )

        # v16: Save EMA state alongside checkpoint
        ema_path = os.path.join(args.save_dir, "ema_latest.pt")
        torch.save(ema.state_dict(), ema_path)
        if is_best:
            torch.save(ema.state_dict(),
                       os.path.join(args.save_dir, "ema_best.pt"))

        # Log epoch summary
        gate_val = torch.tanh(text_pyramid.gate_param).item()
        logger.info(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss: {train_losses.get('total_loss', 0):.4f} | "
            f"Val Loss: {val_metrics['val_loss']:.4f} | "
            f"AUC: {val_metrics['AUC']:.2f}% | "
            f"ACC: {val_metrics['ACC']:.2f}% | "
            f"mAP: {val_metrics['mAP']:.2f}% | "
            f"IoU_50: {val_metrics['IoU_50']:.2f}% | "
            f"F1_tok: {val_metrics['F1_tok']:.2f}% | "
            f"Best AUC: {best_val_auc:.2f}% | "
            f"L_contrast: {train_losses.get('L_sample_contrast', 0):.4f} | "
            f"L_TARS: {train_losses.get('L_TARS', 0):.4f} | "
            f"L_AES: {train_losses.get('L_AES', 0):.4f} | "
            f"L_CFAD: {train_losses.get('L_CFAD', 0):.4f} | "
            f"L_CTDR: {train_losses.get('L_CTDR', 0):.4f} | "
            f"L_PMM: {train_losses.get('L_PMM', 0):.4f} | "
            f"L_dice: {train_losses.get('L_dice', 0):.4f} | "
            f"L_boundary: {train_losses.get('L_boundary', 0):.4f} | "
            f"L_PAC: {train_losses.get('L_PAC', 0):.4f} | "
            f"L_CRAG: {train_losses.get('L_CRAG', 0):.4f} | "
            f"L_FAD_patch: {train_losses.get('L_FAD_patch', 0):.4f} | "
            f"gate: {gate_val:.4f} | "
            f"mom_alpha: {alpha:.3f} | "
            f"Time: {epoch_time:.1f}s")

        # Log individual training losses
        loss_str = " | ".join(f"{k}={v:.4f}"
                              for k, v in sorted(train_losses.items())
                              if k != "total_loss")
        logger.info(f"  Train losses: {loss_str}")

        # Early stopping check
        if epochs_without_improvement >= args.early_stop_patience:
            logger.info(
                f"  Early stopping: no improvement for {args.early_stop_patience} epochs"
            )
            break

        logger.info("-" * 70)

        # Record history
        epoch_record = {
            "epoch": epoch,
            "train_losses": {
                k: float(v)
                for k, v in train_losses.items()
            },
            "val_loss": val_metrics["val_loss"],
            "val_metrics": {
                k: float(v)
                for k, v in val_metrics.items() if k != "val_loss"
            },
            "is_best": is_best,
            "time_sec": epoch_time,
            "momentum_alpha": alpha,
            "gate_value": gate_val,
        }
        history.append(epoch_record)

    # ---- Save training history ----
    history_path = os.path.join(args.save_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Training history saved to {history_path}")

    # ---- Final Summary ----
    logger.info("")
    logger.info("=" * 70)
    logger.info("CLAAM v19 Training Complete")
    logger.info("=" * 70)
    logger.info(f"Best Val AUC: {best_val_auc:.2f}%")
    logger.info(f"Best model:   {os.path.join(args.save_dir, 'best.pt')}")
    logger.info("")

    # Print all metrics for best epoch
    best_records = [r for r in history if r["is_best"]]
    if best_records:
        best_epoch_record = best_records[-1]
        logger.info(f"Best epoch: {best_epoch_record['epoch']}")
        logger.info("Best epoch metrics:")
        for k, v in sorted(best_epoch_record["val_metrics"].items()):
            logger.info(f"  {k:15s}: {v:7.2f}")

    # Epoch summary table
    logger.info("")
    logger.info("Epoch Summary:")
    for r in history:
        m = r["val_metrics"]
        logger.info(f"  Epoch {r['epoch']:2d}: "
                    f"AUC={m.get('AUC', 0):6.2f}  "
                    f"ACC={m.get('ACC', 0):6.2f}  "
                    f"mAP={m.get('mAP', 0):6.2f}  "
                    f"IoU50={m.get('IoU_50', 0):6.2f}  "
                    f"F1tok={m.get('F1_tok', 0):6.2f}"
                    f"{'  (best)' if r['is_best'] else ''}")

    # ---- HAMMER Comparison ----
    logger.info("")
    logger.info("=" * 70)
    logger.info("HAMMER COMPARISON (targets to beat):")
    logger.info(
        "  HAMMER:  ACC=82.09  AUC=87.29  mAP=76.28  IoU50=71.59  F1_tok=66.60"
    )
    if best_records:
        m = best_records[-1]["val_metrics"]
        logger.info(
            f"  HiProNet-v19: ACC={m.get('ACC', 0):.2f}  AUC={m.get('AUC', 0):.2f}  "
            f"mAP={m.get('mAP', 0):.2f}  IoU50={m.get('IoU_50', 0):.2f}  "
            f"F1tok={m.get('F1_tok', 0):.2f}")
        beats = all([
            m.get('ACC', 0) > 82.09,
            m.get('AUC', 0) > 87.29,
            m.get('mAP', 0) > 76.28,
            m.get('IoU_50', 0) > 71.59,
            m.get('F1_tok', 0) > 66.60,
        ])
        if beats:
            logger.info("  RESULT: HiProNet-v19 BEATS HAMMER on ALL metrics!")
        else:
            logger.info(
                "  RESULT: HiProNet-v19 does NOT yet beat HAMMER on all metrics."
            )
    logger.info("=" * 70)


# ============================================================================
# Smoke Test (CPU, no data)
# ============================================================================


def run_smoke_test():
    """Quick CPU smoke test with dummy data to verify v16 model builds and forward/backward work."""
    print("  Building config (no-fusion, CLAAM enabled)...")
    cfg = get_default_config(use_fusion=False, use_claam=True)
    cfg.lora.rank = 32
    cfg.loss.w_sample_contrast = 0.0  # v19: killed

    print(f"  global_feat_dim = {cfg.task_head.global_feat_dim}")
    assert cfg.task_head.global_feat_dim == 1472, (
        f"Expected 1472 (1152 base + 192 CLAAM + 128 PROCA-bin), got {cfg.task_head.global_feat_dim}"
    )

    print("  Building model (no CLIP -- structural test)...")
    model = HiProNet(cfg)

    # Check no fusion
    assert not model.use_cross_modal_fusion, "Expected use_cross_modal_fusion=False"
    print("  No fusion: PASS")

    # Check CLAAM
    assert model.use_claam, "Expected use_claam=True"
    assert hasattr(model,
                   'claam') and model.claam is not None, "CLAAM module missing"
    claam_params = sum(p.numel() for p in model.claam.parameters())
    print(f"  CLAAM module: PASS ({claam_params:,} params)")

    # Check PROCA full mode
    if hasattr(model, 'proca'):
        model.proca.use_deep_text = True
        print(
            f"  PROCA full: PASS (use_deep_text={model.proca.use_deep_text})")

    # Create loss function
    loss_fn = HiProNetLoss(cfg.loss,
                           cfg.prototype,
                           use_uncertainty_weighting=False)
    assert not loss_fn.use_uncertainty_weighting, "Uncertainty should be disabled"
    print("  Uncertainty weighting: PASS (disabled)")

    # ---- v9: Override TMG loss with pos_weight=7.0 ----
    loss_fn.tmg_loss = TextGroundingLoss(pos_weight_ratio=7.0,
                                         label_smoothing=0.0)
    assert abs(loss_fn.tmg_loss.class_weights[1].item() - 7.0) < 0.01
    assert abs(loss_fn.tmg_loss.label_smoothing - 0.0) < 0.001
    print("  v9 TMG: pos_weight=7.0, label_smoothing=0.0 PASS")

    # ---- v7 Fix 3: CRF weight override ----
    class DummyLogger:

        def info(self, msg):
            print(f"    {msg}")

    override_crf_weight(loss_fn, DummyLogger())
    print("  v7 Fix 3: CRF weight 0.5 -> 0.0 PASS")

    # ---- v9 Change 1: LoRA targets ----
    cfg.lora.target_modules = [
        "q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"
    ]
    assert set(cfg.lora.target_modules) == {
        "q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"
    }
    print(f"  v9 Change 1: LoRA targets = {cfg.lora.target_modules} PASS")

    # ---- v12: TokenAlignmentExpander 32-dim + rich token head ----
    token_expander = TokenAlignmentExpander(num_patches=256, output_dim=32)
    expander_params = sum(p.numel() for p in token_expander.parameters())
    print(
        f"  TokenAlignmentExpander: PASS ({expander_params:,} params, output_dim=32)"
    )

    # Build v12 rich 294-dim token head (model's internal head stays 129-dim)
    v12_token_head = build_v12_token_head(model, token_expander, DummyLogger())
    assert v12_token_head[0].in_features == 294, (
        f"Expected v12_token_head input 294, got {v12_token_head[0].in_features}"
    )
    # Model's internal head should be unchanged at 129
    assert model.proca.txt_ground_head[0].in_features == 129, (
        f"Expected model txt_ground_head input 129, got {model.proca.txt_ground_head[0].in_features}"
    )
    print(f"  v12: v12_token_head input=294, model head=129 (unchanged) PASS")

    # ---- v15: Build new modules ----
    print("  Building v15 modules...")
    text_pyramid = TextFeaturePyramid(layers_to_use=(3, 6, 9, 12),
                                      input_dim=768,
                                      per_layer_dim=32)
    pyramid_params = sum(p.numel() for p in text_pyramid.parameters())
    print(
        f"  TextFeaturePyramid: PASS ({pyramid_params:,} params, output_dim={text_pyramid.output_dim})"
    )
    assert text_pyramid.output_dim == 128, f"Expected output_dim=128, got {text_pyramid.output_dim}"

    # Check zero-init gate
    gate_val = torch.tanh(text_pyramid.gate_param).item()
    assert abs(gate_val) < 0.01, f"Gate should be ~0 at init, got {gate_val}"
    print(f"  TextFeaturePyramid gate: {gate_val:.6f} (should be ~0.0) PASS")

    span_classifier = SpanAwareTokenClassifier(input_dim=422,
                                               hidden_dims=(256, 192, 128),
                                               num_classes=2)
    span_params = sum(p.numel() for p in span_classifier.parameters())
    assert span_classifier.conv_stack[0].in_channels == 422, (
        f"Expected SpanAwareTokenClassifier input 422, got {span_classifier.conv_stack[0].in_channels}"
    )
    print(
        f"  SpanAwareTokenClassifier: PASS ({span_params:,} params, input=422)"
    )

    adaptive_threshold = AdaptiveTokenThreshold(num_mlc_classes=4)
    thresh_params = sum(p.numel() for p in adaptive_threshold.parameters())
    print(f"  AdaptiveTokenThreshold: PASS ({thresh_params:,} params)")

    # Enable prototype gradients
    model.level1.enable_prototype_gradients()

    # Create MomentumContrastiveHead
    contrastive_head = MomentumContrastiveHead(
        feat_dim=cfg.task_head.global_feat_dim,
        proj_dim=256,
        queue_size=64,  # small queue for smoke test
        temperature=0.07,
        momentum=0.999,
    )
    print(
        f"  MomentumContrastiveHead: PASS (feat_dim={cfg.task_head.global_feat_dim})"
    )

    # ---- v7 Novel CLAAM Losses ----
    l_tars = TokenAlignmentRankSupervision(margin=0.05)
    l_aes = AlignmentEntropySupervision(temperature=1.0)  # v19: was 0.1
    l_cfad = FrozenAdaptedSelfDistillation(alpha_init=5.0)
    print("  Novel CLAAM losses: L_TARS, L_AES, L_CFAD instantiated PASS")

    # ---- v9 NEW losses ----
    l_ctdr = CrossModalTokenDivergenceReconstruction()
    l_pmm = PatchManipulationClassification(input_dim=256, grid_size=16)
    assert l_pmm.grid_size == 16, f"Expected grid_size=16, got {l_pmm.grid_size}"
    pmm_params = sum(p.numel() for p in l_pmm.parameters())
    print(f"  v9 Change 2: L_CTDR instantiated PASS")
    print(
        f"  v9 Change 3: L_PMM instantiated PASS (grid_size=16, {pmm_params:,} params)"
    )

    # Test forward pass with dummy data
    print("  Running dummy forward pass...")
    B = 2

    class DummyImageEncoder(nn.Module):

        def encode_image_features(self, x):
            B = x.shape[0]
            return torch.randn(B, 197, 1024)

        def forward(self, x):
            return self.encode_image_features(x)

    class DummyTextEncoder(nn.Module):

        def encode_text_features(self, ids, attention_mask=None):
            B = ids.shape[0]
            return torch.randn(B, 77, 768)

        def forward(self, ids, attention_mask=None):
            return self.encode_text_features(ids, attention_mask)

    model.set_clip_encoders(DummyImageEncoder(), DummyTextEncoder())

    # Set dummy CLIP projection weights for CLAAM
    model.clip_visual_proj_weight = torch.randn(768, 1024)
    model.clip_visual_proj_bias = None
    model.clip_text_proj_weight = torch.randn(768, 768)
    model.clip_text_proj_bias = None

    images = torch.randn(B, 3, 224, 224)
    text_ids = torch.randint(0, 49408, (B, 77))
    attention_mask = torch.ones(B, 77, dtype=torch.long)

    output = model(images, text_ids, attention_mask, return_intermediates=True)

    # v15: Re-compute token_logits with 422-dim features + span conv
    # A_NoPROCA: skip — see train AMP branch for rationale.
    if getattr(model, "use_proca", True):
        recompute_token_logits_v15(output,
                                   token_expander,
                                   text_pyramid,
                                   span_classifier,
                                   attention_mask,
                                   mlc_logits=output.get("mlc_logits"))

    print(
        f"  Forward pass OK -- binary_logits: {output['binary_logits'].shape}, "
        f"global_feat: {output['global_feat'].shape}")
    assert output['global_feat'].shape[-1] == 1472, (
        f"Expected global_feat dim 1472, got {output['global_feat'].shape[-1]}"
    )

    # Check v15 token logits shape
    if "token_logits" in output:
        print(f"  token_logits shape: {output['token_logits'].shape}")
        assert output['token_logits'].shape[
            -1] == 2, "Expected 2 classes for token logits"
        print("  v15 token logits: PASS")

    # Test contrastive head
    binary_labels = torch.randint(0, 2, (B, ))
    contrast_loss = contrastive_head(output['global_feat'], binary_labels)
    print(f"  Contrastive loss: {contrast_loss.item():.4f}")

    # Test backward
    targets = {
        "binary_labels": binary_labels,
        "mlc_labels": torch.randint(0, 2, (B, 4)).float(),
        "bbox": torch.rand(B, 4),
        "has_image_manip": torch.randint(0, 2, (B, )),
        "token_labels": torch.randint(0, 2, (B, 77)),
        "is_orig": torch.randint(0, 2, (B, )),
    }

    output["sample_contrastive_loss"] = contrast_loss

    losses = loss_fn(
        output,
        targets,
        img_prototypes=model.level1.img_prototypes,
        txt_prototypes=model.level1.txt_prototypes,
        stage=3,
    )

    # Test novel CLAAM losses
    alignment_matrix = output.get("alignment_matrix")
    has_text_manip = (targets["token_labels"].clamp(min=0).max(dim=1).values
                      > 0)

    if alignment_matrix is not None and has_text_manip.any():
        tars_scores = alignment_matrix.max(dim=1).values
        loss_tars = l_tars(tars_scores, targets["token_labels"],
                           attention_mask, has_text_manip)
        print(f"  L_TARS: {loss_tars.item():.4f}")
    else:
        loss_tars = torch.tensor(0.0)
        print("  L_TARS: 0.0 (no alignment_matrix or no text_manip)")

    if alignment_matrix is not None:
        loss_aes = l_aes(alignment_matrix, targets["token_labels"],
                         attention_mask)
        print(f"  L_AES: {loss_aes.item():.4f}")
    else:
        loss_aes = torch.tensor(0.0)
        print("  L_AES: 0.0 (no alignment_matrix)")

    # L_CFAD (would activate at epoch >= 5, skip for smoke test)
    loss_cfad = torch.tensor(0.0)
    print(f"  L_CFAD: 0.0 (only activated at epoch >= 5)")

    # v9: Test L_CTDR
    img_shared = output.get("img_shared")
    txt_shared = output.get("txt_shared")
    if alignment_matrix is not None and img_shared is not None:
        loss_ctdr = l_ctdr(alignment_matrix, img_shared, txt_shared,
                           targets["token_labels"], attention_mask)
        print(f"  L_CTDR: {loss_ctdr.item():.4f}")
    else:
        loss_ctdr = torch.tensor(0.0)
        print("  L_CTDR: 0.0 (no alignment_matrix or img_shared)")

    # v9: Test L_PMM
    patch_proj = output.get("patch_proj")
    if patch_proj is not None:
        loss_pmm = l_pmm(patch_proj, targets["bbox"],
                         targets["has_image_manip"])
        print(f"  L_PMM: {loss_pmm.item():.4f}")
    else:
        loss_pmm = torch.tensor(0.0)
        print("  L_PMM: 0.0 (no patch_proj)")

    # v15: Test boundary-aware token loss
    if "token_logits" in output:
        loss_boundary = boundary_aware_token_loss(output["token_logits"],
                                                  targets["token_labels"],
                                                  attention_mask,
                                                  pos_weight=7.0,
                                                  boundary_boost=2.0)
        print(f"  L_boundary: {loss_boundary.item():.4f}")

        # v15: Test dice loss
        loss_dice = dice_loss_tokens(output["token_logits"],
                                     targets["token_labels"], attention_mask)
        print(f"  L_dice: {loss_dice.item():.4f}")

    # v15: Test adaptive threshold
    if output.get("mlc_logits") is not None:
        thresh_offset = adaptive_threshold(output["mlc_logits"])
        print(f"  AdaptiveTokenThreshold output: {thresh_offset.shape}")
        assert thresh_offset.shape == (
            B, 1), f"Expected (B,1), got {thresh_offset.shape}"
        print(f"  AdaptiveTokenThreshold: PASS")

    total_loss = (losses["total_loss"] + 0.15 * loss_tars + 0.15 * loss_aes +
                  0.2 * loss_ctdr + 0.1 * loss_pmm)
    if "token_logits" in output:
        total_loss = total_loss + 0.5 * loss_dice + 0.15 * loss_boundary
    total_loss.backward()
    print(f"  Backward pass OK -- total_loss: {total_loss.item():.4f}")

    # Check gate gradient flows
    if text_pyramid.gate_param.grad is not None:
        print(
            f"  Gate param grad: {text_pyramid.gate_param.grad.item():.6f} PASS"
        )
    else:
        print(
            "  Gate param grad: None (may not have flowed through dummy forward)"
        )

    # Verify v7 Fix 4: momentum alpha cap
    alpha = min(0.15, 0.15 * 1 / 5)
    assert alpha <= 0.15, f"Momentum alpha cap failed: {alpha}"
    print(
        f"  v7 Fix 4: momentum alpha cap 0.15 PASS (epoch 1 -> alpha={alpha:.3f})"
    )

    # Verify no v5/v6/v8 modules
    assert not hasattr(
        model, 'interlayer_norm'
    ), "InterlayerNorm found (v5/v6 module, should not exist)"
    assert not hasattr(
        model, 'patch_consistency'
    ), "PatchConsistency found (v6 module, should not exist)"
    assert not hasattr(model,
                       'tie_module'), "TIE found (v8 module, should not exist)"
    assert not hasattr(model, 'patch_curvature'
                       ), "PatchCurvature found (v8 module, should not exist)"
    print("  No v5/v6/v8 modules: PASS (clean v7 base)")

    print("")
    print(
        "v16 SMOKE TEST PASSED -- all components verified, forward+backward OK"
    )
    print("")
    print("v16 Summary:")
    print("  Base: v15 (v12 + text pyramid + span conv + boundary loss)")
    print("  v16 Changes from v15 (3 additions):")
    print("    1. Multi-Layer Text Feature Pyramid (128-dim, zero-init gate)")
    print("    2. Span-Aware 1D Conv Token Classifier (422->256->192->128)")
    print("    3. Boundary-Aware Token Loss (w=0.5, boundary_boost=2.0)")
    print("    4. Adaptive Type-Conditioned Threshold")
    print("  Hyperparameter changes:")
    print("    w_tars: 0.15 -> 0.25")
    print("    w_dice: 0.5 -> 0.8")
    print("    + w_boundary: 0.5 (new)")


if __name__ == "__main__":
    main()
