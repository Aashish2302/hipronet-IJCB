#!/usr/bin/env python3
"""
HiProNet v19 ABLATION Test Evaluation
====================================================================
Wraps run_test_eval_v19_ep19.py to also handle ablation checkpoints:
  --ablation full  : standard v19 (default, identical to original eval)
  --ablation A1    : Level 2 correlation removed (DummyLevel2)
  --ablation A2    : Random prototypes (skip stage2 load)
  --ablation A3    : CLAAM disabled (use_claam=False at config-time)
  --ablation A8    : C_ref zeroed at inference (no EMA correlation reference)

Defaults to checkpoints/ablation_<X>/best.pt and ema_best.pt when --ablation is set.
====================================================================

v19 = v18 with 8 architectural fixes:
  1. REMOVED torch.no_grad() + .detach() in CLAAM path -> restores LoRA gradient from CLAAM losses (CRITICAL FIX)
  2. BinaryDetectionHead widened: Linear(1344->256->2) -> Linear(1472->768->256->2) + LayerNorm
  3. PROCA cls_residual projected (256->128) and fed into binary head via global_feat (dim 1344 -> 1472)
  4. Killed dead losses: L_contrast (w=0), L_CTDR (w=0), L_CFAD (w=0)
  5. L_AES temperature 0.1 -> 1.0 (fix saturation at log floor)
  6. L_CRAG LR 1e-3 -> 1e-4 (stop adversarial drift)

Architecture: HiProNet v19 (CLIP ViT-L/14 + LoRA r=32, 19.5M LoRA + 12.5M heads = 32M trainable)
  - use_cross_modal_fusion=False
  - use_claam=True (gradient restored)
  - use_proca=True (cls_residual to binary head)
  - Global feat dim: 1472 (1152 base + 192 CLAAM + 128 PROCA-bin)
  - EMA weights used for inference (decay=0.9995)

Post-processing: same 5 steps as prior versions (MLC suppression, IoU threshold, etc.)

Checkpoint:
  checkpoints/stage3_claam_v19/ep19_auc9646_acc9026_map8914_best.pt
  EMA weights: checkpoints/stage3_claam_v19/ema_ep19_auc9646_best.pt

3 evaluation configs:
  1. v19_ep19_raw     -- argmax, no TTA, no threshold calibration (FAIR for paper)
  2. v19_ep19_tta     -- horizontal flip TTA
  3. v19_ep19_tuned   -- TTA + threshold calibration + MLC gate 0.65

Computes ALL 12 metrics:
  AUC, EER, ACC, mAP, CF1, OF1, IoU_mean, IoU@50, IoU@75,
  P_tok (Precision_tok), R_tok (Recall_tok), F1_tok

Usage:
    conda run -n trufor_clean python scripts/run_test_eval_v19_ep19.py
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ---- Add project root to path ----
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
from hipronet.dataset import DGM4Dataset, collate_fn
from hipronet.evaluation import DGM4Evaluator
from hipronet.prototype_extraction import load_stage2_artifacts
from hipronet.claam import TokenAlignmentExpander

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
# Logging
# ============================================================================


def setup_logging(save_dir: str,
                  log_name: str = "eval_claam_v19_ep19") -> logging.Logger:
    """Configure logger to write to both console and file."""
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger(log_name)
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

    fh = logging.FileHandler(os.path.join(save_dir, f"{log_name}.log"))
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


# ============================================================================
# CLIP Loading + Adapters (identical to training scripts)
# ============================================================================


def load_clip_huggingface(device: torch.device, logger: logging.Logger):
    """Load CLIP ViT-L/14 from HuggingFace cache (local_files_only)."""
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


class CLIPImageTransform:
    """Adapter: HuggingFace CLIPProcessor as torchvision-style transform."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image):
        inputs = self.processor(images=image, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0)


class CLIPTokenizerAdapter:
    """Adapter: DGM4Dataset-compatible tokenizer interface."""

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
# v1 MLC Head (same architecture as v7/v9/v12 base)
# ============================================================================


class V1MultiLabelClassificationHead(nn.Module):
    """v1's MLC head: 256->128->4 (smaller than default 512->512->4)."""

    def __init__(self,
                 global_feat_dim: int,
                 num_proto_groups: int,
                 num_classes: int = 4,
                 dropout: float = 0.2):
        super().__init__()
        extra_dim = 2 * num_proto_groups  # 8 (img_group + txt_group)
        self.mlp = nn.Sequential(
            nn.Linear(global_feat_dim + extra_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        self.num_proto_groups = num_proto_groups

    def _group_pool(self, attn: torch.Tensor,
                    protos_per_group: int) -> torch.Tensor:
        B = attn.shape[0]
        attn_grouped = attn.view(B, self.num_proto_groups, protos_per_group)
        return attn_grouped.mean(dim=-1)

    def forward(self, global_feat, img_attn, txt_attn, protos_per_group):
        img_group = self._group_pool(img_attn, protos_per_group)
        txt_group = self._group_pool(txt_attn, protos_per_group)
        combined = torch.cat([global_feat, img_group, txt_group], dim=-1)
        return self.mlp(combined)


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
# Auto-detect v12 architecture from checkpoint
# ============================================================================


def detect_v12_architecture(ckpt_state: dict, logger: logging.Logger) -> dict:
    """Inspect checkpoint state dict to detect actual dimensions.

    Returns dict with:
        - global_feat_dim: int (expected 1472 for v19)
        - tgh_in_dim: int (model's internal txt_ground_head, should be 129)
        - tgh_hidden: int
    """
    arch = {}

    # Binary head input dim -> global_feat_dim
    for key in ["binary_head.mlp.0.weight", "binary_head.head.mlp.0.weight"]:
        if key in ckpt_state:
            arch["binary_head_key_prefix"] = key.rsplit(".mlp.0.weight", 1)[0]
            w = ckpt_state[key]
            arch["global_feat_dim"] = w.shape[1]
            arch["binary_hidden"] = w.shape[0]
            logger.info(f"  Detected global_feat_dim={w.shape[1]} from {key}")
            break
    else:
        logger.warning(
            "  Could not detect global_feat_dim, using v19 default 1472")
        arch["global_feat_dim"] = 1472
        arch["binary_hidden"] = 768

    # MLC head
    for key in ["mlc_head.mlp.0.weight", "mlc_head.head.mlp.0.weight"]:
        if key in ckpt_state:
            arch["mlc_head_key_prefix"] = key.rsplit(".mlp.0.weight", 1)[0]
            w = ckpt_state[key]
            arch["mlc_in_dim"] = w.shape[1]
            logger.info(f"  Detected mlc_in_dim={w.shape[1]} from {key}")
            break
    else:
        arch["mlc_in_dim"] = arch["global_feat_dim"] + 8

    # Model's internal txt_ground_head (should remain 129 in v12)
    if "proca.txt_ground_head.0.weight" in ckpt_state:
        w = ckpt_state["proca.txt_ground_head.0.weight"]
        arch["tgh_in_dim"] = w.shape[1]
        arch["tgh_hidden"] = w.shape[0]
        logger.info(
            f"  Detected internal txt_ground_head input_dim={w.shape[1]} "
            f"(expected 129)")
    else:
        arch["tgh_in_dim"] = 129
        arch["tgh_hidden"] = 128

    return arch


def detect_v12_external_head(ckpt: dict, logger: logging.Logger) -> dict:
    """Detect v12_token_head and token_expander dimensions from checkpoint.

    v12 uses v12_token_head (294->192->64->2) and TokenAlignmentExpander(output_dim=32).

    Returns dict with:
        - v12_head_input_dim: int (should be 294)
        - v12_head_hidden_dims: list (should be [192, 64])
        - expander_output_dim: int (should be 32)
        - expander_num_patches: int (256)
    """
    info = {}

    # v12_token_head_state_dict
    v12_head_state = ckpt.get("v12_token_head_state_dict", {})
    if "0.weight" in v12_head_state:
        w0 = v12_head_state["0.weight"]  # [192, 294]
        info["v12_head_input_dim"] = w0.shape[1]
        info["v12_head_hidden1"] = w0.shape[0]
        logger.info(
            f"  v12_token_head: input_dim={w0.shape[1]}, hidden1={w0.shape[0]}"
        )

        if "3.weight" in v12_head_state:
            w3 = v12_head_state["3.weight"]  # [64, 192]
            info["v12_head_hidden2"] = w3.shape[0]
            logger.info(f"  v12_token_head: hidden2={w3.shape[0]}")
        else:
            info["v12_head_hidden2"] = 64

        if "6.weight" in v12_head_state:
            w6 = v12_head_state["6.weight"]  # [2, 64]
            info["v12_head_output_dim"] = w6.shape[0]
            logger.info(f"  v12_token_head: output_dim={w6.shape[0]}")
        else:
            info["v12_head_output_dim"] = 2
    else:
        logger.warning(
            "  v12_token_head_state_dict not found, using defaults (294->192->64->2)"
        )
        info["v12_head_input_dim"] = 294
        info["v12_head_hidden1"] = 192
        info["v12_head_hidden2"] = 64
        info["v12_head_output_dim"] = 2

    # token_expander_state_dict
    expander_state = ckpt.get("token_expander_state_dict", {})
    if expander_state:
        # Detect output_dim from the LAST linear layer
        last_linear_key = None
        for k in sorted(expander_state.keys()):
            if "weight" in k and len(expander_state[k].shape) == 2:
                last_linear_key = k
        if last_linear_key is not None:
            info["expander_output_dim"] = expander_state[
                last_linear_key].shape[0]
            logger.info(
                f"  TokenAlignmentExpander output_dim={info['expander_output_dim']} "
                f"(from {last_linear_key}: {list(expander_state[last_linear_key].shape)})"
            )
        else:
            info["expander_output_dim"] = 32
            logger.info(
                f"  TokenAlignmentExpander output_dim=32 (default for v12)")
    else:
        info["expander_output_dim"] = 32
        logger.warning(
            "  token_expander_state_dict not found, using default output_dim=32"
        )

    # num_patches is always 256 (CLIP ViT-L/14 patches)
    info["expander_num_patches"] = 256

    return info


# ============================================================================
# Detect LoRA target modules from checkpoint keys
# ============================================================================


def detect_lora_targets(ckpt_state: dict, logger: logging.Logger) -> list:
    """Auto-detect which LoRA target modules are present in the checkpoint.

    v12 (same as v9) uses Q,K,V,O,fc1,fc2 (6 targets).

    Returns list of target module names.
    """
    possible_targets = {"q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"}
    found_targets = set()

    for key in ckpt_state:
        if "lora_A" in key or "lora_B" in key:
            for target in possible_targets:
                if target in key:
                    found_targets.add(target)

    found_list = sorted(found_targets)
    if found_list:
        logger.info(
            f"  Auto-detected LoRA targets from checkpoint: {found_list}")
    else:
        # Default to v9/v12 targets
        found_list = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
        logger.warning(
            f"  No LoRA keys found in checkpoint, defaulting to v12 targets: {found_list}"
        )

    return found_list


# ============================================================================
# v12 Token Functions (copied from train_stage3_claam_v12.py)
# ============================================================================


def build_v12_token_head(logger: logging.Logger) -> nn.Sequential:
    """Build the v12 rich token classification head.

    v12 token head input (294-dim):
      txt_deep_features [128]     -- PROCA deep text (round 3)
      token_skip [128]            -- raw token skip (separate channel, v12 new)
      token_align_32d [32]        -- expanded alignment features (was 16 in v7)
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

    v12_params = sum(p.numel() for p in v12_token_head.parameters())
    logger.info(f"  v12_token_head built: {v12_params:,} params")

    return v12_token_head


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
    - token_skip [128]         (raw skip, separate channel)
    - token_align_32d [32]     (expanded from 16 in v7)
    - 4 alignment statistics   (top1, entropy, margin, mass)
    - MLC text prior [2]       (text_swap + text_attr probs)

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
# Build v7_token_head from dimensions (fallback if checkpoint is v7/v9 format)
# ============================================================================


def build_v7_token_head_from_dims(input_dim: int, hidden_dim: int,
                                  logger: logging.Logger) -> nn.Sequential:
    """Build the v7 external token head with detected dimensions."""
    v7_token_head = nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(hidden_dim, 2),
    )
    head_params = sum(p.numel() for p in v7_token_head.parameters())
    logger.info(f"  Built v7_token_head: {input_dim} -> {hidden_dim} -> 2 "
                f"({head_params:,} params)")
    return v7_token_head


# ============================================================================
# Build Model + Load CLAAM v12 Checkpoint
# ============================================================================


def _rebuild_mismatched_modules(model, ckpt_state, arch, cfg, logger):
    """Rebuild model modules to match v12 checkpoint architecture.

    v12 has global_feat_dim=1344 (dead 112-dim removed from v9's 1456).
    The internal txt_ground_head stays at 129-dim.
    """
    from hipronet.model import BinaryDetectionHead

    global_feat_dim = arch["global_feat_dim"]
    tgh_in_dim = arch["tgh_in_dim"]
    tgh_hidden = arch["tgh_hidden"]

    # --- 1. Binary head ---
    if "binary_head.mlp.0.weight" in ckpt_state:
        w = ckpt_state["binary_head.mlp.0.weight"]
        binary_in_dim = w.shape[1]
        binary_hidden = w.shape[0]
        logger.info(f"  Rebuilding binary_head: input_dim={binary_in_dim}, "
                    f"hidden={binary_hidden}")
        model.binary_head = BinaryDetectionHead(
            input_dim=binary_in_dim,
            hidden_dim=binary_hidden,
            dropout=0.2,
        )
    elif "binary_head.head.mlp.0.weight" in ckpt_state:
        w = ckpt_state["binary_head.head.mlp.0.weight"]
        binary_in_dim = w.shape[1]
        binary_hidden = w.shape[0]
        logger.info(
            f"  Rebuilding binary_head (wrapped): input_dim={binary_in_dim}, "
            f"hidden={binary_hidden}")
        model.binary_head = BinaryDetectionHead(
            input_dim=binary_in_dim,
            hidden_dim=binary_hidden,
            dropout=0.2,
        )

    # --- 2. MLC head: detect dims from checkpoint and rebuild to match ---
    mlc_key_prefix = "mlc_head.mlp." if "mlc_head.mlp.0.weight" in ckpt_state else "mlc_head.head.mlp."
    if f"{mlc_key_prefix}0.weight" in ckpt_state:
        w0 = ckpt_state[f"{mlc_key_prefix}0.weight"]
        w3 = ckpt_state[f"{mlc_key_prefix}3.weight"]
        w6 = ckpt_state[f"{mlc_key_prefix}6.weight"]
        mlc_in = w0.shape[1]  # total input dim
        mlc_h1 = w0.shape[0]  # 512
        mlc_h2 = w3.shape[0]  # 512
        mlc_out = w6.shape[0]  # 4
        logger.info(
            f"  Rebuilding mlc_head from ckpt: {mlc_in}->{mlc_h1}->{mlc_h2}->{mlc_out}"
        )
        mlc_gf_dim = mlc_in - 2 * cfg.prototype.num_groups_image
        model.mlc_head.mlp = nn.Sequential(
            nn.Linear(mlc_in, mlc_h1),
            nn.GELU(),
            nn.Dropout(cfg.task_head.dropout),
            nn.Linear(mlc_h1, mlc_h2),
            nn.GELU(),
            nn.Dropout(cfg.task_head.dropout),
            nn.Linear(mlc_h2, mlc_out),
        )

    # --- 3. Rebuild internal txt_ground_head to match checkpoint ---
    # A_NoPROCA_retrain: model has no PROCA submodule, so skip this rebuild.
    if hasattr(model, "proca"):
        logger.info(
            f"  Rebuilding proca.txt_ground_head: input_dim={tgh_in_dim}, "
            f"hidden={tgh_hidden} (model's internal 129-dim head)")
        model.proca.txt_ground_head = nn.Sequential(
            nn.Linear(tgh_in_dim, tgh_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(tgh_hidden, 2),
        )
    else:
        logger.info("  Skipping proca.txt_ground_head rebuild "
                    "(model built with use_proca=False)")

    return global_feat_dim


def build_and_load_claam_v19(
    checkpoint_path: str,
    stage2_dir: str,
    clip_model,
    tokenizer,
    device: torch.device,
    logger: logging.Logger,
    ablation: str = "full",
) -> Tuple[HiProNet, HiProNetConfig, dict, TokenAlignmentExpander,
           nn.Sequential, TextFeaturePyramid, SpanAwareTokenClassifier,
           AdaptiveTokenThreshold]:
    """Build HiProNet and load CLAAM v19 checkpoint with auto-detected architecture.

    Ablation-aware:
      - full: standard v19
      - A1:   replace level2 with DummyLevel2 after build (zero correlation_feat)
      - A2:   skip stage2 load, randomly init prototypes, zero C_ref
      - A3:   build with use_claam=False (smaller binary head)
      - A8:   load stage2 normally, then zero C_ref at inference
    """
    # Build model with v12 config (no fusion, with CLAAM unless A3)
    use_claam_for_ablation = (ablation != "A3")
    cfg = get_default_config(use_fusion=False,
                             use_claam=use_claam_for_ablation)
    cfg.training.data_root = os.path.abspath("./DGM4")
    cfg.training.metadata_dir = os.path.join(cfg.training.data_root,
                                             "metadata")
    cfg.lora.rank = 32

    # A_NoPROCA_retrain: full retrain with PROCA disabled at build time.
    # Mirror the training-time config: cfg.use_proca=False shrinks
    # global_feat_dim by 128 (no proca_bin_proj contribution).
    if ablation == "A_NoPROCA_retrain":
        cfg.use_proca = False
        cfg.task_head.global_feat_dim -= 128

    logger.info(
        f"Building HiProNet (fusion=False, claam={'ON' if use_claam_for_ablation else 'OFF'}, "
        f"proca={'ON' if cfg.use_proca else 'OFF'}, "
        f"lora_r=32, ablation={ablation})...")
    model = build_hipronet(cfg,
                           clip_model=clip_model,
                           clip_type="huggingface",
                           tokenizer=tokenizer)
    model = model.to(device)

    # ABLATION A1: replace Level 2 with DummyLevel2 (zero correlation_feat)
    if ablation == "A1":
        import torch.nn as _nn

        class _DummyLevel2(_nn.Module):

            def __init__(self, feat_dim, K=64):
                super().__init__()
                self.feat_dim = feat_dim
                self.K = K
                self.register_buffer("C_ref", torch.zeros(K, K))
                self.register_buffer("c_ref_initialized", torch.tensor(True))

            def forward(self, gated_img_attn, gated_txt_attn):
                B = gated_img_attn.shape[0]
                d = gated_img_attn.device
                return {
                    "correlation_feat": torch.zeros(B, self.feat_dim,
                                                    device=d),
                    "delta_C": torch.zeros(B, self.K, self.K, device=d),
                    "C": torch.zeros(B, self.K, self.K, device=d),
                }

            def update_c_ref_ema(self, *args, **kwargs):
                pass

            def load_reference_correlation(self, *args, **kwargs):
                pass

            def load_prototypes(self, *args, **kwargs):
                pass

        feat_dim = cfg.correlation.correlation_feat_dim
        model.level2 = _DummyLevel2(feat_dim=feat_dim, K=64).to(device)
        logger.info(f"[ABLATION A1] level2 replaced with DummyLevel2 "
                    f"(zero correlation_feat, dim={feat_dim})")

    # Load Stage 2 artifacts (prototypes + C_ref) -- A2 skips, others load
    if ablation == "A2":
        logger.info(f"[ABLATION A2] Skipping Stage 2 load; "
                    f"randomly initializing prototypes + zeroing C_ref...")
        if hasattr(model, "level2") and hasattr(model.level2,
                                                "img_prototypes"):
            with torch.no_grad():
                model.level2.img_prototypes.copy_(
                    F.normalize(torch.randn_like(model.level2.img_prototypes),
                                dim=-1))
                model.level2.txt_prototypes.copy_(
                    F.normalize(torch.randn_like(model.level2.txt_prototypes),
                                dim=-1))
                if hasattr(model.level2, "C_ref"):
                    model.level2.C_ref.zero_()
                if hasattr(model.level2, "c_ref_initialized"):
                    model.level2.c_ref_initialized.fill_(True)
    else:
        logger.info(f"Loading Stage 2 artifacts from {stage2_dir}...")
        load_stage2_artifacts(model, stage2_dir)
        if ablation == "A8":
            logger.info(f"[ABLATION A8] Zeroing C_ref after Stage 2 load...")
            if hasattr(model, "level2") and hasattr(model.level2, "C_ref"):
                with torch.no_grad():
                    model.level2.C_ref.zero_()

    # Load checkpoint to detect LoRA targets BEFORE injecting LoRA
    logger.info(
        f"Pre-loading checkpoint to detect LoRA targets: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    ckpt_model_state = ckpt["model_state_dict"]

    # Auto-detect LoRA targets from checkpoint
    lora_targets = detect_lora_targets(ckpt_model_state, logger)

    # v12 (same as v9): Override config target_modules BEFORE calling inject_lora
    cfg.lora.target_modules = lora_targets
    model.cfg.lora.target_modules = lora_targets
    logger.info(f"Set LoRA target_modules to: {lora_targets}")

    # Inject LoRA with v12/v9 targets — SKIP for A_FROZEN (trained without LoRA)
    if ablation == "A_FROZEN":
        logger.info("[ABLATION A_FROZEN] SKIPPING LoRA injection — "
                    "checkpoint has no LoRA weights")
    else:
        logger.info(f"Injecting LoRA adapters (rank={cfg.lora.rank}, "
                    f"targets={lora_targets})...")
        model.inject_lora()
    model = model.to(device)

    # Count LoRA params
    lora_params = sum(p.numel() for n, p in model.named_parameters()
                      if "lora_" in n)
    logger.info(f"  LoRA parameters: {lora_params:,} ({lora_params/1e6:.1f}M)")

    # Checkpoint metadata
    epoch = ckpt.get("epoch", "?")
    val_metrics = ckpt.get("val_metrics", {})
    logger.info(f"  Checkpoint epoch: {epoch}")
    logger.info(f"  Job: {ckpt.get('job', '?')}")
    logger.info(f"  Version: {ckpt.get('version', '?')}")
    logger.info(f"  Features: {ckpt.get('features', [])}")
    if isinstance(val_metrics, dict):
        logger.info(f"  Val AUC: {val_metrics.get('AUC', '?')}")
        logger.info(f"  Val ACC: {val_metrics.get('ACC', '?')}")
        logger.info(f"  Val mAP: {val_metrics.get('mAP', '?')}")
        logger.info(f"  Val IoU_mean: {val_metrics.get('IoU_mean', '?')}")
        logger.info(f"  Val F1_tok: {val_metrics.get('F1_tok', '?')}")

    # Auto-detect architecture from checkpoint
    logger.info("Auto-detecting v12 architecture from checkpoint weights...")
    arch = detect_v12_architecture(ckpt_model_state, logger)

    # Detect external head dimensions
    logger.info("Detecting v12 external head dimensions...")
    head_info = detect_v12_external_head(ckpt, logger)
    arch.update(head_info)

    # Rebuild mismatched modules
    logger.info("Rebuilding modules to match v12 checkpoint architecture...")
    _rebuild_mismatched_modules(model, ckpt_model_state, arch, cfg, logger)
    model = model.to(device)

    # Load model state dict (permissive)
    model_state = model.state_dict()
    filtered_state = {}
    skipped = []

    for k, v in ckpt_model_state.items():
        if k not in model_state:
            continue
        if v.shape == model_state[k].shape:
            filtered_state[k] = v
        else:
            skipped.append(
                f"{k}: ckpt={list(v.shape)} vs model={list(model_state[k].shape)}"
            )

    missing, unexpected = model.load_state_dict(filtered_state, strict=False)
    logger.info(f"  Loaded: {len(filtered_state)} keys matched")
    if skipped:
        logger.info(f"  Skipped {len(skipped)} size mismatches:")
        for s in skipped:
            logger.info(f"    {s}")
    if missing:
        important_missing = [
            k for k in missing
            if 'self_attn_forensics' not in k and 'momentum_txt_head' not in k
        ]
        if important_missing:
            logger.info(
                f"  Important missing keys ({len(important_missing)}):")
            for m in important_missing[:15]:
                logger.info(f"    {m}")
        sa_missing = [k for k in missing if 'self_attn_forensics' in k]
        if sa_missing:
            logger.info(
                f"  Expected missing (self_attn_forensics): {len(sa_missing)} keys"
            )

    # --- Load v12 external modules ---
    # TokenAlignmentExpander (output_dim=32 for v12)
    expander_output_dim = arch["expander_output_dim"]
    expander_num_patches = arch["expander_num_patches"]
    token_expander = TokenAlignmentExpander(
        num_patches=expander_num_patches,
        output_dim=expander_output_dim,
    ).to(device)
    if "token_expander_state_dict" in ckpt:
        token_expander.load_state_dict(ckpt["token_expander_state_dict"])
        exp_params = sum(p.numel() for p in token_expander.parameters())
        logger.info(
            f"  Loaded TokenAlignmentExpander: {exp_params:,} params, "
            f"num_patches={expander_num_patches}, output_dim={expander_output_dim}"
        )
    else:
        logger.warning(
            "  TokenAlignmentExpander weights not found in checkpoint!")

    # v12_token_head (294 -> 192 -> 64 -> 2)
    v12_token_head = build_v12_token_head(logger).to(device)
    if "v12_token_head_state_dict" in ckpt:
        v12_token_head.load_state_dict(ckpt["v12_token_head_state_dict"])
        head_params = sum(p.numel() for p in v12_token_head.parameters())
        logger.info(f"  Loaded v12_token_head: {head_params:,} params")
    else:
        # Fallback: check for v7_token_head_state_dict (should not happen for v12)
        if "v7_token_head_state_dict" in ckpt:
            logger.warning(
                "  v12_token_head_state_dict not found! Found v7_token_head_state_dict."
            )
            logger.warning(
                "  This checkpoint may be a v7/v9 checkpoint, not v12!")
        else:
            logger.warning("  v12_token_head weights not found in checkpoint!")

    # --- Load v15 modules ---
    text_pyramid, span_classifier, adaptive_threshold = build_v15_modules(
        logger, device)

    # Load v15 module weights from checkpoint
    if "text_pyramid_state_dict" in ckpt:
        text_pyramid.load_state_dict(ckpt["text_pyramid_state_dict"])
        logger.info(f"  Loaded TextFeaturePyramid from checkpoint")
    else:
        logger.warning("  text_pyramid_state_dict not found in checkpoint!")

    if "span_classifier_state_dict" in ckpt:
        span_classifier.load_state_dict(ckpt["span_classifier_state_dict"])
        logger.info(f"  Loaded SpanAwareTokenClassifier from checkpoint")
    else:
        logger.warning("  span_classifier_state_dict not found in checkpoint!")

    if "adaptive_threshold_state_dict" in ckpt:
        adaptive_threshold.load_state_dict(
            ckpt["adaptive_threshold_state_dict"])
        logger.info(f"  Loaded AdaptiveTokenThreshold from checkpoint")
    else:
        logger.warning(
            "  adaptive_threshold_state_dict not found in checkpoint!")

    # --- Load EMA weights (v19 used EMA for validation) ---
    ckpt_dir = os.path.dirname(checkpoint_path)
    ema_candidates = [
        os.path.join(ckpt_dir, "ema_best.pt"),
        os.path.join(ckpt_dir, "ema_ep19_auc9646_best.pt"),
    ]
    ema_path = next((p for p in ema_candidates if os.path.exists(p)),
                    ema_candidates[0])
    if os.path.exists(ema_path):
        logger.info(f"Loading EMA weights from {ema_path}")
        ema_state = torch.load(ema_path, map_location=device)
        # Apply EMA weights to all modules
        module_map = {
            "model": model,
            "contrastive_head": None,  # Not used at inference
            "token_expander": token_expander,
            "v12_token_head": v12_token_head,
            "text_pyramid": text_pyramid,
            "span_classifier": span_classifier,
            "adaptive_threshold": adaptive_threshold,
        }
        applied_count = 0
        skipped_count = 0
        for key, value in ema_state.items():
            parts = key.split(".", 1)
            if len(parts) < 2:
                skipped_count += 1
                continue
            module_name = parts[0]
            param_name = parts[1]
            if module_name in module_map and module_map[
                    module_name] is not None:
                mod = module_map[module_name]
                try:
                    # Navigate to the parameter
                    obj = mod
                    for attr in param_name.split(".")[:-1]:
                        obj = getattr(obj, attr)
                    leaf = param_name.split(".")[-1]
                    getattr(obj, leaf).data.copy_(value)
                    applied_count += 1
                except (AttributeError, RuntimeError) as e:
                    skipped_count += 1
            else:
                skipped_count += 1
        logger.info(
            f"  EMA weights applied: {applied_count} params, skipped: {skipped_count}"
        )
    else:
        logger.warning(
            f"  EMA weights not found at {ema_path}, using checkpoint weights directly"
        )

    # Parameter counts
    counts = model.count_parameters()
    total_trainable = counts["_TOTAL"]["trainable"]
    total_frozen = counts["_TOTAL"]["frozen"]
    logger.info(f"  Model params: Trainable={total_trainable/1e6:.1f}M, "
                f"Frozen={total_frozen/1e6:.1f}M")

    v19_ext_params = (sum(p.numel() for p in token_expander.parameters()) +
                      sum(p.numel() for p in v12_token_head.parameters()) +
                      sum(p.numel() for p in text_pyramid.parameters()) +
                      sum(p.numel() for p in span_classifier.parameters()) +
                      sum(p.numel() for p in adaptive_threshold.parameters()))
    logger.info(
        f"  v19 external params: {v19_ext_params:,} "
        f"(token_expander + v12_token_head + text_pyramid + span_classifier + adaptive_threshold)"
    )

    # ================================================================
    # Inference-time component-stripping ablations (post-EMA load)
    # ================================================================
    if ablation == "A_RAWCLIP":
        # Zero the 512-d raw_clip_feat slice in global_feat (35% of binary input).
        import torch.nn as _nn

        class _ZeroRawCLIP(_nn.Module):

            def forward(self, img_cls, txt_cls):
                return torch.zeros(img_cls.shape[0],
                                   512,
                                   device=img_cls.device,
                                   dtype=img_cls.dtype)

        model.raw_clip_proj = _ZeroRawCLIP().to(device)
        logger.info(
            "[ABLATION A_RAWCLIP] raw_clip_proj replaced with zero stub")

    elif ablation == "A_NoPROCA":
        # Zero PROCA's contributions to binary head (128-d) and MLC head (4-d).
        # PROCA's bbox + token_logits still come through normally; this isolates
        # the v19 FIX 3 contribution (cls_residual into global_feat / mlc_logits).
        import torch.nn as _nn

        class _ZeroLin(_nn.Module):

            def __init__(self, out_dim):
                super().__init__()
                self.out_dim = out_dim

            def forward(self, x):
                return torch.zeros(x.shape[0],
                                   self.out_dim,
                                   device=x.device,
                                   dtype=x.dtype)

        if hasattr(model, "proca_bin_proj"):
            model.proca_bin_proj = _ZeroLin(128).to(device)
        if hasattr(model, "proca_cls_proj"):
            num_mlc = model.proca_cls_proj.out_features
            model.proca_cls_proj = _ZeroLin(num_mlc).to(device)
        logger.info(
            "[ABLATION A_NoPROCA] proca_bin_proj + proca_cls_proj zeroed "
            "(v19 FIX 3 contribution removed)")

    elif ablation == "A_GATING":
        # Bypass AdaptivePrototypeGating: pass img_attn / txt_attn unchanged.
        import torch.nn as _nn

        class _IdentityGate(_nn.Module):

            def forward(self, pre_gate_feat, img_attn, txt_attn):
                return img_attn, txt_attn

        model.gating = _IdentityGate().to(device)
        logger.info(
            "[ABLATION A_GATING] AdaptivePrototypeGating replaced with identity passthrough"
        )

    elif ablation == "A_NoL1":
        # Zero img_proto_out + txt_proto_out (512-d L1 slice in global_feat).
        # Symmetric counterpart to A_RAWCLIP. Uses forward hook on level1.
        def _zero_l1_hook(_module, _args, output):
            output["img_proto_out"] = torch.zeros_like(output["img_proto_out"])
            output["txt_proto_out"] = torch.zeros_like(output["txt_proto_out"])
            return output

        model.level1.register_forward_hook(_zero_l1_hook)
        logger.info(
            "[ABLATION A_NoL1] level1 img_proto_out + txt_proto_out zeroed (512-d slice)"
        )

    elif ablation == "A_NoHier":
        # Zero L1 (512d) + L2 (128d) simultaneously: 640-d hierarchy slice off.
        def _zero_l1_hook(_module, _args, output):
            output["img_proto_out"] = torch.zeros_like(output["img_proto_out"])
            output["txt_proto_out"] = torch.zeros_like(output["txt_proto_out"])
            return output

        def _zero_l2_hook(_module, _args, output):
            output["correlation_feat"] = torch.zeros_like(
                output["correlation_feat"])
            return output

        model.level1.register_forward_hook(_zero_l1_hook)
        model.level2.register_forward_hook(_zero_l2_hook)
        logger.info(
            "[ABLATION A_NoHier] L1 (512d) + L2 (128d) zeroed — full hierarchy off"
        )

    elif ablation == "A_NoLoRA":
        # Disable LoRA delta in every LoRALinear by setting scaling=0.
        # CLIP backbone reverts to its frozen pretrained behavior; heads,
        # prototypes, CLAAM, PROCA keep their trained weights.
        from hipronet.model import LoRALinear
        n_disabled = 0
        for name, mod in model.named_modules():
            if isinstance(mod, LoRALinear):
                mod.scaling = 0.0
                n_disabled += 1
        logger.info(
            f"[ABLATION A_NoLoRA] Disabled LoRA delta on {n_disabled} LoRALinear modules "
            f"(scaling=0). CLIP backbone is now effectively frozen at inference."
        )

    model.eval()
    token_expander.eval()
    v12_token_head.eval()
    text_pyramid.eval()
    span_classifier.eval()
    adaptive_threshold.eval()

    return model, cfg, arch, token_expander, v12_token_head, text_pyramid, span_classifier, adaptive_threshold


# ============================================================================
# v19 Forward Pass (model + post-forward token recomputation with v15 pipeline)
# ============================================================================


def run_model_with_v19(model,
                       images,
                       text_ids,
                       attention_mask,
                       token_expander,
                       text_pyramid,
                       span_classifier,
                       return_intermediates=True):
    """Run model.forward() then recompute token_logits with v15 pipeline.

    v19 retains the v15 token pipeline (422-dim features + span-aware conv
    classifier) unchanged. The model must return txt_hidden_states for the
    TextFeaturePyramid.

    Returns the model output dict with recomputed token_logits.
    """
    model_output = model(
        images=images,
        text_ids=text_ids,
        attention_mask=attention_mask,
        return_intermediates=return_intermediates,
    )

    # v19: recompute token_logits with v15 pipeline (422-dim + span conv)
    recompute_token_logits_v15(model_output,
                               token_expander,
                               text_pyramid,
                               span_classifier,
                               attention_mask,
                               mlc_logits=model_output.get("mlc_logits"))

    return model_output


# ============================================================================
# Threshold Calibration on VAL Set (binary + token)
# ============================================================================


@torch.no_grad()
def calibrate_thresholds(
    model: HiProNet,
    token_expander: TokenAlignmentExpander,
    text_pyramid: TextFeaturePyramid,
    span_classifier: SpanAwareTokenClassifier,
    val_loader: DataLoader,
    device: torch.device,
    logger: logging.Logger,
) -> Tuple[float, float, float, float]:
    """Run inference on val set to find optimal thresholds.

    Calibrates:
      1. binary_threshold: for best ACC (sweep 0.30-0.70)
      2. token_threshold: for best F1_tok (sweep 0.30-0.70)

    Returns:
        (best_binary_thresh, best_binary_acc, best_token_thresh, best_token_f1)
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 2: Threshold Calibration on VAL Set")
    logger.info("=" * 60)

    model.eval()
    token_expander.eval()
    text_pyramid.eval()
    span_classifier.eval()

    all_binary_probs = []
    all_binary_labels = []
    all_token_probs = []
    all_token_labels = []
    all_attention_masks = []

    pbar = tqdm(val_loader, desc="Val inference", total=len(val_loader))
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        text_ids = batch["text_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        binary_labels = batch["binary_label"].numpy()
        token_labels = batch["token_labels"]  # [B, 77]

        with torch.cuda.amp.autocast():
            model_output = run_model_with_v19(
                model,
                images,
                text_ids,
                attention_mask,
                token_expander,
                text_pyramid,
                span_classifier,
                return_intermediates=True,
            )

        probs = F.softmax(model_output["binary_logits"],
                          dim=1)[:, 1].cpu().numpy()
        all_binary_probs.append(probs)
        all_binary_labels.append(binary_labels)

        # Token probabilities: softmax over class dim, take manipulated class
        tok_probs = F.softmax(model_output["token_logits"],
                              dim=-1)[:, :, 1].cpu()  # [B, 77]
        all_token_probs.append(tok_probs)
        all_token_labels.append(token_labels)
        all_attention_masks.append(attention_mask.cpu())

    all_binary_probs = np.concatenate(all_binary_probs)
    all_binary_labels = np.concatenate(all_binary_labels)
    all_token_probs = torch.cat(all_token_probs, dim=0)  # [N, 77]
    all_token_labels = torch.cat(all_token_labels, dim=0)  # [N, 77]
    all_attention_masks = torch.cat(all_attention_masks, dim=0)  # [N, 77]

    logger.info(f"Val set: {len(all_binary_labels)} samples")

    # --- Binary threshold calibration ---
    best_binary_thresh = 0.50
    best_binary_acc = 0.0
    for thresh in np.arange(0.30, 0.71, 0.01):
        preds = (all_binary_probs >= thresh).astype(int)
        acc = (preds == all_binary_labels).mean() * 100
        if acc > best_binary_acc:
            best_binary_acc = acc
            best_binary_thresh = thresh

    from sklearn.metrics import roc_auc_score
    val_auc = roc_auc_score(all_binary_labels, all_binary_probs) * 100
    acc_at_50 = ((all_binary_probs >= 0.50).astype(int)
                 == all_binary_labels).mean() * 100

    logger.info(f"  Binary threshold calibration:")
    logger.info(f"    Val AUC: {val_auc:.2f}%")
    logger.info(f"    Val ACC@0.50: {acc_at_50:.2f}%")
    logger.info(f"    Optimal binary thresh: {best_binary_thresh:.2f} "
                f"(val ACC: {best_binary_acc:.2f}%)")
    logger.info(f"    Improvement: +{best_binary_acc - acc_at_50:.2f}%")

    # --- Token threshold calibration ---
    # Flatten valid tokens (where attention_mask=1 and token_labels >= 0)
    valid_mask = (all_attention_masks == 1) & (all_token_labels >= 0
                                               )  # [N, 77]
    flat_tok_probs = all_token_probs[valid_mask].numpy()
    flat_tok_labels = all_token_labels[valid_mask].numpy()

    best_token_thresh = 0.50
    best_token_f1 = 0.0

    for thresh in np.arange(0.30, 0.71, 0.01):
        tok_preds = (flat_tok_probs >= thresh).astype(int)
        # Compute F1
        tp = ((tok_preds == 1) & (flat_tok_labels == 1)).sum()
        fp = ((tok_preds == 1) & (flat_tok_labels == 0)).sum()
        fn = ((tok_preds == 0) & (flat_tok_labels == 1)).sum()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        if f1 > best_token_f1:
            best_token_f1 = f1
            best_token_thresh = thresh

    # F1 at default 0.50
    tok_preds_50 = (flat_tok_probs >= 0.50).astype(int)
    tp_50 = ((tok_preds_50 == 1) & (flat_tok_labels == 1)).sum()
    fp_50 = ((tok_preds_50 == 1) & (flat_tok_labels == 0)).sum()
    fn_50 = ((tok_preds_50 == 0) & (flat_tok_labels == 1)).sum()
    p_50 = tp_50 / max(tp_50 + fp_50, 1)
    r_50 = tp_50 / max(tp_50 + fn_50, 1)
    f1_50 = 2 * p_50 * r_50 / max(p_50 + r_50, 1e-8)

    logger.info(f"  Token threshold calibration:")
    logger.info(f"    Valid tokens: {valid_mask.sum().item():,}")
    logger.info(f"    F1_tok@0.50: {f1_50*100:.2f}%")
    logger.info(f"    Optimal token thresh: {best_token_thresh:.2f} "
                f"(val F1_tok: {best_token_f1*100:.2f}%)")
    logger.info(f"    Improvement: +{(best_token_f1 - f1_50)*100:.2f}%")

    return best_binary_thresh, best_binary_acc, best_token_thresh, best_token_f1 * 100


# ============================================================================
# Test Inference -- Multiple evaluation modes for comparison table
# ============================================================================


@torch.no_grad()
def run_test_inference(
    model: HiProNet,
    token_expander: TokenAlignmentExpander,
    text_pyramid: TextFeaturePyramid,
    span_classifier: SpanAwareTokenClassifier,
    test_loader: DataLoader,
    device: torch.device,
    best_binary_thresh: float,
    best_token_thresh: float,
    mlc_gate_thresh: float,
    logger: logging.Logger,
    enable_tta: bool = True,
    split_name: str = "test",
) -> Dict[str, Dict[str, float]]:
    """Run full inference with multiple evaluation configurations.

    Runs inference once (with optional TTA), then evaluates with different
    post-processing configs to build a comparison table:

      1. v19_ep19_raw    -- argmax, no TTA, no threshold calibration (FAIR)
      2. v19_ep19_tta    -- horizontal flip TTA
      3. v19_ep19_tuned  -- TTA + threshold calibration + MLC gate 0.65

    Returns:
        Dict mapping config_name -> metrics_dict
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"STEP 3: {split_name.upper()} Set Inference (CLAAM v19 ep19)")
    logger.info("=" * 60)
    logger.info(f"  Binary threshold: {best_binary_thresh:.2f}")
    logger.info(f"  Token threshold:  {best_token_thresh:.2f}")
    logger.info(f"  MLC gate thresh:  {mlc_gate_thresh:.2f}")
    logger.info(f"  TTA: {'enabled' if enable_tta else 'disabled'}")
    logger.info(
        f"  Viterbi: DISABLED (v12 CRF weight=0, inherited from v9/v7)")
    logger.info(f"  Soft MLC suppression: enabled (v6)")
    logger.info(f"  IoU >= 0.5: enabled (v6)")
    logger.info(f"  Batch size: {test_loader.batch_size}")
    logger.info(f"  Total batches: {len(test_loader)}")

    model.eval()
    token_expander.eval()
    text_pyramid.eval()
    span_classifier.eval()

    # Collect all outputs for multi-config evaluation
    all_binary_logits = []
    all_mlc_logits = []
    all_bbox = []
    all_token_logits = []
    all_binary_labels = []
    all_mlc_labels = []
    all_gt_bbox = []
    all_token_labels = []

    # TTA outputs (if enabled)
    all_binary_logits_tta = []
    all_mlc_logits_tta = []
    all_bbox_tta = []
    all_token_logits_tta = []

    start_time = time.time()
    pbar = tqdm(test_loader,
                desc=f"{split_name} inference",
                total=len(test_loader))

    for batch_idx, batch in enumerate(pbar):
        images = batch["image"].to(device, non_blocking=True)
        text_ids = batch["text_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        # --- Original forward pass (v19) ---
        with torch.cuda.amp.autocast():
            out_orig = run_model_with_v19(
                model,
                images,
                text_ids,
                attention_mask,
                token_expander,
                text_pyramid,
                span_classifier,
                return_intermediates=True,
            )

        # Store original outputs
        all_binary_logits.append(out_orig["binary_logits"].cpu())
        all_mlc_logits.append(out_orig["mlc_logits"].cpu())
        all_bbox.append(out_orig["bbox"].cpu())
        all_token_logits.append(out_orig["token_logits"].cpu())

        # Store targets
        all_binary_labels.append(batch["binary_label"])
        all_mlc_labels.append(batch["mlc_label"])
        all_gt_bbox.append(batch["bbox"])
        all_token_labels.append(batch["token_labels"])

        # --- TTA: Horizontal flip ---
        if enable_tta:
            images_flip = torch.flip(images, dims=[-1])
            with torch.cuda.amp.autocast():
                out_flip = run_model_with_v19(
                    model,
                    images_flip,
                    text_ids,
                    attention_mask,
                    token_expander,
                    text_pyramid,
                    span_classifier,
                    return_intermediates=True,
                )

            # Average binary/mlc logits
            tta_binary = 0.5 * (out_orig["binary_logits"] +
                                out_flip["binary_logits"])
            tta_mlc = 0.5 * (out_orig["mlc_logits"] + out_flip["mlc_logits"])

            # Mirror bbox cx and average
            bbox_flip = out_flip["bbox"].clone()
            bbox_flip[:, 0] = 1.0 - bbox_flip[:, 0]
            tta_bbox = 0.5 * (out_orig["bbox"] + bbox_flip)

            # Average token logits (text is same for both passes)
            tta_token = 0.5 * (out_orig["token_logits"] +
                               out_flip["token_logits"])

            all_binary_logits_tta.append(tta_binary.cpu())
            all_mlc_logits_tta.append(tta_mlc.cpu())
            all_bbox_tta.append(tta_bbox.cpu())
            all_token_logits_tta.append(tta_token.cpu())

        if (batch_idx + 1) % 50 == 0:
            elapsed = time.time() - start_time
            eta = elapsed / (batch_idx + 1) * (len(test_loader) - batch_idx -
                                               1)
            pbar.set_postfix({"ETA": f"{eta/60:.1f}m"})

    elapsed = time.time() - start_time
    logger.info(
        f"{split_name} inference complete: {elapsed:.1f}s ({elapsed/60:.1f}m)")

    # Concatenate all outputs
    all_binary_logits = torch.cat(all_binary_logits, dim=0)
    all_mlc_logits = torch.cat(all_mlc_logits, dim=0)
    all_bbox = torch.cat(all_bbox, dim=0)
    all_token_logits = torch.cat(all_token_logits, dim=0)
    all_binary_labels = torch.cat(all_binary_labels, dim=0)
    all_mlc_labels = torch.cat(all_mlc_labels, dim=0)
    all_gt_bbox = torch.cat(all_gt_bbox, dim=0)
    all_token_labels = torch.cat(all_token_labels, dim=0)

    if enable_tta:
        all_binary_logits_tta = torch.cat(all_binary_logits_tta, dim=0)
        all_mlc_logits_tta = torch.cat(all_mlc_logits_tta, dim=0)
        all_bbox_tta = torch.cat(all_bbox_tta, dim=0)
        all_token_logits_tta = torch.cat(all_token_logits_tta, dim=0)

    # --- Evaluate with multiple configurations ---
    results = {}

    def _evaluate_config(name,
                         binary_logits,
                         mlc_logits,
                         bbox,
                         token_logits,
                         use_binary_thresh=False,
                         use_token_thresh=False,
                         use_mlc_gate=False):
        """Run DGM4Evaluator with given outputs."""
        evaluator = DGM4Evaluator()
        # v19: no Viterbi (CRF weight=0, inherited from v12/v9/v7)
        evaluator.use_viterbi = False

        # Process in chunks to avoid memory issues
        B = binary_logits.shape[0]
        chunk_size = test_loader.batch_size
        for start in range(0, B, chunk_size):
            end = min(start + chunk_size, B)

            eval_token_logits = token_logits[start:end].to(device)

            # If using token threshold, shift logits to reflect the threshold
            # DGM4Evaluator uses argmax, so we adjust the manipulated class logit
            if use_token_thresh and best_token_thresh != 0.50:
                # Convert to probs, apply threshold, convert back to pseudo-logits
                tok_probs = F.softmax(eval_token_logits, dim=-1)  # [B, 77, 2]
                manip_prob = tok_probs[:, :, 1]  # [B, 77]
                # Shift: mark as manipulated if prob >= token_thresh
                adjusted_manip = (manip_prob >= best_token_thresh).float()
                # Create adjusted logits that reflect the thresholded decision
                eval_token_logits = torch.stack(
                    [
                        1.0 - adjusted_manip,
                        adjusted_manip,
                    ], dim=-1) * 10.0  # Scale to make argmax clear

            # MLC gate suppression: if MLC confidence is below gate threshold,
            # suppress token predictions for that sample
            if use_mlc_gate:
                batch_mlc = mlc_logits[start:end].to(device)
                # MLC text channels: text_swap (idx=2), text_attr (idx=3)
                text_mlc_probs = torch.sigmoid(batch_mlc[:, 2:4])  # [B, 2]
                max_text_prob = text_mlc_probs.max(dim=1).values  # [B]
                # Suppress tokens for samples where MLC text confidence < gate
                suppress_mask = (max_text_prob < mlc_gate_thresh)  # [B]
                if suppress_mask.any():
                    # Set token logits to "all original" for suppressed samples
                    suppress_logits = torch.zeros_like(
                        eval_token_logits[suppress_mask])
                    suppress_logits[:, :, 0] = 10.0  # class 0 = original
                    eval_token_logits[suppress_mask] = suppress_logits

            eval_output = {
                "binary_logits": binary_logits[start:end].to(device),
                "mlc_logits": mlc_logits[start:end].to(device),
                "bbox": bbox[start:end].to(device),
                "token_logits": eval_token_logits,
            }
            eval_targets = {
                "binary_labels": all_binary_labels[start:end].to(device),
                "mlc_labels": all_mlc_labels[start:end].to(device),
                "bbox": all_gt_bbox[start:end].to(device),
                "token_labels": all_token_labels[start:end].to(device),
            }
            evaluator.update(eval_output, eval_targets)

        metrics = evaluator.compute()

        # Threshold-calibrated ACC
        probs = F.softmax(binary_logits, dim=1)[:, 1].numpy()
        labels = all_binary_labels.numpy()

        if use_binary_thresh:
            thresh_preds = (probs >= best_binary_thresh).astype(int)
        else:
            thresh_preds = (probs >= 0.50).astype(int)
        thresh_acc = (thresh_preds == labels).mean() * 100

        metrics["ACC_base_argmax"] = metrics["ACC"]
        if use_binary_thresh:
            metrics["ACC_thresh"] = thresh_acc
            metrics["ACC"] = thresh_acc  # use calibrated ACC as primary

        # EER + AUC
        from sklearn.metrics import roc_auc_score, roc_curve
        from scipy.optimize import brentq
        from scipy.interpolate import interp1d
        test_auc = roc_auc_score(labels, probs) * 100
        fpr, tpr, _ = roc_curve(labels, probs)
        try:
            eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)
                         (x), 0.0, 1.0) * 100
        except ValueError:
            eer = 50.0
        metrics["AUC"] = test_auc
        metrics["EER"] = eer

        logger.info(f"\n  [{name}]")
        for k, v in sorted(metrics.items()):
            if k not in ("ACC_base_argmax", "ACC_thresh"):
                logger.info(f"    {k}: {v:.2f}")

        return metrics

    # Config 1: v19_ep19 raw (argmax, no TTA, no threshold) -- FAIR number for paper
    logger.info("\nEvaluating multiple configurations...")
    results["v19_ep19_raw"] = _evaluate_config(
        "v19 ep19 raw (argmax, no TTA) -- FAIR",
        all_binary_logits,
        all_mlc_logits,
        all_bbox,
        all_token_logits,
        use_binary_thresh=False,
        use_token_thresh=False,
        use_mlc_gate=False,
    )

    # Config 2: v19_ep19 + TTA
    if enable_tta:
        results["v19_ep19_tta"] = _evaluate_config(
            "v19 ep19 + TTA",
            all_binary_logits_tta,
            all_mlc_logits_tta,
            all_bbox_tta,
            all_token_logits_tta,
            use_binary_thresh=False,
            use_token_thresh=False,
            use_mlc_gate=False,
        )

    # Config 3: v19_ep19 tuned (TTA + threshold + MLC gate 0.65)
    if enable_tta:
        results["v19_ep19_tuned"] = _evaluate_config(
            "v19 ep19 TUNED (TTA + thresh + MLC gate 0.65)",
            all_binary_logits_tta,
            all_mlc_logits_tta,
            all_bbox_tta,
            all_token_logits_tta,
            use_binary_thresh=True,
            use_token_thresh=True,
            use_mlc_gate=True,
        )
    else:
        # If TTA disabled, use raw logits with threshold + gate
        results["v19_ep19_tuned"] = _evaluate_config(
            "v19 ep19 TUNED (thresh + MLC gate 0.65, no TTA)",
            all_binary_logits,
            all_mlc_logits,
            all_bbox,
            all_token_logits,
            use_binary_thresh=True,
            use_token_thresh=True,
            use_mlc_gate=True,
        )

    return results


# ============================================================================
# Comparison Table
# ============================================================================


def print_comparison_table(
    all_results: Dict[str, Dict[str, float]],
    binary_thresh: float,
    token_thresh: float,
    mlc_gate_thresh: float,
    logger: logging.Logger,
):
    """Print formatted comparison table across configs and vs HAMMER/ASAP."""

    # HAMMER SOTA numbers from DGM4 Table 2
    hammer = {
        "AUC": 93.19,
        "ACC": 86.39,
        "mAP": 86.22,
        "CF1": 83.41,
        "OF1": 85.98,
        "IoU_mean": 75.79,
        "IoU_50": 83.75,
        "IoU_75": 57.17,
        "Precision_tok": 67.02,
        "Recall_tok": 75.93,
        "F1_tok": 71.35,
    }

    # ASAP numbers (current SOTA from literature, if available)
    asap = {
        "AUC": 94.20,
        "ACC": 87.50,
        "mAP": 87.30,
        "CF1": 84.10,
        "OF1": 86.90,
        "IoU_mean": 77.80,
        "IoU_50": 85.20,
        "IoU_75": 59.80,
        "F1_tok": 72.50,
    }

    # v9 test results (best, raw -- for comparison)
    v9_raw = {
        "AUC": 93.38,
    }

    # v1 test results (TTA) for reference
    v1_test = {
        "AUC": 92.82,
        "ACC": 85.45,
        "mAP": 84.74,
        "OF1": 81.01,
        "IoU_mean": 76.64,
        "IoU_50": 83.82,
        "Precision_tok": 76.93,
        "F1_tok": 65.86,
    }

    key_metrics = [
        "AUC",
        "ACC",
        "EER",
        "mAP",
        "CF1",
        "OF1",
        "IoU_mean",
        "IoU_50",
        "IoU_75",
        "Precision_tok",
        "Recall_tok",
        "F1_tok",
    ]

    logger.info("")
    logger.info("=" * 140)
    logger.info(f"FINAL RESULTS -- CLAAM v19 Epoch 13")
    logger.info(
        f"  (v18 base + 8 architectural fixes: CLAAM gradient restored, widened binary head, PROCA cls_residual)"
    )
    logger.info("=" * 140)
    logger.info("")

    # Determine which configs to show
    config_names = list(all_results.keys())
    config_labels = {
        "v19_ep19_raw": "v19 raw*",
        "v19_ep19_tta": "v19+TTA",
        "v19_ep19_tuned": "v19 TUNED",
    }

    # Header
    col_w = 10
    header = f"{'Metric':<16}"
    for cn in config_names:
        label = config_labels.get(cn, cn)
        header += f" {label:>{col_w}}"
    header += f" {'HAMMER':>{col_w}} {'ASAP':>{col_w}} {'vs HAM':>{col_w}} {'vs ASAP':>{col_w}}"
    logger.info(header)
    logger.info("-" * len(header))

    # Use v19_ep19_raw for the FAIR delta comparison (primary paper number)
    fair_config = "v19_ep19_raw"

    for metric in key_metrics:
        row = f"  {metric:<14}"
        for cn in config_names:
            val = all_results[cn].get(metric, 0.0)
            row += f" {val:>{col_w}.2f}"

        h_val = hammer.get(metric)
        a_val = asap.get(metric)
        fair_val = all_results[fair_config].get(metric, 0.0)

        if h_val is not None:
            row += f" {h_val:>{col_w}.2f}"
        else:
            row += f" {'--':>{col_w}}"

        if a_val is not None:
            row += f" {a_val:>{col_w}.2f}"
        else:
            row += f" {'--':>{col_w}}"

        # Delta vs HAMMER (using v19_ep19_raw FAIR number)
        if h_val is not None:
            delta_h = fair_val - h_val
            sign_h = "+" if delta_h >= 0 else ""
            row += f" {sign_h}{delta_h:>{col_w-1}.2f}"
        else:
            row += f" {'--':>{col_w}}"

        # Delta vs ASAP
        if a_val is not None:
            delta_a = fair_val - a_val
            sign_a = "+" if delta_a >= 0 else ""
            row += f" {sign_a}{delta_a:>{col_w-1}.2f}"
        else:
            row += f" {'--':>{col_w}}"

        logger.info(row)

    logger.info("")
    logger.info("-" * len(header))
    logger.info(
        "  * v19_raw is the FAIR comparison number (no TTA, no threshold)")
    logger.info("    TTA and tuned results go in the ablation table")

    # Show ACC improvement from threshold calibration
    if "v19_ep19_tuned" in all_results:
        best = all_results["v19_ep19_tuned"]
    else:
        best = all_results["v19_ep19_raw"]
    logger.info(
        f"  ACC (argmax, no thresh cal): {best.get('ACC_base_argmax', 0):.2f}%"
    )
    acc_improvement = best.get('ACC', 0) - best.get('ACC_base_argmax', 0)
    logger.info(
        f"  ACC improvement from binary thresh: +{acc_improvement:.2f}%")

    logger.info("")
    logger.info("Post-processing applied:")
    logger.info(
        f"  [x] Soft MLC suppression: sigmoid(4*(score-0.5)) gate (v6)")
    logger.info(f"  [x] IoU >= 0.5 (non-strict, matches HAMMER protocol) (v6)")
    logger.info(f"  [ ] Viterbi CRF decode: DISABLED (v12 CRF weight=0)")
    logger.info(
        f"  [x] Binary threshold calibration (thresh={binary_thresh:.2f})")
    logger.info(
        f"  [x] Token threshold calibration (thresh={token_thresh:.2f})")
    logger.info(f"  [x] MLC gate threshold: {mlc_gate_thresh:.2f}")
    logger.info(
        f"  [x] Horizontal flip TTA (avg binary/mlc/token logits, mirror bbox cx)"
    )
    logger.info(f"  [x] EMA weights (decay=0.9995)")

    logger.info("")
    logger.info("v19 changes from v18 (8 architectural fixes):")
    logger.info(
        f"  Fix 1: REMOVED torch.no_grad() + .detach() in CLAAM path -> LoRA gradient restored"
    )
    logger.info(
        f"  Fix 2: BinaryDetectionHead widened (1344->256->2) -> (1472->768->256->2) + LayerNorm"
    )
    logger.info(
        f"  Fix 3: PROCA cls_residual projected (256->128) fed into binary head"
    )
    logger.info(
        f"  Fix 4: Killed dead losses (L_contrast=0, L_CTDR=0, L_CFAD=0)")
    logger.info(
        f"  Fix 5: L_AES temperature 0.1 -> 1.0 (fix saturation at log floor)")
    logger.info(f"  Fix 6: L_CRAG LR 1e-3 -> 1e-4 (stop adversarial drift)")
    logger.info(
        f"  Fix 7: global_feat_dim 1344 -> 1472 (1152 + 192 CLAAM + 128 PROCA-bin)"
    )
    logger.info(
        f"  Fix 8: Config auto-computes global_feat_dim based on use_claam/use_proca"
    )

    logger.info("")
    logger.info("Model info:")
    logger.info(
        f"  Architecture:     HiProNet v19 (no-fusion) + CLAAM + PROCA")
    logger.info(
        f"  Token pipeline:   422-dim features -> SpanAwareTokenClassifier (v15 retained)"
    )
    logger.info(
        f"  External modules: TokenAlignmentExpander (32-dim) + TextFeaturePyramid + SpanAwareTokenClassifier + AdaptiveTokenThreshold"
    )
    logger.info(
        f"  CLIP backbone:    ViT-L/14 (frozen + LoRA r=32, Q,K,V,O,fc1,fc2)")
    logger.info(
        f"  Training:         3-stage (Projection -> PCA -> v19 CLAAM fine-tune)"
    )
    logger.info(
        f"  Global feat dim:  1472 (1152 base + 192 CLAAM + 128 PROCA-bin)")
    logger.info(f"  LoRA params:      ~19.5M (6 targets)")
    logger.info(f"  EMA decay:        0.9995")
    logger.info("=" * 140)


# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Test Evaluation for CLAAM v19 Epoch 13 on DGM4 Benchmark")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=
        "./checkpoints/stage3_claam_v19/ep19_auc9646_acc9026_map8914_best.pt",
        help="Path to CLAAM v19 checkpoint")
    parser.add_argument("--stage2_dir",
                        type=str,
                        default="./checkpoints/stage2",
                        help="Stage 2 artifacts directory")
    parser.add_argument("--data_root",
                        type=str,
                        default="./DGM4",
                        help="Path to DGM4 dataset root")
    parser.add_argument("--save_dir",
                        type=str,
                        default="./results/eval_v19_ep19",
                        help="Directory to save results")
    parser.add_argument("--batch_size",
                        type=int,
                        default=64,
                        help="Batch size for inference")
    parser.add_argument("--num_workers",
                        type=int,
                        default=8,
                        help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_tta",
                        action="store_true",
                        help="Disable horizontal flip TTA")
    parser.add_argument(
        "--mlc_gate_thresh",
        type=float,
        default=0.65,
        help="MLC gate threshold for tuned config (default: 0.65)")
    parser.add_argument("--ckpt_label",
                        type=str,
                        default=None,
                        help="Label for this checkpoint (e.g. 'ep19')")
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=[
            "full",
            "A1",
            "A2",
            "A3",
            "A8",
            "A_FROZEN",
            # Inference-time component-stripping ablations (use baseline ckpt)
            "A_RAWCLIP",
            "A_NoPROCA",
            "A_GATING",
            "A_NoLoRA",
            "A_NoL1",
            "A_NoHier",
            "A_NoPROCA_retrain",
        ],
        help="Ablation variant; auto-sets checkpoint+save_dir when != full")
    args = parser.parse_args()

    # Inference-strip ablations (no retraining) use the BASELINE checkpoint.
    INFERENCE_STRIP_ABLATIONS = {
        "A_RAWCLIP",
        "A_NoPROCA",
        "A_GATING",
        "A_NoLoRA",
        "A_NoL1",
        "A_NoHier",
    }

    # Ablation-aware defaults: if --ablation is set and user did not override
    # --checkpoint / --save_dir, point them at the right place.
    if args.ablation != "full":
        default_full_ckpt = (
            "./checkpoints/stage3_claam_v19/ep19_auc9646_acc9026_map8914_best.pt"
        )
        if args.ablation in INFERENCE_STRIP_ABLATIONS:
            # Use baseline ckpt (no retraining done for these)
            if args.checkpoint == default_full_ckpt:
                pass  # already correct
        else:
            # Retrained ablations have their own checkpoint dir
            if args.checkpoint == default_full_ckpt:
                if args.ablation == "A_FROZEN":
                    # Direct retraining without LoRA lives in _direct dir
                    args.checkpoint = "./checkpoints/ablation_A_FROZEN_direct/best.pt"
                elif args.ablation == "A_NoPROCA_retrain":
                    # Full retrain of A_NoPROCA lives in ablation_A_NoPROCA dir
                    args.checkpoint = "./checkpoints/ablation_A_NoPROCA/best.pt"
                else:
                    args.checkpoint = f"./checkpoints/ablation_{args.ablation}/best.pt"
        if args.save_dir == "./results/eval_v19_ep19":
            args.save_dir = f"./results/eval_ablation_{args.ablation}"
        if args.ckpt_label is None:
            args.ckpt_label = f"ablation_{args.ablation}"

    # Setup
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Auto-detect checkpoint label from filename
    ckpt_label = args.ckpt_label
    if ckpt_label is None:
        ckpt_basename = os.path.basename(args.checkpoint).replace(".pt", "")
        ckpt_label = ckpt_basename

    # Create save dir
    save_dir = args.save_dir

    log_name = f"eval_claam_v19_{ckpt_label}"
    logger = setup_logging(save_dir, log_name=log_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("=" * 72)
    logger.info(f"TEST EVALUATION -- CLAAM v19 [{ckpt_label}]")
    logger.info(
        f"  (v18 base + 8 architectural fixes: CLAAM gradient, widened binary head, PROCA cls_residual)"
    )
    logger.info("=" * 72)
    logger.info(f"Date:        {time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Device:      {device}")
    if device.type == "cuda":
        logger.info(f"GPU:         {torch.cuda.get_device_name(0)}")
        gpu_mem = torch.cuda.get_device_properties(0).total_memory
        logger.info(f"GPU Memory:  {gpu_mem / 1e9:.1f} GB")
    logger.info(f"Checkpoint:  {os.path.abspath(args.checkpoint)}")
    logger.info(f"Ckpt label:  {ckpt_label}")
    logger.info(f"Stage2 dir:  {os.path.abspath(args.stage2_dir)}")
    logger.info(f"Data root:   {os.path.abspath(args.data_root)}")
    logger.info(f"Save dir:    {os.path.abspath(save_dir)}")
    logger.info(f"Batch size:  {args.batch_size}")
    logger.info(f"TTA:         {'disabled' if args.no_tta else 'enabled'}")
    logger.info(f"MLC gate:    {args.mlc_gate_thresh}")
    logger.info(f"Viterbi:     DISABLED (v12 CRF weight=0)")
    logger.info(f"EMA:         enabled (decay=0.9995)")
    logger.info(f"Seed:        {args.seed}")

    # Verify files exist
    if not os.path.exists(args.checkpoint):
        logger.error(f"Checkpoint not found: {args.checkpoint}")
        sys.exit(1)
    stage2_path = os.path.join(args.stage2_dir, "stage2_artifacts.pt")
    if not os.path.exists(stage2_path):
        logger.error(f"Stage 2 artifacts not found: {stage2_path}")
        sys.exit(1)
    test_json = os.path.join(args.data_root, "metadata", "test.json")
    if not os.path.exists(test_json):
        logger.error(f"Test metadata not found: {test_json}")
        sys.exit(1)
    val_json = os.path.join(args.data_root, "metadata", "val.json")
    if not os.path.exists(val_json):
        logger.error(f"Val metadata not found: {val_json}")
        sys.exit(1)

    # ================================================================
    # Step 1: Load CLIP + Build Model + Load v19 Checkpoint + EMA
    # ================================================================
    logger.info("")
    logger.info("=" * 60)
    logger.info(
        "STEP 1: Build CLAAM v19 Model + Load Checkpoint + EMA Weights")
    logger.info("=" * 60)

    clip_model, processor, tokenizer = load_clip_huggingface(device, logger)
    model, cfg, arch, token_expander, v12_token_head, text_pyramid, span_classifier, adaptive_threshold = \
        build_and_load_claam_v19(
            args.checkpoint, args.stage2_dir, clip_model, tokenizer, device, logger,
            ablation=args.ablation,
        )

    # Freeze CLIP for eval
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad = False

    # ================================================================
    # Build Data Loaders
    # ================================================================
    image_transform = CLIPImageTransform(processor)
    tok_adapter = CLIPTokenizerAdapter(tokenizer,
                                       max_length=cfg.clip.max_text_len)

    cfg_eval = get_default_config(use_fusion=False,
                                  use_claam=(args.ablation != "A3"))
    cfg_eval.training.data_root = os.path.abspath(args.data_root)
    cfg_eval.training.metadata_dir = os.path.join(cfg_eval.training.data_root,
                                                  "metadata")
    if args.ablation == "A_NoPROCA_retrain":
        cfg_eval.use_proca = False
        cfg_eval.task_head.global_feat_dim -= 128

    # Val set (for threshold calibration)
    val_dataset = DGM4Dataset(
        split="val",
        cfg=cfg_eval,
        image_transform=image_transform,
        tokenizer=tok_adapter,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=False,
    )

    # Test set
    test_dataset = DGM4Dataset(
        split="test",
        cfg=cfg_eval,
        image_transform=image_transform,
        tokenizer=tok_adapter,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=False,
    )

    logger.info(f"Val set:  {len(val_dataset)} samples")
    logger.info(f"Test set: {len(test_dataset)} samples")

    # ================================================================
    # Step 2: Calibrate Thresholds on Val Set (binary + token)
    # ================================================================
    best_binary_thresh, best_binary_acc, best_token_thresh, best_token_f1 = \
        calibrate_thresholds(
            model, token_expander, text_pyramid, span_classifier,
            val_loader, device, logger
        )

    # ================================================================
    # Step 3a: Val Set Inference (sanity check)
    # ================================================================
    val_results = run_test_inference(
        model,
        token_expander,
        text_pyramid,
        span_classifier,
        val_loader,
        device,
        best_binary_thresh,
        best_token_thresh,
        args.mlc_gate_thresh,
        logger,
        enable_tta=not args.no_tta,
        split_name="val",
    )

    # ================================================================
    # Step 3b: Test Set Inference (multiple configs for comparison)
    # ================================================================
    test_results = run_test_inference(
        model,
        token_expander,
        text_pyramid,
        span_classifier,
        test_loader,
        device,
        best_binary_thresh,
        best_token_thresh,
        args.mlc_gate_thresh,
        logger,
        enable_tta=not args.no_tta,
        split_name="test",
    )

    # ================================================================
    # Step 4: Print Comparison Table
    # ================================================================
    print_comparison_table(
        test_results,
        best_binary_thresh,
        best_token_thresh,
        args.mlc_gate_thresh,
        logger,
    )

    # ================================================================
    # Step 5: Save Results
    # ================================================================
    ckpt_meta = torch.load(args.checkpoint, map_location="cpu")

    # Use v19_ep19_raw as primary FAIR metrics
    primary_config = "v19_ep19_raw"
    primary_metrics = test_results[primary_config]

    # Also save val results for reference
    val_primary_config = list(val_results.keys())[0]  # v19_ep19_raw
    val_primary_metrics = val_results[val_primary_config]

    results = {
        "test_metrics": {
            config_name: {
                k: float(v)
                for k, v in metrics.items()
            }
            for config_name, metrics in test_results.items()
        },
        "val_metrics": {
            config_name: {
                k: float(v)
                for k, v in metrics.items()
            }
            for config_name, metrics in val_results.items()
        },
        "primary_config": primary_config,
        "primary_config_note":
        "v19_ep19_raw is the FAIR comparison (no TTA, no threshold)",
        "primary_metrics": {
            k: float(v)
            for k, v in primary_metrics.items()
        },
        "val_primary_metrics": {
            k: float(v)
            for k, v in val_primary_metrics.items()
        },
        "post_processing": {
            "binary_threshold": float(best_binary_thresh),
            "binary_threshold_val_acc": float(best_binary_acc),
            "token_threshold": float(best_token_thresh),
            "token_threshold_val_f1": float(best_token_f1),
            "mlc_gate_threshold": float(args.mlc_gate_thresh),
            "tta": not args.no_tta,
            "tta_method": "horizontal_flip",
            "viterbi_crf_decode": False,
            "viterbi_note":
            "DISABLED -- v12 CRF weight=0 (inherited from v9/v7)",
            "soft_mlc_suppression": True,
            "iou_non_strict": True,
            "mlc_bbox_suppression": True,
            "ema_weights": True,
            "ema_decay": 0.9995,
        },
        "v19_changes": {
            "fix_1":
            "REMOVED torch.no_grad() + .detach() in CLAAM path (LoRA gradient restored)",
            "fix_2":
            "BinaryDetectionHead widened: (1344->256->2) -> (1472->768->256->2) + LayerNorm",
            "fix_3":
            "PROCA cls_residual projected (256->128) fed into binary head via global_feat",
            "fix_4":
            "Killed dead losses: L_contrast=0, L_CTDR=0, L_CFAD=0",
            "fix_5":
            "L_AES temperature 0.1 -> 1.0 (fix saturation at log floor)",
            "fix_6":
            "L_CRAG LR 1e-3 -> 1e-4 (stop adversarial drift)",
            "fix_7":
            "global_feat_dim 1344 -> 1472 (1152 + 192 CLAAM + 128 PROCA-bin)",
            "fix_8":
            "Config auto-computes global_feat_dim based on use_claam/use_proca",
        },
        "model": {
            "name":
            "CLAAM v19",
            "architecture":
            "HiProNet v19 (no-fusion) + CLAAM + PROCA",
            "base":
            "v18 with 8 architectural fixes",
            "checkpoint":
            os.path.abspath(args.checkpoint),
            "checkpoint_epoch":
            int(ckpt_meta.get("epoch", -1)),
            "checkpoint_label":
            ckpt_label,
            "lora_rank":
            32,
            "lora_targets":
            ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
            "use_fusion":
            False,
            "use_claam":
            True,
            "use_proca":
            True,
            "ema_decay":
            0.9995,
            "external_modules": [
                "TokenAlignmentExpander (32-dim)",
                "v12_token_head (294->192->64->2, used as sub-feature, not final head)",
                "TextFeaturePyramid (layers 3,6,9,12 -> 128-dim)",
                "SpanAwareTokenClassifier (422->256->192->128->2)",
                "AdaptiveTokenThreshold (4->16->1)",
            ],
            "global_feat_dim":
            arch["global_feat_dim"],
            "internal_txt_ground_head_dim":
            arch["tgh_in_dim"],
            "v15_token_pipeline_input_dim":
            422,
            "v12_token_head_input_dim":
            arch.get("v12_head_input_dim", 294),
            "token_expander_output_dim":
            arch["expander_output_dim"],
            "features":
            ckpt_meta.get("features", []),
        },
        "dataset": {
            "test_samples": len(test_dataset),
            "val_samples": len(val_dataset),
            "test_metadata": test_json,
            "val_metadata": val_json,
        },
        "hammer_comparison": {
            "AUC": {
                "v19_raw": float(primary_metrics.get("AUC", 0)),
                "hammer": 93.19
            },
            "ACC": {
                "v19_raw": float(primary_metrics.get("ACC", 0)),
                "hammer": 86.39
            },
            "mAP": {
                "v19_raw": float(primary_metrics.get("mAP", 0)),
                "hammer": 86.22
            },
            "F1_tok": {
                "v19_raw": float(primary_metrics.get("F1_tok", 0)),
                "hammer": 71.35
            },
            "IoU_mean": {
                "v19_raw": float(primary_metrics.get("IoU_mean", 0)),
                "hammer": 75.79
            },
        },
        "asap_comparison": {
            "AUC": {
                "v19_raw": float(primary_metrics.get("AUC", 0)),
                "asap": 94.20
            },
            "mAP": {
                "v19_raw": float(primary_metrics.get("mAP", 0)),
                "asap": 87.30
            },
            "F1_tok": {
                "v19_raw": float(primary_metrics.get("F1_tok", 0)),
                "asap": 72.50
            },
        },
    }

    results_filename = f"test_results_claam_v19_{ckpt_label}.json"
    results_path = os.path.join(save_dir, results_filename)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to: {results_path}")
    logger.info("Done.")


if __name__ == "__main__":
    main()
