#!/usr/bin/env python3
"""
HiProNet Stage 2: Prototype Extraction via PCA
================================================

Standalone script for Stage 2 of the HiProNet 3-stage pipeline.

This stage does NOT train anything. It:
  1. Loads the trained Stage 1 checkpoint (best.pt)
  2. Forwards ALL 208K training samples through frozen CLIP + trained projections
  3. Collects 256-dim projected features for all images and texts
  4. Groups samples by manipulation type (4 groups per modality)
  5. Computes image prototypes via standard PCA (4 groups x 16 = 64)
  6. Computes text prototypes via topic-decorrelated PCA (4 groups x 16 = 64)
  7. Loads prototypes into model, computes C_ref from original samples
  8. Saves everything to checkpoints/stage2/stage2_artifacts.pt

Usage:
    python scripts/train_stage2.py \\
        --stage1_ckpt ./checkpoints/stage1/best.pt \\
        --data_root ./DGM4 \\
        --save_dir ./checkpoints/stage2 \\
        --batch_size 64 --num_workers 4 --seed 42
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
from hipronet.dataset import DGM4Dataset, collate_fn
from hipronet.prototype_extraction import (
    extract_projected_features,
    compute_pca_prototypes,
    compute_topic_decorrelated_pca_prototypes,
    compute_reference_correlation,
    run_stage2,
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
# Logging
# ============================================================================

def setup_logging(save_dir: str, log_file: str = "stage2.log") -> logging.Logger:
    """Configure logger to write to both console and file."""
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger("stage2")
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
# CLIP Transform/Tokenizer Adapters (same as Stage 1)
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
# Quality Analysis
# ============================================================================

def analyze_prototype_quality_detailed(
    img_prototypes: torch.Tensor,
    txt_prototypes: torch.Tensor,
    C_ref: torch.Tensor,
    img_stats: Dict,
    txt_stats: Dict,
    cfg: HiProNetConfig,
    logger: logging.Logger,
) -> Dict:
    """Run comprehensive quality checks on Stage 2 outputs.

    Returns quality_report dict with all metrics and PASS/FAIL for Gate 3.
    """
    quality = {}
    num_groups = cfg.prototype.num_groups_image
    ppg = cfg.prototype.num_prototypes_per_group
    gate3_pass = True

    for name, protos, stats, group_names in [
        ("image", img_prototypes, img_stats, cfg.prototype.image_group_names),
        ("text", txt_prototypes, txt_stats, cfg.prototype.text_group_names),
    ]:
        logger.info(f"\n{'='*60}")
        logger.info(f"{name.upper()} Prototype Quality Analysis")
        logger.info(f"{'='*60}")

        N, D = protos.shape
        protos_norm = F.normalize(protos, dim=-1)

        # Full cosine similarity matrix
        sim = protos_norm @ protos_norm.T

        # Per-group analysis
        intra_sims = []
        for g in range(num_groups):
            gname = group_names[g]
            start = g * ppg
            end = (g + 1) * ppg
            group_sim = sim[start:end, start:end]
            mask = ~torch.eye(ppg, dtype=torch.bool)
            intra = group_sim[mask].mean().item()
            intra_sims.append(intra)

            # Explained variance from stats
            ev_key = "explained_variance" if "explained_variance" in stats.get(gname, {}) else "explained_variance_decorrelated"
            ev = stats.get(gname, {}).get(ev_key, stats.get(gname, {}).get("explained_variance", 0.0))
            n_samples = stats.get(gname, {}).get("n_samples", 0)

            logger.info(f"  Group {g} ({gname}):")
            logger.info(f"    Prototypes: {ppg}")
            logger.info(f"    Samples: {n_samples}")
            logger.info(f"    Explained variance: {ev:.4f}")
            logger.info(f"    Intra-group cosine similarity: {intra:.4f}")

            quality[f"{name}_group_{g}_intra_sim"] = intra
            quality[f"{name}_group_{g}_explained_var"] = ev
            quality[f"{name}_group_{g}_n_samples"] = n_samples

        # Inter-group similarities
        inter_sims = []
        for g1 in range(num_groups):
            for g2 in range(g1 + 1, num_groups):
                s1, e1 = g1 * ppg, (g1 + 1) * ppg
                s2, e2 = g2 * ppg, (g2 + 1) * ppg
                inter = sim[s1:e1, s2:e2].mean().item()
                inter_sims.append(inter)
                logger.info(f"  Inter-group ({group_names[g1]}, {group_names[g2]}): {inter:.4f}")
                quality[f"{name}_inter_{g1}_{g2}"] = inter

        avg_intra = np.mean(intra_sims)
        avg_inter = np.mean(inter_sims)

        # Cosine distance = 1 - cosine_similarity
        # Inter-group distance should be LARGER than intra-group distance
        # i.e. inter-group similarity should be LOWER than intra-group similarity
        # In distance terms: (1 - avg_inter) > (1 - avg_intra)  =>  avg_inter < avg_intra
        intra_dist = 1.0 - avg_intra
        inter_dist = 1.0 - avg_inter

        logger.info(f"\n  Average intra-group cosine distance: {intra_dist:.4f}")
        logger.info(f"  Average inter-group cosine distance: {inter_dist:.4f}")
        logger.info(f"  Separation ratio (inter/intra): {inter_dist / max(intra_dist, 1e-8):.4f}")

        quality[f"{name}_avg_intra_dist"] = intra_dist
        quality[f"{name}_avg_inter_dist"] = inter_dist
        quality[f"{name}_separation_ratio"] = inter_dist / max(intra_dist, 1e-8)

        # Gate 3 check: inter-group distance > intra-group distance
        if inter_dist > intra_dist:
            logger.info(f"  Gate 3 ({name}): PASS (inter_dist {inter_dist:.4f} > intra_dist {intra_dist:.4f})")
            quality[f"{name}_gate3"] = "PASS"
        else:
            logger.info(f"  Gate 3 ({name}): FAIL (inter_dist {inter_dist:.4f} <= intra_dist {intra_dist:.4f})")
            quality[f"{name}_gate3"] = "FAIL"
            gate3_pass = False

        # Effective rank via SVD
        svd_vals = torch.linalg.svdvals(protos)
        svd_probs = svd_vals / svd_vals.sum()
        eff_rank = torch.exp(-(svd_probs * torch.log(svd_probs + 1e-10)).sum()).item()
        logger.info(f"  Effective rank: {eff_rank:.1f} / {N}")
        quality[f"{name}_effective_rank"] = eff_rank

    # C_ref analysis
    logger.info(f"\n{'='*60}")
    logger.info("C_ref Analysis")
    logger.info(f"{'='*60}")
    logger.info(f"  Shape: {C_ref.shape}")
    logger.info(f"  Range: [{C_ref.min().item():.6f}, {C_ref.max().item():.6f}]")
    logger.info(f"  Mean: {C_ref.mean().item():.6f}")
    logger.info(f"  Std: {C_ref.std().item():.6f}")

    # Rank and condition number
    svd_vals_cref = torch.linalg.svdvals(C_ref)
    rank_cref = (svd_vals_cref > 1e-6).sum().item()
    cond_number = (svd_vals_cref[0] / svd_vals_cref[max(0, int(rank_cref) - 1)]).item() if rank_cref > 0 else float("inf")

    logger.info(f"  Rank (tol=1e-6): {rank_cref} / {min(C_ref.shape)}")
    logger.info(f"  Condition number: {cond_number:.2f}")
    logger.info(f"  Non-degenerate: {'YES' if rank_cref > 1 else 'NO'}")

    quality["C_ref_rank"] = rank_cref
    quality["C_ref_condition_number"] = cond_number
    quality["C_ref_mean"] = C_ref.mean().item()
    quality["C_ref_std"] = C_ref.std().item()

    # Overall Gate 3
    logger.info(f"\n{'='*60}")
    if gate3_pass:
        logger.info("OVERALL Gate 3: PASS -- inter-group distance > intra-group distance for both modalities")
    else:
        logger.info("OVERALL Gate 3: FAIL -- some modality has inter <= intra group distance")
    logger.info(f"{'='*60}")
    quality["gate3_overall"] = "PASS" if gate3_pass else "FAIL"

    return quality


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="HiProNet Stage 2: Prototype Extraction (PCA, no training)"
    )
    parser.add_argument("--stage1_ckpt", type=str,
                        default="./checkpoints/stage1/best.pt",
                        help="Path to Stage 1 best checkpoint")
    parser.add_argument("--data_root", type=str, default="./DGM4",
                        help="Path to DGM4 dataset root")
    parser.add_argument("--save_dir", type=str, default="./checkpoints/stage2",
                        help="Directory to save Stage 2 artifacts")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for feature extraction")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit samples (for debugging)")
    args = parser.parse_args()

    # ---- Setup ----
    set_seed(args.seed)
    logger = setup_logging(args.save_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("=" * 70)
    logger.info("HiProNet Stage 2: Prototype Extraction via PCA")
    logger.info("=" * 70)
    logger.info(f"Device:        {device}")
    if device.type == "cuda":
        logger.info(f"GPU:           {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory:    {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    logger.info(f"Stage 1 ckpt:  {os.path.abspath(args.stage1_ckpt)}")
    logger.info(f"Data root:     {os.path.abspath(args.data_root)}")
    logger.info(f"Save dir:      {os.path.abspath(args.save_dir)}")
    logger.info(f"Batch size:    {args.batch_size}")
    logger.info(f"Num workers:   {args.num_workers}")
    logger.info(f"Seed:          {args.seed}")
    if args.max_samples:
        logger.info(f"Max samples:   {args.max_samples} (DEBUG MODE)")

    # ---- Verify Stage 1 checkpoint exists ----
    if not os.path.isfile(args.stage1_ckpt):
        logger.error(f"Stage 1 checkpoint not found: {args.stage1_ckpt}")
        logger.error("Stage 1 must complete before running Stage 2.")
        sys.exit(1)

    # ---- Load CLIP ----
    t0 = time.time()
    logger.info("\n[1/6] Loading CLIP ViT-L/14...")
    clip_model, processor, tokenizer = load_clip_huggingface(device, logger)
    logger.info(f"  CLIP loaded in {time.time() - t0:.1f}s")

    # ---- Build HiProNet ----
    t0 = time.time()
    logger.info("\n[2/6] Building HiProNet and loading Stage 1 weights...")
    cfg = get_default_config(use_fusion=False)
    cfg.training.data_root = os.path.abspath(args.data_root)
    cfg.training.metadata_dir = os.path.join(cfg.training.data_root, "metadata")
    cfg.training.stage2_batch_size = args.batch_size

    model = build_hipronet(cfg, clip_model=clip_model, clip_type="huggingface")

    # Load Stage 1 checkpoint
    ckpt = torch.load(args.stage1_ckpt, map_location="cpu")
    # Load state dict (may have extra keys from optimizer etc.)
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        state_dict = ckpt

    # Load with strict=False because CLIP encoder wrappers may differ
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logger.info(f"  Loaded Stage 1 weights: {len(missing)} missing, {len(unexpected)} unexpected keys")
    if missing:
        # Filter out CLIP keys (expected to be missing if saved separately)
        non_clip_missing = [k for k in missing if not k.startswith("clip_")]
        if non_clip_missing:
            logger.warning(f"  Non-CLIP missing keys: {non_clip_missing[:10]}")
    logger.info(f"  Stage 1 weights loaded in {time.time() - t0:.1f}s")

    # Move to device and set to eval mode (no gradients needed)
    model = model.to(device)
    model.eval()

    # ---- Build Dataset ----
    t0 = time.time()
    logger.info("\n[3/6] Building training dataset...")
    image_transform = CLIPImageTransform(processor)
    tokenizer_adapter = CLIPTokenizerAdapter(tokenizer, max_length=cfg.clip.max_text_len)

    train_dataset = DGM4Dataset(
        split="train",
        cfg=cfg,
        image_transform=image_transform,
        tokenizer=tokenizer_adapter,
        max_samples=args.max_samples,
    )
    logger.info(f"  Dataset: {len(train_dataset)} samples, loaded in {time.time() - t0:.1f}s")

    # ---- Run Stage 2 pipeline (uses run_stage2 from prototype_extraction.py) ----
    t0 = time.time()
    logger.info("\n[4/6] Extracting features and computing PCA prototypes...")
    logger.info("  This calls run_stage2() which does:")
    logger.info("    - Feature extraction (forward pass all samples)")
    logger.info("    - Image PCA prototypes (standard)")
    logger.info("    - Text PCA prototypes (topic-decorrelated)")
    logger.info("    - C_ref computation from original samples")

    artifacts = run_stage2(
        model=model,
        dataset=train_dataset,
        cfg=cfg,
        save_dir=args.save_dir,
        device=str(device),
    )

    extraction_time = time.time() - t0
    logger.info(f"\n  Stage 2 pipeline completed in {extraction_time:.1f}s ({extraction_time/60:.1f} min)")

    # ---- Quality Analysis ----
    logger.info("\n[5/6] Running quality analysis...")
    quality_report = analyze_prototype_quality_detailed(
        img_prototypes=artifacts["img_prototypes"],
        txt_prototypes=artifacts["txt_prototypes"],
        C_ref=artifacts["C_ref"],
        img_stats=artifacts["img_stats"],
        txt_stats=artifacts["txt_stats"],
        cfg=cfg,
        logger=logger,
    )

    # Save quality report
    quality_path = os.path.join(args.save_dir, "quality_report.json")
    # Convert numpy/torch types for JSON serialization
    quality_json = {}
    for k, v in quality_report.items():
        if isinstance(v, (np.floating, np.integer)):
            quality_json[k] = float(v)
        elif isinstance(v, (float, int, str)):
            quality_json[k] = v
        else:
            quality_json[k] = str(v)

    with open(quality_path, "w") as f:
        json.dump(quality_json, f, indent=2)
    logger.info(f"\n  Quality report saved to {quality_path}")

    # ---- Summary ----
    logger.info("\n[6/6] Summary")
    logger.info("=" * 70)
    logger.info(f"  Image prototypes: {artifacts['img_prototypes'].shape}")
    logger.info(f"  Text prototypes:  {artifacts['txt_prototypes'].shape}")
    logger.info(f"  C_ref:            {artifacts['C_ref'].shape}")
    logger.info(f"  Gate 3:           {quality_report['gate3_overall']}")
    logger.info(f"  Total time:       {extraction_time:.1f}s")
    logger.info(f"  Artifacts:        {os.path.join(args.save_dir, 'stage2_artifacts.pt')}")
    logger.info(f"  Features:         {os.path.join(args.save_dir, 'stage2_features.pt')}")
    logger.info(f"  Quality report:   {quality_path}")
    logger.info("=" * 70)

    if quality_report["gate3_overall"] == "PASS":
        logger.info("Stage 2 completed successfully. Ready for Stage 3.")
    else:
        logger.warning("Stage 2 completed but Gate 3 FAILED.")
        logger.warning("Inter-group distance should be > intra-group distance.")
        logger.warning("Consider: longer Stage 1 training, different PCA components, or data issues.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
