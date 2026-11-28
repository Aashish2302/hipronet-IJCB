"""
HiProNet Stage 2 — Prototype Extraction via PCA
================================================

After Stage 1 trains the forensic projections (g_img, g_txt), this module:

1. Extracts 256-dim projected features for all training samples
2. Groups features by manipulation type (4 groups per modality)
3. Applies PCA per group -> top-K components become prototypes
4. Computes reference correlation matrix C_ref from original samples
5. Saves prototypes and C_ref for Stage 3 loading

The 4th prototype group in each modality is the KEY INSIGHT:
  - Image group 3: features from images in text-only manipulation samples
    (the image is untouched, providing a "normal image" reference)
  - Text group 3: features from text in image-only manipulation samples
    (the text is untouched, providing a "normal text" reference)

This cross-modal reference lets the model know what "normal" looks like
in each modality even when the OTHER modality is manipulated.
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from tqdm import tqdm
from sklearn.decomposition import PCA

from hipronet.config import HiProNetConfig, get_default_config, TextPrototypeExtractionConfig
from hipronet.dataset import DGM4Dataset, collate_fn, get_image_group, get_text_group


# ============================================================================
# Feature Extraction
# ============================================================================

@torch.no_grad()
def extract_projected_features(
    model,  # HiProNet with trained projections
    dataset: DGM4Dataset,
    batch_size: int = 128,
    num_workers: int = 4,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """Extract projected features for all samples in the dataset.

    Uses the trained g_img and g_txt projections from Stage 1 to map
    CLIP features into the 256-dim forensic space.

    Returns:
        Dictionary with:
          img_features: [N, 256] — projected image CLS features
          txt_features: [N, 256] — projected text CLS features
          img_groups: [N] — image prototype group assignments
          txt_groups: [N] — text prototype group assignments
          fake_cls: list of N class strings
    """
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    model.eval()
    model = model.to(device)

    all_img_feats = []
    all_txt_feats = []
    all_img_groups = []
    all_txt_groups = []
    all_fake_cls = []

    print(f"Extracting features from {len(dataset)} samples...")

    for batch in tqdm(loader, desc="Feature extraction"):
        images = batch["image"].to(device)
        text_ids = batch["text_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        # Encode → fuse → project (single source of truth)
        img_proj, txt_proj, _, _ = model.encode_and_project(images, text_ids, attention_mask)

        all_img_feats.append(img_proj.cpu())
        all_txt_feats.append(txt_proj.cpu())
        all_img_groups.append(batch["image_group"])
        all_txt_groups.append(batch["text_group"])
        all_fake_cls.extend(batch["fake_cls"])

    return {
        "img_features": torch.cat(all_img_feats, dim=0),
        "txt_features": torch.cat(all_txt_feats, dim=0),
        "img_groups": torch.cat(all_img_groups, dim=0),
        "txt_groups": torch.cat(all_txt_groups, dim=0),
        "fake_cls": all_fake_cls,
    }


# ============================================================================
# PCA Prototype Computation
# ============================================================================

def compute_pca_prototypes(
    features: torch.Tensor,
    groups: torch.Tensor,
    num_groups: int,
    num_components: int,
    group_names: Optional[List[str]] = None,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Compute PCA-derived prototypes for each group.

    For each group of features:
      1. Center the features (subtract mean)
      2. Apply PCA
      3. Take top-K principal components as prototypes

    The prototypes are the PRINCIPAL DIRECTIONS of maximum variance
    within each manipulation type. They capture the most discriminative
    patterns for that manipulation class.

    Args:
        features: [N, D] — all projected features
        groups: [N] — group assignment per sample
        num_groups: number of groups (e.g., 4)
        num_components: number of PCA components per group (e.g., 16)
        group_names: optional names for logging

    Returns:
        prototypes: [num_groups * num_components, D] — stacked prototypes
        stats: dictionary with per-group sample counts and explained variance
    """
    D = features.shape[1]
    prototypes_list = []
    stats = {}

    for g in range(num_groups):
        mask = (groups == g)
        group_feats = features[mask].numpy()
        group_name = group_names[g] if group_names else f"group_{g}"

        n_samples = group_feats.shape[0]
        print(f"  Group {g} ({group_name}): {n_samples} samples")

        if n_samples < num_components:
            print(f"    WARNING: only {n_samples} samples, padding with random vectors")
            pca = PCA(n_components=min(n_samples, num_components))
            pca.fit(group_feats)
            components = pca.components_  # [K, D]
            # Pad to num_components with random unit vectors
            n_pad = num_components - components.shape[0]
            pad = np.random.randn(n_pad, D)
            pad = pad / np.linalg.norm(pad, axis=1, keepdims=True)
            components = np.vstack([components, pad])
            explained = pca.explained_variance_ratio_.sum()
        else:
            pca = PCA(n_components=num_components)
            pca.fit(group_feats)
            components = pca.components_  # [num_components, D]
            explained = pca.explained_variance_ratio_.sum()

        print(f"    Explained variance ratio (top {num_components}): {explained:.4f}")
        stats[group_name] = {
            "n_samples": n_samples,
            "explained_variance": float(explained),
        }

        prototypes_list.append(torch.tensor(components, dtype=torch.float32))

    # Stack all group prototypes: [num_groups * num_components, D]
    prototypes = torch.cat(prototypes_list, dim=0)
    print(f"  Total prototypes: {prototypes.shape}")

    return prototypes, stats


# ============================================================================
# Topic-Decorrelated PCA for Text Prototypes (Core Novelty)
# ============================================================================

def compute_topic_decorrelated_pca_prototypes(
    features: torch.Tensor,
    groups: torch.Tensor,
    num_groups: int,
    num_components: int,
    text_cfg: TextPrototypeExtractionConfig,
    group_names: Optional[List[str]] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Compute text prototypes using topic-decorrelated PCA.

    PROBLEM: CLIP text embeddings are dominated by semantic/topic directions
    (e.g., "sports" vs "politics") rather than manipulation-specific signals.
    Standard PCA on text features would capture topic variation, not
    manipulation patterns.

    SOLUTION (our novelty): Topic-Decorrelated PCA
      1. Compute PCA on the ORIGINAL text features to find topic directions
      2. Project OUT the top-K topic directions (explaining ~70% of variance)
      3. Apply PCA on the RESIDUAL features per manipulation group
      4. The resulting prototypes capture manipulation-specific variation
         that is orthogonal to topic/content variation

    This is analogous to "confound removal" in neuroscience fMRI analysis.

    Args:
        features: [N, D] — all projected text features
        groups: [N] — group assignment per sample
        num_groups: number of groups (4)
        num_components: PCA components per group (16)
        text_cfg: text prototype extraction configuration
        group_names: optional names for logging

    Returns:
        prototypes: [num_groups * num_components, D]
        stats: dictionary with extraction statistics
    """
    D = features.shape[1]
    stats = {}

    # Step 1: Find topic directions from ORIGINAL text features (group 0)
    orig_mask = (groups == 0)
    orig_feats = features[orig_mask].numpy()
    n_orig = orig_feats.shape[0]
    print(f"\n  --- Topic Decorrelation ---")
    print(f"  Original text samples for topic estimation: {n_orig}")

    # Full PCA on original features to find topic structure
    pca_full = PCA(n_components=min(D, n_orig))
    pca_full.fit(orig_feats)

    # Determine how many components to remove (explain target variance)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    threshold = text_cfg.topic_decorr_variance_threshold

    # Find K such that top-K components explain >= threshold of orig variance
    n_topic = np.searchsorted(cumvar, threshold) + 1
    n_topic = max(n_topic, text_cfg.topic_decorr_min_components)
    n_topic = min(n_topic, text_cfg.topic_decorr_max_components)

    print(f"  Topic components to remove: {n_topic} "
          f"(explaining {cumvar[n_topic-1]:.1%} of original variance)")

    # Topic subspace: top-K principal components of original text features
    topic_components = pca_full.components_[:n_topic]  # [K, D]
    topic_basis = topic_components.T  # [D, K]

    stats["topic_removal"] = {
        "n_topic_components": int(n_topic),
        "variance_explained_by_topics": float(cumvar[n_topic - 1]),
        "n_orig_samples": n_orig,
    }

    # Step 2: Project out topic directions from ALL text features
    features_np = features.numpy()
    features_centered = features_np - features_np.mean(axis=0, keepdims=True)

    # Projection onto topic subspace
    topic_proj = features_centered @ topic_basis @ topic_basis.T  # [N, D]
    # Residual: remove topic component
    features_decorr = features_centered - topic_proj  # [N, D]

    print(f"  Original feature variance: {np.var(features_centered):.6f}")
    print(f"  Decorrelated feature variance: {np.var(features_decorr):.6f}")
    print(f"  Variance retained: {np.var(features_decorr) / np.var(features_centered):.1%}")

    features_decorr_tensor = torch.tensor(features_decorr, dtype=torch.float32)

    # Step 3: PCA per group on decorrelated features
    prototypes_list = []
    for g in range(num_groups):
        mask = (groups == g)
        group_feats = features_decorr_tensor[mask].numpy()
        group_name = group_names[g] if group_names else f"group_{g}"

        n_samples = group_feats.shape[0]
        print(f"\n  Group {g} ({group_name}): {n_samples} samples (topic-decorrelated)")

        if n_samples < num_components:
            print(f"    WARNING: only {n_samples} samples, padding with random")
            pca = PCA(n_components=min(n_samples, num_components))
            pca.fit(group_feats)
            components = pca.components_
            n_pad = num_components - components.shape[0]
            pad = np.random.randn(n_pad, D)
            pad = pad / np.linalg.norm(pad, axis=1, keepdims=True)
            components = np.vstack([components, pad])
            explained = pca.explained_variance_ratio_.sum()
        else:
            pca = PCA(n_components=num_components)
            pca.fit(group_feats)
            components = pca.components_
            explained = pca.explained_variance_ratio_.sum()

        print(f"    Explained variance (post-decorrelation): {explained:.4f}")

        # Verify orthogonality to topic subspace
        overlap = np.abs(components @ topic_basis).mean()
        print(f"    Mean overlap with topic subspace: {overlap:.6f} (should be ~0)")

        stats[group_name] = {
            "n_samples": n_samples,
            "explained_variance_decorrelated": float(explained),
            "topic_overlap": float(overlap),
        }

        prototypes_list.append(torch.tensor(components, dtype=torch.float32))

    prototypes = torch.cat(prototypes_list, dim=0)
    print(f"\n  Total text prototypes (topic-decorrelated): {prototypes.shape}")

    return prototypes, stats


# ============================================================================
# Reference Correlation Matrix
# ============================================================================

@torch.no_grad()
def compute_reference_correlation(
    model,  # HiProNet with loaded prototypes
    dataset: DGM4Dataset,
    batch_size: int = 128,
    num_workers: int = 4,
    device: str = "cuda",
) -> torch.Tensor:
    """Compute reference correlation matrix C_ref from original samples.

    C_ref captures the expected co-activation pattern of image and text
    prototypes for authentic (non-manipulated) image-text pairs. During
    inference, deviations from C_ref signal manipulation.

    Process:
      1. Forward all orig samples through Level 1 (get attention weights)
      2. Compute outer product of attention weights for each sample
      3. Average across all orig samples -> C_ref [64, 64]

    Args:
        model: HiProNet with initialized prototypes (post Stage 2 PCA)
        dataset: DGM4 training dataset
        batch_size: extraction batch size
        num_workers: data loader workers
        device: computation device

    Returns:
        C_ref: [num_img_protos, num_txt_protos] reference correlation matrix
    """
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    model.eval()
    model = model.to(device)

    C_sum = None
    n_orig = 0

    print("Computing reference correlation matrix from original samples...")

    for batch in tqdm(loader, desc="C_ref computation"):
        is_orig = batch["is_orig"].bool()
        if not is_orig.any():
            continue

        images = batch["image"].to(device)
        text_ids = batch["text_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        # Encode → fuse → get CLS tokens for prototype matching
        _, _, img_cls, txt_cls = model.encode_and_project(images, text_ids, attention_mask)

        # Level 1: prototype matching
        l1_out = model.level1(img_cls, txt_cls)

        img_attn = l1_out["img_attn_weights"]  # [B, 64]
        txt_attn = l1_out["txt_attn_weights"]  # [B, 64]

        # Filter to orig samples only
        img_attn_orig = img_attn[is_orig.to(device)]
        txt_attn_orig = txt_attn[is_orig.to(device)]

        # Outer product: [B_orig, 64, 64]
        C_batch = torch.bmm(
            img_attn_orig.unsqueeze(2),
            txt_attn_orig.unsqueeze(1)
        )

        if C_sum is None:
            C_sum = C_batch.sum(dim=0)
        else:
            C_sum += C_batch.sum(dim=0)
        n_orig += img_attn_orig.shape[0]

    C_ref = C_sum / n_orig
    print(f"  Computed from {n_orig} original samples")
    print(f"  C_ref shape: {C_ref.shape}, range: [{C_ref.min():.6f}, {C_ref.max():.6f}]")

    return C_ref.cpu()


# ============================================================================
# Full Stage 2 Pipeline
# ============================================================================

def run_stage2(
    model,
    dataset: DGM4Dataset,
    cfg: HiProNetConfig,
    save_dir: str,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """Run complete Stage 2: feature extraction + PCA + C_ref computation.

    Args:
        model: HiProNet with trained Stage 1 projections
        dataset: DGM4 training dataset
        cfg: configuration
        save_dir: directory to save prototypes and C_ref
        device: computation device

    Returns:
        Dictionary with img_prototypes, txt_prototypes, C_ref
    """
    os.makedirs(save_dir, exist_ok=True)
    pcfg = cfg.prototype

    # Step 1: Extract projected features
    features = extract_projected_features(
        model, dataset,
        batch_size=cfg.training.stage2_batch_size,
        device=device,
    )

    # Step 2: Compute PCA prototypes for image modality
    print("\n--- Image Prototype Extraction ---")
    img_prototypes, img_stats = compute_pca_prototypes(
        features["img_features"],
        features["img_groups"],
        num_groups=pcfg.num_groups_image,
        num_components=pcfg.num_prototypes_per_group,
        group_names=pcfg.image_group_names,
    )

    # Step 3: Compute topic-decorrelated PCA prototypes for text modality
    print("\n--- Text Prototype Extraction (Topic-Decorrelated PCA) ---")
    txt_prototypes, txt_stats = compute_topic_decorrelated_pca_prototypes(
        features["txt_features"],
        features["txt_groups"],
        num_groups=pcfg.num_groups_text,
        num_components=pcfg.num_prototypes_per_group,
        text_cfg=cfg.text_proto_extraction,
        group_names=pcfg.text_group_names,
    )

    # Step 4: Load prototypes into model for C_ref computation
    model.level1.load_prototypes(img_prototypes, txt_prototypes)

    # Step 5: Compute reference correlation matrix
    C_ref = compute_reference_correlation(
        model, dataset,
        batch_size=cfg.training.stage2_batch_size,
        device=device,
    )

    # Step 6: Save everything
    save_path = os.path.join(save_dir, "stage2_artifacts.pt")
    artifacts = {
        "img_prototypes": img_prototypes,
        "txt_prototypes": txt_prototypes,
        "C_ref": C_ref,
        "img_stats": img_stats,
        "txt_stats": txt_stats,
    }
    torch.save(artifacts, save_path)
    print(f"\nStage 2 artifacts saved to {save_path}")

    # Also save features for analysis
    features_path = os.path.join(save_dir, "stage2_features.pt")
    torch.save(features, features_path)
    print(f"Features saved to {features_path}")

    return artifacts


def load_stage2_artifacts(model, save_dir: str) -> None:
    """Load Stage 2 artifacts into model.

    Loads prototypes into Level 1 and C_ref into Level 2.

    Args:
        model: HiProNet instance
        save_dir: directory containing stage2_artifacts.pt
    """
    path = os.path.join(save_dir, "stage2_artifacts.pt")
    artifacts = torch.load(path, map_location="cpu")

    # Load prototypes into Level 1
    model.level1.load_prototypes(
        artifacts["img_prototypes"],
        artifacts["txt_prototypes"]
    )
    print(f"Loaded prototypes: img={artifacts['img_prototypes'].shape}, "
          f"txt={artifacts['txt_prototypes'].shape}")

    # Load C_ref into Level 2
    model.level2.load_reference_correlation(artifacts["C_ref"])
    print(f"Loaded C_ref: {artifacts['C_ref'].shape}")

    # Print stats
    print("\nPrototype extraction statistics:")
    for modality, stats_key in [("Image", "img_stats"), ("Text", "txt_stats")]:
        print(f"  {modality}:")
        for group_name, s in artifacts[stats_key].items():
            if not isinstance(s, dict) or 'n_samples' not in s:
                continue  # skip non-group entries like 'topic_removal'
            ev_key = 'explained_variance' if 'explained_variance' in s else 'explained_variance_decorrelated'
            print(f"    {group_name}: {s['n_samples']} samples, "
                  f"explained var = {s[ev_key]:.4f}")


# ============================================================================
# Prototype Visualization Utilities
# ============================================================================

def analyze_prototype_quality(artifacts_path: str) -> None:
    """Analyze prototype quality: inter/intra-group distances, orthogonality."""
    artifacts = torch.load(artifacts_path, map_location="cpu")

    for name, protos in [("Image", artifacts["img_prototypes"]),
                         ("Text", artifacts["txt_prototypes"])]:
        print(f"\n{'='*60}")
        print(f"{name} Prototype Analysis")
        print(f"{'='*60}")

        N, D = protos.shape
        num_groups = 4
        ppg = N // num_groups  # prototypes per group

        # Normalize
        protos_norm = torch.nn.functional.normalize(protos, dim=-1)

        # Full similarity matrix
        sim = protos_norm @ protos_norm.T

        # Intra-group similarity (should be moderate — diverse within type)
        for g in range(num_groups):
            start = g * ppg
            end = (g + 1) * ppg
            group_sim = sim[start:end, start:end]
            # Exclude diagonal
            mask = ~torch.eye(ppg).bool()
            intra = group_sim[mask].mean().item()
            print(f"  Group {g} intra-similarity: {intra:.4f}")

        # Inter-group similarity (should be low — types are distinct)
        for g1 in range(num_groups):
            for g2 in range(g1 + 1, num_groups):
                s1, e1 = g1 * ppg, (g1 + 1) * ppg
                s2, e2 = g2 * ppg, (g2 + 1) * ppg
                inter = sim[s1:e1, s2:e2].mean().item()
                print(f"  Inter-group ({g1}, {g2}) similarity: {inter:.4f}")

        # Effective rank (how many prototypes are "useful")
        svd_vals = torch.linalg.svdvals(protos)
        svd_probs = svd_vals / svd_vals.sum()
        eff_rank = torch.exp(-(svd_probs * torch.log(svd_probs + 1e-10)).sum()).item()
        print(f"  Effective rank: {eff_rank:.1f} / {N}")


# ============================================================================
# Quick Test
# ============================================================================

if __name__ == "__main__":
    cfg = get_default_config()

    # Test group assignment consistency
    from hipronet.dataset import get_image_group, get_text_group

    test_classes = [
        "orig", "face_swap", "face_attribute",
        "text_swap", "text_attribute",
        "face_swap&text_swap", "face_swap&text_attribute",
        "face_attribute&text_swap", "face_attribute&text_attribute",
    ]

    print("Prototype Group Assignments:")
    print(f"{'Class':40s} {'Img Group':>10s} {'Txt Group':>10s}")
    print("-" * 62)
    for cls in test_classes:
        ig = get_image_group(cls)
        tg = get_text_group(cls)
        print(f"{cls:40s} {ig:>10d} {tg:>10d}")

    # Test PCA with synthetic data
    print("\n\nSynthetic PCA prototype test:")
    N_per_group = 100
    D = 256
    num_groups = 4
    ppg = 16

    features = []
    groups = []
    for g in range(num_groups):
        # Each group has a different mean direction
        mean = torch.randn(D)
        mean = mean / mean.norm() * (g + 1)  # different magnitudes
        feats = mean.unsqueeze(0) + 0.5 * torch.randn(N_per_group, D)
        features.append(feats)
        groups.extend([g] * N_per_group)

    features = torch.cat(features, dim=0)
    groups = torch.tensor(groups)

    prototypes, stats = compute_pca_prototypes(
        features, groups, num_groups=4, num_components=16,
        group_names=["orig", "face_swap", "face_attribute", "text_manip_intact"]
    )
    print(f"\nPrototype shape: {prototypes.shape}")
    print("Stats:", json.dumps(stats, indent=2))
