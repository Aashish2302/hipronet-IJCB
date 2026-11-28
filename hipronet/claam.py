"""
CLAAM: CLIP Alignment Anomaly Maps
===================================
Exploits CLIP's pretrained cross-modal alignment to detect manipulation
WITHOUT any learned cross-attention layers.

CLIP was trained to align images and text in a shared 768-dim space.
For authentic pairs: patches align with corresponding tokens naturally.
For manipulated pairs: alignment breaks in manipulation-specific patterns.

This module computes the dense 196x77 alignment matrix and extracts
manipulation features from it using a lightweight CNN.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPAlignmentFeatureExtractor(nn.Module):
    """Extract manipulation features from CLIP's native dense alignment.

    Uses CLIP's visual_projection and text_projection to map patches/tokens
    to the shared contrastive space, then computes dense cosine similarity.
    The resulting 196x77 alignment map is processed by a CNN to extract
    manipulation-specific features.

    For authentic pairs: structured alignment (faces->names, backgrounds->locations)
    For face_swap: face region alignment breaks (wrong identity)
    For text_swap: token columns go cold (describe wrong scene)
    For text_attribute: subtle token shifts (sentiment words misalign)
    """

    def __init__(self, num_patches=256, max_tokens=77, feat_dim=128, dropout=0.1,
                 logit_scale=None):
        super().__init__()
        self.logit_scale = logit_scale  # CLIP's learned temperature (~100.0)

        # CNN to process alignment map as a "manipulation fingerprint image"
        self.alignment_cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(8),  # 196x77 -> 8x8
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Global alignment statistics
        self.stats_proj = nn.Sequential(
            nn.Linear(4, 32),  # 4 statistics: mean, std, min_row_max, min_col_max
            nn.GELU(),
            nn.Linear(32, 32),
        )

        self.output_dim = feat_dim + 32  # 128 + 32 = 160

    def forward(self, img_patches_shared, txt_tokens_shared, attention_mask=None):
        """
        Args:
            img_patches_shared: [B, 196, 768] image patches in CLIP shared space
            txt_tokens_shared: [B, 77, 768] text tokens in CLIP shared space
            attention_mask: [B, 77] where 1=valid, 0=padding
        Returns:
            align_feat: [B, 160] alignment anomaly features
            alignment_matrix: [B, 196, 77] raw alignment (for grounding)
            patch_align_scores: [B, 196] per-patch max alignment
            token_align_scores: [B, 77] per-token max alignment
        """
        # L2 normalize (CLIP contrastive space is cosine-based)
        img_norm = F.normalize(img_patches_shared, dim=-1)
        txt_norm = F.normalize(txt_tokens_shared, dim=-1)

        # Dense alignment matrix
        alignment = torch.bmm(img_norm, txt_norm.transpose(1, 2))  # [B, 196, 77]
        if self.logit_scale is not None:
            alignment = alignment * self.logit_scale  # Apply CLIP's temperature

        # Mask padding tokens if provided
        if attention_mask is not None:
            pad_mask = (attention_mask == 0).unsqueeze(1)  # [B, 1, 77]
            alignment = alignment.masked_fill(pad_mask, 0.0)

        # CNN features from alignment map
        cnn_feat = self.alignment_cnn(alignment.unsqueeze(1))  # [B, 128]

        # Global alignment statistics
        mean_align = alignment.mean(dim=(1, 2))  # [B]
        std_align = alignment.std(dim=(1, 2))    # [B]
        # Min of row-maxes: weakest patch alignment (manipulation indicator)
        min_row_max = alignment.max(dim=2).values.min(dim=1).values  # [B]
        # Min of col-maxes: weakest token alignment
        min_col_max = alignment.max(dim=1).values.min(dim=1).values  # [B]

        stats = torch.stack([mean_align, std_align, min_row_max, min_col_max], dim=-1)
        stats_feat = self.stats_proj(stats)  # [B, 32]

        # Combine
        align_feat = torch.cat([cnn_feat, stats_feat], dim=-1)  # [B, 160]

        # Per-patch and per-token scores (for grounding)
        patch_align_scores = alignment.max(dim=-1).values   # [B, 196]
        token_align_scores = alignment.max(dim=-2).values   # [B, 77]

        return align_feat, alignment, patch_align_scores, token_align_scores


class TokenAlignmentExpander(nn.Module):
    """Expand per-token alignment from 1-dim max to 16-dim rich features.

    Instead of just max(alignment_column), compress the full 196-dim
    alignment column per token through an MLP to preserve alignment
    distribution shape (WHERE each token aligns or fails to align).
    """
    def __init__(self, num_patches=256, output_dim=16):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(num_patches, 64),
            nn.GELU(),
            nn.Linear(64, output_dim),
            nn.LayerNorm(output_dim),
        )
        self.output_dim = output_dim

    def forward(self, alignment_matrix, attention_mask=None):
        """
        Args:
            alignment_matrix: [B, 196, 77] raw alignment from CLAAM
            attention_mask: [B, 77] optional mask
        Returns:
            token_align_features: [B, 77, output_dim] rich per-token features
        """
        # Transpose to get per-token columns: [B, 77, 196]
        token_columns = alignment_matrix.permute(0, 2, 1)
        # Compress each 196-dim column to output_dim
        token_align_features = self.proj(token_columns)  # [B, 77, output_dim]

        if attention_mask is not None:
            # Zero out padding tokens
            token_align_features = token_align_features * attention_mask.unsqueeze(-1).float()

        return token_align_features


class InterlayerNormForensics(nn.Module):
    """Feature norm statistics from CLIP ViT intermediate layers.

    Real images exhibit smooth norm evolution across ViT layers.
    Manipulated images show abrupt norm transitions at manipulation boundaries.

    Hooks into 4 ViT layers [5, 11, 17, 23] and computes per-layer:
      - CLS token norm
      - Mean patch norm
      - Std of patch norms
      - Inter-layer CLS norm delta (3 transitions)
    Plus trajectory features (first-to-last norm change, max transition).

    Total: 4*3 + 3 + 2 = 17 raw features -> projected to output_dim.

    Cost: ~2.5K params, zero extra forward passes (reuses existing hooks).

    Integrate into v5 training by hooking ViT encoder layers (not self_attn)
    to capture hidden_states, then pass to this module.
    """

    def __init__(self, output_dim=32):
        super().__init__()
        # 17 raw features -> 32-dim
        self.proj = nn.Sequential(
            nn.Linear(17, 48), nn.GELU(),
            nn.Linear(48, output_dim), nn.LayerNorm(output_dim),
        )
        self.output_dim = output_dim

    def forward(self, hidden_states_list):
        """
        Args:
            hidden_states_list: list of 4 tensors [B, 197, 1024] from ViT layers
                                (layers 5, 11, 17, 23 of CLIP ViT-L/14)
        Returns:
            [B, output_dim] norm forensics features
        """
        stats = []
        prev_cls_norm = None
        for hs in hidden_states_list:
            cls_norm = hs[:, 0, :].norm(dim=-1)           # [B]
            patch_norms = hs[:, 1:, :].norm(dim=-1)       # [B, 196]
            mean_pn = patch_norms.mean(dim=-1)             # [B]
            std_pn = patch_norms.std(dim=-1)               # [B]
            stats.extend([cls_norm, mean_pn, std_pn])
            if prev_cls_norm is not None:
                stats.append((cls_norm - prev_cls_norm).abs())  # [B]
            prev_cls_norm = cls_norm

        # Overall trajectory: last - first CLS norm
        first_norm = hidden_states_list[0][:, 0, :].norm(dim=-1)
        last_norm = hidden_states_list[-1][:, 0, :].norm(dim=-1)
        stats.append(last_norm - first_norm)

        # Max transition among the 3 inter-layer gaps
        transitions = []
        for i in range(len(hidden_states_list) - 1):
            t = (hidden_states_list[i + 1][:, 0, :].norm(dim=-1) -
                 hidden_states_list[i][:, 0, :].norm(dim=-1)).abs()
            transitions.append(t)
        max_transition = torch.stack(transitions, dim=-1).max(dim=-1).values
        stats.append(max_transition)

        raw = torch.stack(stats, dim=-1)  # [B, 17]
        return self.proj(raw)


class CLIPSelfAttentionForensics(nn.Module):
    """Extract manipulation features from CLIP ViT's internal self-attention.

    Hooks into 4 ViT layers, extracts per-patch:
    - Attention entropy (manipulated patches attend abnormally)
    - Attention asymmetry (manipulation boundaries show asymmetric attention)
    - CLS attention (where does CLS focus?)

    Processes via tiny CNN on spatial grid (16x16 for ViT-L/14 @ 224x224).
    Cost: ~50K params, zero extra forward passes.
    """
    def __init__(self, num_layers=4, feat_dim=112):
        super().__init__()
        channels = num_layers * 3  # 3 features per layer = 12 channels

        self.spatial_cnn = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.Linear(64*16, 64), nn.LayerNorm(64),
        )
        self.stats_proj = nn.Sequential(
            nn.Linear(channels * 4, 48), nn.GELU(), nn.Linear(48, 48), nn.LayerNorm(48),
        )
        self.output_dim = 64 + 48  # 112

    def forward(self, attention_maps_list):
        """
        Args: attention_maps_list: list of 4 tensors, each [B, num_heads, 197, 197]
        Returns: [B, 112] features
        """
        B = attention_maps_list[0].shape[0]
        per_patch = []

        for attn in attention_maps_list:
            attn_avg = attn.mean(dim=1)  # [B, 197, 197] average across heads
            pp = attn_avg[:, 1:, 1:]  # [B, 196, 196] patch-to-patch

            entropy = -(pp * (pp + 1e-10).log()).sum(dim=-1)  # [B, 196]
            asym = (pp - pp.transpose(1,2)).abs().mean(dim=-1)  # [B, 196]
            cls_attn = attn_avg[:, 0, 1:]  # [B, 196]
            per_patch.extend([entropy, asym, cls_attn])

        features = torch.stack(per_patch, dim=1)  # [B, 12, N_patches]
        G = int(features.shape[-1] ** 0.5)  # grid size (16 for ViT-L/14 @ 224x224)
        spatial = features.view(B, -1, G, G)
        cnn_feat = self.spatial_cnn(spatial)  # [B, 64]

        stats = torch.cat([
            features.mean(dim=-1), features.std(dim=-1),
            features.min(dim=-1).values, features.max(dim=-1).values,
        ], dim=-1)
        stats_feat = self.stats_proj(stats)  # [B, 48]

        return torch.cat([cnn_feat, stats_feat], dim=-1)  # [B, 112]


class CLIPZeroShotManipulationDetector(nn.Module):
    """Zero-shot manipulation scoring using CLIP prompt engineering.

    Encodes manipulation-specific prompts and computes similarity of
    image/text features to each prompt. The DIVERGENCE between image
    and text prompt scores indicates manipulation.
    """

    def __init__(self, clip_text_encoder, tokenizer, output_dim=32):
        super().__init__()

        prompts = [
            "A genuine photograph with an accurate text description",
            "An authentic news photograph of the described person",
            "A photograph where the face has been digitally replaced",
            "An image with artificially swapped facial identity",
            "A photograph with digitally modified facial expression or attributes",
            "A news article with text that does not match the image content",
            "Text that has been modified to change the meaning of the article",
            "A news photograph with subtle edits to the accompanying caption",
        ]

        # Pre-encode prompts (frozen, computed once)
        with torch.no_grad():
            tokens = tokenizer(prompts, padding=True, truncation=True,
                               max_length=77, return_tensors="pt")
            # Move tokens to same device as encoder
            device = next(clip_text_encoder.parameters()).device
            tokens = {k: v.to(device) for k, v in tokens.items()}
            prompt_features = clip_text_encoder(**tokens).pooler_output  # [8, 768]
            prompt_features = F.normalize(prompt_features, dim=-1)

        self.register_buffer("prompt_features", prompt_features)
        self.num_prompts = len(prompts)

        # Project divergence features
        self.proj = nn.Sequential(
            nn.Linear(self.num_prompts * 3, 64),  # img_scores + txt_scores + divergence
            nn.GELU(),
            nn.Linear(64, output_dim),
            nn.LayerNorm(output_dim),
        )
        self.output_dim = output_dim

    def forward(self, img_cls_shared, txt_cls_shared):
        """
        Args:
            img_cls_shared: [B, 768] image CLS in CLIP shared space (BEFORE LoRA)
            txt_cls_shared: [B, 768] text CLS in CLIP shared space (BEFORE LoRA)
        Returns:
            zs_feat: [B, output_dim] zero-shot manipulation features
        """
        img_norm = F.normalize(img_cls_shared, dim=-1)
        txt_norm = F.normalize(txt_cls_shared, dim=-1)

        img_scores = img_norm @ self.prompt_features.T  # [B, 8]
        txt_scores = txt_norm @ self.prompt_features.T  # [B, 8]
        divergence = (img_scores - txt_scores).abs()    # [B, 8]

        combined = torch.cat([img_scores, txt_scores, divergence], dim=-1)  # [B, 24]
        return self.proj(combined)  # [B, 32]


class TrainableImportanceEstimator(nn.Module):
    """Trainable Importance Estimator for multi-layer CLIP CLS aggregation.

    Extracts CLS tokens from multiple ViT layers and learns which layers
    are most important for manipulation detection. Middle layers (8-16)
    encode forgery artifacts that the final semantic layer discards.

    Based on RINE (ECCV 2024), adapted for multimodal manipulation detection.
    Novel for DGM4: first multi-layer CLS fusion in this domain.
    """
    def __init__(self, num_layers: int = 4, input_dim: int = 1024,
                 proj_dim: int = 256, output_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.num_layers = num_layers
        # Project each layer's CLS from input_dim to proj_dim
        self.layer_proj = nn.Linear(input_dim, proj_dim)
        # Learnable importance weights [num_layers, proj_dim]
        # Per-feature importance across layers (not just per-layer scalar)
        self.importance = nn.Parameter(torch.zeros(num_layers, proj_dim))
        # Final projection
        self.output_proj = nn.Sequential(
            nn.Linear(proj_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output_dim = output_dim

    def forward(self, layer_cls_list):
        """
        Args:
            layer_cls_list: list of N tensors, each [B, input_dim]
                           (CLS tokens from ViT layers)
        Returns:
            aggregated: [B, output_dim]
        """
        assert len(layer_cls_list) == self.num_layers, \
            f"Expected {self.num_layers} layers, got {len(layer_cls_list)}"

        # Stack and project: [B, N, input_dim] -> [B, N, proj_dim]
        stacked = torch.stack(layer_cls_list, dim=1)  # [B, N, input_dim]
        projected = self.layer_proj(stacked)  # [B, N, proj_dim]

        # Importance-weighted aggregation
        weights = F.softmax(self.importance, dim=0)  # [N, proj_dim]
        weighted = projected * weights.unsqueeze(0)  # [B, N, proj_dim]
        aggregated = weighted.sum(dim=1)  # [B, proj_dim]

        # Final projection
        return self.output_proj(aggregated)  # [B, output_dim]
