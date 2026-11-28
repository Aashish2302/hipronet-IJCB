"""
HiProNet: Hierarchical Prototype Reasoning Network
===================================================

A 3-level hierarchical architecture for multi-modal media manipulation
detection and grounding on the DGM4 benchmark.

Level 1: Modality-Specific Prototype Matching (forensic feature extraction)
Level 2: Cross-Modal Prototype Correlation (correlation anomaly detection)
Level 3: Task-Specific Prototype-Guided Reasoning (4 sub-tasks)

Novel components:
  - Dual PCA-derived prototype banks (image + text) from CLIP
  - Prototype Correlation Matrix (PCM) for cross-modal reasoning
  - Prototype-guided grounding via attention-weighted similarity
  - Adaptive Prototype Relevance Gating
  - Manipulation-Aware Prototype Contrastive Loss (in losses.py)

Target: IJCB 2026, ~7M trainable parameters with frozen CLIP backbone.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List

from hipronet.config import HiProNetConfig, get_default_config
from hipronet.proca import PROCAModule, PROCAConfig
from hipronet.claam import CLIPAlignmentFeatureExtractor, CLIPZeroShotManipulationDetector, CLIPSelfAttentionForensics


# ============================================================================
# Utility Modules
# ============================================================================

class LoRALinear(nn.Module):
    """Low-Rank Adaptation for a linear layer.

    Implements LoRA: W' = W + (alpha/r) * B @ A
    where A in R^{r x d_in}, B in R^{d_out x r}.
    Original weight W is frozen; only A, B are trained.
    """

    def __init__(self, original_linear: nn.Linear, rank: int, alpha: float,
                 dropout: float = 0.0):
        super().__init__()
        self.original_linear = original_linear
        d_in = original_linear.in_features
        d_out = original_linear.out_features
        self.rank = rank
        self.scaling = alpha / rank

        self.lora_A = nn.Parameter(torch.zeros(rank, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Initialize A with Kaiming, B with zeros (so LoRA starts as identity)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        # Freeze original weights
        for param in self.original_linear.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original forward (frozen)
        result = self.original_linear(x)
        # LoRA delta
        lora_out = self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T
        return result + self.scaling * lora_out


def inject_lora(model: nn.Module, target_modules: List[str], rank: int,
                alpha: float, dropout: float = 0.0) -> nn.Module:
    """Inject LoRA adapters into specified linear layers of a model.

    Walks the model tree and replaces matching nn.Linear modules with
    LoRALinear wrappers.
    """
    for name, module in model.named_modules():
        for target in target_modules:
            if target in name and isinstance(module, nn.Linear):
                # Navigate to parent module
                parts = name.split(".")
                parent = model
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                attr_name = parts[-1]
                lora_layer = LoRALinear(module, rank, alpha, dropout)
                setattr(parent, attr_name, lora_layer)
    return model


# ============================================================================
# Level 1: Modality-Specific Prototype Matching
# ============================================================================

class ForensicProjectionMLP(nn.Module):
    """Multi-layer projection from CLIP features into the forensic prototype space.

    Maps high-dimensional CLIP features through a deeper MLP to a lower-dimensional
    space where PCA prototypes live. Deeper projection learns more expressive
    forensic features than a single linear layer.

    Follows GAPL-style projection but extended to multiple layers for richer
    manipulation-sensitive feature extraction.
    """

    def __init__(self, dims: List[int], activation: str = "GELU",
                 norm: str = "LayerNorm", dropout: float = 0.1):
        """
        Args:
            dims: list of dimensions, e.g. [1024, 512, 256]
                  First element is input dim, last is output dim.
            activation: activation function name
            norm: normalization layer name
            dropout: dropout rate for hidden layers (not applied to output)
        """
        super().__init__()
        assert len(dims) >= 2, "Need at least input and output dimensions"

        act_fn = {"GELU": nn.GELU, "ReLU": nn.ReLU, "SiLU": nn.SiLU}[activation]
        norm_fn = {"LayerNorm": nn.LayerNorm, "BatchNorm1d": nn.BatchNorm1d}[norm]

        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                # Hidden layers: norm + activation + dropout
                layers.append(norm_fn(dims[i + 1]))
                layers.append(act_fn())
                layers.append(nn.Dropout(dropout))
            else:
                # Output layer: just norm + activation (no dropout)
                layers.append(norm_fn(dims[i + 1]))
                layers.append(act_fn())

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class PrototypeMatchingModule(nn.Module):
    """Multi-head attention based prototype matching.

    Given a query feature (from a sample), attends over the prototype bank
    to produce:
      1. A prototype-enriched feature (weighted combination of prototypes)
      2. Attention weights over prototypes (for interpretability and Level 2)

    The attention weights reveal which prototypes (and thus which manipulation
    types) the sample most resembles.
    """

    def __init__(self, dim: int, num_heads: int, num_prototypes: int,
                 dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.num_prototypes = num_prototypes

        # Multi-head attention: query = sample feat, key/value = prototypes
        self.mha = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, query: torch.Tensor, prototypes: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: [B, 1, dim] — sample feature (CLS token projected)
            prototypes: [num_prototypes, dim] — prototype bank

        Returns:
            proto_out: [B, dim] — prototype-enriched feature
            attn_weights: [B, num_prototypes] — attention over prototypes
        """
        B = query.shape[0]
        # Expand prototypes for batch: [B, num_prototypes, dim]
        proto_expanded = prototypes.unsqueeze(0).expand(B, -1, -1)

        # Cross-attention: query attends to prototype bank
        attn_out, attn_weights = self.mha(
            query=query,              # [B, 1, dim]
            key=proto_expanded,       # [B, num_prototypes, dim]
            value=proto_expanded,     # [B, num_prototypes, dim]
            need_weights=True,
            average_attn_weights=True  # average across heads -> [B, 1, num_prototypes]
        )
        # attn_out: [B, 1, dim], attn_weights: [B, 1, num_prototypes]

        proto_out = self.norm(attn_out.squeeze(1) + query.squeeze(1))  # residual
        attn_weights = attn_weights.squeeze(1)  # [B, num_prototypes]

        return proto_out, attn_weights


class Level1_ModalityPrototypeMatching(nn.Module):
    """Level 1: Independent modality-specific prototype matching.

    Image stream: CLIP ViT features -> projection -> attend over image prototypes
    Text stream:  CLIP text features -> projection -> attend over text prototypes

    Each stream produces:
      - A prototype-enriched feature vector (256-dim)
      - Attention weights over 64 prototypes (revealing manipulation type affinity)
    """

    def __init__(self, cfg: HiProNetConfig):
        super().__init__()
        pcfg = cfg.prototype
        proj_cfg = cfg.projection

        # Image forensic projection MLP: e.g. 1024 -> 512 -> 256
        self.img_projection = ForensicProjectionMLP(
            dims=proj_cfg.image_mlp_dims,
            activation=proj_cfg.activation,
            norm=proj_cfg.norm,
            dropout=proj_cfg.dropout,
        )
        # Text forensic projection MLP: e.g. 768 -> 512 -> 256
        self.txt_projection = ForensicProjectionMLP(
            dims=proj_cfg.text_mlp_dims,
            activation=proj_cfg.activation,
            norm=proj_cfg.norm,
            dropout=proj_cfg.dropout,
        )

        # Patch/token projections (for Level 3 grounding) — same architecture
        self.patch_projection = ForensicProjectionMLP(
            dims=proj_cfg.image_mlp_dims,
            activation=proj_cfg.activation,
            norm=proj_cfg.norm,
            dropout=proj_cfg.dropout,
        )
        self.token_projection = ForensicProjectionMLP(
            dims=proj_cfg.text_mlp_dims,
            activation=proj_cfg.activation,
            norm=proj_cfg.norm,
            dropout=proj_cfg.dropout,
        )

        # Prototype matching modules
        self.img_proto_matching = PrototypeMatchingModule(
            dim=pcfg.projection_dim,
            num_heads=pcfg.num_attention_heads,
            num_prototypes=pcfg.total_prototypes_image,
            dropout=pcfg.attention_dropout
        )
        self.txt_proto_matching = PrototypeMatchingModule(
            dim=pcfg.projection_dim,
            num_heads=pcfg.num_attention_heads,
            num_prototypes=pcfg.total_prototypes_text,
            dropout=pcfg.attention_dropout
        )

        # Prototype banks (initialized from PCA in Stage 2, then mostly frozen)
        # These are nn.Parameters so they can receive tiny gradient updates via MAPCL
        self.register_buffer(
            "img_prototypes",
            torch.randn(pcfg.total_prototypes_image, pcfg.projection_dim)
        )
        self.register_buffer(
            "txt_prototypes",
            torch.randn(pcfg.total_prototypes_text, pcfg.projection_dim)
        )
        # Track whether prototypes have been initialized from PCA
        self.register_buffer("prototypes_initialized", torch.tensor(False))

    def load_prototypes(self, img_prototypes: torch.Tensor,
                        txt_prototypes: torch.Tensor):
        """Load PCA-derived prototypes from Stage 2 extraction.

        After loading, prototypes are converted to nn.Parameters with
        requires_grad=True but trained at a very small LR.
        """
        assert img_prototypes.shape == self.img_prototypes.shape, (
            f"Expected {self.img_prototypes.shape}, got {img_prototypes.shape}"
        )
        assert txt_prototypes.shape == self.txt_prototypes.shape, (
            f"Expected {self.txt_prototypes.shape}, got {txt_prototypes.shape}"
        )
        self.img_prototypes.copy_(img_prototypes)
        self.txt_prototypes.copy_(txt_prototypes)
        self.prototypes_initialized.fill_(True)

    def enable_prototype_gradients(self):
        """Convert prototype buffers to parameters for MAPCL training.

        Called at the start of Stage 3. Prototypes become trainable
        but should use a very small learning rate (1e-6).
        """
        self.img_prototypes = nn.Parameter(self.img_prototypes.clone())
        self.txt_prototypes = nn.Parameter(self.txt_prototypes.clone())

    def forward(self, img_cls: torch.Tensor, txt_cls: torch.Tensor,
                img_patches: Optional[torch.Tensor] = None,
                txt_tokens: Optional[torch.Tensor] = None
                ) -> Dict[str, torch.Tensor]:
        """
        Args:
            img_cls: [B, image_embed_dim] — CLIP image CLS token
            txt_cls: [B, text_embed_dim] — CLIP text CLS token
            img_patches: [B, num_patches, image_patch_dim] — CLIP patch tokens
            txt_tokens: [B, seq_len, text_embed_dim] — CLIP token embeddings

        Returns:
            Dictionary with keys:
              img_proto_out: [B, projection_dim]
              txt_proto_out: [B, projection_dim]
              img_attn_weights: [B, num_prototypes_image]
              txt_attn_weights: [B, num_prototypes_text]
              img_proj: [B, projection_dim] — projected image CLS (for aux uses)
              txt_proj: [B, projection_dim] — projected text CLS
              patch_proj: [B, num_patches, projection_dim] (if patches provided)
              token_proj: [B, seq_len, projection_dim] (if tokens provided)
        """
        # Project CLS tokens to forensic space
        img_proj = self.img_projection(img_cls)       # [B, 256]
        txt_proj = self.txt_projection(txt_cls)       # [B, 256]

        # Prototype matching
        img_query = img_proj.unsqueeze(1)              # [B, 1, 256]
        txt_query = txt_proj.unsqueeze(1)              # [B, 1, 256]

        img_proto_out, img_attn = self.img_proto_matching(
            img_query, self.img_prototypes
        )
        txt_proto_out, txt_attn = self.txt_proto_matching(
            txt_query, self.txt_prototypes
        )

        result = {
            "img_proto_out": img_proto_out,            # [B, 256]
            "txt_proto_out": txt_proto_out,            # [B, 256]
            "img_attn_weights": img_attn,              # [B, 64]
            "txt_attn_weights": txt_attn,              # [B, 64]
            "img_proj": img_proj,                      # [B, 256]
            "txt_proj": txt_proj,                      # [B, 256]
        }

        # Project patch/token features for grounding (Level 3)
        if img_patches is not None:
            result["patch_proj"] = self.patch_projection(img_patches)  # [B, 196, 256]
        if txt_tokens is not None:
            result["token_proj"] = self.token_projection(txt_tokens)   # [B, seq, 256]

        return result


# ============================================================================
# Level 2: Cross-Modal Prototype Correlation
# ============================================================================

class CorrelationCNNBranch(nn.Module):
    """Process correlation anomaly matrix with 2D convolutions.

    Treats the 64x64 delta_C matrix as a single-channel 2D "image"
    where spatial patterns encode cross-modal manipulation signatures.
    """

    def __init__(self, channels: List[int], kernel_size: int, output_dim: int):
        super().__init__()
        layers = []
        in_ch = 1  # single channel: the correlation anomaly map
        for out_ch in channels:
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
            ])
            in_ch = out_ch
        layers.append(nn.AdaptiveAvgPool2d(4))  # 64x64 -> 4x4
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(channels[-1] * 4 * 4, output_dim)

    def forward(self, delta_C: torch.Tensor) -> torch.Tensor:
        """
        Args:
            delta_C: [B, 64, 64] correlation anomaly matrix
        Returns:
            features: [B, output_dim]
        """
        x = delta_C.unsqueeze(1)    # [B, 1, 64, 64]
        x = self.conv(x)            # [B, C, 4, 4]
        x = x.flatten(1)            # [B, C*16]
        return self.fc(x)


class CorrelationTransformerBranch(nn.Module):
    """Process flattened correlation anomaly with a small transformer.

    Treats each row of delta_C as a token (64 tokens of dim 64),
    capturing per-image-prototype anomaly patterns across text prototypes.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int,
                 num_heads: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, input_dim, hidden_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN for training stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, delta_C: torch.Tensor) -> torch.Tensor:
        """
        Args:
            delta_C: [B, 64, 64] — each row is one image-prototype's
                     correlation pattern across all text prototypes
        Returns:
            features: [B, output_dim]
        """
        x = self.input_proj(delta_C) + self.pos_embed  # [B, 64, hidden_dim]
        x = self.transformer(x)                         # [B, 64, hidden_dim]
        x = self.pool(x.transpose(1, 2)).squeeze(-1)    # [B, hidden_dim]
        return self.fc(x)


class Level2_CrossModalCorrelation(nn.Module):
    """Level 2: Prototype Correlation Matrix (PCM) — the core novelty.

    Computes an outer-product correlation between image and text prototype
    attention weights, compares to a learned reference correlation from
    authentic samples, and processes the anomaly through CNN + Transformer.

    The key insight: manipulation disrupts the expected co-activation
    pattern of image and text prototypes. Image-only manipulation causes
    row anomalies, text-only causes column anomalies, combined causes
    block anomalies. The PATTERN of anomaly reveals the manipulation TYPE.
    """

    def __init__(self, cfg: HiProNetConfig):
        super().__init__()
        ccfg = cfg.correlation
        n_img = cfg.prototype.total_prototypes_image
        n_txt = cfg.prototype.total_prototypes_text

        # Reference correlation matrix (learned from orig samples during Stage 2)
        self.register_buffer(
            "C_ref", torch.zeros(n_img, n_txt)
        )
        self.register_buffer("c_ref_initialized", torch.tensor(False))

        # Anomaly processing branches
        if ccfg.method in ("cnn", "hybrid_cnn_transformer"):
            self.cnn_branch = CorrelationCNNBranch(
                channels=ccfg.cnn_channels,
                kernel_size=ccfg.cnn_kernel_size,
                output_dim=ccfg.correlation_feat_dim // 2 if ccfg.method == "hybrid_cnn_transformer" else ccfg.correlation_feat_dim
            )
        if ccfg.method in ("transformer", "hybrid_cnn_transformer"):
            self.transformer_branch = CorrelationTransformerBranch(
                input_dim=n_txt,
                hidden_dim=ccfg.transformer_dim,
                num_layers=ccfg.num_transformer_layers,
                num_heads=ccfg.transformer_heads,
                output_dim=ccfg.correlation_feat_dim // 2 if ccfg.method == "hybrid_cnn_transformer" else ccfg.correlation_feat_dim,
                dropout=ccfg.transformer_dropout
            )

        self.method = ccfg.method
        self.output_norm = nn.LayerNorm(ccfg.correlation_feat_dim)

    def load_reference_correlation(self, C_ref: torch.Tensor):
        """Load reference correlation matrix computed from orig samples."""
        assert C_ref.shape == self.C_ref.shape
        self.C_ref.copy_(C_ref)
        self.c_ref_initialized.fill_(True)

    @torch.no_grad()
    def update_c_ref_ema(self, C_batch: torch.Tensor, is_orig: torch.Tensor,
                         momentum: float = 0.99):
        """EMA update C_ref from orig samples in the current batch.

        Called during Stage 3 training to keep C_ref aligned with the
        evolving gated attention distribution (since gating changes the
        attention pattern relative to the Stage 2 raw attention).

        Args:
            C_batch: [B, 64, 64] — correlation matrices for all samples
            is_orig: [B] — boolean mask
            momentum: EMA momentum (0.99 = slow update)
        """
        mask = is_orig.bool()
        if not mask.any():
            return
        C_orig_mean = C_batch[mask].mean(dim=0)  # [64, 64]
        self.C_ref.mul_(momentum).add_(C_orig_mean, alpha=1 - momentum)

    def forward(self, img_attn: torch.Tensor, txt_attn: torch.Tensor
                ) -> Dict[str, torch.Tensor]:
        """
        Args:
            img_attn: [B, 64] — image prototype attention weights
            txt_attn: [B, 64] — text prototype attention weights

        Returns:
            correlation_feat: [B, correlation_feat_dim]
            delta_C: [B, 64, 64] — correlation anomaly matrix (for visualization)
            C: [B, 64, 64] — raw correlation matrix
        """
        # Step 1: Outer product correlation
        # C[i,j] = how much image prototype i and text prototype j co-activate
        C = torch.bmm(
            img_attn.unsqueeze(2),   # [B, 64, 1]
            txt_attn.unsqueeze(1)    # [B, 1, 64]
        )  # [B, 64, 64]

        # Step 2: Correlation anomaly (deviation from reference)
        delta_C = C - self.C_ref.unsqueeze(0)  # [B, 64, 64]

        # Step 3: Process anomaly
        if self.method == "cnn":
            correlation_feat = self.cnn_branch(delta_C)
        elif self.method == "transformer":
            correlation_feat = self.transformer_branch(delta_C)
        elif self.method == "hybrid_cnn_transformer":
            cnn_feat = self.cnn_branch(delta_C)
            tf_feat = self.transformer_branch(delta_C)
            correlation_feat = torch.cat([cnn_feat, tf_feat], dim=-1)
        else:
            raise ValueError(f"Unknown correlation method: {self.method}")

        correlation_feat = self.output_norm(correlation_feat)

        return {
            "correlation_feat": correlation_feat,  # [B, 128]
            "delta_C": delta_C,                    # [B, 64, 64]
            "C": C,                                # [B, 64, 64]
        }


# ============================================================================
# Adaptive Prototype Relevance Gating (Novel Addition B)
# ============================================================================

class AdaptivePrototypeGating(nn.Module):
    """Per-sample gating that prunes irrelevant prototypes.

    Not all 64 prototypes are equally relevant to every sample.
    A lightweight MLP predicts a gate vector that scales prototype
    attention weights, effectively disabling irrelevant prototypes.

    This is applied BEFORE Level 2, so the correlation matrix only
    reflects relevant prototype activations.
    """

    def __init__(self, global_feat_dim: int, num_img_protos: int,
                 num_txt_protos: int, hidden_dim: int = 128,
                 dropout: float = 0.1, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature

        # Image gate
        self.img_gate = nn.Sequential(
            nn.Linear(global_feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_img_protos),
        )
        # Text gate
        self.txt_gate = nn.Sequential(
            nn.Linear(global_feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_txt_protos),
        )

    def forward(self, pre_gate_feat: torch.Tensor,
                img_attn: torch.Tensor, txt_attn: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pre_gate_feat: [B, feat_dim] — concatenation of img/txt proto features
            img_attn: [B, 64] — raw image prototype attention
            txt_attn: [B, 64] — raw text prototype attention

        Returns:
            gated_img_attn: [B, 64]
            gated_txt_attn: [B, 64]
        """
        img_gate = torch.sigmoid(self.img_gate(pre_gate_feat) / self.temperature)
        txt_gate = torch.sigmoid(self.txt_gate(pre_gate_feat) / self.temperature)

        gated_img_attn = img_attn * img_gate
        gated_txt_attn = txt_attn * txt_gate

        # Re-normalize so attention weights still sum to 1
        gated_img_attn = gated_img_attn / gated_img_attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        gated_txt_attn = gated_txt_attn / gated_txt_attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        return gated_img_attn, gated_txt_attn


# ============================================================================
# Level 3: Task-Specific Prototype-Guided Reasoning
# ============================================================================

class BinaryDetectionHead(nn.Module):
    """Task 1: Binary classification — real vs. manipulated.

    FIX 7 (v19): widened from a single hidden layer to a 3-linear-layer
    MLP with input LayerNorm for better capacity on the enriched global
    feature vector (which now also includes the PROCA binary residual).
    """

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.input_ln = nn.LayerNorm(input_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, 768),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(768, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, global_feat: torch.Tensor) -> torch.Tensor:
        """Returns: logits [B, 2]"""
        return self.net(self.input_ln(global_feat))


class MultiLabelClassificationHead(nn.Module):
    """Task 2: Multi-label manipulation type classification.

    Uses both the global feature AND the group-pooled prototype attention
    weights, which provide direct manipulation-type indicators.

    Prototype groups (16 each):
      Image: [orig | face_swap | face_attribute | text_manip_img_intact]
      Text:  [orig | text_swap | text_attribute | img_manip_txt_intact]

    Group-pooling averages attention within each group -> 4-dim per modality.
    """

    def __init__(self, global_feat_dim: int, num_proto_groups: int,
                 hidden_dim: int, num_classes: int, dropout: float = 0.2):
        super().__init__()
        # 2 * num_proto_groups for img + txt group-pooled attention
        extra_dim = 2 * num_proto_groups
        self.mlp = nn.Sequential(
            nn.Linear(global_feat_dim + extra_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )
        self.num_proto_groups = num_proto_groups

    def _group_pool(self, attn: torch.Tensor, protos_per_group: int
                    ) -> torch.Tensor:
        """Pool attention weights within each prototype group.

        Args:
            attn: [B, total_prototypes] (e.g., [B, 64])
        Returns:
            pooled: [B, num_groups] (e.g., [B, 4])
        """
        B = attn.shape[0]
        # Reshape to [B, num_groups, protos_per_group]
        attn_grouped = attn.view(B, self.num_proto_groups, protos_per_group)
        # Average within each group
        return attn_grouped.mean(dim=-1)  # [B, num_groups]

    def forward(self, global_feat: torch.Tensor,
                img_attn: torch.Tensor, txt_attn: torch.Tensor,
                protos_per_group: int) -> torch.Tensor:
        """Returns: logits [B, num_classes] (pre-sigmoid)"""
        img_group = self._group_pool(img_attn, protos_per_group)  # [B, 4]
        txt_group = self._group_pool(txt_attn, protos_per_group)  # [B, 4]
        combined = torch.cat([global_feat, img_group, txt_group], dim=-1)
        return self.mlp(combined)


class PrototypeGuidedImageGroundingHead(nn.Module):
    """Task 3: Bounding box regression for manipulated image region.

    Uses prototype-guided patch attention: each patch's relevance is
    determined by its similarity to the ACTIVATED image prototypes
    (weighted by attention). This focuses the grounding on patches
    that match manipulation-specific patterns.

    Architecture:
      1. Compute prototype-weighted patch relevance scores
      2. Cross-attention: img_proto_out queries patch tokens
      3. Aggregate via attention-weighted pooling
      4. MLP -> 4 (bbox coordinates, normalized 0-1)
    """

    def __init__(self, projection_dim: int, num_prototypes: int,
                 hidden_dim: int, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.projection_dim = projection_dim

        # Cross-attention: proto_out as query, patches as key/value
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=projection_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.cross_norm = nn.LayerNorm(projection_dim)

        # Prototype-guided relevance scoring
        # For each patch, compute similarity to the attention-weighted prototype centroid
        self.relevance_proj = nn.Linear(projection_dim, 1)

        # Bbox regression MLP
        self.bbox_mlp = nn.Sequential(
            nn.Linear(projection_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 4),
            nn.Sigmoid(),  # normalize bbox to [0, 1]
        )

    def forward(self, img_proto_out: torch.Tensor,
                patch_proj: torch.Tensor,
                img_attn: torch.Tensor,
                prototypes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            img_proto_out: [B, dim] — prototype-enriched image feature
            patch_proj: [B, num_patches, dim] — projected patch tokens
            img_attn: [B, 64] — prototype attention weights
            prototypes: [64, dim] — image prototype bank

        Returns:
            bbox: [B, 4] — predicted bounding box (cx, cy, w, h) normalized [0,1]
            patch_relevance: [B, num_patches] — per-patch manipulation relevance
        """
        B, N, D = patch_proj.shape

        # 1. Prototype-guided relevance: similarity to attention-weighted centroid
        #    centroid = sum(attn_i * prototype_i) for all prototypes
        proto_centroid = torch.matmul(
            img_attn,         # [B, 64]
            prototypes        # [64, dim]
        )  # [B, dim]

        # Per-patch relevance = cosine similarity to centroid
        centroid_expanded = proto_centroid.unsqueeze(1).expand_as(patch_proj)  # [B, N, dim]
        patch_relevance = F.cosine_similarity(
            F.normalize(patch_proj, dim=-1, eps=1e-8),
            F.normalize(centroid_expanded, dim=-1, eps=1e-8),
            dim=-1
        )  # [B, N]

        # 2. Cross-attention: proto_out queries patches
        query = img_proto_out.unsqueeze(1)  # [B, 1, dim]
        attn_out, _ = self.cross_attn(
            query=query, key=patch_proj, value=patch_proj
        )  # [B, 1, dim]
        attn_feat = self.cross_norm(attn_out.squeeze(1) + img_proto_out)  # [B, dim]

        # 3. Relevance-weighted patch pooling
        relevance_weights = F.softmax(patch_relevance, dim=-1)  # [B, N]
        weighted_patches = torch.bmm(
            relevance_weights.unsqueeze(1),  # [B, 1, N]
            patch_proj                       # [B, N, dim]
        ).squeeze(1)  # [B, dim]

        # 4. Bbox regression from cross-attn feat + weighted patches
        combined = torch.cat([attn_feat, weighted_patches], dim=-1)  # [B, 2*dim]
        bbox = self.bbox_mlp(combined)  # [B, 4]

        return bbox, patch_relevance


class PrototypeGuidedTextGroundingHead(nn.Module):
    """Task 4: Per-token manipulation classification.

    Uses prototype-guided token scoring: each token's manipulation
    probability is influenced by its similarity to activated text
    prototypes. This helps detect subtle single-word changes
    (text_attribute) by leveraging prototype-specific patterns.

    Architecture:
      1. Compute prototype-weighted token relevance
      2. Concatenate token features with relevance score
      3. Per-token MLP -> binary classification
    """

    def __init__(self, projection_dim: int, num_prototypes: int,
                 hidden_dim: int, num_classes: int = 2, dropout: float = 0.2):
        super().__init__()
        # Per-token classifier: input = token_proj (dim) + relevance (1) + global context (dim)
        self.token_classifier = nn.Sequential(
            nn.Linear(projection_dim + 1 + projection_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )
        self.projection_dim = projection_dim

    def forward(self, txt_proto_out: torch.Tensor,
                token_proj: torch.Tensor,
                txt_attn: torch.Tensor,
                prototypes: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            txt_proto_out: [B, dim] — prototype-enriched text feature
            token_proj: [B, seq_len, dim] — projected token embeddings
            txt_attn: [B, 64] — text prototype attention weights
            prototypes: [64, dim] — text prototype bank
            attention_mask: [B, seq_len] — 1 for real tokens, 0 for padding

        Returns:
            token_logits: [B, seq_len, 2] — per-token binary logits
            token_relevance: [B, seq_len] — per-token manipulation relevance
        """
        B, S, D = token_proj.shape

        # 1. Prototype-guided relevance
        proto_centroid = torch.matmul(txt_attn, prototypes)  # [B, dim]
        centroid_expanded = proto_centroid.unsqueeze(1).expand_as(token_proj)
        token_relevance = F.cosine_similarity(
            F.normalize(token_proj, dim=-1, eps=1e-8),
            F.normalize(centroid_expanded, dim=-1, eps=1e-8),
            dim=-1
        )  # [B, S]

        # 2. Broadcast global context to each token
        global_ctx = txt_proto_out.unsqueeze(1).expand(B, S, D)  # [B, S, dim]

        # 3. Per-token classification
        token_input = torch.cat([
            token_proj,                           # [B, S, dim]
            token_relevance.unsqueeze(-1),        # [B, S, 1]
            global_ctx,                           # [B, S, dim]
        ], dim=-1)  # [B, S, 2*dim + 1]

        token_logits = self.token_classifier(token_input)  # [B, S, 2]

        return token_logits, token_relevance


# ============================================================================
# Raw CLIP Skip-Connection Projection (v2)
# ============================================================================

class RawCLIPProjection(nn.Module):
    """Skip connection: project raw CLIP CLS features for classification heads.
    Bypasses the 256-dim prototype bottleneck."""
    def __init__(self, img_dim: int = 1024, txt_dim: int = 768,
                 output_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(img_dim + txt_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, img_cls, txt_cls):
        return self.proj(torch.cat([img_cls, txt_cls], dim=-1))


# ============================================================================
# Gated Cross-Modal Fusion Adapter (Flamingo-style)
# ============================================================================

class GatedCrossModalFusionLayer(nn.Module):
    """Single bidirectional cross-attention layer with Flamingo-style gated residuals.

    Image tokens attend to text tokens, then text tokens attend to image tokens.
    Gates are initialized to 0 so training starts as pure pass-through (no fusion).
    """
    def __init__(self, d_model: int = 768, n_heads: int = 12,
                 ff_dim: int = 3072, dropout: float = 0.1):
        super().__init__()
        # Image attends to text
        self.img_cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.img_norm1 = nn.LayerNorm(d_model)
        self.img_ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )
        self.img_norm2 = nn.LayerNorm(d_model)
        # Gate for image (initialized to 0 = no fusion at start)
        self.img_gate = nn.Parameter(torch.zeros(1))

        # Text attends to image
        self.txt_cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.txt_norm1 = nn.LayerNorm(d_model)
        self.txt_ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )
        self.txt_norm2 = nn.LayerNorm(d_model)
        # Gate for text (initialized to 0)
        self.txt_gate = nn.Parameter(torch.zeros(1))

    def forward(self, img_tokens, txt_tokens, txt_key_padding_mask=None):
        """
        Args:
            img_tokens: [B, N_img, d_model] (196 patches)
            txt_tokens: [B, N_txt, d_model] (77 tokens)
            txt_key_padding_mask: [B, N_txt] bool, True=padded
        Returns:
            fused_img: [B, N_img, d_model]
            fused_txt: [B, N_txt, d_model]
        """
        # Force float32 for cross-attention to prevent FP16 overflow.
        with torch.cuda.amp.autocast(enabled=False):
            img_tokens = img_tokens.float()
            txt_tokens = txt_tokens.float()

            # Safety: if ALL text tokens are padded for any sample in the
            # batch, softmax gets all -inf => NaN.  Force at least 1 valid
            # token per sample (the CLS / first token).
            if txt_key_padding_mask is not None:
                all_masked = txt_key_padding_mask.all(dim=-1)  # [B]
                if all_masked.any():
                    txt_key_padding_mask = txt_key_padding_mask.clone()
                    txt_key_padding_mask[all_masked, 0] = False  # unmask first token

            # Image cross-attends to text (gated)
            img_gate = torch.tanh(self.img_gate)
            img_normed = self.img_norm1(img_tokens)
            img_cross, _ = self.img_cross_attn(
                query=img_normed, key=txt_tokens, value=txt_tokens,
                key_padding_mask=txt_key_padding_mask
            )
            img_tokens = img_tokens + img_gate * img_cross
            img_tokens = img_tokens + img_gate * self.img_ffn(self.img_norm2(img_tokens))

            # Text cross-attends to image (gated)
            txt_gate = torch.tanh(self.txt_gate)
            txt_normed = self.txt_norm1(txt_tokens)
            txt_cross, _ = self.txt_cross_attn(
                query=txt_normed, key=img_tokens, value=img_tokens
            )
            txt_tokens = txt_tokens + txt_gate * txt_cross
            txt_tokens = txt_tokens + txt_gate * self.txt_ffn(self.txt_norm2(txt_tokens))

        return img_tokens, txt_tokens


class GatedCrossModalFusion(nn.Module):
    """4-layer gated cross-modal fusion adapter for CLIP.

    Projects CLIP image patches (1024-dim) and text tokens (768-dim)
    to a shared dimension, then applies 4 bidirectional cross-attention layers.
    Flamingo-style gating ensures training starts as pure CLIP (gates=0).
    """
    def __init__(self, img_dim: int = 1024, txt_dim: int = 768,
                 d_model: int = 768, n_heads: int = 12, n_layers: int = 4,
                 ff_dim: int = 3072, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model

        # Project image patches to shared dimension (text is already 768)
        self.img_proj = nn.Linear(img_dim, d_model) if img_dim != d_model else nn.Identity()
        self.txt_proj = nn.Linear(txt_dim, d_model) if txt_dim != d_model else nn.Identity()

        # 4 cross-attention layers
        self.layers = nn.ModuleList([
            GatedCrossModalFusionLayer(d_model, n_heads, ff_dim, dropout)
            for _ in range(n_layers)
        ])

        # Output norms
        self.img_output_norm = nn.LayerNorm(d_model)
        self.txt_output_norm = nn.LayerNorm(d_model)

    def forward(self, img_patches, txt_tokens, attention_mask=None):
        """
        Args:
            img_patches: [B, 196, 1024] raw CLIP image patches
            txt_tokens: [B, 77, 768] raw CLIP text tokens
            attention_mask: [B, 77] where 1=valid, 0=padding
        Returns:
            fused_img_patches: [B, 196, 768]
            fused_txt_tokens: [B, 77, 768]
            fused_img_cls: [B, 768] (first token)
            fused_txt_cls: [B, 768] (first token)
        """
        # Project to shared dimension
        img = self.img_proj(img_patches)   # [B, 196, 768]
        txt = self.txt_proj(txt_tokens)    # [B, 77, 768]

        # Create padding mask for text (True = padded)
        txt_padding_mask = None
        if attention_mask is not None:
            txt_padding_mask = (attention_mask == 0)  # True where padded

        # Apply 4 cross-attention layers
        for layer in self.layers:
            img, txt = layer(img, txt, txt_key_padding_mask=txt_padding_mask)

        # Final norms
        img = self.img_output_norm(img)
        txt = self.txt_output_norm(txt)

        # Extract CLS tokens (first token for both)
        img_cls = img[:, 0, :]   # [B, 768] - CLS patch
        txt_cls = txt[:, 0, :]   # [B, 768] - CLS token

        return img, txt, img_cls, txt_cls


# ============================================================================
# Full HiProNet Model
# ============================================================================

class HiProNet(nn.Module):
    """Hierarchical Prototype Reasoning Network.

    End-to-end model for DGM4 multi-modal manipulation detection:
      - Binary detection (real vs fake)
      - Manipulation type classification (4 types, multi-label)
      - Image grounding (bounding box)
      - Text grounding (per-token classification)

    Architecture:
      CLIP (frozen + LoRA) -> Level 1 (Prototype Matching)
                           -> Adaptive Gating
                           -> Level 2 (Cross-Modal Correlation)
                           -> Level 3 (Task Heads)
    """

    def __init__(self, cfg: HiProNetConfig):
        super().__init__()
        self.cfg = cfg
        cfg.validate()

        # ---- CLIP Backbone (loaded externally) ----
        # CLIP encoders are set via set_clip_encoders() after loading
        self.clip_image_encoder = None
        self.clip_text_encoder = None

        # ---- Gated Cross-Modal Fusion Adapter (4 layers) ----
        self.use_cross_modal_fusion = getattr(cfg, 'use_cross_modal_fusion', True)
        if self.use_cross_modal_fusion:
            self.cross_modal_fusion = GatedCrossModalFusion(
                img_dim=cfg.clip.image_embed_dim,   # 1024
                txt_dim=cfg.clip.text_embed_dim,     # 768
                d_model=768,
                n_heads=12,
                n_layers=4,
                ff_dim=3072,
                dropout=0.1,
            )

        # ---- Level 1: Modality-Specific Prototype Matching ----
        self.level1 = Level1_ModalityPrototypeMatching(cfg)

        # Override projection input dims when fusion is enabled (768 instead of 1024)
        if self.use_cross_modal_fusion:
            self.level1.img_projection = ForensicProjectionMLP(
                dims=[768, 512, 256],
                activation=cfg.projection.activation,
                norm=cfg.projection.norm,
                dropout=cfg.projection.dropout,
            )
            self.level1.patch_projection = ForensicProjectionMLP(
                dims=[768, 512, 256],
                activation=cfg.projection.activation,
                norm=cfg.projection.norm,
                dropout=cfg.projection.dropout,
            )

        # ---- Adaptive Prototype Gating ----
        pre_gate_dim = 2 * cfg.prototype.projection_dim  # img_proto_out + txt_proto_out
        self.gating = AdaptivePrototypeGating(
            global_feat_dim=pre_gate_dim,
            num_img_protos=cfg.prototype.total_prototypes_image,
            num_txt_protos=cfg.prototype.total_prototypes_text,
            hidden_dim=cfg.gating.hidden_dim,
            dropout=cfg.gating.dropout,
            temperature=cfg.gating.temperature,
        )

        # ---- Level 2: Cross-Modal Prototype Correlation ----
        self.level2 = Level2_CrossModalCorrelation(cfg)

        # ---- Raw CLIP skip connection for classification (v2) ----
        self.raw_clip_proj = RawCLIPProjection(
            img_dim=cfg.clip.image_embed_dim,    # 1024
            txt_dim=cfg.clip.text_embed_dim,     # 768
            output_dim=cfg.task_head.raw_clip_proj_dim,  # 512
            dropout=cfg.task_head.dropout,
        )

        # ---- PROCA: Prototype-Routed Cross-Modal Attention (v2) ----
        self.use_proca = getattr(cfg, 'use_proca', True)
        if self.use_proca:
            proca_cfg = PROCAConfig(
                d_proto=cfg.prototype.projection_dim,        # 256
                num_prototypes=cfg.prototype.total_prototypes_image,  # 64
                d_head=128,
                num_active_channels=8,                       # top-8 prototype channels
                num_attn_heads=4,
                grounding_hidden_dim=128,
                cls_residual_dim=cfg.prototype.projection_dim,  # 256
                bbox_hidden_dim=256,
                dropout=cfg.task_head.dropout,
            )
            self.proca = PROCAModule(
                d_proto=proca_cfg.d_proto,
                num_prototypes=proca_cfg.num_prototypes,
                d_head=proca_cfg.d_head,
                num_active_channels=proca_cfg.num_active_channels,
                num_attn_heads=proca_cfg.num_attn_heads,
                grounding_hidden_dim=proca_cfg.grounding_hidden_dim,
                cls_residual_dim=proca_cfg.cls_residual_dim,
                bbox_hidden_dim=proca_cfg.bbox_hidden_dim,
                dropout=proca_cfg.dropout,
            )
            # Classification residual projection from PROCA grounding signal
            # Maps PROCA cls_residual (256) to classification logit space
            self.proca_cls_proj = nn.Linear(
                proca_cfg.cls_residual_dim, cfg.task_head.num_manipulation_types
            )
            # FIX 8 (v19): projection of raw PROCA cls_residual (256) into a
            # 128-dim feature appended to global_feat for the binary head.
            # This gives binary detection direct access to PROCA's grounding
            # signal (previously only the 4-dim MLC-bound residual was used).
            self.proca_bin_proj = nn.Linear(proca_cfg.cls_residual_dim, 128)

            # PROCA Lite: when cross-modal fusion is enabled, disable deep text
            # layers in PROCA (fusion already provides cross-modal signal)
            if self.use_cross_modal_fusion:
                self.proca.use_deep_text = False

        # ---- CLAAM: CLIP Alignment Anomaly Maps + Zero-Shot (Sprint 2) ----
        self.use_claam = getattr(cfg, 'use_claam', False)
        if self.use_claam:
            # CLAAM feature extractor: processes 196x77 alignment matrix
            self.claam = CLIPAlignmentFeatureExtractor(
                num_patches=cfg.clip.num_patches,   # 256 for ViT-L/14 @ 224x224
                max_tokens=cfg.clip.max_text_len,    # 77
                feat_dim=128,
                dropout=cfg.task_head.dropout,
            )
            # Zero-shot detector: initialized during build_hipronet() with CLIP text encoder
            # Stores pre-encoded prompt embeddings as buffer
            self.zero_shot = None  # Set via set_zero_shot_detector()

            # CLIP projection weights (visual_projection, text_projection)
            # Saved as buffers during build_hipronet() to project patches/tokens
            # into CLIP's shared contrastive space (BEFORE LoRA adaptation)
            self.register_buffer('clip_visual_proj_weight', None)
            self.register_buffer('clip_visual_proj_bias', None)
            self.register_buffer('clip_text_proj_weight', None)
            self.register_buffer('clip_text_proj_bias', None)

            # Self-attention forensics removed in v12: HuggingFace CLIP does not
            # return attention weights (output[1]=None) unless output_attentions=True,
            # so the 112-dim feature was always zeros. Removed to clean up global_feat.
            self._attn_hooks = []
            self._attn_maps = []

        # ---- Level 3: Task-Specific Heads ----
        tcfg = cfg.task_head

        self.binary_head = BinaryDetectionHead(
            input_dim=tcfg.global_feat_dim,
            hidden_dim=tcfg.hidden_dim,
            dropout=tcfg.dropout,
        )

        self.mlc_head = MultiLabelClassificationHead(
            global_feat_dim=tcfg.global_feat_dim,
            num_proto_groups=cfg.prototype.num_groups_image,
            hidden_dim=tcfg.hidden_dim,
            num_classes=tcfg.num_manipulation_types,
            dropout=tcfg.dropout,
        )

        self.img_grounding_head = PrototypeGuidedImageGroundingHead(
            projection_dim=cfg.prototype.projection_dim,
            num_prototypes=cfg.prototype.total_prototypes_image,
            hidden_dim=tcfg.bbox_hidden_dim,
            dropout=tcfg.dropout,
        )

        self.txt_grounding_head = PrototypeGuidedTextGroundingHead(
            projection_dim=cfg.prototype.projection_dim,
            num_prototypes=cfg.prototype.total_prototypes_text,
            hidden_dim=tcfg.token_hidden_dim,
            num_classes=tcfg.num_token_classes,
            dropout=tcfg.dropout,
        )

    def set_clip_encoders(self, image_encoder: nn.Module, text_encoder: nn.Module):
        """Set CLIP encoders (called after loading CLIP weights).

        The encoders are frozen by default. LoRA is injected in Stage 3.
        """
        self.clip_image_encoder = image_encoder
        self.clip_text_encoder = text_encoder
        # Freeze all CLIP parameters
        for param in self.clip_image_encoder.parameters():
            param.requires_grad = False
        for param in self.clip_text_encoder.parameters():
            param.requires_grad = False

    def set_clip_projections(self, visual_projection: nn.Linear,
                              text_projection: nn.Linear):
        """Save CLIP's visual_projection and text_projection weights as frozen buffers.

        These project from encoder hidden dim to the shared contrastive space (768-dim).
        Used by CLAAM to compute dense alignment before LoRA adaptation.

        Args:
            visual_projection: CLIPModel.visual_projection (1024 -> 768)
            text_projection: CLIPModel.text_projection (768 -> 768)
        """
        self.clip_visual_proj_weight = visual_projection.weight.clone().detach()
        if visual_projection.bias is not None:
            self.clip_visual_proj_bias = visual_projection.bias.clone().detach()
        else:
            self.clip_visual_proj_bias = None

        self.clip_text_proj_weight = text_projection.weight.clone().detach()
        if text_projection.bias is not None:
            self.clip_text_proj_bias = text_projection.bias.clone().detach()
        else:
            self.clip_text_proj_bias = None

    def set_zero_shot_detector(self, clip_text_encoder_raw, tokenizer):
        """Initialize the CLIPZeroShotManipulationDetector with the raw CLIP text encoder.

        Must be called before the first forward pass if use_claam=True.

        Args:
            clip_text_encoder_raw: the full HuggingFace CLIPTextModel (not our wrapper)
            tokenizer: HuggingFace CLIPTokenizer
        """
        self.zero_shot = CLIPZeroShotManipulationDetector(
            clip_text_encoder=clip_text_encoder_raw,
            tokenizer=tokenizer,
            output_dim=32,
        )

    def inject_lora(self):
        """Inject LoRA adapters into CLIP encoders (called at Stage 3 start)."""
        lcfg = self.cfg.lora
        if self.clip_image_encoder is not None:
            self.clip_image_encoder = inject_lora(
                self.clip_image_encoder,
                lcfg.target_modules, lcfg.rank, lcfg.alpha, lcfg.dropout
            )
        if self.clip_text_encoder is not None:
            self.clip_text_encoder = inject_lora(
                self.clip_text_encoder,
                lcfg.target_modules, lcfg.rank, lcfg.alpha, lcfg.dropout
            )

    def _encode_image(self, images: torch.Tensor
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract CLS and patch tokens from CLIP image encoder.

        Returns:
            cls_token: [B, image_embed_dim]
            patch_tokens: [B, num_patches, image_embed_dim]
        """
        # CLIP ViT forward: get all token outputs
        # For open_clip / huggingface CLIP, this varies. We assume a method
        # that returns (cls, patches) or we hook into intermediate outputs.
        #
        # Generic approach: forward through visual transformer
        if self.clip_image_encoder is None:
            raise RuntimeError("CLIP image encoder not set. Call set_clip_encoders().")

        # Most CLIP ViT implementations:
        # x = patch_embed(images) -> [B, N+1, D] (with CLS prepended)
        # x = transformer(x) -> [B, N+1, D]
        # CLS = x[:, 0], patches = x[:, 1:]
        #
        # We use a hook-based approach for compatibility:
        features = self.clip_image_encoder.encode_image_features(images)
        # features: [B, N+1, D] where N = num_patches
        cls_token = features[:, 0, :]        # [B, D]
        patch_tokens = features[:, 1:, :]    # [B, N, D]
        return cls_token, patch_tokens

    def _encode_text(self, text_ids: torch.Tensor,
                     attention_mask: Optional[torch.Tensor] = None,
                     return_hidden_states: bool = False
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract CLS and token embeddings from CLIP text encoder.

        Args:
            text_ids: [B, seq_len] tokenized input IDs
            attention_mask: [B, seq_len] attention mask
            return_hidden_states: if True, also return intermediate hidden states

        Returns:
            cls_token: [B, text_embed_dim]
            token_embeddings: [B, seq_len, text_embed_dim]
            hidden_states (only when return_hidden_states=True):
                tuple of [B, seq_len, text_embed_dim] tensors, detached from graph
        """
        if self.clip_text_encoder is None:
            raise RuntimeError("CLIP text encoder not set. Call set_clip_encoders().")

        features = self.clip_text_encoder.encode_text_features(
            text_ids, attention_mask=attention_mask,
            return_hidden_states=return_hidden_states
        )

        if return_hidden_states:
            # features is a dict with 'token_embeddings', 'cls_token', 'hidden_states'
            token_embeddings = features['token_embeddings']  # [B, seq_len, D]
            cls_token = features['cls_token']                # [B, D]
            # Detach hidden states from computation graph by default
            # (frozen+LoRA encoder; gradients handled in training script)
            hidden_states = tuple(h.detach() for h in features['hidden_states'])
            return cls_token, token_embeddings, hidden_states
        else:
            # features: [B, seq_len, D]
            # For CLIP, CLS is typically the EOS token embedding projected
            # We use the first token or EOS token depending on implementation
            cls_token = features[:, 0, :]          # [B, D]
            token_embeddings = features             # [B, seq_len, D]
            return cls_token, token_embeddings

    @torch.no_grad()
    def encode_and_project(self, images, text_ids, attention_mask):
        """Helper: CLIP → fusion (if enabled) → forensic projection → 256-dim features.

        Single source of truth for feature extraction. Used by prototype_extraction.py
        so it doesn't need to duplicate fusion logic.

        Returns:
            img_proj: [B, 256] projected image features
            txt_proj: [B, 256] projected text features
            img_cls: [B, D] CLS token (after fusion if enabled)
            txt_cls: [B, D] CLS token (after fusion if enabled)
        """
        img_cls, img_patches = self._encode_image(images)
        txt_cls, txt_tokens = self._encode_text(text_ids, attention_mask)

        # Apply fusion if enabled
        if self.use_cross_modal_fusion and hasattr(self, 'cross_modal_fusion'):
            with torch.cuda.amp.autocast(enabled=False):
                _, _, img_cls, txt_cls = self.cross_modal_fusion(
                    img_patches.float(), txt_tokens.float(), attention_mask
                )

        # Project to 256-dim
        img_proj = self.level1.img_projection(img_cls)
        txt_proj = self.level1.txt_projection(txt_cls)

        return img_proj, txt_proj, img_cls, txt_cls

    def forward(self, images: torch.Tensor, text_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                return_intermediates: bool = False
                ) -> Dict[str, torch.Tensor]:
        """Full forward pass through all 3 levels.

        Args:
            images: [B, 3, H, W] — input images
            text_ids: [B, seq_len] — tokenized text input IDs
            attention_mask: [B, seq_len] — text attention mask
            return_intermediates: if True, return all intermediate features

        Returns:
            Dictionary with:
              binary_logits: [B, 2]
              mlc_logits: [B, 4]
              bbox: [B, 4]
              token_logits: [B, seq_len, 2]
              + optional intermediates for loss computation and visualization
        """
        # ================================================================
        # CLIP Feature Extraction
        # ================================================================
        B = images.shape[0]

        # Self-attention hooks removed in v12 (were always dead — HuggingFace
        # CLIP returns None for attention weights unless output_attentions=True)

        img_cls, img_patches = self._encode_image(images)
        # Request hidden states only when return_intermediates is True
        txt_hidden_states = None
        if return_intermediates:
            txt_cls, txt_tokens, txt_hidden_states = self._encode_text(
                text_ids, attention_mask, return_hidden_states=True
            )
        else:
            txt_cls, txt_tokens = self._encode_text(text_ids, attention_mask)

        # ================================================================
        # Raw CLIP skip connection (v2) — uses ORIGINAL CLIP features
        # to bypass both fusion and prototype bottleneck
        # ================================================================
        raw_clip_feat = self.raw_clip_proj(img_cls, txt_cls)  # [B, 512]

        # ================================================================
        # CLAAM: CLIP Alignment Anomaly Maps (Sprint 2)
        # Uses ORIGINAL CLIP features (before LoRA adaptation) projected
        # to the shared contrastive space via saved projection weights
        # ================================================================
        claam_feat = None
        zs_feat = None
        patch_align_scores = None
        token_align_scores = None
        if self.use_claam and self.clip_visual_proj_weight is not None:
            # FIX 6 (v19): removed torch.no_grad() wrapper and .detach() calls so
            # gradients can flow back through img_patches/txt_tokens into LoRA.
            # clip_{visual,text}_proj_{weight,bias} are registered buffers (frozen),
            # so they receive no updates — only upstream features get gradient.
            # Project patches/tokens to CLIP's shared 768-dim space
            img_shared = F.linear(
                img_patches, self.clip_visual_proj_weight,
                self.clip_visual_proj_bias
            )  # [B, 196, 768]
            txt_shared = F.linear(
                txt_tokens, self.clip_text_proj_weight,
                self.clip_text_proj_bias
            )  # [B, 77, 768]
            # CLS tokens in shared space (for zero-shot)
            img_cls_shared = F.linear(
                img_cls, self.clip_visual_proj_weight,
                self.clip_visual_proj_bias
            )  # [B, 768]
            txt_cls_shared = F.linear(
                txt_cls, self.clip_text_proj_weight,
                self.clip_text_proj_bias
            )  # [B, 768]

            # CLAAM alignment features (gradients now flow through to LoRA)
            claam_feat, alignment_matrix, patch_align_scores, token_align_scores = \
                self.claam(img_shared, txt_shared, attention_mask)
            # claam_feat: [B, 160]

            # Zero-shot manipulation scoring
            if self.zero_shot is not None:
                zs_feat = self.zero_shot(img_cls_shared, txt_cls_shared)
                # zs_feat: [B, 32]

        # ================================================================
        # Gated Cross-Modal Fusion (between CLIP and Level 1)
        # FP32 forced: cross-attention with d_model=768 overflows in FP16
        # (QK^T dot products can exceed FP16 max=65504 as gates open)
        # ================================================================
        if self.use_cross_modal_fusion:
            with torch.cuda.amp.autocast(enabled=False):
                fused_img_patches, fused_txt_tokens, fused_img_cls, fused_txt_cls = \
                    self.cross_modal_fusion(
                        img_patches.float(), txt_tokens.float(), attention_mask
                    )

            # Replace raw CLIP features with fused features for downstream
            img_patches = fused_img_patches   # [B, 196, 768] (was 1024)
            txt_tokens = fused_txt_tokens     # [B, 77, 768] (unchanged dim)
            img_cls = fused_img_cls           # [B, 768] (was 1024)
            txt_cls = fused_txt_cls           # [B, 768] (unchanged dim)

        # ================================================================
        # Level 1: Modality-Specific Prototype Matching
        # ================================================================
        l1_out = self.level1(
            img_cls=img_cls,
            txt_cls=txt_cls,
            img_patches=img_patches,
            txt_tokens=txt_tokens
        )

        img_proto_out = l1_out["img_proto_out"]       # [B, 256]
        txt_proto_out = l1_out["txt_proto_out"]       # [B, 256]
        img_attn = l1_out["img_attn_weights"]         # [B, 64]
        txt_attn = l1_out["txt_attn_weights"]         # [B, 64]

        # ================================================================
        # Adaptive Prototype Gating
        # ================================================================
        pre_gate_feat = torch.cat([img_proto_out, txt_proto_out], dim=-1)  # [B, 512]
        gated_img_attn, gated_txt_attn = self.gating(
            pre_gate_feat, img_attn, txt_attn
        )

        # ================================================================
        # Level 2: Cross-Modal Prototype Correlation
        # ================================================================
        l2_out = self.level2(gated_img_attn, gated_txt_attn)
        correlation_feat = l2_out["correlation_feat"]  # [B, 128]
        delta_C = l2_out["delta_C"]                    # [B, 64, 64]

        # ================================================================
        # Tasks 3 & 4: Grounding (PROCA or legacy heads)
        # FIX 8 (v19): moved BEFORE global_feat assembly so the raw PROCA
        # cls_residual (256-dim) can be projected (proca_bin_proj -> 128)
        # and concatenated into global_feat for the binary head.
        # ================================================================
        protos_per_group = self.cfg.prototype.num_prototypes_per_group

        if self.use_proca:
            # PROCA: Prototype-Routed Cross-Modal Attention
            proca_out = self.proca(
                patch_proj=l1_out["patch_proj"],           # [B, 196, 256]
                token_proj=l1_out["token_proj"],           # [B, seq, 256]
                img_prototypes=self.level1.img_prototypes, # [64, 256]
                txt_prototypes=self.level1.txt_prototypes, # [64, 256]
                img_attn=gated_img_attn,                   # [B, 64]
                txt_attn=gated_txt_attn,                   # [B, 64]
                delta_C=delta_C,                           # [B, 64, 64]
                attention_mask=attention_mask,
                patch_align_scores=patch_align_scores,     # [B, 196] or None
                token_align_scores=token_align_scores,     # [B, 77] or None
            )
            bbox = proca_out["bbox"]                                      # [B, 4]
            patch_relevance = proca_out.get("img_ground_logits",
                                            torch.zeros(B, self.cfg.clip.num_patches,
                                                        device=images.device))  # [B, 196]
            token_logits = proca_out["token_logits"]                      # [B, seq, 2]
            token_relevance = proca_out.get("txt_ground_logits",
                                            torch.zeros(B, token_logits.shape[1],
                                                        device=images.device))  # [B, seq]
            cls_residual = proca_out.get("cls_residual", None)            # [B, 256]
        else:
            # Fallback to v1 grounding heads
            bbox, patch_relevance = self.img_grounding_head(
                img_proto_out=img_proto_out,
                patch_proj=l1_out["patch_proj"],
                img_attn=gated_img_attn,
                prototypes=self.level1.img_prototypes,
            )
            token_logits, token_relevance = self.txt_grounding_head(
                txt_proto_out=txt_proto_out,
                token_proj=l1_out["token_proj"],
                txt_attn=gated_txt_attn,
                prototypes=self.level1.txt_prototypes,
                attention_mask=attention_mask,
            )
            cls_residual = None
            proca_out = None

        # ================================================================
        # Construct Global Feature (v2: includes raw CLIP skip + optional CLAAM)
        # FIX 8 (v19): appends PROCA binary residual (128) when available,
        # expanding global_feat from 1344 -> 1472.
        # ================================================================
        global_feat_parts = [
            img_proto_out,     # [B, 256]
            txt_proto_out,     # [B, 256]
            correlation_feat,  # [B, 128]
            raw_clip_feat,     # [B, 512]
        ]
        if self.use_claam and claam_feat is not None:
            global_feat_parts.append(claam_feat)  # [B, 160]
            if zs_feat is not None:
                global_feat_parts.append(zs_feat)  # [B, 32]
            else:
                # Pad with zeros if zero_shot not initialized
                global_feat_parts.append(
                    torch.zeros(B, 32, device=images.device, dtype=img_proto_out.dtype)
                )
            # v12: self-attention forensics (112-dim) removed — was always zeros

        # FIX 8 (v19): PROCA binary residual branch.
        # Always append 128 dims — use projected cls_residual when PROCA is
        # active, else zeros — so global_feat dim is fixed regardless of
        # use_proca (keeps checkpoint/head shapes stable).
        if self.use_proca:
            if cls_residual is not None:
                binary_residual = self.proca_bin_proj(cls_residual)  # [B, 128]
            else:
                binary_residual = torch.zeros(
                    B, 128, device=images.device, dtype=img_proto_out.dtype
                )
            global_feat_parts.append(binary_residual)

        global_feat = torch.cat(global_feat_parts, dim=-1)  # [B, 1152/1280/1344/1472]

        # ================================================================
        # Level 3: Task-Specific Classification Heads
        # ================================================================

        # Task 1: Binary Detection
        binary_logits = self.binary_head(global_feat)  # [B, 2]

        # Task 2: Multi-Label Classification
        mlc_logits = self.mlc_head(
            global_feat, gated_img_attn, gated_txt_attn,
            protos_per_group=protos_per_group,
        )  # [B, 4]

        # Grounding-to-classification feedback from PROCA
        if cls_residual is not None:
            mlc_logits = mlc_logits + self.proca_cls_proj(cls_residual)  # [B, 4]

        # ================================================================
        # Assemble Output
        # ================================================================
        output = {
            "binary_logits": binary_logits,
            "mlc_logits": mlc_logits,
            "bbox": bbox,
            "token_logits": token_logits,
            # Attention weights (for loss computation and visualization)
            "img_attn_weights": img_attn,
            "txt_attn_weights": txt_attn,
            "gated_img_attn": gated_img_attn,
            "gated_txt_attn": gated_txt_attn,
            # Grounding relevance maps
            "patch_relevance": patch_relevance,
            "token_relevance": token_relevance,
        }

        # Add CLAAM shared-space features for DenseTokenPatchContrastiveLoss
        if self.use_claam and claam_feat is not None:
            output["img_shared"] = img_shared      # [B, 256, 768]
            output["txt_shared"] = txt_shared      # [B, 77, 768]
            output["img_cls_shared"] = img_cls_shared    # [B, 768] CLS in shared space
            output["txt_tokens_shared"] = txt_shared     # [B, 77, 768] alias for v6 semantic consistency
            output["alignment_matrix"] = alignment_matrix  # [B, 256, 77]

        # Add PROCA-specific outputs for analysis/visualization
        if proca_out is not None:
            output["proca_routing_img"] = proca_out["routing_weights_img"]
            output["proca_routing_txt"] = proca_out["routing_weights_txt"]
            output["proca_active_idx_img"] = proca_out["active_proto_idx_img"]
            output["proca_active_idx_txt"] = proca_out["active_proto_idx_txt"]
            output["proca_cls_residual"] = proca_out["cls_residual"]
            # Expose deepened text features (128-dim) for external token head (v7/v12)
            if "txt_deep_features" in proca_out:
                output["txt_deep_features"] = proca_out["txt_deep_features"]
            # v12: expose raw token skip (separate channel for rich token head)
            if "token_skip" in proca_out:
                output["token_skip"] = proca_out["token_skip"]
            if "bbox_gate" in proca_out:
                output["bbox_gate"] = proca_out["bbox_gate"]
            # Propagate momentum distillation outputs for loss computation
            if proca_out.get("momentum_token_logits") is not None:
                output["momentum_token_logits"] = proca_out["momentum_token_logits"]
                output["momentum_alpha"] = self.proca.momentum_alpha

        if return_intermediates:
            output.update({
                "img_proto_out": img_proto_out,
                "txt_proto_out": txt_proto_out,
                "correlation_feat": correlation_feat,
                "delta_C": l2_out["delta_C"],
                "C": l2_out["C"],
                "global_feat": global_feat,
                "img_proj": l1_out["img_proj"],
                "txt_proj": l1_out["txt_proj"],
                "patch_proj": l1_out.get("patch_proj"),
                "token_proj": l1_out.get("token_proj"),
                "txt_raw": txt_tokens,  # [B, 77, 768] raw CLIP text tokens (post-LoRA)
            })
            # Multi-layer text hidden states (v15): list of [B, 77, 768] tensors,
            # detached from computation graph. Callers can select specific layers
            # (e.g., layers [-1, -4, -8]) for multi-layer text feature extraction.
            if txt_hidden_states is not None:
                output["txt_hidden_states"] = list(txt_hidden_states)
            # CLAAM intermediates
            if self.use_claam and claam_feat is not None:
                output["claam_feat"] = claam_feat
                output["alignment_matrix"] = alignment_matrix
                output["patch_align_scores"] = patch_align_scores
                output["token_align_scores"] = token_align_scores
                if zs_feat is not None:
                    output["zs_feat"] = zs_feat

        return output

    def get_parameter_groups(self) -> List[Dict]:
        """Return parameter groups with different learning rates for Stage 3.

        Groups:
          1. LoRA parameters (5e-5)
          2. Prototypes (1e-6)
          3. Text grounding head (5e-5, lower than other heads for stability)
          4. PROCA text grounding params (2e-4, separate for better token F1)
          5. Task heads — includes PROCA image, raw_clip_proj, binary/mlc heads,
             img grounding, projections, gating, correlation (1e-4)
        """
        lora_params = []
        prototype_params = []
        txt_grounding_params = []
        proca_txt_params = []
        task_head_params = []

        # Collect PROCA text-related parameter IDs first
        proca_txt_param_ids = set()
        if hasattr(self, 'proca'):
            for name, param in self.proca.named_parameters():
                if param.requires_grad and (
                    "txt_ground" in name or "txt_cross" in name or
                    "txt_self" in name or "txt_ffn" in name or "txt_norm" in name or
                    "token_skip" in name
                ):
                    proca_txt_params.append(param)
                    proca_txt_param_ids.add(id(param))

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in proca_txt_param_ids:
                continue  # already in proca_txt_params
            if "lora_" in name:
                lora_params.append(param)
            elif "prototypes" in name:
                prototype_params.append(param)
            elif "txt_grounding_head" in name:
                txt_grounding_params.append(param)
            else:
                task_head_params.append(param)

        # Explicitly ensure PROCA image params, raw_clip_proj, and cross_modal_fusion are
        # in task_head_params (they already are via the else branch, but this
        # documents intent and guards against future regressions)
        existing_ids = {id(p) for p in task_head_params} | proca_txt_param_ids
        if hasattr(self, 'proca'):
            for n, p in self.proca.named_parameters():
                if p.requires_grad and id(p) not in existing_ids:
                    task_head_params.append(p)
                    existing_ids.add(id(p))
        if hasattr(self, 'raw_clip_proj'):
            for n, p in self.raw_clip_proj.named_parameters():
                if p.requires_grad and id(p) not in existing_ids:
                    task_head_params.append(p)
                    existing_ids.add(id(p))
        if hasattr(self, 'cross_modal_fusion'):
            for n, p in self.cross_modal_fusion.named_parameters():
                if p.requires_grad and id(p) not in existing_ids:
                    task_head_params.append(p)
                    existing_ids.add(id(p))
        # CLAAM + ZeroShot + SelfAttnForensics params go to task_head_params LR (1e-4)
        for module_name in ('claam', 'zero_shot', 'self_attn_forensics'):
            mod = getattr(self, module_name, None)
            if mod is not None and isinstance(mod, nn.Module):
                for n, p in mod.named_parameters():
                    if p.requires_grad and id(p) not in existing_ids:
                        task_head_params.append(p)
                        existing_ids.add(id(p))

        tcfg = self.cfg.training
        return [
            {"params": task_head_params, "lr": tcfg.stage3_lr_task_heads,
             "weight_decay": tcfg.stage3_weight_decay},
            {"params": lora_params, "lr": tcfg.stage3_lr_lora,
             "weight_decay": tcfg.stage3_weight_decay},
            {"params": prototype_params, "lr": tcfg.stage3_lr_prototypes,
             "weight_decay": 0.0},  # no weight decay on prototypes
            {"params": txt_grounding_params, "lr": tcfg.stage3_lr_lora,
             "weight_decay": tcfg.stage3_weight_decay},  # 5e-5 (lower, same as LoRA)
            {"params": proca_txt_params, "lr": 2e-4,
             "weight_decay": tcfg.stage3_weight_decay},  # PROCA text: higher LR for token F1
        ]

    def count_parameters(self) -> Dict[str, int]:
        """Count parameters by component."""
        counts = {}
        total_trainable = 0
        total_frozen = 0

        for name, param in self.named_parameters():
            component = name.split(".")[0]
            if component not in counts:
                counts[component] = {"trainable": 0, "frozen": 0}
            if param.requires_grad:
                counts[component]["trainable"] += param.numel()
                total_trainable += param.numel()
            else:
                counts[component]["frozen"] += param.numel()
                total_frozen += param.numel()

        counts["_TOTAL"] = {"trainable": total_trainable, "frozen": total_frozen}
        return counts


# ============================================================================
# Feature Manifold Curvature Map (v8)
# ============================================================================

class PatchCurvatureMap(nn.Module):
    """Feature manifold curvature map for manipulation boundary detection.

    Computes second-order spatial derivative of CLIP patch feature similarity.
    Authentic images have smooth feature manifolds. Manipulation boundaries
    (face swap edges, spliced regions) create sharp curvature discontinuities.

    Novel for DGM4: first to exploit CLIP feature geometry for grounding.
    Zero-shot curvature computation, lightweight stats projection.
    """
    def __init__(self, grid_size: int = 16, stats_output_dim: int = 32):
        super().__init__()
        self.grid_size = grid_size
        # Project curvature statistics to a compact feature
        self.stats_proj = nn.Sequential(
            nn.Linear(6, 32),  # 6 curvature stats
            nn.GELU(),
            nn.Linear(32, stats_output_dim),
            nn.LayerNorm(stats_output_dim),
        )
        self.output_dim = stats_output_dim

    def forward(self, patch_features):
        """
        Args:
            patch_features: [B, N_patches, D] — patch features from CLIP
                           N_patches should be grid_size^2 (256 for 16x16)
        Returns:
            curvature_map: [B, N_patches] — per-patch curvature score
            curvature_stats: [B, stats_output_dim] — global curvature summary
        """
        B, N, D = patch_features.shape
        G = self.grid_size

        # Normalize features for cosine-based curvature
        feat_norm = F.normalize(patch_features, dim=-1)  # [B, N, D]

        # Reshape to spatial grid
        grid = feat_norm.view(B, G, G, D)

        # First-order: similarity to neighbors (gradient magnitude)
        # Pad for neighbor access
        padded = F.pad(grid.permute(0, 3, 1, 2), (1, 1, 1, 1), mode='replicate')
        padded = padded.permute(0, 2, 3, 1)  # [B, G+2, G+2, D]

        # Compute similarity with 4-connected neighbors (up, down, left, right)
        center = grid  # [B, G, G, D]
        up    = padded[:, 0:G,   1:G+1, :]
        down  = padded[:, 2:G+2, 1:G+1, :]
        left  = padded[:, 1:G+1, 0:G,   :]
        right = padded[:, 1:G+1, 2:G+2, :]

        # First-order gradient: 1 - cosine_sim with each neighbor
        grad_up    = 1.0 - (center * up).sum(dim=-1)
        grad_down  = 1.0 - (center * down).sum(dim=-1)
        grad_left  = 1.0 - (center * left).sum(dim=-1)
        grad_right = 1.0 - (center * right).sum(dim=-1)

        # Gradient magnitude (L2 norm of gradient vector)
        grad_magnitude = torch.sqrt(
            grad_up**2 + grad_down**2 + grad_left**2 + grad_right**2 + 1e-8
        )  # [B, G, G]

        # Second-order: Laplacian (curvature)
        # Laplacian = sum of second differences
        laplacian = (grad_up + grad_down + grad_left + grad_right) - 4.0 * torch.zeros_like(grad_up)
        # Simplified: curvature = variance of neighbor similarities
        neighbor_sims = torch.stack([
            (center * up).sum(-1), (center * down).sum(-1),
            (center * left).sum(-1), (center * right).sum(-1)
        ], dim=-1)  # [B, G, G, 4]
        curvature = neighbor_sims.var(dim=-1)  # [B, G, G] — high variance = boundary

        # Flatten
        curvature_flat = curvature.view(B, N)  # [B, 256]
        grad_mag_flat = grad_magnitude.view(B, N)  # [B, 256]

        # Global statistics for detection head
        stats = torch.stack([
            curvature_flat.mean(dim=1),          # mean curvature
            curvature_flat.std(dim=1),           # curvature spread
            curvature_flat.max(dim=1).values,    # max curvature (sharpest boundary)
            (curvature_flat > 0.01).float().mean(dim=1),  # fraction of high-curvature patches
            grad_mag_flat.mean(dim=1),           # mean gradient magnitude
            grad_mag_flat.max(dim=1).values,     # max gradient (steepest change)
        ], dim=-1)  # [B, 6]

        curvature_stats = self.stats_proj(stats)  # [B, stats_output_dim]

        return curvature_flat, curvature_stats


# ============================================================================
# Intra-modal Patch Self-Consistency (v6)
# ============================================================================

class PatchSelfConsistency(nn.Module):
    """Intra-modal patch self-consistency for manipulation detection.

    Spliced/swapped face regions have different feature statistics than
    surrounding context. For each patch, compute mean cosine similarity
    with spatial neighbors on a grid (16x16 for ViT-L/14 with 224x224 input).

    Inspired by CSCL (CVPR 2025) contextual consistency decoder.
    Returns per-patch consistency scores and global summary statistics.
    """
    def __init__(self, grid_size=16, stats_output_dim=16):
        super().__init__()
        self.grid_size = grid_size
        self.stats_proj = nn.Sequential(
            nn.Linear(4, 32),
            nn.GELU(),
            nn.Linear(32, stats_output_dim),
            nn.LayerNorm(stats_output_dim),
        )
        self.output_dim = stats_output_dim  # added to global_feat
        self.stats_output_dim = stats_output_dim  # alias for v6 training script

    def forward(self, patch_features):
        """
        Args:
            patch_features: [B, G*G, D] patch features from CLIP ViT
                           (e.g. [B, 256, D] for ViT-L/14 with 224x224 input)
                           (should be L2 normalized or from projection)
        Returns:
            patch_consistency: [B, G*G] per-patch consistency score (0=anomalous, 1=consistent)
            consistency_stats: [B, stats_output_dim] global summary for detection head
        """
        B, N, D = patch_features.shape
        G = self.grid_size  # 16 for ViT-L/14 with 224x224 input (224/14=16)

        # Normalize features
        patch_norm = F.normalize(patch_features, dim=-1)  # [B, G*G, D]

        # Reshape to grid: [B, G, G, D]
        grid = patch_norm.view(B, G, G, D)

        # Compute neighbor consistency via shifted grids
        # Pad grid for neighbor access
        padded = F.pad(grid.permute(0, 3, 1, 2), (1, 1, 1, 1), mode='replicate')  # [B, D, G+2, G+2]
        padded = padded.permute(0, 2, 3, 1)  # [B, G+2, G+2, D]

        # 8-directional neighbors
        neighbor_sims = []
        for di, dj in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
            neighbor = padded[:, 1+di:1+di+G, 1+dj:1+dj+G, :]  # [B, G, G, D]
            # Cosine similarity with center patch
            sim = (grid * neighbor).sum(dim=-1)  # [B, G, G] (already L2-normed)
            neighbor_sims.append(sim)

        # Mean consistency across 8 neighbors: [B, G, G]
        consistency_map = torch.stack(neighbor_sims, dim=-1).mean(dim=-1)

        # Flatten back to [B, N]
        patch_consistency = consistency_map.view(B, N)

        # Global statistics for detection head
        stats = torch.stack([
            patch_consistency.mean(dim=1),    # mean consistency
            patch_consistency.std(dim=1),     # std (high = inconsistent regions exist)
            patch_consistency.min(dim=1).values,  # min (most anomalous patch)
            (patch_consistency < 0.5).float().mean(dim=1),  # fraction of low-consistency patches
        ], dim=-1)  # [B, 4]

        consistency_stats = self.stats_proj(stats)  # [B, stats_output_dim]

        return patch_consistency, consistency_stats


# ============================================================================
# Cross-Modal Entailment Network (CMEN)
# ============================================================================

class CrossModalEntailmentNetwork(nn.Module):
    """Cross-Modal Entailment Network (CMEN) for token-level manipulation grounding.

    Novel architecture: frames token manipulation detection as cross-modal
    Natural Language Inference (NLI). For each token:

    Stage 1 — Visual Evidence Extraction:
        Use CLAAM alignment to extract per-token visual evidence via
        learned attention refinement over image patches.

    Stage 2 — Alignment Anomaly Detection:
        Compute token isolation score in alignment space. Manipulated
        tokens have anomalous alignment patterns that don't match
        their neighbors.

    Stage 3 — Cross-Modal Entailment Classification:
        Compare what the token CLAIMS (text feature) vs what the image
        SHOWS (visual evidence) using NLI-style features:
        - element-wise difference (where do they disagree?)
        - element-wise product (where do they agree?)
        - isolation score (is this token an outlier?)

    Key advantages over PROCA-based token grounding:
    - Full 768-dim features (vs PROCA's 128-dim compression)
    - Dedicated pathway (zero gradient competition with bbox)
    - Novel NLI framing (no other DGM4 model does this)
    - Uses CLAAM alignment (our unique advantage)

    ~550K trainable parameters. Training-only pathway (can be detached
    from CLIP backbone to avoid affecting other metrics).
    """

    def __init__(self, feat_dim: int = 768, proj_dim: int = 256,
                 num_patches: int = 256, dropout: float = 0.1):
        super().__init__()
        self.feat_dim = feat_dim
        self.proj_dim = proj_dim

        # Stage 1: Evidence Extraction — refine alignment attention
        self.evidence_refiner = nn.Sequential(
            nn.Linear(num_patches, num_patches),
            nn.GELU(),
        )

        # Stage 3: Entailment Classification
        # Project both claim (text) and evidence (visual) to same dim
        self.claim_proj = nn.Linear(feat_dim, proj_dim)
        self.evidence_proj = nn.Linear(feat_dim, proj_dim)

        # Entailment head: [claim, evidence, diff, product, isolation] -> 2
        entailment_input_dim = proj_dim * 4 + 1  # 1024 + 1 = 1025
        self.entailment_head = nn.Sequential(
            nn.Linear(entailment_input_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='linear')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, txt_shared: torch.Tensor, img_shared: torch.Tensor,
                alignment_matrix: torch.Tensor,
                attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            txt_shared: [B, S, 768] text tokens in CLIP shared space
            img_shared: [B, N, 768] image patches in CLIP shared space (N=256)
            alignment_matrix: [B, N, S] raw cosine alignment from CLAAM
            attention_mask: [B, S] where 1=valid, 0=padding
        Returns:
            token_logits: [B, S, 2] per-token manipulation classification
        """
        B, S, D = txt_shared.shape
        N = img_shared.shape[1]

        # =============================================================
        # Stage 1: Visual Evidence Extraction
        # For each token, compute weighted average of image patches
        # using refined alignment attention
        # =============================================================

        # Raw alignment per token: [B, S, N]
        raw_attn = alignment_matrix.permute(0, 2, 1)  # [B, S, N]

        # Refine attention (learn which patches are most informative per token)
        refined_attn = self.evidence_refiner(raw_attn)  # [B, S, N]
        refined_attn = F.softmax(refined_attn, dim=-1)  # normalize over patches

        # Per-token visual evidence: weighted patch features
        evidence = torch.bmm(refined_attn, img_shared)  # [B, S, 768]

        # =============================================================
        # Stage 2: Alignment Anomaly Detection (Isolation Scoring)
        # Tokens with anomalous alignment patterns are isolated from
        # their neighbors in alignment space
        # =============================================================

        # Token alignment fingerprints (normalized)
        fingerprints = F.normalize(raw_attn, dim=-1)  # [B, S, N]

        # Pairwise alignment similarity between tokens
        align_sim = torch.bmm(fingerprints, fingerprints.transpose(1, 2))  # [B, S, S]

        # Mask padding tokens
        if attention_mask is not None:
            mask_2d = attention_mask.unsqueeze(1) * attention_mask.unsqueeze(2)  # [B, S, S]
            align_sim = align_sim.masked_fill(mask_2d == 0, -6e4)  # FP16 safe (max ~65504)

        # Alignment-space attention
        align_attn = F.softmax(align_sim / (N ** 0.5), dim=-1)  # [B, S, S]

        # Context-aligned representation (what the token's alignment neighbors look like)
        aligned_context = torch.bmm(align_attn, txt_shared)  # [B, S, 768]

        # Isolation score: how different is this token from its alignment neighborhood?
        isolation = 1.0 - F.cosine_similarity(txt_shared, aligned_context, dim=-1)  # [B, S]

        # =============================================================
        # Stage 3: Cross-Modal Entailment Classification
        # Compare claim (what token says) vs evidence (what image shows)
        # =============================================================

        # Project to comparison space
        claim = self.claim_proj(txt_shared)     # [B, S, 256]
        evid = self.evidence_proj(evidence)      # [B, S, 256]

        # NLI comparison features
        diff = claim - evid           # disagreement signal
        product = claim * evid        # agreement signal

        # Combine all features
        features = torch.cat([
            claim,                          # [B, S, 256]
            evid,                           # [B, S, 256]
            diff,                           # [B, S, 256]
            product,                        # [B, S, 256]
            isolation.unsqueeze(-1),        # [B, S, 1]
        ], dim=-1)  # [B, S, 1025]

        # Classify: entailed (authentic=0) vs contradicted (manipulated=1)
        token_logits = self.entailment_head(features)  # [B, S, 2]

        return token_logits


# ============================================================================
# CLIP Encoder Wrappers (for compatibility with different CLIP implementations)
# ============================================================================

class CLIPImageEncoderWrapper(nn.Module):
    """Wraps a CLIP ViT image encoder to expose intermediate features.

    Supports open_clip and huggingface CLIP implementations.
    """

    def __init__(self, clip_model, model_type: str = "open_clip"):
        super().__init__()
        self.model_type = model_type
        if model_type == "open_clip":
            self.visual = clip_model.visual
        else:
            self.visual = clip_model.vision_model

    def encode_image_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return all token features [B, N+1, D] including CLS."""
        if self.model_type == "open_clip":
            # open_clip ViT: manually forward to get all tokens
            v = self.visual
            x = v.conv1(images)  # [B, D, H/P, W/P]
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # [B, N, D]
            # Prepend CLS token
            cls_token = v.class_embedding.unsqueeze(0).unsqueeze(0).expand(
                x.shape[0], -1, -1
            ) + v.positional_embedding[:1].unsqueeze(0)
            x = torch.cat([cls_token, x + v.positional_embedding[1:].unsqueeze(0)], dim=1)
            x = v.ln_pre(x)
            # Transformer blocks
            x = x.permute(1, 0, 2)  # [N+1, B, D] for nn.TransformerEncoder
            x = v.transformer(x)
            x = x.permute(1, 0, 2)  # [B, N+1, D]
            x = v.ln_post(x)
            return x  # [B, N+1, D]
        else:
            # Huggingface CLIP
            outputs = self.visual(pixel_values=images, output_hidden_states=True)
            return outputs.last_hidden_state  # [B, N+1, D]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encode_image_features(images)


class CLIPTextEncoderWrapper(nn.Module):
    """Wraps a CLIP text encoder to expose intermediate features."""

    def __init__(self, clip_model, model_type: str = "open_clip"):
        super().__init__()
        self.model_type = model_type
        if model_type == "open_clip":
            self.transformer = clip_model.transformer
            self.token_embedding = clip_model.token_embedding
            self.positional_embedding = clip_model.positional_embedding
            self.ln_final = clip_model.ln_final
        else:
            self.text_model = clip_model.text_model

    def encode_text_features(self, text_ids: torch.Tensor,
                             attention_mask: Optional[torch.Tensor] = None,
                             return_hidden_states: bool = False
                             ) -> torch.Tensor:
        """Return all token features [B, seq_len, D].

        Args:
            text_ids: [B, seq_len] tokenized input IDs
            attention_mask: [B, seq_len] attention mask
            return_hidden_states: if True, return a dict with
                'token_embeddings', 'cls_token', and 'hidden_states'
                instead of just the token embeddings tensor.

        Returns:
            If return_hidden_states=False (default): [B, seq_len, D] tensor
            If return_hidden_states=True: dict with
                'token_embeddings': [B, seq_len, D]
                'cls_token': [B, D]
                'hidden_states': tuple of [B, seq_len, D] tensors (one per layer + embedding)
        """
        if self.model_type == "open_clip":
            x = self.token_embedding(text_ids)  # [B, seq_len, D]
            x = x + self.positional_embedding[:x.shape[1]]
            x = x.permute(1, 0, 2)  # [seq_len, B, D]
            # Create causal mask for text transformer
            attn_mask = torch.empty(x.shape[0], x.shape[0], device=x.device)
            attn_mask.fill_(float("-inf"))
            attn_mask.triu_(1)

            if return_hidden_states:
                # Manually iterate through resblocks to collect per-layer outputs
                hidden_states_list = [x.permute(1, 0, 2)]  # embedding layer output [B, seq, D]
                if hasattr(self.transformer, 'resblocks'):
                    for block in self.transformer.resblocks:
                        x = block(x, attn_mask=attn_mask)
                        hidden_states_list.append(x.permute(1, 0, 2))  # [B, seq, D]
                else:
                    # Fallback: run through transformer normally (no per-layer states)
                    x = self.transformer(x, attn_mask=attn_mask)
                    hidden_states_list.append(x.permute(1, 0, 2))
                x = x.permute(1, 0, 2)  # [B, seq_len, D]
                x = self.ln_final(x)
                hidden_states = tuple(hidden_states_list)
                return {
                    'token_embeddings': x,
                    'cls_token': x[:, 0, :],
                    'hidden_states': hidden_states,
                }
            else:
                x = self.transformer(x, attn_mask=attn_mask)
                x = x.permute(1, 0, 2)  # [B, seq_len, D]
                x = self.ln_final(x)
                return x
        else:
            outputs = self.text_model(
                input_ids=text_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            if return_hidden_states:
                return {
                    'token_embeddings': outputs.last_hidden_state,
                    'cls_token': outputs.last_hidden_state[:, 0, :],
                    'hidden_states': outputs.hidden_states,
                }
            return outputs.last_hidden_state

    def forward(self, text_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                return_hidden_states: bool = False) -> torch.Tensor:
        return self.encode_text_features(text_ids, attention_mask,
                                         return_hidden_states=return_hidden_states)


# ============================================================================
# Model Construction
# ============================================================================

def build_hipronet(cfg: Optional[HiProNetConfig] = None,
                   clip_model=None,
                   clip_type: str = "open_clip",
                   tokenizer=None) -> HiProNet:
    """Build HiProNet model, optionally with CLIP encoders.

    Args:
        cfg: Configuration. Uses defaults if None.
        clip_model: Pre-loaded CLIP model (from open_clip or transformers).
        clip_type: "open_clip" or "huggingface"
        tokenizer: CLIPTokenizer (required if use_claam=True for zero-shot prompts)

    Returns:
        Initialized HiProNet model.
    """
    if cfg is None:
        cfg = get_default_config()

    model = HiProNet(cfg)

    if clip_model is not None:
        img_encoder = CLIPImageEncoderWrapper(clip_model, clip_type)
        txt_encoder = CLIPTextEncoderWrapper(clip_model, clip_type)
        model.set_clip_encoders(img_encoder, txt_encoder)

        # Save CLIP projection weights for CLAAM (if enabled)
        if getattr(cfg, 'use_claam', False) and clip_type == "huggingface":
            if hasattr(clip_model, 'visual_projection'):
                model.set_clip_projections(
                    clip_model.visual_projection,
                    clip_model.text_projection,
                )
            # Initialize zero-shot detector with raw CLIP text model
            if tokenizer is not None and hasattr(clip_model, 'text_model'):
                model.set_zero_shot_detector(clip_model.text_model, tokenizer)

    return model


# ============================================================================
# Quick Test
# ============================================================================

if __name__ == "__main__":
    cfg = get_default_config()
    print("Building HiProNet (without CLIP for structural test)...")

    # Build model without CLIP (test internal components)
    model = HiProNet(cfg)

    # Simulate Level 1 inputs (as if CLIP features were extracted)
    B = 4
    img_cls = torch.randn(B, cfg.clip.image_embed_dim)
    txt_cls = torch.randn(B, cfg.clip.text_embed_dim)
    img_patches = torch.randn(B, cfg.clip.num_patches, cfg.clip.image_patch_dim)
    txt_tokens = torch.randn(B, cfg.clip.max_text_len, cfg.clip.text_embed_dim)

    # Level 1
    l1_out = model.level1(img_cls, txt_cls, img_patches, txt_tokens)
    print(f"Level 1 outputs:")
    for k, v in l1_out.items():
        print(f"  {k}: {v.shape}")

    # Gating
    pre_gate = torch.cat([l1_out["img_proto_out"], l1_out["txt_proto_out"]], dim=-1)
    gated_img, gated_txt = model.gating(
        pre_gate, l1_out["img_attn_weights"], l1_out["txt_attn_weights"]
    )
    print(f"\nGated attention shapes: img={gated_img.shape}, txt={gated_txt.shape}")

    # Level 2
    l2_out = model.level2(gated_img, gated_txt)
    print(f"\nLevel 2 outputs:")
    for k, v in l2_out.items():
        print(f"  {k}: {v.shape}")

    # Raw CLIP skip connection
    raw_clip_feat = model.raw_clip_proj(img_cls, txt_cls)
    print(f"\nRaw CLIP feat: {raw_clip_feat.shape}")

    # Global feature (v2: includes raw CLIP skip)
    global_feat = torch.cat([
        l1_out["img_proto_out"], l1_out["txt_proto_out"],
        l2_out["correlation_feat"], raw_clip_feat,
    ], dim=-1)
    print(f"Global feature: {global_feat.shape}")

    # Task heads
    binary = model.binary_head(global_feat)
    print(f"Binary logits: {binary.shape}")

    mlc = model.mlc_head(global_feat, gated_img, gated_txt,
                         cfg.prototype.num_prototypes_per_group)
    print(f"MLC logits: {mlc.shape}")

    bbox, patch_rel = model.img_grounding_head(
        l1_out["img_proto_out"], l1_out["patch_proj"],
        gated_img, model.level1.img_prototypes
    )
    print(f"Bbox: {bbox.shape}, Patch relevance: {patch_rel.shape}")

    tok_logits, tok_rel = model.txt_grounding_head(
        l1_out["txt_proto_out"], l1_out["token_proj"],
        gated_txt, model.level1.txt_prototypes
    )
    print(f"Token logits: {tok_logits.shape}, Token relevance: {tok_rel.shape}")

    # Parameter counts
    counts = model.count_parameters()
    print(f"\nParameter counts:")
    for component, c in counts.items():
        if c["trainable"] > 0 or c["frozen"] > 0:
            print(f"  {component}: {c['trainable']:,} trainable, {c['frozen']:,} frozen")
