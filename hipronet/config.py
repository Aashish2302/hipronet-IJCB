"""
HiProNet Configuration — Hierarchical Prototype Reasoning Network
for Detecting and Grounding Multi-Modal Media Manipulation (DGM4).

IJCB 2026 Submission.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import os


@dataclass
class CrossModalFusionConfig:
    """Gated Cross-Modal Fusion Adapter configuration.

    Fuses CLIP image (1024-dim) and text (768-dim) features through
    bidirectional cross-attention with learnable gating (Flamingo-style).
    Produces a shared 768-dim fused representation for each modality,
    which then feeds into the forensic projection MLPs.

    Key design: Gates are initialized at 0 (tanh(0)=0), so fusion
    starts as a no-op and gradually learns cross-modal interactions.
    """
    enabled: bool = True
    d_model: int = 768          # shared dimension for fusion
    n_heads: int = 12           # attention heads per layer
    n_layers: int = 4           # number of fusion layers
    ff_dim: int = 3072          # feedforward dimension
    dropout: float = 0.1


@dataclass
class CLIPConfig:
    """CLIP backbone configuration."""
    model_name: str = "ViT-L/14"
    image_size: int = 224
    # ViT-L/14 dimensions
    image_embed_dim: int = 1024      # CLS token dim from ViT-L/14
    image_patch_dim: int = 1024      # patch token dim (same as CLS for ViT-L/14)
    text_embed_dim: int = 768        # CLS token dim from text encoder
    num_patches: int = 256           # 16x16 patches for ViT-L/14 with 224x224 input (224/14=16)
    patch_grid: int = 16             # sqrt(num_patches)
    max_text_len: int = 77           # CLIP default


@dataclass
class LoRAConfig:
    """LoRA adapter configuration for CLIP fine-tuning."""
    rank: int = 32
    alpha: float = 32.0              # scaling = alpha / rank
    dropout: float = 0.05
    # Apply LoRA to these attention projection layers
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "v_proj"           # query and value projections only (standard)
    ])


@dataclass
class ProjectionMLPConfig:
    """Projection MLP configuration for Stage 1 forensic feature extraction."""
    # Image projection (analogous to GAPL: 1024 -> 128, we use 1024 -> 256)
    image_mlp_dims: List[int] = field(default_factory=lambda: [1024, 512, 256])
    # Text projection (768 -> 512 -> 256, adapted for text encoder dim)
    text_mlp_dims: List[int] = field(default_factory=lambda: [768, 512, 256])
    activation: str = "GELU"
    norm: str = "LayerNorm"
    dropout: float = 0.1              # applied to hidden layers, not output


@dataclass
class TextPrototypeExtractionConfig:
    """Text prototype construction via topic-decorrelated PCA (core novelty)."""
    samples_per_group: int = 3000     # samples to extract per prototype group
    topic_decorr_variance_threshold: float = 0.70  # remove top PCs explaining this much orig variance
    topic_decorr_min_components: int = 10   # minimum topic components to remove
    topic_decorr_max_components: int = 40   # maximum topic components to remove
    # Groups correspond to PrototypeConfig.text_group_names


@dataclass
class PrototypeConfig:
    """Prototype bank and matching configuration."""
    projection_dim: int = 256        # d_proto: shared forensic feature dimension
    num_prototypes_per_group: int = 16
    num_groups_image: int = 4        # orig, face_swap, face_attribute, text_manip_img
    num_groups_text: int = 4         # orig, text_swap, text_attribute, img_manip_txt
    total_prototypes_image: int = 64  # 4 * 16
    total_prototypes_text: int = 64   # 4 * 16
    num_attention_heads: int = 8     # for prototype matching MHA
    attention_dropout: float = 0.1
    # Prototype update
    prototype_lr: float = 1e-6       # tiny LR for MAPCL-driven prototype updates
    prototype_momentum: float = 0.999  # EMA momentum if using momentum update instead

    # Image prototype group labels (for interpretability and contrastive loss)
    image_group_names: List[str] = field(default_factory=lambda: [
        "orig", "face_swap", "face_attribute", "text_manip_img_intact"
    ])
    # Text prototype group labels
    text_group_names: List[str] = field(default_factory=lambda: [
        "orig", "text_swap", "text_attribute", "img_manip_txt_intact"
    ])


@dataclass
class CorrelationConfig:
    """Prototype Correlation Module (Level 2) configuration."""
    # Correlation anomaly processing
    method: str = "hybrid_cnn_transformer"   # "cnn", "transformer", "hybrid_cnn_transformer"
    # CNN branch
    cnn_channels: List[int] = field(default_factory=lambda: [32, 64])
    cnn_kernel_size: int = 3
    # Transformer branch
    num_transformer_layers: int = 2
    transformer_heads: int = 4
    transformer_dim: int = 128
    transformer_dropout: float = 0.1
    # Output
    correlation_feat_dim: int = 128
    # Reference correlation
    ref_update_momentum: float = 0.99  # EMA for updating C_ref during training


@dataclass
class GatingConfig:
    """Adaptive Prototype Relevance Gating (Novel Addition B)."""
    hidden_dim: int = 128
    dropout: float = 0.1
    temperature: float = 1.0         # sigmoid temperature for sharper/softer gating


@dataclass
class PROCAConfig:
    """Prototype-Routed Cross-Attention (PROCA) configuration (Novel Addition v2)."""
    enabled: bool = True
    d_head: int = 128
    n_heads: int = 4
    top_r: int = 8          # number of active prototype channels
    dropout: float = 0.1
    gate_temperature: float = 5.0


@dataclass
class TaskHeadConfig:
    """Task-specific head configurations."""
    # Shared
    raw_clip_proj_dim: int = 512
    # v19: base global_feat = 256 (img) + 256 (txt) + 128 (corr) + 512 (raw_clip) = 1152.
    # If use_proca: +128 (FIX 8 binary residual). If use_claam: +192 (align+zs).
    # Adjusted in get_default_config() to match enabled features.
    global_feat_dim: int = 1152
    hidden_dim: int = 256
    dropout: float = 0.2

    # Binary classification
    num_binary_classes: int = 2

    # Multi-label classification (4 manipulation types)
    num_manipulation_types: int = 4   # face_swap, face_attribute, text_swap, text_attribute
    mlc_extra_dim: int = 8           # group-pooled attention features (4 img + 4 txt)

    # Image grounding
    bbox_hidden_dim: int = 256
    bbox_num_queries: int = 1        # single bbox prediction (DGM4 has one manip region)
    bbox_output_dim: int = 4         # (cx, cy, w, h) normalized cxcywh

    # Text grounding
    token_hidden_dim: int = 128
    num_token_classes: int = 2       # 0 = original, 1 = manipulated


@dataclass
class LossConfig:
    """Loss function weights and configurations."""
    # Task loss weights
    w_bic: float = 1.0               # binary classification
    w_mlc: float = 1.0               # multi-label classification
    w_img: float = 2.0               # image grounding (bbox) — upweighted per HAMMER convention
    w_tmg: float = 1.0               # text grounding (token)

    # Regularization loss weights
    w_mapcl: float = 0.01            # Manipulation-Aware Prototype Contrastive Loss (was 0.1)
    w_sparse: float = 0.001          # Prototype Attention Sparsity Regularization (reduced from 0.005)
    w_correlation_reg: float = 0.01  # Correlation matrix symmetry regularization (reduced from 0.05)
    w_sample_contrast: float = 0.0   # Sample-level momentum contrastive loss (0 = disabled)

    # MAPCL parameters
    mapcl_temperature: float = 0.15  # contrastive temperature (was 0.07, less sharp)
    mapcl_margin: float = 0.3        # margin for inter-group separation (was 0.5, more achievable)

    # Bbox loss mix
    bbox_l1_weight: float = 5.0
    bbox_giou_weight: float = 2.0

    # Token classification
    token_ignore_index: int = -100   # padding token label


@dataclass
class TrainingConfig:
    """3-stage training protocol configuration."""
    # Data
    data_root: str = "./DGM4"
    metadata_dir: str = ""  # auto-set
    batch_size: int = 32
    num_workers: int = 8
    pin_memory: bool = True

    # Stage 1: Projection Training
    stage1_epochs: int = 5
    stage1_lr: float = 1e-3
    stage1_weight_decay: float = 0.01

    # Stage 2: Prototype Extraction (no gradient, just PCA)
    stage2_batch_size: int = 128     # larger batch for faster extraction
    stage2_pca_components: int = 16  # prototypes per group = top-K PCA components

    # Stage 3: Full Fine-tuning
    stage3_epochs: int = 30
    stage3_lr_task_heads: float = 1e-4   # restored from v1 (was 5e-5 in v2)
    stage3_lr_lora: float = 5e-5         # restored from v1 (was 2e-5 in v2)
    stage3_lr_prototypes: float = 1e-6
    stage3_weight_decay: float = 0.01
    stage3_warmup_ratio: float = 0.15   # 15% warmup (~4.5 epochs, increased for PROCA stability)
    stage3_scheduler: str = "cosine"

    # General
    gradient_clip_norm: float = 1.0
    seed: int = 42
    fp16: bool = True                    # mixed precision training
    log_interval: int = 50
    eval_interval: int = 1               # evaluate every N epochs
    save_dir: str = "checkpoints/hipronet"

    # Accumulation (effective batch = batch_size * accum_steps)
    gradient_accumulation_steps: int = 2

    def __post_init__(self):
        self.metadata_dir = os.path.join(self.data_root, "metadata")


@dataclass
class HiProNetConfig:
    """Master configuration for HiProNet."""
    clip: CLIPConfig = field(default_factory=CLIPConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    projection: ProjectionMLPConfig = field(default_factory=ProjectionMLPConfig)
    text_proto_extraction: TextPrototypeExtractionConfig = field(default_factory=TextPrototypeExtractionConfig)
    prototype: PrototypeConfig = field(default_factory=PrototypeConfig)
    correlation: CorrelationConfig = field(default_factory=CorrelationConfig)
    gating: GatingConfig = field(default_factory=GatingConfig)
    task_head: TaskHeadConfig = field(default_factory=TaskHeadConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    proca: PROCAConfig = field(default_factory=PROCAConfig)
    use_proca: bool = True
    cross_modal_fusion: CrossModalFusionConfig = field(default_factory=CrossModalFusionConfig)
    use_cross_modal_fusion: bool = True
    use_claam: bool = False           # CLAAM: CLIP Alignment Anomaly Maps + ZeroShot

    def validate(self):
        """Sanity checks on configuration consistency."""
        expected_global = (
            2 * self.prototype.projection_dim
            + self.correlation.correlation_feat_dim
            + self.task_head.raw_clip_proj_dim
        )
        if self.use_claam:
            # CLAAM adds 160 (alignment) + 32 (zero-shot) = 192
            # (self-attn forensics 112-dim removed in v12 — was always zeros)
            expected_global += 192
        if self.use_proca:
            # v19 FIX 8: PROCA binary residual projection (cls_residual -> 128)
            expected_global += 128
        assert self.task_head.global_feat_dim == expected_global, (
            f"global_feat_dim ({self.task_head.global_feat_dim}) must equal "
            f"2*projection_dim ({2*self.prototype.projection_dim}) + "
            f"correlation_feat_dim ({self.correlation.correlation_feat_dim}) + "
            f"raw_clip_proj_dim ({self.task_head.raw_clip_proj_dim})"
            f"{' + claam(160) + zero_shot(32)' if self.use_claam else ''}"
            f"{' + proca_bin(128)' if self.use_proca else ''}"
            f" = {expected_global}"
        )
        assert self.prototype.total_prototypes_image == (
            self.prototype.num_groups_image * self.prototype.num_prototypes_per_group
        )
        assert self.prototype.total_prototypes_text == (
            self.prototype.num_groups_text * self.prototype.num_prototypes_per_group
        )
        assert self.prototype.projection_dim % self.prototype.num_attention_heads == 0, (
            "projection_dim must be divisible by num_attention_heads"
        )
        # Validate projection MLP output dims match prototype projection_dim
        assert self.projection.image_mlp_dims[-1] == self.prototype.projection_dim, (
            f"Image MLP output dim ({self.projection.image_mlp_dims[-1]}) must match "
            f"projection_dim ({self.prototype.projection_dim})"
        )
        assert self.projection.text_mlp_dims[-1] == self.prototype.projection_dim, (
            f"Text MLP output dim ({self.projection.text_mlp_dims[-1]}) must match "
            f"projection_dim ({self.prototype.projection_dim})"
        )
        # Validate MLP input dims match upstream output dims
        if self.use_cross_modal_fusion and self.cross_modal_fusion.enabled:
            # When fusion is enabled, both modalities are projected to d_model (768)
            # before entering the forensic projection MLPs
            fusion_dim = self.cross_modal_fusion.d_model
            assert self.projection.image_mlp_dims[0] == fusion_dim, (
                f"Image MLP input dim ({self.projection.image_mlp_dims[0]}) must match "
                f"fusion d_model ({fusion_dim}) when cross-modal fusion is enabled"
            )
            assert self.projection.text_mlp_dims[0] == fusion_dim, (
                f"Text MLP input dim ({self.projection.text_mlp_dims[0]}) must match "
                f"fusion d_model ({fusion_dim}) when cross-modal fusion is enabled"
            )
        else:
            # Without fusion, MLP inputs come directly from CLIP
            assert self.projection.image_mlp_dims[0] == self.clip.image_embed_dim, (
                f"Image MLP input dim ({self.projection.image_mlp_dims[0]}) must match "
                f"CLIP image_embed_dim ({self.clip.image_embed_dim})"
            )
            assert self.projection.text_mlp_dims[0] == self.clip.text_embed_dim, (
                f"Text MLP input dim ({self.projection.text_mlp_dims[0]}) must match "
                f"CLIP text_embed_dim ({self.clip.text_embed_dim})"
            )
        # Validate topic decorrelation bounds
        assert 0 < self.text_proto_extraction.topic_decorr_variance_threshold < 1.0
        assert self.text_proto_extraction.topic_decorr_min_components > 0
        assert self.text_proto_extraction.topic_decorr_max_components >= self.text_proto_extraction.topic_decorr_min_components
        return True


def get_default_config(use_fusion: bool = True, use_claam: bool = False) -> HiProNetConfig:
    """Return default HiProNet configuration.

    Args:
        use_fusion: If True (default), enables cross-modal fusion adapter
                    and adjusts projection MLP input dims accordingly.
        use_claam: If True, enables CLAAM (CLIP Alignment Anomaly Maps)
                   and ZeroShot modules, expanding global_feat_dim by 192.
    """
    cfg = HiProNetConfig()
    cfg.use_cross_modal_fusion = use_fusion
    cfg.cross_modal_fusion.enabled = use_fusion
    cfg.use_claam = use_claam
    if use_fusion:
        # Fusion output is d_model=768 for both modalities
        # Image MLP input changes from 1024 (raw CLIP) to 768 (fused)
        # Text MLP input stays at 768 (same as CLIP text and fusion d_model)
        cfg.projection.image_mlp_dims = [768, 512, 256]
    else:
        # Original: image MLP input is 1024 (raw CLIP ViT-L/14)
        cfg.projection.image_mlp_dims = [1024, 512, 256]
    # v19 FIX 8: adjust global_feat_dim based on enabled modules.
    #   base        = 2*256 (img/txt) + 128 (corr) + 512 (raw_clip) = 1152
    #   + use_claam -> +192 (align 160 + zero-shot 32)
    #   + use_proca -> +128 (PROCA binary residual projection)
    global_dim = 1152
    if use_claam:
        global_dim += 192
    if cfg.use_proca:
        global_dim += 128
    cfg.task_head.global_feat_dim = global_dim  # 1152/1280/1344/1472
    cfg.validate()
    return cfg


if __name__ == "__main__":
    cfg = get_default_config(use_fusion=True)
    print("HiProNet Configuration (with Cross-Modal Fusion):")
    print(f"  CLIP model: {cfg.clip.model_name}")
    print(f"  Cross-modal fusion: enabled={cfg.use_cross_modal_fusion}, "
          f"d_model={cfg.cross_modal_fusion.d_model}, "
          f"layers={cfg.cross_modal_fusion.n_layers}, "
          f"heads={cfg.cross_modal_fusion.n_heads}")
    print(f"  Image projection: {' -> '.join(str(d) for d in cfg.projection.image_mlp_dims)}")
    print(f"  Text projection:  {' -> '.join(str(d) for d in cfg.projection.text_mlp_dims)}")
    print(f"  Projection dim: {cfg.prototype.projection_dim}")
    print(f"  Prototypes: {cfg.prototype.total_prototypes_image} img + {cfg.prototype.total_prototypes_text} txt")
    print(f"  Text proto groups: {cfg.prototype.text_group_names}")
    print(f"  Topic decorrelation: {cfg.text_proto_extraction.topic_decorr_variance_threshold:.0%} variance threshold")
    print(f"  Samples per group: {cfg.text_proto_extraction.samples_per_group}")
    print(f"  Correlation feat dim: {cfg.correlation.correlation_feat_dim}")
    print(f"  Global feat dim: {cfg.task_head.global_feat_dim}")
    print(f"  LoRA rank: {cfg.lora.rank}")
    print(f"  Stage 1 epochs: {cfg.training.stage1_epochs}")
    print(f"  Stage 3 epochs: {cfg.training.stage3_epochs}")
    cfg.validate()
    print("Configuration validated successfully.")
