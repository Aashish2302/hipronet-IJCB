"""
HiProNet Loss Functions
=======================

Complete loss suite for the 4-task DGM4 benchmark plus novel regularizers:

  Task Losses:
    1. L_BIC  — Binary classification (CrossEntropy)
    2. L_MLC  — Multi-label manipulation type (BCEWithLogits)
    3. L_IMG  — Image grounding bbox (L1 + GIoU)
    4. L_TMG  — Text grounding token classification (CrossEntropy)

  Regularization Losses (Novel):
    5. L_MAPCL  — Manipulation-Aware Prototype Contrastive Loss
    6. L_sparse — Prototype Attention Sparsity (entropy regularization)
    7. L_corr   — Correlation Matrix Symmetry Regularization

  CLAAM-Based Supervision Losses (Novel — Key Contribution):
    11. L_TARS — Token Alignment Rank Supervision
    12. L_AES  — Alignment Entropy Supervision
    13. L_CFAD — Frozen-vs-Adapted CLAAM Self-Distillation
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from hipronet.config import LossConfig, PrototypeConfig


# ============================================================================
# Task Loss 1: Binary Classification
# ============================================================================

class BinaryClassificationLoss(nn.Module):
    """Cross-entropy for real vs. fake binary detection."""

    def __init__(self):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B, 2] — binary classification logits
            labels: [B] — 0 (real) or 1 (fake)
        """
        return self.criterion(logits, labels)


# ============================================================================
# Task Loss 2: Multi-Label Classification
# ============================================================================

class MultiLabelClassificationLoss(nn.Module):
    """Plain BCE loss for 4 manipulation types (multi-label).

    Labels are multi-hot: e.g., face_swap&text_attribute -> [1, 0, 0, 1]
    Mapping: [face_swap, face_attribute, text_swap, text_attribute]

    v2.1 FIX: Reverted from focal loss to plain BCE. Focal loss was
    suppressing the MLC gradient (L_MLC collapsed to ~0.035), preventing
    the model from learning manipulation type classification.
    """

    def __init__(self, pos_weight=None):
        super().__init__()
        if pos_weight is not None:
            pw_tensor = torch.tensor(pos_weight, dtype=torch.float32)
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)
            self.register_buffer("pos_weight", pw_tensor)
        else:
            self.criterion = nn.BCEWithLogitsLoss()
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B, 4] — multi-label logits (pre-sigmoid)
            labels: [B, 4] — multi-hot labels (float)
        """
        return self.criterion(logits, labels.float())


# ============================================================================
# Task Loss 3: Image Grounding (Bounding Box)
# ============================================================================

def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert boxes from [cx, cy, w, h] to [x1, y1, x2, y2].

    Args:
        boxes: [..., 4] tensor in (cx, cy, w, h) format.

    Returns:
        boxes_xyxy: [..., 4] tensor in (x1, y1, x2, y2) format.
    """
    cx, cy, w, h = boxes.unbind(-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Compute Generalized IoU between two sets of boxes.

    Boxes in (x1, y1, x2, y2) format, normalized to [0, 1].

    Args:
        boxes1: [B, 4]
        boxes2: [B, 4]

    Returns:
        giou: [B] — GIoU values in [-1, 1]
    """
    # Ensure valid boxes (x2 > x1, y2 > y1)
    boxes1 = torch.stack([
        torch.min(boxes1[..., 0], boxes1[..., 2]),
        torch.min(boxes1[..., 1], boxes1[..., 3]),
        torch.max(boxes1[..., 0], boxes1[..., 2]),
        torch.max(boxes1[..., 1], boxes1[..., 3]),
    ], dim=-1)
    boxes2 = torch.stack([
        torch.min(boxes2[..., 0], boxes2[..., 2]),
        torch.min(boxes2[..., 1], boxes2[..., 3]),
        torch.max(boxes2[..., 0], boxes2[..., 2]),
        torch.max(boxes2[..., 1], boxes2[..., 3]),
    ], dim=-1)

    # Intersection
    inter_x1 = torch.max(boxes1[..., 0], boxes2[..., 0])
    inter_y1 = torch.max(boxes1[..., 1], boxes2[..., 1])
    inter_x2 = torch.min(boxes1[..., 2], boxes2[..., 2])
    inter_y2 = torch.min(boxes1[..., 3], boxes2[..., 3])

    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    # Union
    area1 = (boxes1[..., 2] - boxes1[..., 0]) * (boxes1[..., 3] - boxes1[..., 1])
    area2 = (boxes2[..., 2] - boxes2[..., 0]) * (boxes2[..., 3] - boxes2[..., 1])
    union = area1 + area2 - inter_area

    iou = inter_area / (union + 1e-7)

    # Enclosing box
    enclose_x1 = torch.min(boxes1[..., 0], boxes2[..., 0])
    enclose_y1 = torch.min(boxes1[..., 1], boxes2[..., 1])
    enclose_x2 = torch.max(boxes1[..., 2], boxes2[..., 2])
    enclose_y2 = torch.max(boxes1[..., 3], boxes2[..., 3])

    enclose_area = (enclose_x2 - enclose_x1) * (enclose_y2 - enclose_y1)

    giou = iou - (enclose_area - union) / (enclose_area + 1e-7)

    return giou


class ImageGroundingLoss(nn.Module):
    """L1 + GIoU loss for bounding box regression.

    Only computed for samples with image manipulation (face_swap or face_attribute).
    Samples without image manipulation are masked out.
    """

    def __init__(self, l1_weight: float = 5.0, giou_weight: float = 2.0):
        super().__init__()
        self.l1_weight = l1_weight
        self.giou_weight = giou_weight

    def forward(self, pred_bbox: torch.Tensor, gt_bbox: torch.Tensor,
                has_image_manip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_bbox: [B, 4] — predicted bbox in cxcywh format (normalized 0-1)
            gt_bbox: [B, 4] — ground truth bbox in cxcywh format (normalized 0-1)
            has_image_manip: [B] — boolean mask, 1 if sample has image manip

        Returns:
            loss: scalar (0 if no valid samples in batch)
        """
        mask = has_image_manip.bool()
        if not mask.any():
            return torch.tensor(0.0, device=pred_bbox.device, requires_grad=True)

        pred = pred_bbox[mask]
        gt = gt_bbox[mask]

        # L1 loss (in cxcywh space — matches HAMMER convention)
        l1_loss = F.l1_loss(pred, gt, reduction="mean")

        # Convert cxcywh -> xyxy for GIoU computation
        pred_xyxy = box_cxcywh_to_xyxy(pred)
        gt_xyxy = box_cxcywh_to_xyxy(gt)

        # GIoU loss
        giou = generalized_box_iou(pred_xyxy, gt_xyxy)
        giou_loss = (1 - giou).mean()

        return self.l1_weight * l1_loss + self.giou_weight * giou_loss


# ============================================================================
# Task Loss 4: Text Grounding (Token Classification)
# ============================================================================

class TextGroundingLoss(nn.Module):
    """Per-token cross-entropy for manipulated token detection.

    Uses ignore_index=-100 for padding tokens (standard PyTorch convention).
    Only meaningful for samples with text manipulation, but we compute it
    on all samples since orig samples have all-zero labels (valid supervision).

    Uses class weighting to compensate for severe token-level class imbalance:
    ~97% of non-padding tokens are class 0 (original), only ~3% are class 1
    (manipulated). Without weighting, the model learns to predict all-zero.

    Also uses label smoothing to stabilize gradients.
    """

    def __init__(self, ignore_index: int = -100,
                 pos_weight_ratio: float = 3.0,
                 label_smoothing: float = 0.05):
        super().__init__()
        # Class weights: upweight the rare manipulated-token class
        # weight[0] = 1.0 (original), weight[1] = pos_weight_ratio (manipulated)
        class_weights = torch.tensor([1.0, pos_weight_ratio])
        self.register_buffer("class_weights", class_weights)
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def forward(self, token_logits: torch.Tensor,
                token_labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_logits: [B, seq_len, 2] — per-token binary logits
            token_labels: [B, seq_len] — 0/1 labels, -100 for padding

        Returns:
            loss: scalar
        """
        B, S, C = token_logits.shape
        # Flatten for cross-entropy
        logits_flat = token_logits.view(-1, C)      # [B*S, 2]
        labels_flat = token_labels.view(-1)          # [B*S]

        criterion = nn.CrossEntropyLoss(
            weight=self.class_weights.to(logits_flat.device),
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )
        loss = criterion(logits_flat, labels_flat)

        # NaN guard: when all tokens are padding (-100), CE returns NaN (0/0 avg)
        if torch.isnan(loss):
            loss = torch.tensor(0.0, device=loss.device, requires_grad=True)
        return loss


# ============================================================================
# Novel Loss 5: Manipulation-Aware Prototype Contrastive Loss (MAPCL)
# ============================================================================

class ManipulationAwarePrototypeContrastiveLoss(nn.Module):
    """MAPCL: Push prototypes of different manipulation types apart,
    pull prototypes of the same type together.

    This addresses GAPL's limitation of fully frozen prototypes by allowing
    the prototype bank to be gently refined through contrastive supervision.

    Applied to both image and text prototype banks independently.

    Formulation (InfoNCE-style):
      For each prototype p_i in group g:
        Positive set: other prototypes in group g
        Negative set: all prototypes in groups != g
        L = -log(sum_pos exp(sim/tau) / (sum_pos + sum_neg) exp(sim/tau))

    Plus a margin term: push inter-group centroids at least `margin` apart.
    """

    def __init__(self, num_groups: int, protos_per_group: int,
                 temperature: float = 0.15, margin: float = 0.3,
                 max_loss: float = 5.0):
        super().__init__()
        self.num_groups = num_groups
        self.protos_per_group = protos_per_group
        self.temperature = temperature
        self.margin = margin
        self.max_loss = max_loss  # clamp to prevent gradient domination

    def forward(self, prototypes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            prototypes: [num_groups * protos_per_group, dim]

        Returns:
            loss: scalar contrastive loss
        """
        N = prototypes.shape[0]
        D = prototypes.shape[1]

        # Normalize prototypes
        proto_norm = F.normalize(prototypes, dim=-1)

        # Similarity matrix
        sim = torch.mm(proto_norm, proto_norm.T) / self.temperature  # [N, N]

        # Create group labels
        group_labels = torch.arange(self.num_groups, device=prototypes.device
                                    ).repeat_interleave(self.protos_per_group)  # [N]

        # InfoNCE: for each prototype, positives are same-group prototypes
        mask_pos = (group_labels.unsqueeze(0) == group_labels.unsqueeze(1))  # [N, N]
        mask_self = torch.eye(N, device=prototypes.device).bool()
        mask_pos = mask_pos & ~mask_self  # exclude self

        # Numerator: sum of positive similarities
        pos_sim = sim.masked_fill(~mask_pos, float("-inf"))
        # Denominator: all non-self similarities
        all_sim = sim.masked_fill(mask_self, float("-inf"))

        # LogSumExp trick for numerical stability
        log_num = torch.logsumexp(pos_sim, dim=-1)    # [N]
        log_den = torch.logsumexp(all_sim, dim=-1)    # [N]

        valid = torch.isfinite(log_num) & torch.isfinite(log_den)
        if valid.any():
            contrastive_loss = -(log_num[valid] - log_den[valid]).mean()
        else:
            contrastive_loss = torch.zeros(1, device=prototypes.device, requires_grad=True).squeeze()

        # Margin loss: push group centroids apart
        centroids = proto_norm.view(
            self.num_groups, self.protos_per_group, D
        ).mean(dim=1)  # [num_groups, D]

        centroid_sim = torch.mm(centroids, centroids.T)  # [num_groups, num_groups]
        # Off-diagonal elements should be below (1 - margin)
        mask_off_diag = ~torch.eye(self.num_groups, device=prototypes.device).bool()
        off_diag_sim = centroid_sim[mask_off_diag]
        margin_loss = F.relu(off_diag_sim - (1 - self.margin)).mean()

        total = contrastive_loss + margin_loss
        # Clamp to prevent MAPCL from dominating gradient signal
        return torch.clamp(total, max=self.max_loss)


# ============================================================================
# Novel Loss 6: Prototype Attention Sparsity Regularization
# ============================================================================

class PrototypeAttentionSparsityLoss(nn.Module):
    """Encourage sparse but not degenerate prototype attention.

    Each sample should strongly activate a SMALL CLUSTER of prototypes
    (target ~4 active prototypes), not spread uniformly (too diffuse)
    and not collapse to 1 (too sparse, loses multi-prototype benefit).

    We use a target entropy formulation:
      L_sparse = |H(p) - H_target|
    where H_target = log(k_target) corresponds to uniform over k_target prototypes.

    This prevents the collapse to zero-entropy that was observed in training.
    """

    def __init__(self, target_active_protos: int = 4, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        # Target entropy = log(k), meaning roughly k prototypes equally active
        self.target_entropy = math.log(target_active_protos)

    def forward(self, img_attn: torch.Tensor, txt_attn: torch.Tensor
                ) -> torch.Tensor:
        """
        Args:
            img_attn: [B, 64] — prototype attention weights (sum to 1)
            txt_attn: [B, 64] — prototype attention weights (sum to 1)

        Returns:
            loss: scalar — deviation from target entropy (L2)
        """
        def entropy(p):
            return -(p * torch.log(p + self.eps)).sum(dim=-1)  # [B]

        img_H = entropy(img_attn)  # [B]
        txt_H = entropy(txt_attn)  # [B]

        # L2 distance to target entropy
        img_loss = ((img_H - self.target_entropy) ** 2).mean()
        txt_loss = ((txt_H - self.target_entropy) ** 2).mean()

        return img_loss + txt_loss


# ============================================================================
# Novel Loss 7: Correlation Matrix Regularization
# ============================================================================

class CorrelationRegularizationLoss(nn.Module):
    """Encourage the correlation anomaly delta_C to be small for orig samples.

    For authentic (original) samples, the correlation pattern should match
    the reference: delta_C should be near zero. This regularization ensures
    the model doesn't drift the correlation baseline.

    BUG FIX: The raw MSE of delta_C was vanishingly small (~1e-8) because
    attention weights are probability distributions (entries ~1/64), so their
    outer product has entries ~1/4096. We fix this by:
      1. Using Frobenius norm (not element-wise MSE) with proper scaling
      2. Scaling delta_C relative to C magnitude to get a meaningful signal
    """

    def __init__(self, scale: float = 100.0):
        super().__init__()
        # Scale factor to bring loss into a meaningful range.
        # delta_C entries are ~1/4096, so MSE is ~1e-8.
        # Scaling by 100 brings Frobenius norm to ~O(0.01) range (reduced from 1000).
        self.scale = scale

    def forward(self, delta_C: torch.Tensor,
                is_orig: torch.Tensor) -> torch.Tensor:
        """
        Args:
            delta_C: [B, 64, 64] — correlation anomaly matrix
            is_orig: [B] — boolean, 1 for original/authentic samples

        Returns:
            loss: scalar (0 if no orig samples in batch)
        """
        mask = is_orig.bool()
        if not mask.any():
            return torch.tensor(0.0, device=delta_C.device, requires_grad=True)

        # For orig samples, delta_C should be zero
        orig_delta = delta_C[mask]  # [N_orig, 64, 64]

        # Scaled Frobenius norm per sample, then average
        # ||delta_C||_F = sqrt(sum(delta_C^2)) per sample
        frob_norm = torch.norm(orig_delta.flatten(1), p=2, dim=1)  # [N_orig]
        return (self.scale * frob_norm).mean()


# ============================================================================
# Novel Loss 8: Dense Token-Patch Contrastive Loss (CLAAM v2)
# ============================================================================

class DenseTokenPatchContrastiveLoss(nn.Module):
    """Token-patch contrastive using CLAAM alignment for positive pairs.
    Applied only to authentic (orig) samples to teach good alignment."""

    def __init__(self, temperature: float = 0.1, top_k: int = 3):
        super().__init__()
        self.tau = temperature
        self.top_k = top_k

    def forward(self, img_shared: torch.Tensor, txt_shared: torch.Tensor,
                alignment_matrix: torch.Tensor, attention_mask: torch.Tensor,
                is_orig: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img_shared: [B, 196, 768] patches in CLIP shared space
            txt_shared: [B, 77, 768] tokens in CLIP shared space
            alignment_matrix: [B, 196, 77] from CLAAM
            attention_mask: [B, 77]
            is_orig: [B] bool
        Returns:
            loss: scalar
        """
        if not is_orig.any():
            return torch.tensor(0.0, device=img_shared.device, requires_grad=True)

        mask = is_orig.bool()
        img_s = F.normalize(img_shared[mask], dim=-1)  # [B', 196, 768]
        txt_s = F.normalize(txt_shared[mask], dim=-1)  # [B', 77, 768]
        A = alignment_matrix[mask]  # [B', 196, 77]
        amask = attention_mask[mask].bool()  # [B', 77]

        B = img_s.shape[0]
        if B < 2:
            return torch.tensor(0.0, device=img_shared.device, requires_grad=True)

        # Token-to-patch similarity: [B, 77, 196]
        sim = torch.bmm(txt_s, img_s.transpose(1, 2)) / self.tau

        # Get top-K positive patches per token from alignment
        _, topk_idx = A.transpose(1, 2).topk(self.top_k, dim=-1)  # [B, 77, K]

        # Gather positive similarities
        pos_sim = sim.gather(2, topk_idx)  # [B, 77, K]

        # InfoNCE per token
        log_num = torch.logsumexp(pos_sim, dim=-1)  # [B, 77]
        log_den = torch.logsumexp(sim, dim=-1)  # [B, 77]

        token_loss = -(log_num - log_den)  # [B, 77]

        # Mask padding
        token_loss = token_loss * amask.float()
        loss = token_loss.sum() / amask.float().sum().clamp(min=1)

        return loss


# ============================================================================
# Novel Loss 9: Manipulation-Guided Attention Loss (CLAAM v4)
# ============================================================================

class ManipulationGuidedAttentionLoss(nn.Module):
    """Supervises cross-attention to focus on manipulated regions.
    Inspired by ASAP (CVPR 2025).

    During TRAINING ONLY, adds a loss that pushes PROCA's cross-attention
    (via the CLAAM alignment_matrix) to attend more to manipulated
    token-patch pairs. This teaches the alignment to be manipulation-aware.

    Added in CLAAM v4 (Change 3).
    """

    def __init__(self):
        super().__init__()

    def forward(self, alignment_matrix: torch.Tensor,
                token_labels: torch.Tensor,
                has_image_manip: torch.Tensor,
                has_text_manip: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            alignment_matrix: [B, 196, 77] from CLAAM
            token_labels: [B, 77] (0=real, 1=fake, -100=padding)
            has_image_manip: [B] bool
            has_text_manip: [B] bool
            attention_mask: [B, 77]
        Returns:
            loss: scalar
        """
        B, N_patches, N_tokens = alignment_matrix.shape

        # Create guidance mask: 1 where token OR patch is manipulated
        token_mask = (token_labels == 1).float()  # [B, N_tokens]
        # We don't have per-patch labels, so use has_image_manip as proxy
        patch_mask = has_image_manip.float().unsqueeze(-1).expand(-1, N_patches)  # [B, N_patches]

        # Guidance: attention should be HIGH where manipulation exists
        guidance = torch.bmm(
            patch_mask.unsqueeze(-1),  # [B, N_patches, 1]
            token_mask.unsqueeze(1)    # [B, 1, N_tokens]
        )  # [B, N_patches, N_tokens]

        # Also include text-only manipulation (token is fake, any patch)
        text_guidance = token_mask.unsqueeze(1).expand(-1, N_patches, -1)  # [B, N_patches, N_tokens]
        guidance = torch.clamp(guidance + text_guidance, 0, 1)

        # Mask padding
        valid = (token_labels != -100).float().unsqueeze(1)  # [B, 1, 77]
        guidance = guidance * valid

        # Loss: alignment should be high where guidance is 1
        # Force float32 to avoid AMP BCE crash
        with torch.cuda.amp.autocast(enabled=False):
            align_prob = torch.sigmoid(alignment_matrix.float() * 5)  # sharpen
            guidance = guidance.float()
            valid = valid.float()

            if guidance.sum() < 1:
                return torch.tensor(0.0, device=alignment_matrix.device, requires_grad=True)

            loss = F.binary_cross_entropy(align_prob, guidance, reduction='none')
            loss = (loss * valid).sum() / valid.sum().clamp(min=1)
        return loss


# ============================================================================
# Novel Loss 10: Momentum Contrastive Head (Sample-Level SupCon)
# ============================================================================

class MomentumContrastiveHead(nn.Module):
    """Sample-level Supervised Contrastive Learning with momentum queue.

    Shapes the global_feat space for better binary detection (AUC) by
    pulling same-class samples together and pushing different-class samples
    apart in the projected feature space.

    Uses a momentum-updated projector and a FIFO queue to provide a large
    pool of negatives without extra forward passes (MoCo-style).

    The loss follows the SupCon formulation (Khosla et al., NeurIPS 2020):
      For anchor i with label y_i:
        L_i = -1/|P(i)| * sum_{p in P(i)} log(exp(z_i . z_p / tau) / sum_{a in A(i)} exp(z_i . z_a / tau))
      where P(i) = positives (same class in queue), A(i) = all queue entries.
    """

    def __init__(self, feat_dim: int, proj_dim: int = 256, queue_size: int = 16384,
                 temperature: float = 0.07, momentum: float = 0.999):
        super().__init__()
        self.feat_dim = feat_dim
        self.proj_dim = proj_dim
        self.queue_size = queue_size
        self.temperature = temperature
        self.momentum = momentum

        # Online projector: feat_dim -> proj_dim (2-layer MLP)
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.GELU(),
            nn.Linear(feat_dim, proj_dim),
        )

        # Momentum projector: EMA copy of projector (frozen, no grad)
        self.momentum_projector = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.GELU(),
            nn.Linear(feat_dim, proj_dim),
        )
        # Initialize momentum projector as exact copy
        for param_q, param_k in zip(self.projector.parameters(),
                                     self.momentum_projector.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        # Queue buffers (FIFO)
        self.register_buffer("queue", torch.randn(queue_size, proj_dim))
        self.queue = F.normalize(self.queue, dim=-1)
        self.register_buffer("queue_labels", torch.zeros(queue_size, dtype=torch.long))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("queue_filled", torch.tensor(False))

    @torch.no_grad()
    def update_momentum(self):
        """EMA update of momentum projector from online projector.

        MUST be called AFTER backward() in the training loop, not during forward().
        This is the standard MoCo pattern: forward computes loss using the
        current momentum projector, then after backward, we update the
        momentum projector from the (now-updated) online projector.
        """
        for param_q, param_k in zip(self.projector.parameters(),
                                     self.momentum_projector.parameters()):
            param_k.data.mul_(self.momentum).add_(param_q.data, alpha=1.0 - self.momentum)

    @torch.no_grad()
    def _enqueue(self, keys: torch.Tensor, labels: torch.Tensor):
        """Enqueue momentum-projected features and labels into the FIFO queue.

        Args:
            keys: [B, proj_dim] L2-normalized momentum features
            labels: [B] binary labels
        """
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr.item())

        if ptr + batch_size <= self.queue_size:
            self.queue[ptr:ptr + batch_size] = keys
            self.queue_labels[ptr:ptr + batch_size] = labels
        else:
            # Wrap around
            overflow = (ptr + batch_size) - self.queue_size
            self.queue[ptr:] = keys[:batch_size - overflow]
            self.queue_labels[ptr:] = labels[:batch_size - overflow]
            self.queue[:overflow] = keys[batch_size - overflow:]
            self.queue_labels[:overflow] = labels[batch_size - overflow:]

        new_ptr = (ptr + batch_size) % self.queue_size
        self.queue_ptr[0] = new_ptr

        # Mark queue as filled once we've wrapped around at least once
        if not self.queue_filled and (ptr + batch_size) >= self.queue_size:
            self.queue_filled.fill_(True)

    def forward(self, global_feat: torch.Tensor, binary_labels: torch.Tensor) -> torch.Tensor:
        """Compute sample-level SupCon loss with momentum queue.

        NOTE: Call update_momentum() AFTER backward() in your training loop.

        Args:
            global_feat: [B, feat_dim] global feature vector
            binary_labels: [B] binary labels (0=real, 1=fake)

        Returns:
            contrastive_loss: scalar loss (0.0 if queue is too small)
        """
        B = global_feat.shape[0]
        device = global_feat.device

        # Project online features and L2 normalize
        z_online = F.normalize(self.projector(global_feat), dim=-1)  # [B, proj_dim]

        # Compute momentum features (no grad, no update — update happens after backward)
        with torch.no_grad():
            z_momentum = F.normalize(
                self.momentum_projector(global_feat.detach()), dim=-1
            )  # [B, proj_dim]

        # Get current queue (clone to avoid in-place modification issues with autograd)
        queue_feats = self.queue.clone().detach()    # [Q, proj_dim]
        queue_labs = self.queue_labels.clone().detach()  # [Q]

        # Determine effective queue size (only use filled portion)
        if self.queue_filled:
            effective_q = self.queue_size
        else:
            effective_q = int(self.queue_ptr.item())

        if effective_q < 2:
            # Not enough queue entries yet, enqueue and return zero loss
            with torch.no_grad():
                self._enqueue(z_momentum, binary_labels)
            return torch.tensor(0.0, device=device, requires_grad=True)

        queue_feats = queue_feats[:effective_q]  # [Q_eff, proj_dim]
        queue_labs = queue_labs[:effective_q]     # [Q_eff]

        # Compute similarity: each online anchor vs all queue entries
        # Use float32 for numerical stability under AMP
        z_online_f32 = z_online.float()
        queue_feats_f32 = queue_feats.float()

        logits = torch.mm(z_online_f32, queue_feats_f32.T) / self.temperature  # [B, Q_eff]

        # SupCon: for each anchor, positives = same-class queue entries
        labels_match = (binary_labels.unsqueeze(1) == queue_labs.unsqueeze(0))  # [B, Q_eff]

        # Count positives per anchor
        num_positives = labels_match.float().sum(dim=1)  # [B]

        # Mask anchors with no positives (skip them)
        valid_mask = num_positives > 0  # [B]

        if not valid_mask.any():
            with torch.no_grad():
                self._enqueue(z_momentum, binary_labels)
            return torch.tensor(0.0, device=device, requires_grad=True)

        # Numerical stability: subtract max for log-sum-exp
        logits_max, _ = logits.max(dim=1, keepdim=True)
        logits_stable = logits - logits_max.detach()

        # Log denominator: log(sum_a exp(sim(z_i, z_a) / tau))
        log_denom = torch.logsumexp(logits_stable, dim=1)  # [B]

        # For each positive pair, compute log(exp(sim/tau)) - log_denom
        # = logits_stable - log_denom
        # Then average over positives for each anchor
        exp_logits = logits_stable - log_denom.unsqueeze(1)  # [B, Q_eff]

        # Mask non-positives with 0 (before sum), then sum and divide by num_positives
        pos_log_probs = (exp_logits * labels_match.float()).sum(dim=1)  # [B]
        pos_log_probs = pos_log_probs / num_positives.clamp(min=1)     # [B]

        # Loss = -mean of positive log-probs (only for valid anchors)
        loss = -(pos_log_probs[valid_mask]).mean()

        # Enqueue current batch momentum features (after loss computation)
        with torch.no_grad():
            self._enqueue(z_momentum, binary_labels)

        return loss


# ============================================================================
# Novel Loss 11: Token Alignment Rank Supervision (L_TARS)
# ============================================================================

class TokenAlignmentRankSupervision(nn.Module):
    """Token Alignment Rank Supervision (L_TARS).

    Novel loss: manipulated tokens should have LOWER alignment scores
    than authentic tokens. Uses pairwise margin ranking in alignment space.

    Insight: manipulation is a RANK DISRUPTION problem — manipulated tokens
    fall in the alignment ranking relative to authentic tokens.

    Training-only, zero inference cost, zero new parameters.
    """
    def __init__(self, margin: float = 0.05, max_pairs: int = 512):
        super().__init__()
        self.margin = margin
        self.max_pairs = max_pairs  # cap pairs per sample for efficiency

    def forward(self, token_align_scores, token_labels, attention_mask, has_text_manip):
        """
        Args:
            token_align_scores: [B, S] per-token max alignment (from CLAAM)
            token_labels: [B, S] ground truth (0=orig, 1=manip, -100=pad)
            attention_mask: [B, S] 1=valid, 0=pad
            has_text_manip: [B] bool, True if sample has text manipulation
        Returns:
            loss: scalar
        """
        device = token_align_scores.device
        total_loss = torch.tensor(0.0, device=device)
        count = 0

        for b in range(token_align_scores.shape[0]):
            if not has_text_manip[b]:
                continue

            valid = (attention_mask[b] == 1) & (token_labels[b] != -100)
            auth_mask = valid & (token_labels[b] == 0)
            manip_mask = valid & (token_labels[b] == 1)

            auth_scores = token_align_scores[b][auth_mask]   # [N_auth]
            manip_scores = token_align_scores[b][manip_mask]  # [N_manip]

            if auth_scores.numel() == 0 or manip_scores.numel() == 0:
                continue

            # Pairwise: each auth score should be > each manip score by margin
            # auth_scores[:, None] - manip_scores[None, :] should be > margin
            n_auth = auth_scores.shape[0]
            n_manip = manip_scores.shape[0]

            # Subsample if too many pairs
            if n_auth * n_manip > self.max_pairs:
                idx_a = torch.randint(n_auth, (min(n_auth, 32),), device=device)
                idx_m = torch.randint(n_manip, (min(n_manip, 16),), device=device)
                auth_sub = auth_scores[idx_a]
                manip_sub = manip_scores[idx_m]
            else:
                auth_sub = auth_scores
                manip_sub = manip_scores

            # margin ranking: loss = max(0, margin - (auth - manip))
            diff = auth_sub.unsqueeze(1) - manip_sub.unsqueeze(0)  # [N_a, N_m]
            pair_loss = torch.clamp(self.margin - diff, min=0.0)

            total_loss = total_loss + pair_loss.mean()
            count += 1

        if count == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        return total_loss / count


# ============================================================================
# Novel Loss 12: Alignment Entropy Supervision (L_AES)
# ============================================================================

class AlignmentEntropySupervision(nn.Module):
    """Alignment Entropy Supervision (L_AES).

    Novel loss: manipulated tokens have HIGH entropy in their alignment
    column (diffuse, no strong patch correspondence), while authentic
    tokens have LOW entropy (peaked alignment at specific patches).

    Computes per-token Shannon entropy of the alignment distribution,
    then supervises with token manipulation labels via BCE.

    Training-only, zero inference cost, zero new parameters.
    """
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
        self.max_entropy = None  # set dynamically based on num_patches

    def forward(self, alignment_matrix, token_labels, attention_mask):
        """
        Args:
            alignment_matrix: [B, N_patches, S] raw alignment from CLAAM
            token_labels: [B, S] (0=orig, 1=manip, -100=pad)
            attention_mask: [B, S]
        Returns:
            loss: scalar
        """
        B, N_patches, S = alignment_matrix.shape

        if self.max_entropy is None:
            self.max_entropy = math.log(N_patches)  # log(256) = 5.545

        # Per-token alignment column -> probability distribution over patches
        # alignment_matrix[:, :, j] is the alignment column for token j
        cols = alignment_matrix.permute(0, 2, 1)  # [B, S, N_patches]
        probs = F.softmax(cols / self.temperature, dim=-1)  # [B, S, N_patches]

        # Shannon entropy per token
        log_probs = torch.log(probs + 1e-8)
        entropy = -(probs * log_probs).sum(dim=-1)  # [B, S]

        # Normalize to [0, 1]
        entropy_norm = entropy / self.max_entropy  # [B, S]

        # Valid mask: non-padding, non-ignore
        valid = (attention_mask == 1) & (token_labels != -100)

        if valid.sum() == 0:
            return torch.tensor(0.0, device=alignment_matrix.device, requires_grad=True)

        # BCE: high entropy -> label 1 (manipulated), low entropy -> label 0 (authentic)
        targets = token_labels.float().clamp(0, 1)  # convert -100 to 0 (masked out anyway)

        # Wrap in autocast disabled for BCE safety
        with torch.cuda.amp.autocast(enabled=False):
            loss = F.binary_cross_entropy(
                entropy_norm[valid].float(),
                targets[valid].float(),
                reduction='mean'
            )

        return loss


# ============================================================================
# Novel Loss 13: Frozen-vs-Adapted CLAAM Self-Distillation (L_CFAD)
# ============================================================================

class FrozenAdaptedSelfDistillation(nn.Module):
    """Frozen-vs-Adapted CLAAM Self-Distillation (L_CFAD).

    HEADLINE NOVELTY: computes alignment divergence between frozen CLIP
    (pristine reference) and LoRA-adapted CLIP (manipulation-aware).

    For authentic samples: both alignments agree (low divergence).
    For manipulated samples: adapted model diverges at manipulation sites.
    This creates a dense per-token supervision signal WITHOUT external models.

    Unlike ASAP's LMA (uses Mistral 7B), we use the model's OWN frozen
    checkpoint as reference — zero external dependencies.

    Training-only, zero inference cost.
    """
    def __init__(self, alpha_init: float = 5.0):
        super().__init__()
        self.alpha_init = alpha_init
        # Learnable temperature to scale divergence before sigmoid
        self.alpha = nn.Parameter(torch.tensor(alpha_init))

    def forward(self, alignment_frozen, alignment_adapted,
                token_labels, attention_mask):
        """
        Args:
            alignment_frozen: [B, N_patches_frozen, S] from frozen CLIP projections
            alignment_adapted: [B, N_patches_adapted, S] from LoRA-adapted features
            token_labels: [B, S] (0=orig, 1=manip, -100=pad)
            attention_mask: [B, S]
        Returns:
            loss: scalar
        """
        B = alignment_frozen.shape[0]
        S = alignment_frozen.shape[2]

        # Collapse patch dimension: per-token divergence
        # Use mean absolute difference across patches
        # First, align patch dimensions if different (256 frozen vs 256 adapted for ViT-L/14)
        N_f = alignment_frozen.shape[1]
        N_a = alignment_adapted.shape[1]

        if N_f != N_a:
            # Interpolate the larger to match the smaller
            min_n = min(N_f, N_a)
            alignment_frozen = F.adaptive_avg_pool1d(
                alignment_frozen.permute(0, 2, 1), min_n
            ).permute(0, 2, 1)  # [B, min_n, S]
            alignment_adapted = F.adaptive_avg_pool1d(
                alignment_adapted.permute(0, 2, 1), min_n
            ).permute(0, 2, 1)  # [B, min_n, S]

        # Per-patch-per-token absolute divergence
        divergence_map = (alignment_frozen - alignment_adapted).abs()  # [B, N, S]

        # Per-token divergence (mean across patches)
        token_div = divergence_map.mean(dim=1)  # [B, S]

        # Sigmoid with learnable temperature
        alpha_clamped = self.alpha.clamp(1.0, 20.0)
        token_div_sigmoid = torch.sigmoid(alpha_clamped * token_div)  # [B, S]

        # Valid mask
        valid = (attention_mask == 1) & (token_labels != -100)

        if valid.sum() == 0:
            return torch.tensor(0.0, device=alignment_frozen.device, requires_grad=True)

        targets = token_labels.float().clamp(0, 1)

        # BCE: high divergence -> manipulated, low divergence -> authentic
        # Wrap in autocast disabled for BCE safety
        with torch.cuda.amp.autocast(enabled=False):
            loss = F.binary_cross_entropy(
                token_div_sigmoid[valid].float(),
                targets[valid].float(),
                reduction='mean'
            )

        return loss


# ============================================================================
# Novel Loss 14: Cross-Modal Token Divergence Reconstruction (L_CTDR)
# ============================================================================

class CrossModalTokenDivergenceReconstruction(nn.Module):
    """Cross-Modal Token Divergence Reconstruction (L_CTDR).

    Uses CLIP alignment matrix to predict expected token features via
    alignment-weighted patch pooling. Divergence between expected and
    actual token features indicates manipulation.

    Achieves ASAP's LMA effect WITHOUT external LLMs:
    - ASAP: Mistral 7B generates caption -> contrastive with text
    - Ours: alignment-weighted patches -> compare with tokens

    Training-only, zero inference cost, zero new parameters.
    """
    def __init__(self):
        super().__init__()

    def forward(self, alignment_matrix, img_shared, txt_shared,
                token_labels, attention_mask):
        """
        Args:
            alignment_matrix: [B, 256, 77] raw cosine alignment from CLAAM
            img_shared: [B, 256, 768] image patches in CLIP shared space
            txt_shared: [B, 77, 768] text tokens in CLIP shared space
            token_labels: [B, 77] (0=orig, 1=manip, -100=pad)
            attention_mask: [B, 77] (1=valid, 0=pad)
        Returns:
            loss: scalar
        """
        B, N_patches, S = alignment_matrix.shape

        # Alignment-weighted patch pooling -> "expected" token features
        # For each token j, weighted average of patches based on alignment
        attn_weights = F.softmax(alignment_matrix.permute(0, 2, 1), dim=-1)  # [B, 77, 256]
        expected_tokens = torch.bmm(attn_weights, img_shared)  # [B, 77, 768]

        # Per-token cosine divergence
        expected_norm = F.normalize(expected_tokens, dim=-1)
        actual_norm = F.normalize(txt_shared, dim=-1)
        cosine_sim = (expected_norm * actual_norm).sum(dim=-1)  # [B, 77]
        divergence = 1.0 - cosine_sim  # [B, 77] in [0, 2], typically [0, 1]

        # Valid mask
        valid = (attention_mask == 1) & (token_labels != -100)

        if valid.sum() == 0:
            return torch.tensor(0.0, device=alignment_matrix.device, requires_grad=True)

        # Normalize divergence to [0, 1] range via sigmoid
        # Center around mean to handle distribution shift
        div_mean = divergence[valid].mean().detach()
        div_score = torch.sigmoid(5.0 * (divergence - div_mean))  # [B, 77]

        targets = token_labels.float().clamp(0, 1)

        with torch.cuda.amp.autocast(enabled=False):
            loss = F.binary_cross_entropy(
                div_score[valid].float(),
                targets[valid].float(),
                reduction='mean'
            )

        return loss


# ============================================================================
# Novel Loss 15: Patch Manipulation Classification (L_PMM)
# ============================================================================

class PatchManipulationClassification(nn.Module):
    """Patch Manipulation Modeling (L_PMM).

    Per-patch binary classification of manipulated vs authentic patches.
    Uses hard negative mining: only patches adjacent to manipulation
    boundary serve as negatives. Distant patches are too easy.

    Inspired by ASAP's PMM. Provides explicit spatial supervision that
    helps both bbox regression AND binary detection.

    Training-only, zero inference cost. Tiny head: 256 params.
    """
    def __init__(self, input_dim: int = 256, grid_size: int = 16):
        super().__init__()
        self.patch_head = nn.Linear(input_dim, 1)  # binary per-patch
        self.grid_size = grid_size
        nn.init.zeros_(self.patch_head.bias)
        nn.init.kaiming_normal_(self.patch_head.weight)

    def forward(self, patch_proj, bbox_gt, has_image_manip):
        """
        Args:
            patch_proj: [B, 256, 256] patch features from ForensicProjectionMLP
            bbox_gt: [B, 4] ground truth bbox in cxcywh format (normalized 0-1)
            has_image_manip: [B] bool, True if sample has face manipulation
        Returns:
            loss: scalar
        """
        B, N, D = patch_proj.shape
        G = self.grid_size  # 16
        device = patch_proj.device

        # Per-patch manipulation logits
        patch_logits = self.patch_head(patch_proj).squeeze(-1)  # [B, 256]

        # Generate per-patch labels from bbox
        # Convert cxcywh to x1y1x2y2 (normalized 0-1)
        cx, cy, w, h = bbox_gt[:, 0], bbox_gt[:, 1], bbox_gt[:, 2], bbox_gt[:, 3]
        x1 = (cx - w / 2).clamp(0, 1)  # [B]
        y1 = (cy - h / 2).clamp(0, 1)
        x2 = (cx + w / 2).clamp(0, 1)
        y2 = (cy + h / 2).clamp(0, 1)

        # Create patch grid coordinates (center of each patch)
        patch_coords_y = (torch.arange(G, device=device).float() + 0.5) / G  # [G]
        patch_coords_x = (torch.arange(G, device=device).float() + 0.5) / G  # [G]
        grid_y, grid_x = torch.meshgrid(patch_coords_y, patch_coords_x, indexing='ij')
        grid_y = grid_y.reshape(-1)  # [256]
        grid_x = grid_x.reshape(-1)  # [256]

        # Patch is positive if its center falls inside the bbox
        # [B, 256]
        in_bbox = (
            (grid_x.unsqueeze(0) >= x1.unsqueeze(1)) &
            (grid_x.unsqueeze(0) <= x2.unsqueeze(1)) &
            (grid_y.unsqueeze(0) >= y1.unsqueeze(1)) &
            (grid_y.unsqueeze(0) <= y2.unsqueeze(1))
        ).float()  # [B, 256] 1=manipulated patch, 0=authentic

        # Hard negative mining: only use patches adjacent to manipulation boundary
        # Dilate the manipulation mask by 1 pixel on the grid
        manip_grid = in_bbox.view(B, G, G)
        padded = F.pad(manip_grid, (1, 1, 1, 1), value=0)  # [B, G+2, G+2]

        # Dilated mask: original + 8-connected neighbors
        dilated = torch.zeros_like(manip_grid)
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                dilated = torch.max(dilated, padded[:, 1+di:1+di+G, 1+dj:1+dj+G])

        dilated_flat = dilated.view(B, N)  # [B, 256]

        # Training mask: positive patches (in_bbox) + hard negatives (dilated but not in_bbox)
        # Ignore easy negatives (far from boundary)
        hard_neg = (dilated_flat > 0.5) & (in_bbox < 0.5)  # adjacent but not in bbox
        train_mask = (in_bbox > 0.5) | hard_neg  # positives + hard negatives

        # Only compute for samples with image manipulation
        sample_mask = has_image_manip.bool()  # [B]
        train_mask = train_mask & sample_mask.unsqueeze(1)  # [B, 256]

        if train_mask.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # Focal loss for patch classification (handles class imbalance within the mask)
        with torch.cuda.amp.autocast(enabled=False):
            logits = patch_logits[train_mask].float()
            targets = in_bbox[train_mask].float()

            # Standard BCE with logits
            loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='mean')

        return loss


# ============================================================================
# Pairwise AUC Ranking Loss (Novel)
# ============================================================================

class PairwiseAUCLoss(nn.Module):
    """Pairwise AUC Ranking Loss.

    Directly optimizes AUC by ensuring fake samples rank above real samples.
    AUC is a ranking metric but standard CE optimizes calibration, not ranking.
    This loss bridges the gap.

    For each (real, fake) pair in the batch:
      score(fake) should exceed score(real) by a margin.

    Novel for DGM4: no existing method explicitly trains for AUC ranking.
    Training-only, zero inference cost.
    """
    def __init__(self, margin: float = 0.5, max_pairs: int = 1024):
        super().__init__()
        self.margin = margin
        self.max_pairs = max_pairs

    def forward(self, binary_logits, binary_labels):
        """
        Args:
            binary_logits: [B, 2] — raw logits (class 0=real, class 1=fake)
            binary_labels: [B] — 0=real, 1=fake
        Returns:
            loss: scalar
        """
        device = binary_logits.device

        # P(fake) score
        prob_fake = F.softmax(binary_logits.float(), dim=1)[:, 1]  # [B]

        real_mask = (binary_labels == 0)
        fake_mask = (binary_labels == 1)

        real_scores = prob_fake[real_mask]  # [N_real] — should be LOW
        fake_scores = prob_fake[fake_mask]  # [N_fake] — should be HIGH

        if real_scores.numel() == 0 or fake_scores.numel() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        n_real = real_scores.shape[0]
        n_fake = fake_scores.shape[0]

        # Subsample if too many pairs
        if n_real * n_fake > self.max_pairs:
            idx_r = torch.randint(n_real, (min(n_real, 32),), device=device)
            idx_f = torch.randint(n_fake, (min(n_fake, 32),), device=device)
            real_sub = real_scores[idx_r]
            fake_sub = fake_scores[idx_f]
        else:
            real_sub = real_scores
            fake_sub = fake_scores

        # Pairwise: fake_score - real_score should be > margin
        diff = fake_sub.unsqueeze(1) - real_sub.unsqueeze(0)  # [N_fake, N_real]
        pair_loss = torch.clamp(self.margin - diff, min=0.0)

        return pair_loss.mean()


# ============================================================================
# Combined Multi-Task Loss
# ============================================================================

class HiProNetLoss(nn.Module):
    """Combined multi-task loss for HiProNet.

    Aggregates all 4 task losses + 3 regularization losses.
    Task losses use learned uncertainty weighting (Kendall et al., CVPR 2018)
    for automatic balancing. Regularization losses use fixed weights.

    Uncertainty weighting learns a log-variance parameter per task:
      L_total = sum_i (1/(2*sigma_i^2)) * L_i + log(sigma_i)
    This automatically down-weights noisy tasks and up-weights clean ones.
    """

    def __init__(self, loss_cfg: LossConfig, proto_cfg: PrototypeConfig,
                 use_uncertainty_weighting: bool = True):
        super().__init__()
        self.cfg = loss_cfg
        self.use_uncertainty_weighting = use_uncertainty_weighting

        # Task losses
        self.bic_loss = BinaryClassificationLoss()
        self.mlc_loss = MultiLabelClassificationLoss()
        self.img_loss = ImageGroundingLoss(
            l1_weight=loss_cfg.bbox_l1_weight,
            giou_weight=loss_cfg.bbox_giou_weight
        )
        self.tmg_loss = TextGroundingLoss(
            ignore_index=loss_cfg.token_ignore_index
        )

        # Learned log-variance parameters for uncertainty weighting (4 tasks)
        # Initialized so that initial effective weight = fixed weight
        # sigma^2 = 1/(2*w) => log_var = log(1/w) = -log(w)
        if use_uncertainty_weighting:
            self.log_var_bic = nn.Parameter(torch.tensor(-math.log(loss_cfg.w_bic)))
            self.log_var_mlc = nn.Parameter(torch.tensor(-math.log(loss_cfg.w_mlc)))
            self.log_var_img = nn.Parameter(torch.tensor(-math.log(loss_cfg.w_img)))
            self.log_var_tmg = nn.Parameter(torch.tensor(-math.log(loss_cfg.w_tmg)))

        # Regularization losses (fixed weights, NOT learned)
        self.mapcl_img = ManipulationAwarePrototypeContrastiveLoss(
            num_groups=proto_cfg.num_groups_image,
            protos_per_group=proto_cfg.num_prototypes_per_group,
            temperature=loss_cfg.mapcl_temperature,
            margin=loss_cfg.mapcl_margin,
        )
        self.mapcl_txt = ManipulationAwarePrototypeContrastiveLoss(
            num_groups=proto_cfg.num_groups_text,
            protos_per_group=proto_cfg.num_prototypes_per_group,
            temperature=loss_cfg.mapcl_temperature,
            margin=loss_cfg.mapcl_margin,
        )
        self.sparse_loss = PrototypeAttentionSparsityLoss()
        self.corr_reg_loss = CorrelationRegularizationLoss()

    def _uncertainty_weight(self, loss: torch.Tensor,
                            log_var: nn.Parameter) -> torch.Tensor:
        """Apply uncertainty weighting: (1/(2*sigma^2)) * L + 0.5 * log(sigma^2)
        = 0.5 * exp(-log_var) * L + 0.5 * log_var
        """
        precision = torch.exp(-log_var)
        return 0.5 * precision * loss + 0.5 * log_var

    def forward(self, model_output: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor],
                img_prototypes: Optional[torch.Tensor] = None,
                txt_prototypes: Optional[torch.Tensor] = None,
                stage: int = 3) -> Dict[str, torch.Tensor]:
        """Compute combined loss.

        Args:
            model_output: Dictionary from HiProNet.forward()
            targets: Dictionary with ground truth:
              - binary_labels: [B] (0 or 1)
              - mlc_labels: [B, 4] (multi-hot float)
              - bbox: [B, 4] (normalized)
              - has_image_manip: [B] (boolean)
              - token_labels: [B, seq_len] (0/1/-100)
              - is_orig: [B] (boolean)
            img_prototypes: [64, 256] — for MAPCL (pass from model.level1)
            txt_prototypes: [64, 256] — for MAPCL
            stage: training stage (1 = BIC only, 3 = full)

        Returns:
            Dictionary with individual losses and total_loss
        """
        losses = {}

        # ---- Task Losses ----

        # Task 1: Binary classification (always active)
        losses["L_BIC"] = self.bic_loss(
            model_output["binary_logits"],
            targets["binary_labels"]
        )

        if stage >= 3:
            # Task 2: Multi-label classification
            losses["L_MLC"] = self.mlc_loss(
                model_output["mlc_logits"],
                targets["mlc_labels"]
            )

            # Task 3: Image grounding
            losses["L_IMG"] = self.img_loss(
                model_output["bbox"],
                targets["bbox"],
                targets["has_image_manip"]
            )

            # Bbox gate loss: supervised by has_image_manip
            # Use float32 to avoid AMP autocast issues with BCE
            if "bbox_gate" in model_output:
                with torch.cuda.amp.autocast(enabled=False):
                    gate_pred = model_output["bbox_gate"].float()
                    gate_target = targets["has_image_manip"].float()
                    gate_loss = F.binary_cross_entropy(gate_pred, gate_target)
                losses["L_bbox_gate"] = gate_loss
                losses["L_IMG"] = losses["L_IMG"] + gate_loss

            # Task 4: Text grounding
            tmg_loss = self.tmg_loss(
                model_output["token_logits"],
                targets["token_labels"]
            )

            # CRF loss (if PROCA has it — either precomputed or via reference)
            if "crf_loss" in model_output:
                tmg_loss = tmg_loss + 0.5 * model_output["crf_loss"]
            elif hasattr(self, '_proca_ref') and self._proca_ref is not None and self._proca_ref.use_crf:
                token_logits_crf = model_output["token_logits"]  # [B, seq, 2]
                token_labels_crf = targets["token_labels"]       # [B, seq]
                valid_mask = (token_labels_crf != -100)
                safe_labels = token_labels_crf.clone()
                safe_labels[~valid_mask] = 0
                crf_loss = self._proca_ref.crf_loss(token_logits_crf, safe_labels, valid_mask)
                losses["L_crf"] = crf_loss
                tmg_loss = tmg_loss + 0.5 * crf_loss

            # Token momentum distillation loss
            if ("momentum_token_logits" in model_output
                    and model_output.get("momentum_alpha", 0) > 0):
                alpha = model_output["momentum_alpha"]
                pred = F.log_softmax(model_output["token_logits"], dim=-1)
                target = F.softmax(model_output["momentum_token_logits"], dim=-1)
                kl_loss = F.kl_div(pred, target, reduction="batchmean")
                tmg_loss = (1 - alpha) * tmg_loss + alpha * kl_loss

            losses["L_TMG"] = tmg_loss

            # ---- Regularization Losses (fixed weights) ----

            # MAPCL on prototype banks
            if img_prototypes is not None and txt_prototypes is not None:
                losses["L_MAPCL_img"] = self.mapcl_img(img_prototypes)
                losses["L_MAPCL_txt"] = self.mapcl_txt(txt_prototypes)
                losses["L_MAPCL"] = losses["L_MAPCL_img"] + losses["L_MAPCL_txt"]
            else:
                losses["L_MAPCL"] = torch.tensor(0.0, device=model_output["binary_logits"].device)

            # Attention sparsity
            losses["L_sparse"] = self.sparse_loss(
                model_output["gated_img_attn"],
                model_output["gated_txt_attn"]
            )

            # Correlation regularization (only if intermediates available)
            if "delta_C" in model_output:
                losses["L_corr_reg"] = self.corr_reg_loss(
                    model_output["delta_C"],
                    targets["is_orig"]
                )
            else:
                losses["L_corr_reg"] = torch.tensor(0.0, device=model_output["binary_logits"].device)

            # Sample-level contrastive loss (pre-computed externally by MomentumContrastiveHead)
            if "sample_contrastive_loss" in model_output:
                losses["L_sample_contrast"] = model_output["sample_contrastive_loss"]

        # ---- Weighted Total ----
        cfg = self.cfg

        # Sample contrastive loss contribution (always fixed weight, regardless of uncertainty mode)
        sample_contrast_term = cfg.w_sample_contrast * losses.get("L_sample_contrast", 0)

        if stage == 1:
            total = cfg.w_bic * losses["L_BIC"]
        elif self.use_uncertainty_weighting:
            # Uncertainty weighting for task losses
            total = (
                self._uncertainty_weight(losses["L_BIC"], self.log_var_bic)
                + self._uncertainty_weight(losses.get("L_MLC", torch.tensor(0.0)), self.log_var_mlc)
                + self._uncertainty_weight(losses.get("L_IMG", torch.tensor(0.0)), self.log_var_img)
                + self._uncertainty_weight(losses.get("L_TMG", torch.tensor(0.0)), self.log_var_tmg)
                # Regularization losses: fixed weights (not learned)
                + cfg.w_mapcl * losses.get("L_MAPCL", 0)
                + cfg.w_sparse * losses.get("L_sparse", 0)
                + cfg.w_correlation_reg * losses.get("L_corr_reg", 0)
                + sample_contrast_term
            )
            # Log the effective weights for monitoring
            with torch.no_grad():
                losses["eff_w_bic"] = 0.5 * torch.exp(-self.log_var_bic)
                losses["eff_w_mlc"] = 0.5 * torch.exp(-self.log_var_mlc)
                losses["eff_w_img"] = 0.5 * torch.exp(-self.log_var_img)
                losses["eff_w_tmg"] = 0.5 * torch.exp(-self.log_var_tmg)
        else:
            # Fallback: fixed weights
            total = (
                cfg.w_bic * losses["L_BIC"]
                + cfg.w_mlc * losses.get("L_MLC", 0)
                + cfg.w_img * losses.get("L_IMG", 0)
                + cfg.w_tmg * losses.get("L_TMG", 0)
                + cfg.w_mapcl * losses.get("L_MAPCL", 0)
                + cfg.w_sparse * losses.get("L_sparse", 0)
                + cfg.w_correlation_reg * losses.get("L_corr_reg", 0)
                + sample_contrast_term
            )

        losses["total_loss"] = total
        return losses


# ============================================================================
# Label Encoding Utilities
# ============================================================================

# DGM4 class string -> multi-hot label mapping
DGM4_CLASS_TO_MULTILABEL = {
    "orig":                          [0, 0, 0, 0],
    "face_swap":                     [1, 0, 0, 0],
    "face_attribute":                [0, 1, 0, 0],
    "text_swap":                     [0, 0, 1, 0],
    "text_attribute":                [0, 0, 0, 1],
    "face_swap&text_swap":           [1, 0, 1, 0],
    "face_swap&text_attribute":      [1, 0, 0, 1],
    "face_attribute&text_swap":      [0, 1, 1, 0],
    "face_attribute&text_attribute": [0, 1, 0, 1],
}


def encode_multilabel(fake_cls: str) -> torch.Tensor:
    """Convert DGM4 class string to multi-hot tensor [4]."""
    return torch.tensor(DGM4_CLASS_TO_MULTILABEL[fake_cls], dtype=torch.float32)


def has_image_manipulation(fake_cls: str) -> bool:
    """Check if class involves image manipulation."""
    return "face_swap" in fake_cls or "face_attribute" in fake_cls


def has_text_manipulation(fake_cls: str) -> bool:
    """Check if class involves text manipulation."""
    return "text_swap" in fake_cls or "text_attribute" in fake_cls


def is_original(fake_cls: str) -> bool:
    """Check if sample is original/authentic."""
    return fake_cls == "orig"


# ============================================================================
# Quick Test
# ============================================================================

if __name__ == "__main__":
    from hipronet.config import get_default_config

    cfg = get_default_config()
    loss_fn = HiProNetLoss(cfg.loss, cfg.prototype)

    B = 8
    seq_len = 77

    model_output = {
        "binary_logits": torch.randn(B, 2),
        "mlc_logits": torch.randn(B, 4),
        "bbox": torch.sigmoid(torch.randn(B, 4)),
        "token_logits": torch.randn(B, seq_len, 2),
        "img_attn_weights": F.softmax(torch.randn(B, 64), dim=-1),
        "txt_attn_weights": F.softmax(torch.randn(B, 64), dim=-1),
        "gated_img_attn": F.softmax(torch.randn(B, 64), dim=-1),
        "gated_txt_attn": F.softmax(torch.randn(B, 64), dim=-1),
        "delta_C": torch.randn(B, 64, 64),
    }

    targets = {
        "binary_labels": torch.randint(0, 2, (B,)),
        "mlc_labels": torch.randint(0, 2, (B, 4)).float(),
        "bbox": torch.rand(B, 4),
        "has_image_manip": torch.randint(0, 2, (B,)),
        "token_labels": torch.where(
            torch.rand(B, seq_len) < 0.1,
            torch.full((B, seq_len), -100, dtype=torch.long),
            torch.randint(0, 2, (B, seq_len))
        ),
        "is_orig": torch.randint(0, 2, (B,)),
    }

    img_protos = torch.randn(64, 256)
    txt_protos = torch.randn(64, 256)

    # Stage 1
    losses_s1 = loss_fn(model_output, targets, stage=1)
    print("Stage 1 losses:")
    for k, v in losses_s1.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {v.item():.4f}")

    # Stage 3
    losses_s3 = loss_fn(model_output, targets, img_protos, txt_protos, stage=3)
    print("\nStage 3 losses:")
    for k, v in losses_s3.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {v.item():.4f}")

    # Label encoding test
    for cls_name, expected in DGM4_CLASS_TO_MULTILABEL.items():
        encoded = encode_multilabel(cls_name)
        assert encoded.tolist() == expected, f"Mismatch for {cls_name}"
    print("\nLabel encoding test passed.")
