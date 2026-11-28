"""
PROCA: Prototype-Routed Cross-Modal Attention
==============================================

The core novelty module for IJCB 2026.

Key insight: Prototypes act as semantic routers that decompose cross-modal
attention into manipulation-type-specific sparse channels. Instead of one
monolithic cross-attention between all patches and tokens (HAMMER), PROCA
runs R parallel prototype-conditioned attention channels, each specialized
for a different manipulation type, then merges them weighted by prototype
activation strength.

The activated prototypes determine both WHICH channels fire and WHERE
within each channel the attention focuses. This is novel because:
  1. It is NOT plain cross-attention (HAMMER) -- prototypes condition it
  2. It is NOT just prototypes (GAPL) -- it enables spatial grounding
  3. The prototype routing is differentiable and end-to-end trainable
  4. Different manipulation types use genuinely different attention patterns

Architecture stages (within PROCA):
  Stage A: Prototype-to-Patch/Token Affinity Maps (zero params, reuses banks)
  Stage B: Anomaly-Gated Routing Weights (1 learnable temperature)
  Stage C: Routed Cross-Attention (shared W_Q, W_K, W_V across channels)
  Stage D: Grounding prediction heads (lightweight MLPs)
  Stage E: Grounding-to-Classification feedback (optional residual)

Designed to plug into HiProNet between Level 2 and Level 3, replacing the
existing PrototypeGuidedImageGroundingHead and PrototypeGuidedTextGroundingHead.
"""

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class TypeConditionedTokenHeads(nn.Module):
    """4 separate token grounding heads, one per manipulation type.

    text_swap manipulations replace entities (nouns) — needs different
    detection pattern than text_attribute which changes sentiment (adjectives).
    Routed by MLC prediction at inference, GT type at training.

    Novel contribution: no other DGM4 method does type-conditioned token grounding.
    """
    def __init__(self, input_dim, num_types=4):
        super().__init__()
        self.num_types = num_types
        # 4 lightweight heads (one per manipulation type)
        # Types: 0=face_swap, 1=face_attribute, 2=text_swap, 3=text_attribute
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(64, 2),  # binary: original vs manipulated
            ) for _ in range(num_types)
        ])
        # Shared fallback head for when no text manipulation type is clear
        self.shared_head = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 2),
        )

    def forward(self, token_features, mlc_logits=None, mlc_labels=None):
        """
        Args:
            token_features: [B, S, D] per-token features
            mlc_logits: [B, 4] multi-label logits (for routing at inference)
            mlc_labels: [B, 4] GT multi-hot labels (for routing at training)
        Returns:
            token_logits: [B, S, 2] per-token manipulation logits
        """
        B, S, D = token_features.shape

        # Determine routing: use GT at training, prediction at inference
        if mlc_labels is not None and self.training:
            # Training: use GT labels for routing
            text_types = mlc_labels[:, 2:4]  # [B, 2] — text_swap, text_attribute
        elif mlc_logits is not None:
            # Inference: use sigmoid of predictions
            text_types = torch.sigmoid(mlc_logits[:, 2:4])  # [B, 2]
        else:
            # Fallback: use shared head
            return self.shared_head(token_features)

        # Compute all relevant head outputs
        # Head indices: 2=text_swap, 3=text_attribute
        h_swap = self.heads[2](token_features)      # [B, S, 2]
        h_attr = self.heads[3](token_features)       # [B, S, 2]
        h_shared = self.shared_head(token_features)  # [B, S, 2]

        # Weighted combination based on type confidence
        w_swap = text_types[:, 0].unsqueeze(-1).unsqueeze(-1)    # [B, 1, 1]
        w_attr = text_types[:, 1].unsqueeze(-1).unsqueeze(-1)    # [B, 1, 1]

        # If both types have low confidence, fall back to shared head
        w_total = w_swap + w_attr + 1e-6

        token_logits = (w_swap * h_swap + w_attr * h_attr + (1.0 - w_total.clamp(max=1.0)) * h_shared) / w_total.clamp(min=0.5)

        return token_logits


class PROCAModule(nn.Module):
    """Prototype-Routed Cross-Modal Attention.

    Takes in:
      - Projected patch features (from Level 1): [B, N_p, d]
      - Projected token features (from Level 1): [B, N_t, d]
      - Prototype banks (from Level 1): [K, d] each
      - Prototype attention weights (from Level 1, gated): [B, K] each
      - Correlation anomaly matrix (from Level 2): [B, K, K]

    Produces:
      - Image grounding logits: [B, N_p] (per-patch manipulation score)
      - Text grounding logits: [B, N_t, 2] (per-token binary classification)
      - Grounding-enhanced classification residual: [B, cls_residual_dim]
      - Bounding box prediction: [B, 4]

    The core mechanism: for each of the top-R most anomalous prototypes,
    create a prototype-conditioned cross-attention channel where:
      - Queries are patch features modulated by the prototype's spatial affinity
      - Keys/Values are token features modulated by the paired text prototype
    Then merge channels weighted by routing scores.
    """

    def __init__(
        self,
        d_proto: int = 256,          # projection/prototype dimension
        num_prototypes: int = 64,     # K per modality
        d_head: int = 128,            # cross-attention head dimension
        num_active_channels: int = 8, # R: top-R prototypes route attention
        num_attn_heads: int = 4,      # multi-head attention within each channel
        grounding_hidden_dim: int = 128,
        cls_residual_dim: int = 256,  # dim of grounding-to-classification signal
        bbox_hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_proto = d_proto
        self.num_prototypes = num_prototypes
        self.d_head = d_head
        self.R = num_active_channels
        self.num_attn_heads = num_attn_heads

        assert d_head % num_attn_heads == 0, (
            f"d_head ({d_head}) must be divisible by num_attn_heads ({num_attn_heads})"
        )
        self.head_dim = d_head // num_attn_heads

        # ---- Stage B: Anomaly-Gated Routing ----
        # Learnable temperature for sigmoid gating of delta_C
        self.gate_temperature = nn.Parameter(torch.tensor(1.0))

        # ---- Stage C: Routed Cross-Attention ----
        # SHARED projection heads for all channels (the differentiation comes
        # from prototype-conditioned modulation, not from per-channel params)

        # Image grounding direction: patches query tokens
        self.W_Q_img = nn.Linear(d_proto, d_head, bias=False)
        self.W_K_img = nn.Linear(d_proto, d_head, bias=False)
        self.W_V_img = nn.Linear(d_proto, d_head, bias=False)
        self.out_proj_img = nn.Linear(d_head, d_head)

        # Text grounding direction: tokens query patches
        self.W_Q_txt = nn.Linear(d_proto, d_head, bias=False)
        self.W_K_txt = nn.Linear(d_proto, d_head, bias=False)
        self.W_V_txt = nn.Linear(d_proto, d_head, bias=False)
        self.out_proj_txt = nn.Linear(d_head, d_head)

        # Post-attention layer norms
        self.norm_img = nn.LayerNorm(d_head)
        self.norm_txt = nn.LayerNorm(d_head)

        # Attention dropout
        self.attn_dropout = nn.Dropout(dropout)

        # ---- Stage D: Grounding Heads ----
        # Image grounding: per-patch binary score -> upsampled to mask
        self.img_ground_head = nn.Sequential(
            nn.Linear(d_head, grounding_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(grounding_hidden_dim, 1),
        )

        # Bounding box regression from grounding features
        self.bbox_head = nn.Sequential(
            nn.Linear(d_head, bbox_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bbox_hidden_dim, bbox_hidden_dim // 2),
            nn.GELU(),
            nn.Linear(bbox_hidden_dim // 2, 4),
            nn.Sigmoid(),  # normalized (cx, cy, w, h)
        )

        # Bbox suppression gate: learns to output 0 for non-manipulated samples
        self.bbox_gate = nn.Sequential(
            nn.Linear(d_head, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        # Text grounding: per-token binary classification
        # Input is d_head + 1 when CLAAM token_align_scores are provided
        self.txt_ground_head = nn.Sequential(
            nn.Linear(d_head + 1, grounding_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(grounding_hidden_dim, 2),
        )

        # ---- Stage E: Grounding-to-Classification Feedback ----
        self.cls_fusion = nn.Sequential(
            nn.Linear(2 * d_head, cls_residual_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ---- Deep Text Grounding (3 rounds of cross-attn + self-attn + FFN) ----
        self.num_txt_deep_layers = 3
        self.txt_cross_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(d_head, num_attn_heads, dropout=dropout, batch_first=True)
            for _ in range(self.num_txt_deep_layers)
        ])
        self.txt_self_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(d_head, num_attn_heads, dropout=dropout, batch_first=True)
            for _ in range(self.num_txt_deep_layers)
        ])
        self.txt_ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_head, d_head * 4), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_head * 4, d_head), nn.Dropout(dropout),
            ) for _ in range(self.num_txt_deep_layers)
        ])
        # 3 norms per layer: post-cross-attn, post-self-attn, post-FFN
        self.txt_norms = nn.ModuleList([
            nn.LayerNorm(d_head) for _ in range(self.num_txt_deep_layers * 3)
        ])

        # Project image grounding features to d_head for deep text cross-attention keys
        # (img_ground_features are already [B, N_p, d_head] from routed cross-attn)

        # ---- PROCA Lite flag ----
        # When use_deep_text=False, skip the 3 rounds of deep text grounding
        # and classify tokens directly from routed cross-attention features.
        # Set to False when cross-modal fusion already provides cross-modal signal.
        self.use_deep_text = True

        # ---- Token skip connection (Fix B) ----
        # Blends direct input signal (256-dim) into token classifier input (128-dim)
        # to preserve fine-grained per-token distinctions from fused features.
        self.token_skip_proj = nn.Linear(d_proto, d_head)  # 256 -> 128

        # ---- CRF Transition Matrix for Text Grounding ----
        self.use_crf = True
        self.crf_transitions = nn.Parameter(torch.randn(2, 2) * 0.1)
        self.crf_start = nn.Parameter(torch.randn(2) * 0.1)
        self.crf_end = nn.Parameter(torch.randn(2) * 0.1)

        # ---- Token Momentum Distillation ----
        self.momentum_txt_head = None  # initialized during training via init_momentum_head()
        self.momentum_alpha = 0.0      # ramps from 0 to 0.4 over training

        self._init_weights()

    def _init_weights(self):
        """Xavier initialization for attention projections, zero-init for output."""
        for module in [self.W_Q_img, self.W_K_img, self.W_V_img,
                       self.W_Q_txt, self.W_K_txt, self.W_V_txt]:
            nn.init.xavier_uniform_(module.weight)
        # v2.1 fix: Full Xavier init so bbox/token heads get meaningful signal from epoch 1
        nn.init.xavier_uniform_(self.out_proj_img.weight, gain=1.0)
        nn.init.zeros_(self.out_proj_img.bias)
        nn.init.xavier_uniform_(self.out_proj_txt.weight, gain=1.0)
        nn.init.zeros_(self.out_proj_txt.bias)

    # ================================================================
    # CRF methods for text grounding
    # ================================================================

    def _crf_forward_score(
        self,
        emissions: torch.Tensor,   # [B, S, 2] -- log-potentials (logits)
        tags: torch.Tensor,         # [B, S] -- gold labels (0 or 1)
        mask: torch.Tensor,         # [B, S] -- 1 for real tokens, 0 for padding
    ) -> torch.Tensor:
        """Compute the numerator of CRF log-likelihood: score of the gold path.

        Returns:
            score: [B] -- gold path scores per sample
        """
        B, S, C = emissions.shape
        # Start transition + first emission
        score = self.crf_start[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, 0:1]).squeeze(1)  # [B]

        for t in range(1, S):
            # Transition score: crf_transitions[tags[t-1], tags[t]]
            trans = self.crf_transitions[tags[:, t - 1], tags[:, t]]  # [B]
            emit = emissions[:, t].gather(1, tags[:, t:t+1]).squeeze(1)  # [B]
            step_score = trans + emit  # [B]
            # Only add for non-padded positions
            score = score + step_score * mask[:, t]

        # End transition: find last valid position per sample
        # lengths: number of real tokens per sample
        lengths = mask.long().sum(dim=1)  # [B]
        last_tags = tags.gather(1, (lengths - 1).clamp(min=0).unsqueeze(1)).squeeze(1)  # [B]
        score = score + self.crf_end[last_tags]

        return score  # [B]

    def _crf_partition(
        self,
        emissions: torch.Tensor,   # [B, S, 2]
        mask: torch.Tensor,         # [B, S]
    ) -> torch.Tensor:
        """Compute the log-partition function (denominator) via forward algorithm.

        Returns:
            log_Z: [B] -- log-partition per sample
        """
        B, S, C = emissions.shape

        # alpha[b, c] = log-sum-exp of all paths ending in state c at position 0
        alpha = self.crf_start.unsqueeze(0) + emissions[:, 0]  # [B, C]

        for t in range(1, S):
            # alpha_expand: [B, C, 1] -- previous states
            # trans: [C, C] -- transitions[prev, next]
            # emit: [B, 1, C] -- emission at position t
            alpha_expand = alpha.unsqueeze(2)  # [B, C_prev, 1]
            trans = self.crf_transitions.unsqueeze(0)  # [1, C_prev, C_next]
            emit = emissions[:, t].unsqueeze(1)  # [B, 1, C_next]

            # new_alpha[b, c_next] = logsumexp over c_prev of (alpha + trans + emit)
            scores = alpha_expand + trans + emit  # [B, C_prev, C_next]
            new_alpha = torch.logsumexp(scores, dim=1)  # [B, C_next]

            # Only update for non-padded positions
            m = mask[:, t].unsqueeze(1)  # [B, 1]
            alpha = new_alpha * m + alpha * (1 - m)

        # Add end transitions
        alpha = alpha + self.crf_end.unsqueeze(0)  # [B, C]
        log_Z = torch.logsumexp(alpha, dim=1)  # [B]

        return log_Z

    def crf_loss(
        self,
        emissions: torch.Tensor,   # [B, S, 2] -- token_logits
        tags: torch.Tensor,         # [B, S] -- gold token labels
        mask: Optional[torch.Tensor] = None,  # [B, S] -- 1=real, 0=pad
    ) -> torch.Tensor:
        """CRF negative log-likelihood loss for text grounding.

        Encourages contiguous manipulation spans by learning transition priors.

        Returns:
            loss: scalar -- mean NLL over batch
        """
        B, S, C = emissions.shape
        if mask is None:
            mask = torch.ones(B, S, device=emissions.device, dtype=emissions.dtype)
        mask = mask.float()

        gold_score = self._crf_forward_score(emissions, tags, mask)  # [B]
        log_Z = self._crf_partition(emissions, mask)  # [B]

        # NLL = log_Z - gold_score (we want to maximize gold_score relative to Z)
        nll = log_Z - gold_score  # [B]
        return nll.mean()

    def viterbi_decode(self, emissions: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Viterbi decoding for CRF — finds optimal label sequence.

        Use at inference to get coherent token label sequences instead of
        independent per-token argmax.

        Args:
            emissions: [B, S, 2] — token logits (same as training)
            mask: [B, S] — 1=real, 0=pad
        Returns:
            best_tags: [B, S] — optimal label sequence (0=original, 1=manipulated)
        """
        B, S, C = emissions.shape
        device = emissions.device

        if mask is None:
            mask = torch.ones(B, S, device=device)
        mask = mask.float()

        # Forward pass: compute best scores
        # alpha[t] = best score ending at position t for each class
        alpha = self.crf_start.unsqueeze(0) + emissions[:, 0]  # [B, C]
        backpointers = []

        for t in range(1, S):
            m = mask[:, t].unsqueeze(-1)  # [B, 1]
            # For each current tag, find best previous tag
            # alpha: [B, C_prev] -> [B, C_prev, 1]
            # transitions: [C_prev, C_next] -> [1, C_prev, C_next]
            scores = alpha.unsqueeze(2) + self.crf_transitions.unsqueeze(0)  # [B, C_prev, C_next]
            best_scores, best_prev = scores.max(dim=1)  # [B, C_next], [B, C_next]

            new_alpha = best_scores + emissions[:, t]  # [B, C]
            alpha = new_alpha * m + alpha * (1 - m)
            backpointers.append(best_prev)

        # Add end transitions
        alpha = alpha + self.crf_end.unsqueeze(0)  # [B, C]

        # Backtrack
        best_last = alpha.argmax(dim=1)  # [B]
        best_tags = [best_last]

        for bp in reversed(backpointers):
            best_last = bp.gather(1, best_last.unsqueeze(1)).squeeze(1)  # [B]
            best_tags.append(best_last)

        best_tags.reverse()
        best_tags = torch.stack(best_tags, dim=1)  # [B, S]

        # Apply mask (set padding to 0)
        best_tags = best_tags * mask.long()

        return best_tags

    # ================================================================
    # Token Momentum Distillation methods
    # ================================================================

    def init_momentum_head(self):
        """Create EMA copy of text grounding head for momentum distillation."""
        self.momentum_txt_head = copy.deepcopy(self.txt_ground_head)
        for p in self.momentum_txt_head.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update_momentum_head(self, momentum: float = 0.999):
        """EMA update of momentum text grounding head.

        Should be called after each training step. The momentum_alpha
        controls the weight of KL(pred, momentum_pred) auxiliary loss.
        """
        if self.momentum_txt_head is None:
            return
        for p_m, p in zip(self.momentum_txt_head.parameters(),
                          self.txt_ground_head.parameters()):
            p_m.data = momentum * p_m.data + (1 - momentum) * p.data

    def _compute_affinity_maps(
        self,
        patch_proj: torch.Tensor,    # [B, N_p, d]
        token_proj: torch.Tensor,    # [B, N_t, d]
        img_prototypes: torch.Tensor, # [K, d]
        txt_prototypes: torch.Tensor, # [K, d]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Stage A: Compute per-prototype spatial/token affinity maps.

        For each prototype k, compute how strongly each patch/token aligns
        with that prototype. This creates a soft spatial mask per prototype.

        Returns:
            A_img: [B, K, N_p] -- per-prototype patch affinity (softmax normalized)
            A_txt: [B, K, N_t] -- per-prototype token affinity (softmax normalized)
        """
        # patch_proj: [B, N_p, d], img_prototypes: [K, d]
        # S_img[b, k, n] = patch_proj[b, n] dot img_prototypes[k] / sqrt(d)
        scale = math.sqrt(self.d_proto)
        S_img = torch.einsum('bnd,kd->bkn', patch_proj, img_prototypes) / scale
        S_txt = torch.einsum('bmd,kd->bkm', token_proj, txt_prototypes) / scale

        A_img = F.softmax(S_img, dim=-1)  # [B, K, N_p]
        A_txt = F.softmax(S_txt, dim=-1)  # [B, K, N_t]

        return A_img, A_txt

    def _compute_routing_weights(
        self,
        img_attn: torch.Tensor,       # [B, K] -- gated prototype attention
        txt_attn: torch.Tensor,        # [B, K]
        delta_C: torch.Tensor,         # [B, K, K] -- correlation anomaly
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stage B: Anomaly-gated routing weights with top-R sparsification.

        Routing weight for each prototype channel is high when the prototype
        is both strongly activated (sample matches this type) AND anomalous
        (the correlation pattern is broken, indicating manipulation).

        For authentic samples, delta_C is near zero, gates are ~0.5,
        and routing weights stay low -- cross-attention is suppressed.
        This is correct: authentic samples don't need grounding.

        Returns:
            r_img: [B, R] -- routing weights for top-R image channels
            r_txt: [B, R] -- routing weights for top-R text channels
            idx_img: [B, R] -- indices of top-R image prototypes
            idx_txt: [B, R] -- indices of top-R text prototypes
            paired_txt_idx: [B, R] -- for each active img proto, its paired txt proto
            paired_img_idx: [B, R] -- for each active txt proto, its paired img proto
        """
        B, K = img_attn.shape

        # Sigmoid gating of anomaly matrix with learnable temperature
        # Higher temperature -> sharper gates -> more binary routing
        gate_matrix = torch.sigmoid(
            delta_C.abs() * self.gate_temperature
        )  # [B, K_img, K_txt], values in (0, 1)
        # NOTE: We use abs(delta_C) because both positive and negative
        # deviations from reference indicate anomaly

        # Marginal anomaly per image prototype:
        # For each image proto k, how anomalous is it across all text protos?
        # Weight by text prototype activation (only consider relevant text protos)
        # g_img[b, k] = max_j( gate_matrix[b, k, j] * txt_attn[b, j] )
        weighted_gates_img = gate_matrix * txt_attn.unsqueeze(1)  # [B, K, K]
        g_img, paired_txt_raw = weighted_gates_img.max(dim=-1)    # [B, K], [B, K]

        # Marginal anomaly per text prototype:
        weighted_gates_txt = gate_matrix * img_attn.unsqueeze(2)  # [B, K, K]
        g_txt, paired_img_raw = weighted_gates_txt.max(dim=1)     # [B, K], [B, K]
        # Note: dim=1 because gate_matrix is [B, K_img, K_txt], max over img axis

        # Combined routing: activated AND anomalous
        r_img_full = img_attn * g_img  # [B, K]
        r_txt_full = txt_attn * g_txt  # [B, K]

        # Top-R sparsification
        R = min(self.R, K)
        r_img_topk, idx_img = r_img_full.topk(R, dim=-1)  # [B, R]
        r_txt_topk, idx_txt = r_txt_full.topk(R, dim=-1)  # [B, R]

        # Normalize routing weights to sum to 1
        r_img_topk = r_img_topk / (r_img_topk.sum(dim=-1, keepdim=True) + 1e-8)
        r_txt_topk = r_txt_topk / (r_txt_topk.sum(dim=-1, keepdim=True) + 1e-8)

        # Get paired prototype indices for each active channel
        # For image grounding channel k: which text prototype pairs with it?
        paired_txt_idx = torch.gather(paired_txt_raw, 1, idx_img)  # [B, R]
        paired_img_idx = torch.gather(paired_img_raw, 1, idx_txt)  # [B, R]

        return r_img_topk, r_txt_topk, idx_img, idx_txt, paired_txt_idx, paired_img_idx

    def _routed_cross_attention(
        self,
        query_features: torch.Tensor,   # [B, N_q, d] -- patches or tokens
        kv_features: torch.Tensor,       # [B, N_kv, d] -- tokens or patches
        A_query: torch.Tensor,           # [B, K, N_q] -- affinity maps for query modality
        A_kv: torch.Tensor,              # [B, K, N_kv] -- affinity maps for kv modality
        routing_weights: torch.Tensor,   # [B, R] -- normalized routing weights
        query_proto_idx: torch.Tensor,   # [B, R] -- which query prototype per channel
        kv_proto_idx: torch.Tensor,      # [B, R] -- which kv prototype per channel
        W_Q: nn.Linear,
        W_K: nn.Linear,
        W_V: nn.Linear,
        out_proj: nn.Linear,
        norm: nn.LayerNorm,
    ) -> torch.Tensor:
        """Run R prototype-conditioned cross-attention channels and merge.

        For each active channel r:
          1. Modulate query features by A_query[query_proto_idx[r]] -- soft spatial mask
          2. Modulate kv features by A_kv[kv_proto_idx[r]] -- soft token mask
          3. Run standard multi-head cross-attention
          4. Weight output by routing_weights[r]

        The modulation is the key: it makes each channel "look" at different
        spatial regions and different tokens, guided by the prototype's
        semantic meaning.

        Returns:
            out: [B, N_q, d_head] -- grounding features per query position
        """
        B, N_q, d = query_features.shape
        N_kv = kv_features.shape[1]
        R = routing_weights.shape[1]
        d_head = self.d_head
        H = self.num_attn_heads
        h_dim = self.head_dim

        # Gather the R affinity maps for active prototypes
        # A_query: [B, K, N_q] -> gather at query_proto_idx: [B, R, N_q]
        A_q_active = torch.gather(
            A_query,
            dim=1,
            index=query_proto_idx.unsqueeze(-1).expand(B, R, N_q)
        )  # [B, R, N_q]

        A_kv_active = torch.gather(
            A_kv,
            dim=1,
            index=kv_proto_idx.unsqueeze(-1).expand(B, R, N_kv)
        )  # [B, R, N_kv]

        # Modulate features: element-wise multiply with affinity
        # Reshape for batched computation: treat R channels as extra batch dim
        # query_features: [B, N_q, d] -> [B, 1, N_q, d] -> [B, R, N_q, d]
        Q_raw = query_features.unsqueeze(1).expand(B, R, N_q, d)
        KV_raw = kv_features.unsqueeze(1).expand(B, R, N_kv, d)

        # Modulate: soft mask via affinity. We use additive modulation:
        # Q_mod = Q_raw * (1 + alpha * A_q) where alpha is the affinity strength
        # This preserves gradient flow better than pure multiplicative masking
        # and avoids zeroing out features in low-affinity regions entirely.
        #
        # Actually, for cleaner implementation and stronger routing effect,
        # we use a temperature-scaled multiplicative approach:
        # Q_mod = Q_raw * softmax(A_q / tau) where tau controls sharpness
        # But A_q is already softmaxed. So we use it as a weighting directly.
        #
        # Final design: multiplicative modulation with residual
        # Q_mod = Q_raw * (0.5 + A_q_normalized)
        # This ensures even low-affinity positions retain 50% signal
        A_q_norm = A_q_active / (A_q_active.max(dim=-1, keepdim=True).values + 1e-8)
        A_kv_norm = A_kv_active / (A_kv_active.max(dim=-1, keepdim=True).values + 1e-8)

        Q_mod = Q_raw * (0.5 + A_q_norm.unsqueeze(-1))   # [B, R, N_q, d]
        KV_mod = KV_raw * (0.5 + A_kv_norm.unsqueeze(-1)) # [B, R, N_kv, d]

        # Flatten batch and channel dims for efficient projection
        # [B, R, N, d] -> [B*R, N, d]
        Q_flat = Q_mod.reshape(B * R, N_q, d)
        KV_flat = KV_mod.reshape(B * R, N_kv, d)

        # Project to attention space
        Q = W_Q(Q_flat)    # [B*R, N_q, d_head]
        K = W_K(KV_flat)   # [B*R, N_kv, d_head]
        V = W_V(KV_flat)   # [B*R, N_kv, d_head]

        # Reshape for multi-head attention: [B*R, N, H, h_dim] -> [B*R, H, N, h_dim]
        Q = Q.view(B * R, N_q, H, h_dim).transpose(1, 2)    # [B*R, H, N_q, h_dim]
        K = K.view(B * R, N_kv, H, h_dim).transpose(1, 2)   # [B*R, H, N_kv, h_dim]
        V = V.view(B * R, N_kv, H, h_dim).transpose(1, 2)   # [B*R, H, N_kv, h_dim]

        # Scaled dot-product attention
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(h_dim)
        attn_weights = F.softmax(attn_scores, dim=-1)        # [B*R, H, N_q, N_kv]
        attn_weights = self.attn_dropout(attn_weights)

        attn_out = torch.matmul(attn_weights, V)             # [B*R, H, N_q, h_dim]

        # Reshape back: [B*R, H, N_q, h_dim] -> [B*R, N_q, d_head]
        attn_out = attn_out.transpose(1, 2).reshape(B * R, N_q, d_head)
        attn_out = out_proj(attn_out)                         # [B*R, N_q, d_head]

        # Reshape to [B, R, N_q, d_head]
        attn_out = attn_out.view(B, R, N_q, d_head)

        # Weighted merge across channels
        # routing_weights: [B, R] -> [B, R, 1, 1]
        weights = routing_weights.unsqueeze(-1).unsqueeze(-1)
        merged = (attn_out * weights).sum(dim=1)  # [B, N_q, d_head]

        # Layer norm
        merged = norm(merged)

        return merged

    def forward(
        self,
        patch_proj: torch.Tensor,       # [B, N_p, d_proto] from Level 1
        token_proj: torch.Tensor,        # [B, N_t, d_proto] from Level 1
        img_prototypes: torch.Tensor,    # [K, d_proto] image prototype bank
        txt_prototypes: torch.Tensor,    # [K, d_proto] text prototype bank
        img_attn: torch.Tensor,          # [B, K] gated image proto attention
        txt_attn: torch.Tensor,          # [B, K] gated text proto attention
        delta_C: torch.Tensor,           # [B, K, K] correlation anomaly matrix
        attention_mask: Optional[torch.Tensor] = None,  # [B, N_t] text padding mask
        patch_align_scores: Optional[torch.Tensor] = None,  # [B, N_p] CLAAM alignment
        token_align_scores: Optional[torch.Tensor] = None,  # [B, N_t] CLAAM alignment
    ) -> Dict[str, torch.Tensor]:
        """Full PROCA forward pass.

        Returns:
            img_ground_logits: [B, N_p] per-patch manipulation score
            bbox: [B, 4] bounding box (cx, cy, w, h) normalized
            token_logits: [B, N_t, 2] per-token binary classification
            cls_residual: [B, cls_residual_dim] grounding feedback for classifier
            routing_weights_img: [B, R] for visualization/analysis
            routing_weights_txt: [B, R] for visualization/analysis
            active_proto_idx_img: [B, R] which prototypes were routed
            active_proto_idx_txt: [B, R]
        """
        B, N_p, d = patch_proj.shape
        N_t = token_proj.shape[1]

        # ============================================================
        # Stage A: Prototype-to-Patch/Token Affinity Maps
        # ============================================================
        A_img, A_txt = self._compute_affinity_maps(
            patch_proj, token_proj, img_prototypes, txt_prototypes
        )
        # A_img: [B, K, N_p], A_txt: [B, K, N_t]

        # ============================================================
        # Stage B: Anomaly-Gated Routing
        # ============================================================
        (r_img, r_txt, idx_img, idx_txt,
         paired_txt_idx, paired_img_idx) = self._compute_routing_weights(
            img_attn, txt_attn, delta_C
        )
        # r_img: [B, R], idx_img: [B, R], paired_txt_idx: [B, R]
        # r_txt: [B, R], idx_txt: [B, R], paired_img_idx: [B, R]

        # ============================================================
        # Stage C: Routed Cross-Attention
        # ============================================================

        # Image grounding: patches attend to tokens, routed by image prototypes
        img_ground_features = self._routed_cross_attention(
            query_features=patch_proj,          # [B, N_p, d]
            kv_features=token_proj,             # [B, N_t, d]
            A_query=A_img,                      # [B, K, N_p]
            A_kv=A_txt,                         # [B, K, N_t]
            routing_weights=r_img,              # [B, R]
            query_proto_idx=idx_img,            # [B, R]
            kv_proto_idx=paired_txt_idx,        # [B, R]
            W_Q=self.W_Q_img,
            W_K=self.W_K_img,
            W_V=self.W_V_img,
            out_proj=self.out_proj_img,
            norm=self.norm_img,
        )
        # img_ground_features: [B, N_p, d_head]

        # Text grounding: tokens attend to patches, routed by text prototypes
        txt_ground_features = self._routed_cross_attention(
            query_features=token_proj,          # [B, N_t, d]
            kv_features=patch_proj,             # [B, N_p, d]
            A_query=A_txt,                      # [B, K, N_t]
            A_kv=A_img,                         # [B, K, N_p]
            routing_weights=r_txt,              # [B, R]
            query_proto_idx=idx_txt,            # [B, R]
            kv_proto_idx=paired_img_idx,        # [B, R]
            W_Q=self.W_Q_txt,
            W_K=self.W_K_txt,
            W_V=self.W_V_txt,
            out_proj=self.out_proj_txt,
            norm=self.norm_txt,
        )
        # txt_ground_features: [B, N_t, d_head]

        # ============================================================
        # Stage D: Grounding Predictions
        # ============================================================

        # Per-patch manipulation score
        img_ground_logits = self.img_ground_head(img_ground_features).squeeze(-1)
        # [B, N_p]

        # CLAAM alignment boost: low alignment = high manipulation score
        if patch_align_scores is not None:
            alpha = 0.3
            img_ground_logits = img_ground_logits + alpha * (1.0 - patch_align_scores)

        # Bounding box from attention-weighted pooling of patch grounding features
        patch_weights = F.softmax(img_ground_logits, dim=-1)  # [B, N_p]
        pooled_img = torch.bmm(
            patch_weights.unsqueeze(1),     # [B, 1, N_p]
            img_ground_features             # [B, N_p, d_head]
        ).squeeze(1)                        # [B, d_head]
        raw_bbox = self.bbox_head(pooled_img)           # [B, 4]
        gate = self.bbox_gate(pooled_img)               # [B, 1]
        bbox = raw_bbox * gate                           # gate->0 suppresses bbox for non-manip

        # ============================================================
        # Deep Text Grounding: 3 rounds of cross-attn + self-attn + FFN
        # ============================================================
        if self.use_deep_text:
            # Deepen text features after routed cross-attention provides
            # the initial cross-modal signal. Each round lets tokens:
            #   1. Re-attend to image patches (cross-attn) for finer visual cues
            #   2. Share info with neighboring tokens (self-attn) for context
            #   3. Transform through FFN for non-linear reasoning
            txt_feat = txt_ground_features  # [B, N_t, d_head]
            for i in range(self.num_txt_deep_layers):
                # Cross-attention: tokens query image patches
                residual = txt_feat
                cross_out, _ = self.txt_cross_attn_layers[i](
                    query=txt_feat,
                    key=img_ground_features,
                    value=img_ground_features,
                )
                txt_feat = self.txt_norms[i * 3](cross_out + residual)

                # Self-attention: tokens share info with neighbors
                residual = txt_feat
                self_out, _ = self.txt_self_attn_layers[i](
                    query=txt_feat, key=txt_feat, value=txt_feat,
                )
                txt_feat = self.txt_norms[i * 3 + 1](self_out + residual)

                # Feed-forward network
                residual = txt_feat
                txt_feat = self.txt_norms[i * 3 + 2](self.txt_ffn_layers[i](txt_feat) + residual)
        else:
            # PROCA Lite: skip deep text layers, classify directly from
            # routed cross-attention features. Fusion already provides
            # cross-modal signal, so deep text refinement is redundant.
            txt_feat = txt_ground_features  # [B, N_t, d_head]

        # Token skip connection (Fix B): blend routed features with direct input
        token_skip = self.token_skip_proj(token_proj)  # [B, N_t, 128]
        txt_feat = txt_feat + 0.5 * token_skip  # residual blend

        # Per-token manipulation classification
        # Concatenate CLAAM token alignment score (or zeros if not provided)
        if token_align_scores is not None:
            token_align_feat = token_align_scores.unsqueeze(-1)  # [B, N_t, 1]
        else:
            token_align_feat = torch.zeros(
                txt_feat.shape[0], txt_feat.shape[1], 1,
                device=txt_feat.device, dtype=txt_feat.dtype
            )  # [B, N_t, 1]
        txt_feat_with_align = torch.cat([txt_feat, token_align_feat], dim=-1)  # [B, N_t, d_head+1]
        token_logits = self.txt_ground_head(txt_feat_with_align)  # [B, N_t, 2]

        # ============================================================
        # Stage E: Grounding-to-Classification Feedback
        # ============================================================
        # Use deepened text features for stronger classification signal
        img_summary = img_ground_features.mean(dim=1)   # [B, d_head]
        txt_summary = txt_feat.mean(dim=1)              # [B, d_head] (deepened)
        cls_residual = self.cls_fusion(
            torch.cat([img_summary, txt_summary], dim=-1)
        )  # [B, cls_residual_dim]

        # Momentum distillation: compute momentum predictions if head exists
        momentum_token_logits = None
        if self.momentum_txt_head is not None and not self.training:
            # During eval, we don't need momentum logits
            pass
        elif self.momentum_txt_head is not None and self.training:
            with torch.no_grad():
                momentum_token_logits = self.momentum_txt_head(txt_feat_with_align.detach())

        return {
            "img_ground_logits": img_ground_logits,       # [B, N_p]
            "bbox": bbox,                                  # [B, 4]
            "bbox_gate": gate.squeeze(-1),                 # [B]
            "token_logits": token_logits,                  # [B, N_t, 2]
            "cls_residual": cls_residual,                  # [B, cls_residual_dim]
            "routing_weights_img": r_img,                  # [B, R]
            "routing_weights_txt": r_txt,                  # [B, R]
            "active_proto_idx_img": idx_img,               # [B, R]
            "active_proto_idx_txt": idx_txt,               # [B, R]
            "img_ground_features": img_ground_features,    # [B, N_p, d_head]
            "txt_ground_features": txt_ground_features,    # [B, N_t, d_head] (initial)
            "txt_deep_features": txt_feat,                 # [B, N_t, d_head] (deepened)
            "token_skip": token_skip,                      # [B, N_t, d_head] (v12: raw skip, separate channel)
            "momentum_token_logits": momentum_token_logits, # [B, N_t, 2] or None
        }


class PROCA(PROCAModule):
    """Convenience alias for PROCAModule with simplified constructor args.

    Maps user-friendly parameter names to PROCAModule's internal names:
        projection_dim -> d_proto
        num_prototypes -> num_prototypes  (same)
        d_head         -> d_head          (same)
        n_heads        -> num_attn_heads
        top_r          -> num_active_channels
    """

    def __init__(
        self,
        projection_dim: int = 256,
        num_prototypes: int = 64,
        d_head: int = 128,
        n_heads: int = 4,
        top_r: int = 8,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__(
            d_proto=projection_dim,
            num_prototypes=num_prototypes,
            d_head=d_head,
            num_active_channels=top_r,
            num_attn_heads=n_heads,
            dropout=dropout,
            **kwargs,
        )


class TokenConsistencyModule(nn.Module):
    """Detects manipulation by measuring token-token consistency.
    Manipulated tokens are inconsistent with their neighbors.

    Runs a small self-attention stack on PROCA's txt_feat [B, S, d_model=128]
    and produces a per-token consistency score. High = consistent with
    surrounding context, low = anomalous (likely manipulated).

    Added in CLAAM v4 (Change 1).
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4, n_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
                dropout=dropout, batch_first=True, norm_first=True
            ) for _ in range(n_layers)
        ])
        # Per-token consistency score: how consistent is this token with context?
        self.consistency_head = nn.Linear(d_model, 1)

    def forward(self, token_features: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            token_features: [B, S, d_model] — PROCA txt_feat (128-dim)
            attention_mask: [B, S] — 1 for real tokens, 0 for padding
        Returns:
            consistency_scores: [B, S] — high=consistent, low=anomalous
        """
        x = token_features
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = (attention_mask == 0)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=key_padding_mask)
        return self.consistency_head(x).squeeze(-1)  # [B, S]


class DualViewDisagreement(nn.Module):
    """Measures how much cross-modal processing (PROCA) changed each token.

    Compares pre-PROCA token features (256-dim from Level 1 projection) with
    post-PROCA features (128-dim from routed cross-attention + deep text).
    Tokens that change a lot during cross-modal processing are suspicious.

    Uses element-wise agreement (product) and disagreement (absolute diff)
    to capture both where pre/post views agree and where they diverge.

    Added in CLAAM v4 (Change 2).
    """

    def __init__(self, pre_dim: int = 256, post_dim: int = 128,
                 output_dim: int = 8):
        super().__init__()
        self.pre_proj = nn.Linear(pre_dim, 64)
        self.post_proj = nn.Linear(post_dim, 64)
        self.output_proj = nn.Linear(128, output_dim)

    def forward(self, pre_features: torch.Tensor,
                post_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pre_features: [B, S, 256] — token_proj BEFORE PROCA
            post_features: [B, S, 128] — txt_feat AFTER PROCA
        Returns:
            disagreement: [B, S, output_dim]
        """
        pre = self.pre_proj(pre_features)    # [B, S, 64]
        post = self.post_proj(post_features)  # [B, S, 64]
        agreement = pre * post                # element-wise: where they agree
        disagreement = (pre - post).abs()     # where they disagree
        combined = torch.cat([agreement, disagreement], dim=-1)  # [B, S, 128]
        return self.output_proj(combined)     # [B, S, output_dim]


class PROCAConfig:
    """Configuration for PROCA module. Separate from main config for modularity."""

    def __init__(
        self,
        d_proto: int = 256,
        num_prototypes: int = 64,
        d_head: int = 128,
        num_active_channels: int = 8,
        num_attn_heads: int = 4,
        grounding_hidden_dim: int = 128,
        cls_residual_dim: int = 256,
        bbox_hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        self.d_proto = d_proto
        self.num_prototypes = num_prototypes
        self.d_head = d_head
        self.num_active_channels = num_active_channels
        self.num_attn_heads = num_attn_heads
        self.grounding_hidden_dim = grounding_hidden_dim
        self.cls_residual_dim = cls_residual_dim
        self.bbox_hidden_dim = bbox_hidden_dim
        self.dropout = dropout


def build_proca(cfg: Optional[PROCAConfig] = None) -> PROCAModule:
    """Factory function to build PROCA module from config."""
    if cfg is None:
        cfg = PROCAConfig()
    return PROCAModule(
        d_proto=cfg.d_proto,
        num_prototypes=cfg.num_prototypes,
        d_head=cfg.d_head,
        num_active_channels=cfg.num_active_channels,
        num_attn_heads=cfg.num_attn_heads,
        grounding_hidden_dim=cfg.grounding_hidden_dim,
        cls_residual_dim=cfg.cls_residual_dim,
        bbox_hidden_dim=cfg.bbox_hidden_dim,
        dropout=cfg.dropout,
    )


def count_proca_parameters(module: PROCAModule) -> Dict[str, int]:
    """Count parameters in PROCA module by component."""
    counts = {
        "gate_temperature": 0,
        "img_cross_attn_proj": 0,
        "txt_cross_attn_proj": 0,
        "out_proj_and_norm": 0,
        "img_grounding_head": 0,
        "txt_grounding_head": 0,
        "bbox_head": 0,
        "cls_fusion": 0,
        "total": 0,
    }

    for name, param in module.named_parameters():
        n = param.numel()
        counts["total"] += n
        if "gate_temperature" in name:
            counts["gate_temperature"] += n
        elif "W_Q_img" in name or "W_K_img" in name or "W_V_img" in name:
            counts["img_cross_attn_proj"] += n
        elif "W_Q_txt" in name or "W_K_txt" in name or "W_V_txt" in name:
            counts["txt_cross_attn_proj"] += n
        elif "out_proj" in name or "norm_" in name:
            counts["out_proj_and_norm"] += n
        elif "img_ground" in name:
            counts["img_grounding_head"] += n
        elif "txt_ground" in name:
            counts["txt_grounding_head"] += n
        elif "bbox" in name:
            counts["bbox_head"] += n
        elif "cls_fusion" in name:
            counts["cls_fusion"] += n

    return counts


# ============================================================================
# Standalone test
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("PROCA: Prototype-Routed Cross-Modal Attention")
    print("=" * 70)

    # Build module with default config
    proca = build_proca()

    # Count parameters
    param_counts = count_proca_parameters(proca)
    print("\nParameter counts:")
    for k, v in param_counts.items():
        print(f"  {k:30s}: {v:>8,d}")

    # Test forward pass with dummy data
    B = 4
    N_p = 196    # 14x14 patches
    N_t = 77     # CLIP max text length
    K = 64       # prototypes per modality
    d = 256      # projection dim

    patch_proj = torch.randn(B, N_p, d)
    token_proj = torch.randn(B, N_t, d)
    img_prototypes = torch.randn(K, d)
    txt_prototypes = torch.randn(K, d)
    img_attn = F.softmax(torch.randn(B, K), dim=-1)
    txt_attn = F.softmax(torch.randn(B, K), dim=-1)
    delta_C = torch.randn(B, K, K) * 0.1  # small anomalies

    print(f"\nInput shapes:")
    print(f"  patch_proj:     {list(patch_proj.shape)}")
    print(f"  token_proj:     {list(token_proj.shape)}")
    print(f"  img_prototypes: {list(img_prototypes.shape)}")
    print(f"  txt_prototypes: {list(txt_prototypes.shape)}")
    print(f"  img_attn:       {list(img_attn.shape)}")
    print(f"  txt_attn:       {list(txt_attn.shape)}")
    print(f"  delta_C:        {list(delta_C.shape)}")

    with torch.no_grad():
        output = proca(
            patch_proj=patch_proj,
            token_proj=token_proj,
            img_prototypes=img_prototypes,
            txt_prototypes=txt_prototypes,
            img_attn=img_attn,
            txt_attn=txt_attn,
            delta_C=delta_C,
        )

    print(f"\nOutput shapes:")
    for k, v in output.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k:30s}: {list(v.shape)}")

    # Test backward pass
    print("\nTesting backward pass...")
    proca.train()
    output = proca(
        patch_proj=patch_proj,
        token_proj=token_proj,
        img_prototypes=img_prototypes,
        txt_prototypes=txt_prototypes,
        img_attn=img_attn,
        txt_attn=txt_attn,
        delta_C=delta_C,
    )
    loss = (
        output["img_ground_logits"].mean()
        + output["bbox"].mean()
        + output["token_logits"].mean()
        + output["cls_residual"].mean()
    )
    loss.backward()
    print("  Backward pass successful!")

    # Check gradient flow
    has_grad = sum(1 for p in proca.parameters() if p.grad is not None)
    total_p = sum(1 for p in proca.parameters())
    print(f"  Parameters with gradients: {has_grad}/{total_p}")

    print("\n" + "=" * 70)
    print("PROCA module test PASSED")
    print("=" * 70)
