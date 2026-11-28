"""
HiProNet Dataset — DGM4 Data Loader
====================================

Loads DGM4 image-text pairs with all annotations for 4-task training:
  - Binary labels (real/fake)
  - Multi-label manipulation type (4 types, multi-hot)
  - Bounding box (for image grounding, normalized to [0,1])
  - Token-level labels (for text grounding, with -100 padding)

Handles CLIP preprocessing (image transforms + tokenization).
"""

import json
import os
import random
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

from hipronet.config import HiProNetConfig, get_default_config
from hipronet.losses import (
    DGM4_CLASS_TO_MULTILABEL,
    has_image_manipulation,
    has_text_manipulation,
    is_original,
)


# ============================================================================
# DGM4 Manipulation Type Decomposition
# ============================================================================

# For prototype extraction (Stage 2), we need to know which "group" a sample
# belongs to for EACH modality independently.
#
# Image groups (4):
#   0: orig           — image is untouched (orig samples)
#   1: face_swap      — image has face swap
#   2: face_attribute — image has face attribute edit
#   3: text_manip_img_intact — image is untouched but text is manipulated
#       (text_swap or text_attribute only samples)
#
# Text groups (4):
#   0: orig           — text is untouched (orig samples)
#   1: text_swap      — text has entity swap
#   2: text_attribute — text has attribute edit
#   3: img_manip_txt_intact — text is untouched but image is manipulated
#       (face_swap or face_attribute only samples)

def get_image_group(fake_cls: str) -> int:
    """Determine which image prototype group this sample belongs to."""
    if fake_cls == "orig":
        return 0
    elif "face_swap" in fake_cls:
        return 1
    elif "face_attribute" in fake_cls:
        return 2
    elif fake_cls in ("text_swap", "text_attribute"):
        # Text-only manipulation: image is untouched (group 3)
        return 3
    else:
        return 0  # fallback

def get_text_group(fake_cls: str) -> int:
    """Determine which text prototype group this sample belongs to."""
    if fake_cls == "orig":
        return 0
    elif "text_swap" in fake_cls:
        return 1
    elif "text_attribute" in fake_cls:
        return 2
    elif fake_cls in ("face_swap", "face_attribute"):
        # Image-only manipulation: text is untouched (group 3)
        return 3
    else:
        return 0  # fallback


# ============================================================================
# DGM4 Dataset
# ============================================================================

class DGM4Dataset(Dataset):
    """DGM4 dataset for HiProNet training and evaluation.

    Each sample provides:
      - image: PIL Image (to be transformed by CLIP preprocessing)
      - text: raw string (to be tokenized by CLIP tokenizer)
      - binary_label: 0 (orig) or 1 (manipulated)
      - mlc_label: [4] multi-hot float tensor
      - bbox: [4] normalized bounding box (cx,cy,w,h in [0,1]), or zeros
      - has_image_manip: boolean
      - has_text_manip: boolean
      - is_orig: boolean
      - token_labels: [max_text_len] — 0/1 for original/manipulated, -100 for padding
      - image_group: int (for prototype extraction)
      - text_group: int (for prototype extraction)
    """

    def __init__(self, split: str, cfg: HiProNetConfig,
                 image_transform=None, tokenizer=None,
                 max_samples: Optional[int] = None):
        """
        Args:
            split: "train", "val", or "test"
            cfg: HiProNet configuration
            image_transform: CLIP image preprocessing (resize, normalize, etc.)
            tokenizer: CLIP tokenizer
            max_samples: limit dataset size (for debugging)
        """
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.image_transform = image_transform
        self.tokenizer = tokenizer
        self.max_text_len = cfg.clip.max_text_len

        # Load metadata
        metadata_path = os.path.join(cfg.training.metadata_dir, f"{split}.json")
        with open(metadata_path, "r") as f:
            self.data = json.load(f)

        if max_samples is not None:
            self.data = self.data[:max_samples]

        # Data root for resolving image paths
        # DGM4 image paths are like "DGM4/manipulation/infoswap/..." or "DGM4/origin/..."
        # We need the parent of the DGM4 directory
        self.data_root = os.path.dirname(cfg.training.data_root)

        print(f"DGM4Dataset [{split}]: {len(self.data)} samples loaded")

    def __len__(self) -> int:
        return len(self.data)

    def _normalize_bbox(self, bbox: List[int], image_w: int, image_h: int
                        ) -> torch.Tensor:
        """Normalize bbox from pixel xyxy to cxcywh [0, 1] range.

        DGM4 stores raw [x1, y1, x2, y2] pixel coords. We convert to
        normalized [cx, cy, w, h] format to match model output convention.

        Args:
            bbox: [x1, y1, x2, y2] in pixel coordinates
            image_w, image_h: original image dimensions

        Returns:
            [4] tensor with normalized cxcywh coordinates
        """
        if len(bbox) == 0:
            return torch.zeros(4, dtype=torch.float32)

        x1, y1, x2, y2 = bbox
        # Normalize to [0, 1]
        x1_n = x1 / image_w
        y1_n = y1 / image_h
        x2_n = x2 / image_w
        y2_n = y2 / image_h
        # Convert xyxy -> cxcywh
        cx = (x1_n + x2_n) / 2.0
        cy = (y1_n + y2_n) / 2.0
        w = x2_n - x1_n
        h = y2_n - y1_n
        return torch.tensor([cx, cy, w, h], dtype=torch.float32).clamp(0, 1)

    def _create_token_labels(self, text: str, fake_text_pos: List[int]
                             ) -> torch.Tensor:
        """Create per-token manipulation labels aligned with CLIP tokenization.

        DGM4 provides `fake_text_pos` as word-level indices (space-split).
        We need to map these to CLIP BPE token indices.

        Strategy: tokenize each word separately, track which BPE tokens
        correspond to manipulated words, then pad/truncate to max_text_len.

        Args:
            text: raw text string
            fake_text_pos: list of word indices that are manipulated

        Returns:
            [max_text_len] tensor: 0=original, 1=manipulated, -100=padding
        """
        words = text.split()
        fake_set = set(fake_text_pos)

        if self.tokenizer is None:
            # Fallback: word-level labels (padded)
            labels = torch.full((self.max_text_len,), -100, dtype=torch.long)
            # BOS token (position 0) is always original
            labels[0] = 0
            for i, word in enumerate(words):
                pos = i + 1  # offset by 1 for BOS/CLS token
                if pos < self.max_text_len - 1:  # leave room for EOS
                    labels[pos] = 1 if i in fake_set else 0
            # EOS token
            eos_pos = min(len(words) + 1, self.max_text_len - 1)
            if eos_pos < self.max_text_len:
                labels[eos_pos] = 0
            return labels

        # With tokenizer: map word-level positions to BPE positions
        # Tokenize each word to know how many BPE tokens it produces
        labels = torch.full((self.max_text_len,), -100, dtype=torch.long)
        labels[0] = 0  # BOS/SOS token is always original

        bpe_pos = 1  # start after BOS
        for word_idx, word in enumerate(words):
            # Tokenize single word (without special tokens)
            word_tokens = self.tokenizer.encode(word)
            # Remove BOS/EOS if tokenizer adds them
            if hasattr(self.tokenizer, 'bos_token_id'):
                word_tokens = [t for t in word_tokens
                               if t not in (self.tokenizer.bos_token_id,
                                            self.tokenizer.eos_token_id)]

            is_manip = word_idx in fake_set
            for _ in word_tokens:
                if bpe_pos < self.max_text_len - 1:
                    labels[bpe_pos] = 1 if is_manip else 0
                    bpe_pos += 1

        # EOS token
        if bpe_pos < self.max_text_len:
            labels[bpe_pos] = 0

        return labels

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.data[idx]

        fake_cls = sample["fake_cls"]
        text = sample["text"]
        image_path = os.path.join(self.data_root, sample["image"])

        # ---- Load and transform image ----
        try:
            image = Image.open(image_path).convert("RGB")
            image_w, image_h = image.size
        except (FileNotFoundError, OSError):
            # Placeholder for missing images (shouldn't happen in production)
            image = Image.new("RGB", (224, 224), (128, 128, 128))
            image_w, image_h = 224, 224

        if self.image_transform is not None:
            image_tensor = self.image_transform(image)
        else:
            # Fallback: simple resize and normalize
            image_tensor = torch.randn(3, 224, 224)  # placeholder

        # ---- Tokenize text ----
        if self.tokenizer is not None:
            text_ids = self.tokenizer(text)
            if isinstance(text_ids, torch.Tensor):
                text_ids = text_ids.squeeze(0)  # [seq_len]
            elif isinstance(text_ids, list):
                text_ids = torch.tensor(text_ids, dtype=torch.long)
            # Pad/truncate to max_text_len
            if len(text_ids) > self.max_text_len:
                text_ids = text_ids[:self.max_text_len]
            else:
                pad_len = self.max_text_len - len(text_ids)
                text_ids = torch.cat([text_ids, torch.zeros(pad_len, dtype=torch.long)])
            attention_mask = (text_ids != 0).long()
        else:
            text_ids = torch.zeros(self.max_text_len, dtype=torch.long)
            attention_mask = torch.ones(self.max_text_len, dtype=torch.long)

        # ---- Labels ----
        binary_label = 0 if fake_cls == "orig" else 1
        mlc_label = torch.tensor(DGM4_CLASS_TO_MULTILABEL[fake_cls], dtype=torch.float32)

        bbox = self._normalize_bbox(
            sample.get("fake_image_box", []), image_w, image_h
        )

        token_labels = self._create_token_labels(
            text, sample.get("fake_text_pos", [])
        )

        return {
            "image": image_tensor,
            "text_ids": text_ids,
            "attention_mask": attention_mask,
            "binary_label": torch.tensor(binary_label, dtype=torch.long),
            "mlc_label": mlc_label,
            "bbox": bbox,
            "has_image_manip": torch.tensor(
                has_image_manipulation(fake_cls), dtype=torch.float32
            ),
            "has_text_manip": torch.tensor(
                has_text_manipulation(fake_cls), dtype=torch.float32
            ),
            "is_orig": torch.tensor(is_original(fake_cls), dtype=torch.float32),
            "token_labels": token_labels,
            "image_group": torch.tensor(get_image_group(fake_cls), dtype=torch.long),
            "text_group": torch.tensor(get_text_group(fake_cls), dtype=torch.long),
            # Metadata (for logging, not used in loss)
            "fake_cls": fake_cls,
            "sample_id": sample.get("id", idx),
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Custom collate that handles mixed tensor/non-tensor fields."""
    collated = {}
    tensor_keys = [
        "image", "text_ids", "attention_mask", "binary_label", "mlc_label",
        "bbox", "has_image_manip", "has_text_manip", "is_orig",
        "token_labels", "image_group", "text_group",
    ]
    for key in tensor_keys:
        collated[key] = torch.stack([b[key] for b in batch])

    # Non-tensor metadata
    collated["fake_cls"] = [b["fake_cls"] for b in batch]
    collated["sample_id"] = [b["sample_id"] for b in batch]

    return collated


def build_dataloaders(cfg: HiProNetConfig, image_transform=None, tokenizer=None
                      ) -> Dict[str, DataLoader]:
    """Build train/val/test data loaders."""
    loaders = {}
    for split in ["train", "val", "test"]:
        dataset = DGM4Dataset(
            split=split,
            cfg=cfg,
            image_transform=image_transform,
            tokenizer=tokenizer,
        )
        shuffle = (split == "train")
        batch_size = cfg.training.batch_size
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=cfg.training.num_workers,
            pin_memory=cfg.training.pin_memory,
            collate_fn=collate_fn,
            drop_last=(split == "train"),
        )
    return loaders


# ============================================================================
# Dataset Statistics (for weighted sampling or loss weighting)
# ============================================================================

def compute_class_weights(dataset: DGM4Dataset) -> Dict[str, torch.Tensor]:
    """Compute inverse-frequency class weights for imbalanced classes."""
    from collections import Counter

    # Binary
    binary_counts = Counter()
    mlc_counts = torch.zeros(4)
    for sample in dataset.data:
        cls = sample["fake_cls"]
        binary_counts[0 if cls == "orig" else 1] += 1
        label = torch.tensor(DGM4_CLASS_TO_MULTILABEL[cls], dtype=torch.float32)
        mlc_counts += label

    total = len(dataset.data)

    # Binary weights: inverse frequency
    binary_weights = torch.tensor([
        total / (2 * binary_counts[0]),
        total / (2 * binary_counts[1]),
    ], dtype=torch.float32)

    # MLC weights: inverse frequency per type
    mlc_weights = total / (2 * mlc_counts.clamp(min=1))

    return {
        "binary_weights": binary_weights,
        "mlc_weights": mlc_weights,
    }


# ============================================================================
# Quick Test
# ============================================================================

if __name__ == "__main__":
    cfg = get_default_config()

    # Test with first 10 samples (no image loading or tokenization)
    dataset = DGM4Dataset("train", cfg, max_samples=10)

    print(f"\nDataset size: {len(dataset)}")

    sample = dataset[0]
    print(f"\nSample 0:")
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
        else:
            print(f"  {k}: {v}")

    # Test collate
    batch = [dataset[i] for i in range(min(4, len(dataset)))]
    collated = collate_fn(batch)
    print(f"\nCollated batch:")
    for k, v in collated.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={v.shape}")
        else:
            print(f"  {k}: {type(v).__name__} of length {len(v)}")

    # Test group assignment
    print("\nGroup assignment test:")
    test_classes = [
        "orig", "face_swap", "face_attribute",
        "text_swap", "text_attribute",
        "face_swap&text_swap", "face_swap&text_attribute",
        "face_attribute&text_swap", "face_attribute&text_attribute",
    ]
    for cls in test_classes:
        ig = get_image_group(cls)
        tg = get_text_group(cls)
        print(f"  {cls:40s} -> img_group={ig}, txt_group={tg}")
