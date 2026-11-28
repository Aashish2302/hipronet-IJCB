# HiProNet: Hierarchical Prototype-Routed Reasoning for Multi-Modal Media Manipulation Detection and Grounding

Official PyTorch implementation of **HiProNet** (IJCB 2026).

**Aashish Negi, Hardik Sharma, Sachin Chaudhary, Praful Hambarde, Amit Shukla**
IIT Mandi · UPES Dehradun · Reagvis Labs

HiProNet detects and grounds multi-modal media manipulation (DGM4): it decides whether an image–caption pair is
authentic, classifies the manipulation type, localizes the manipulated image region, and marks the manipulated
caption tokens. It adapts CLIP ViT-L/14 with LoRA (32M trainable parameters) and uses no external language models.

- **Two-level prototype hierarchy.** Level 1 matches image and text features to modality-specific prototypes
  initialized with topic-decorrelated PCA. Level 2 builds a cross-modal prototype correlation matrix **C**. Its
  anomaly **ΔC**, measured against an authentic reference, drives detection.
- **PROCA (Prototype-Routed Cross-Attention).** Monolithic cross-attention is replaced by sparse, anomaly-gated
  top-R routing over K = 64 prototype channels, giving manipulation-type-specific localization.
- **CLAAM (CLIP Alignment Anomaly Maps).** A parameter-free forensic signal read from the frozen CLIP
  image–text alignment.

A detailed architecture description is in [`docs/architecture.pdf`](docs/architecture.pdf).

## Results on DGM4 (test split)

| Method | AUC | EER↓ | ACC | mAP | CF1 | OF1 | IoU<sub>m</sub> | IoU@50 | IoU@75 | P<sub>tok</sub> | R<sub>tok</sub> | F1<sub>tok</sub> |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HAMMER (CVPR'23) | 93.19 | 14.10 | 86.39 | 86.22 | 79.37 | 80.37 | 76.45 | 83.75 | 76.06 | 75.01 | 68.02 | 71.35 |
| UFAFormer (IJCV'24) | 93.81 | 13.60 | 86.80 | 87.85 | 80.31 | 81.48 | 78.33 | 85.39 | **79.20** | 73.35 | 70.73 | 72.02 |
| ASAP (CVPR'25) | 94.38 | 12.73 | 87.71 | 88.53 | 81.72 | 82.89 | 77.35 | 84.75 | 76.54 | 79.38 | 73.86 | 76.52 |
| **HiProNet (ours)** | **96.68** | **9.24** | **90.81** | **89.99** | **83.72** | **86.43** | **79.80** | **87.49** | 74.88 | **85.76** | **82.18** | **83.93** |

Component ablation (each row is a full Stage-3 retrain):

| Variant | AUC | mAP | IoU<sub>m</sub> | F1<sub>tok</sub> | Flag |
|---|---|---|---|---|---|
| **HiProNet (full)** | **96.68** | **89.99** | 79.80 | **83.93** | — |
| w/o LoRA | 90.78 | 74.66 | 58.43 | 75.60 | `A_FROZEN` |
| w/o CLAAM | 95.06 | 86.06 | 76.19 | 69.00 | `A3` |
| w/o PROCA | 94.15 | 82.82 | 80.24 | 16.10 | `A_NoPROCA` |
| w/o topic decorrelation | 96.46 | 89.81 | 79.13 | 83.14 | `A2` |

## Installation

```bash
git clone https://github.com/Aashish2302/hipronet-IJCB.git
cd hipronet-IJCB
conda create -n hipronet python=3.9 -y && conda activate hipronet
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

The CLIP ViT-L/14 backbone (`openai/clip-vit-large-patch14`) is loaded from the Hugging Face cache. Download it once
before running:

```bash
python -c "from transformers import CLIPModel, CLIPProcessor; CLIPModel.from_pretrained('openai/clip-vit-large-patch14'); CLIPProcessor.from_pretrained('openai/clip-vit-large-patch14')"
```

## Data

Download DGM4 from the [official repository](https://github.com/rshaojimmy/MultiModal-DeepFake) and place it in the
repository root:

```
hipronet-IJCB/
└── DGM4/
    ├── manipulation/
    ├── origin/
    └── metadata/
        ├── train.json
        ├── val.json
        └── test.json
```

We use the original DGM4 split (train for training, val for model selection, test for all reported numbers).
Note that the data loader substitutes a grey placeholder for a missing image, so check that every image path in
the metadata resolves before training or evaluating.

## Pretrained weights

Download the checkpoints from
**[Google Drive](https://drive.google.com/open?id=1KPzqtQURJwsuiW37fbBuE52Z6gZ_L_Sh)** and put the `checkpoints/`
folder in the repository root:

| File | Size | Needed for |
|---|---|---|
| `checkpoints/stage3_claam_v19/ep19_auc9646_acc9026_map8914_best.pt` | 2.1 GB | evaluation (final model) |
| `checkpoints/stage3_claam_v19/ema_ep19_auc9646_best.pt` | 128 MB | evaluation (EMA weights, loaded automatically) |
| `checkpoints/stage2/stage2_artifacts.pt` | 0.1 MB | evaluation and Stage-3 training (prototypes, C<sub>ref</sub>) |
| `checkpoints/stage1/best.pt` | 1.7 GB | Stage-3 training and ablations only |

## Evaluation

```bash
bash scripts/run/evaluate.sh
```

This evaluates the released model on the DGM4 test split and writes a JSON with all twelve metrics to
`results/eval/`. The `raw` entry reproduces the HiProNet row of the table above.

## Training

Training runs in three stages, all launched from the repository root on a single GPU:

```bash
bash scripts/run/stage1.sh   # LoRA-adapted CLIP + fusion warm-up        -> checkpoints/stage1/
bash scripts/run/stage2.sh   # prototype extraction and C_ref            -> checkpoints/stage2/
bash scripts/run/stage3.sh   # full HiProNet (PROCA, CLAAM, hierarchy)   -> checkpoints/stage3_claam_v19/
```

Stage 3 uses batch 32 with 8 accumulation steps (effective batch 256), up to 50 epochs with early stopping on
validation. To reproduce the ablations, run `bash scripts/run/ablations.sh`.

## Repository structure

```
hipronet/                 model, losses, data loader, evaluation metrics, CLAAM, PROCA, prototype extraction
scripts/
  train_stage1.py         Stage 1 training
  train_stage2.py         Stage 2 prototype extraction
  train_stage3.py         Stage 3 training (final model)
  evaluate.py             test-set evaluation
  ablation/               component and loss ablations, ablation-table compiler
  figures/                scripts that render the paper and supplementary figures
  run/                    launch scripts with the exact settings used in the paper
docs/architecture.pdf     detailed architecture description
```

The figure scripts read intermediate arrays produced by `scripts/figures/proca_population_extract.py` and the
evaluation runs. They write PDFs to `figures/`.

## Citation

```bibtex
@inproceedings{negi2026hipronet,
  title     = {HiProNet: Hierarchical Prototype-Routed Reasoning for Multi-Modal Media Manipulation Detection and Grounding},
  author    = {Negi, Aashish and Sharma, Hardik and Chaudhary, Sachin and Hambarde, Praful and Shukla, Amit},
  booktitle = {IEEE International Joint Conference on Biometrics (IJCB)},
  year      = {2026}
}
```

## Acknowledgements

We build on [CLIP](https://github.com/openai/CLIP) and the [DGM4 benchmark](https://github.com/rshaojimmy/MultiModal-DeepFake).

## License

This project is released under the [MIT License](LICENSE).
