# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MultiFrame-LPR is a multi-frame OCR system for the **ICPR 2026 Challenge on Low-Resolution License Plate Recognition**. It uses **ResTranOCR** (ResNet34 + Transformer + STN), which achieved **77.90% validation accuracy** - the best performing configuration from ablation studies.

## Commands

```bash
# Install dependencies (Python 3.11, uv package manager)
uv sync

# Train with best configuration (ResTranOCR + STN)
python train.py

# Custom hyperparameters
python train.py --epochs 50 --batch-size 32 --lr 0.001 --transformer-layers 6

# Submission mode (train on full dataset, generate test predictions)
python train.py --submission-mode -n my_submission

# Run best configuration with detailed logging
python run_ablation.py
```

CLI arguments override defaults from `configs/config.py`. Key flags: `-n` (experiment name), `--aug-level full|light`, `--submission-mode`, `--output-dir`, `--transformer-heads`, `--transformer-layers`.

## Architecture

### Data Pipeline
- **Dataset** (`src/data/dataset.py`): `MultiFrameDataset` loads 5-frame sequences per track. Each track has `lr-001.png` to `lr-005.png` plus `annotations.json`. Supports real LR and synthetic LR (degraded from HR images). Implements scenario-B aware validation splitting, saving splits to `data/val_tracks.json`.
- **Transforms** (`src/data/transforms.py`): Albumentations pipelines. "full" augmentation includes affine, perspective, color jitter, coarse dropout. "light" is resize+normalize only.
- **Collate**: Custom `MultiFrameDataset.collate_fn` handles variable-length label sequences with padding.

### Model Architecture (`src/models/`)
**ResTranOCR** (`restran.py`): **5 frames → STN → ResNet34 → AttentionFusion → Transformer → CTC head**

- Modified ResNet-34 (adjusted strides to preserve width)
- Transformer encoder with positional encoding (3 layers, 8 heads)
- STN always enabled (best performing configuration)

### Shared Components (`src/models/components.py`)
- **STN (Spatial Transformer Network)**: Learns affine alignment per frame. Always enabled (improves accuracy by 2.1%).
- **AttentionFusion**: Channel-wise softmax attention to fuse 5 frames into one feature map.
- **ResNetFeatureExtractor**: ResNet-34 with stride modifications in layers 3-4 to keep sequence length.
- **PositionalEncoding**: Sinusoidal positional encoding for Transformer.

### Training (`src/training/trainer.py`)
- Mixed precision (torch.amp), AdamW + OneCycleLR, gradient clipping (5.0)
- CTC loss with blank token at index 0
- Saves best checkpoint as `{experiment_name}_best.pth` in output dir
- `predict_test()` generates submission files: `track_id,predicted_text;confidence`

### CTC Decoding (`src/utils/postprocess.py`)
Greedy decoding: argmax → collapse repeats → remove blanks → compute confidence scores.

## Key Conventions

- **Config system**: Single `Config` dataclass in `configs/config.py`. All hyperparameters live here. Character set is fixed alphanumeric (0-9, A-Z) with blank at index 0.
- **Model fixed**: Only ResTranOCR with STN is implemented (best performing: 77.90% val acc). No model selection needed.
- **Frame count**: Hardcoded to 5 frames throughout (AttentionFusion, dataset loading).
- **Image size**: Fixed 32×128 (H×W) set in config.
- **Multi-frame tensor shape**: `(batch, 5, C, H, W)` — model flattens frames for backbone processing then reshapes for fusion.
- **Outputs**: Checkpoints and submissions go to `results/` (configurable via `--output-dir`).
