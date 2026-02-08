# MultiFrame-LPR: Multi-Frame License Plate Recognition

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **State-of-the-art multi-frame OCR system for low-resolution license plate recognition**
>
> Achieved **77.90% validation accuracy** on ICPR 2026 Challenge using ResTranOCR (ResNet34 + Transformer + STN)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Model Architecture](#model-architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Quick Start](#quick-start)
- [Training](#training)
- [Evaluation & Testing](#evaluation--testing)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Performance](#performance)
- [Citation](#citation)

---

## 🎯 Overview

MultiFrame-LPR is a deep learning system designed for the **ICPR 2026 Challenge on Low-Resolution License Plate Recognition**. It processes **5 consecutive frames** per track to achieve robust character recognition even in challenging conditions.

### Key Achievements

- ✅ **77.90% validation accuracy** (best configuration)
- ✅ Multi-frame fusion with learned attention
- ✅ Spatial alignment via STN (Spatial Transformer Network)
- ✅ Transformer-based sequence modeling
- ✅ End-to-end trainable with CTC loss

---

## ✨ Features

### Core Features

- **Multi-Frame Processing**: Leverages temporal information from 5 frames
- **Spatial Alignment**: STN automatically corrects rotation, scale, and perspective
- **Attention Fusion**: Learns to weight frames by quality
- **Transformer Encoder**: Captures character dependencies
- **CTC Decoding**: No character-level alignment needed

### Technical Features

- Mixed precision training (AMP)
- Data augmentation pipeline
- Synthetic LR generation from HR images
- Scenario-B aware validation splitting
- Comprehensive logging and checkpointing

---

## 🏗️ Model Architecture

**ResTranOCR Pipeline**:

```
5 Frames → STN → ResNet-34 → Attention Fusion → Transformer → CTC Head → Text
```

### Components

1. **STN (Spatial Transformer Network)**: Geometric alignment
2. **ResNet-34**: Visual feature extraction (modified strides for OCR)
3. **AttentionFusion**: Multi-frame fusion with learned weights
4. **Transformer**: 3-layer encoder with 8 attention heads
5. **CTC Head**: Character classification with blank token

**Total Parameters**: 31,077,676 (~31M)

> 📖 **Detailed Architecture Explanation**: See [explain_model.md](explain_model.md) for comprehensive documentation

---

## 📦 Requirements

### System Requirements

- **OS**: Windows, Linux, or macOS
- **GPU**: NVIDIA GPU with CUDA support (recommended)
  - Minimum: 4GB VRAM
  - Recommended: 6GB+ VRAM (GTX 1660 Ti or better)
- **RAM**: 16GB+ recommended
- **Storage**: 10GB+ free space

### Software Requirements

- **Python**: 3.11.x (strictly required by pyproject.toml)
- **CUDA**: 11.8 or 12.x (for GPU acceleration)
- **Package Manager**: `uv` (recommended) or `pip`

---

## 🚀 Installation

### Option 1: Using UV Package Manager (Recommended)

UV is a fast, modern Python package manager.

#### Step 1: Install UV

**Windows (PowerShell)**:
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Linux/macOS**:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

#### Step 2: Clone Repository

```bash
git clone https://github.com/yourusername/MultiFrame-LPR.git
cd MultiFrame-LPR
```

#### Step 3: Install Dependencies

```bash
# Create virtual environment and install dependencies
uv sync

# Activate virtual environment
# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate
```

---

### Option 2: Using Pip

#### Step 1: Clone Repository

```bash
git clone https://github.com/yourusername/MultiFrame-LPR.git
cd MultiFrame-LPR
```

#### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate
```

#### Step 3: Install PyTorch

**CUDA 12.8** (NVIDIA GPU):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

**CUDA 11.8** (older NVIDIA GPU):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**CPU Only** (no GPU):
```bash
pip install torch torchvision
```

#### Step 4: Install Other Dependencies

```bash
pip install albumentations opencv-python tqdm numpy matplotlib pandas seaborn pillow
```

---

### ✅ Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"
```

Expected output:
```
PyTorch: 2.10.0+cu128
CUDA Available: True
```

Run quick tests:
```bash
# Run model sanity tests
python -X utf8 test/quick_test.py

# Run dataset tests
python -X utf8 test/test_dataset.py
```

---

## 📁 Dataset Preparation

### Dataset Structure

Organize your data following this structure:

```
data/
├── train/
│   ├── Scenario-A/
│   │   ├── Brazilian/
│   │   │   └── track_00001/
│   │   │       ├── lr-001.png
│   │   │       ├── lr-002.png
│   │   │       ├── lr-003.png
│   │   │       ├── lr-004.png
│   │   │       ├── lr-005.png
│   │   │       ├── hr-001.png  (optional, for synthetic LR)
│   │   │       ├── hr-002.png
│   │   │       ├── hr-003.png
│   │   │       ├── hr-004.png
│   │   │       ├── hr-005.png
│   │   │       └── annotations.json
│   │   └── Mercosur/
│   │       └── track_00002/
│   │           └── ...
│   └── Scenario-B/
│       ├── Brazilian/
│       └── Mercosur/
└── public_test/  (optional, for testing)
    └── track_xxxxx/
        ├── lr-001.png
        ├── lr-002.png
        ├── lr-003.png
        ├── lr-004.png
        └── lr-005.png
```

### Annotations Format

Each `annotations.json` file should contain:

```json
{
  "plate_text": "ABC1234",
  "plate_layout": "Brazilian",
  "corners": {}
}
```

### Character Set

**Supported characters**: `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ` (36 characters)

---

## 🏃 Quick Start

### 1. Train with Default Settings

```bash
python train.py
```

This will:
- Use default configuration from `configs/config.py`
- Train ResTranOCR with STN
- Create train/val split (90/10)
- Save best model to `results/restran_best.pth`
- Generate submission file

### 2. Train with Custom Settings

```bash
python train.py \
  --epochs 50 \
  --batch-size 32 \
  --lr 0.001 \
  --transformer-layers 6 \
  -n my_experiment
```

### 3. Submission Mode (Full Training)

```bash
python train.py --submission-mode -n final_submission
```

This will:
- Train on **entire dataset** (no validation split)
- Generate predictions for test data
- Save to `results/submission_final_submission_final.txt`

---

## 🎓 Training

### Basic Training

```bash
python train.py
```

**Output**:
- Checkpoints: `results/restran_best.pth`
- Submission: `results/submission_restran.txt`
- Logs: Console output

### Advanced Training Options

#### Custom Hyperparameters

```bash
python train.py \
  --epochs 50 \
  --batch-size 64 \
  --lr 5e-4 \
  --transformer-heads 8 \
  --transformer-layers 3 \
  --num-workers 10 \
  --seed 42
```

#### Augmentation Levels

**Full augmentation** (default, recommended):
```bash
python train.py --aug-level full
```

**Light augmentation** (faster, less aggressive):
```bash
python train.py --aug-level light
```

#### Custom Output Directory

```bash
python train.py --output-dir experiments/exp_001
```

### Training Configuration

Default hyperparameters in `configs/config.py`:

```python
BATCH_SIZE = 64
LEARNING_RATE = 5e-4
EPOCHS = 30
TRANSFORMER_HEADS = 8
TRANSFORMER_LAYERS = 3
TRANSFORMER_FF_DIM = 2048
GRAD_CLIP = 5.0
```

**CLI arguments override config values.**

### Monitoring Training

Training progress shows:
- Epoch number and progress bar
- Training loss
- Validation loss and accuracy
- Learning rate
- Best model checkpoints

Example output:
```
Epoch 1/30: 100%|██████████| 313/313 [02:15<00:00, 2.31it/s]
Train Loss: 2.3456 | Val Loss: 1.9876 | Val Acc: 45.23% | LR: 5.00e-04
  ⭐ Saved Best Model: results/restran_best.pth (45.23%)

Epoch 2/30: 100%|██████████| 313/313 [02:14<00:00, 2.33it/s]
Train Loss: 1.8765 | Val Loss: 1.6543 | Val Acc: 52.10% | LR: 4.50e-04
  ⭐ Saved Best Model: results/restran_best.pth (52.10%)
```

---

## 🧪 Evaluation & Testing

### Test Trained Model

```bash
python test/test_model.py \
  --checkpoint results/restran_best.pth \
  --data-root data/public_test \
  --output-file predictions.txt \
  --batch-size 32
```

**With visualizations**:
```bash
python test/test_model.py \
  --checkpoint results/restran_best.pth \
  --data-root data/public_test \
  --output-file predictions.txt \
  --visualize
```

This generates:
- Confidence distribution histogram
- Confidence statistics
- Prediction length distribution

### Evaluate Predictions

Compare predictions against ground truth:

```bash
python test/evaluate.py \
  --predictions predictions.txt \
  --ground-truth data/train \
  --output-errors errors.csv \
  --verbose
```

**Output metrics**:
- Exact match accuracy
- Character-level accuracy
- Average edit distance
- Confidence scores (correct vs wrong)
- Error analysis (top mistakes)

### Quick Sanity Tests

```bash
# Test model initialization and forward pass
python -X utf8 test/quick_test.py

# Test dataset loading
python -X utf8 test/test_dataset.py
```

---

## 📂 Project Structure

```
MultiFrame-LPR/
├── configs/
│   ├── config.py          # Configuration dataclass
│   └── __init__.py
├── src/
│   ├── data/
│   │   ├── dataset.py     # MultiFrameDataset
│   │   ├── transforms.py  # Augmentation pipelines
│   │   └── __init__.py
│   ├── models/
│   │   ├── components.py  # STN, Fusion, ResNet, PositionalEncoding
│   │   ├── restran.py     # ResTranOCR model
│   │   └── __init__.py
│   ├── training/
│   │   ├── trainer.py     # Trainer class
│   │   └── __init__.py
│   ├── utils/
│   │   ├── common.py      # seed_everything
│   │   ├── postprocess.py # CTC decoding
│   │   └── __init__.py
│   └── __init__.py
├── test/
│   ├── test_model.py      # Model testing script
│   ├── evaluate.py        # Prediction evaluation
│   ├── quick_test.py      # Sanity tests
│   └── test_dataset.py    # Dataset tests
├── data/
│   ├── train/             # Training data
│   ├── public_test/       # Test data
│   └── val_tracks.json    # Validation split
├── results/               # Output directory
│   ├── *_best.pth         # Model checkpoints
│   └── submission_*.txt   # Submission files
├── train.py               # Main training script
├── run_ablation.py        # Best config training
├── pyproject.toml         # Dependencies
├── README.md              # This file
├── explain_model.md       # Architecture documentation
├── tutorial.md            # Function reference
└── TEST_RESULTS.md        # Test results
```

---

## ⚙️ Configuration

### Config File: `configs/config.py`

Key parameters:

```python
# Model
MODEL_TYPE = "restran"
USE_STN = True

# Data
DATA_ROOT = "data/train"
IMG_HEIGHT = 32
IMG_WIDTH = 128
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Training
BATCH_SIZE = 64
LEARNING_RATE = 5e-4
EPOCHS = 30
GRAD_CLIP = 5.0
SPLIT_RATIO = 0.9

# Model Architecture
TRANSFORMER_HEADS = 8
TRANSFORMER_LAYERS = 3
TRANSFORMER_FF_DIM = 2048
TRANSFORMER_DROPOUT = 0.1
```

### Modifying Configuration

**Option 1: Edit `configs/config.py`** (permanent changes)

**Option 2: Use CLI arguments** (temporary overrides)
```bash
python train.py --batch-size 32 --epochs 50 --lr 0.001
```

### Environment Variables

```bash
# Set CUDA device
export CUDA_VISIBLE_DEVICES=0

# Python encoding (for Windows)
export PYTHONIOENCODING=utf-8
```

---

## 🔧 Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory

**Error**: `RuntimeError: CUDA out of memory`

**Solutions**:
```bash
# Reduce batch size
python train.py --batch-size 32

# Reduce number of workers
python train.py --num-workers 4

# Use gradient accumulation (modify trainer.py)
```

#### 2. Unicode Encoding Error (Windows)

**Error**: `UnicodeEncodeError: 'charmap' codec can't encode character`

**Solution**:
```bash
# Use UTF-8 mode
python -X utf8 train.py

# Or set environment variable
set PYTHONIOENCODING=utf-8
python train.py
```

#### 3. No Module Named 'torch'

**Error**: `ModuleNotFoundError: No module named 'torch'`

**Solution**:
```bash
# Activate virtual environment first
# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate

# Then check if torch is installed
python -c "import torch; print(torch.__version__)"
```

#### 4. Dataset Not Found

**Error**: `ERROR: No data found.`

**Solution**:
```bash
# Check data path
ls data/train/Scenario-A/Brazilian/

# Use correct path
python train.py --data-root data/train
```

#### 5. Validation Dataset is Empty

**Issue**: Validation shows 0 samples

**Cause**: Validation tracks don't have all 5 frames

**Solution**: Check that validation tracks have complete frame sets (lr-001 to lr-005)

### Performance Issues

#### Slow Training

1. **Enable CUDNN benchmark**:
   ```python
   # In configs/config.py
   USE_CUDNN_BENCHMARK = True
   ```

2. **Increase num_workers**:
   ```bash
   python train.py --num-workers 12
   ```

3. **Use mixed precision** (enabled by default)

4. **Reduce augmentation**:
   ```bash
   python train.py --aug-level light
   ```

#### Low Accuracy

1. **Increase training epochs**:
   ```bash
   python train.py --epochs 50
   ```

2. **Adjust learning rate**:
   ```bash
   python train.py --lr 0.0005
   ```

3. **Check data quality**: Ensure annotations are correct

4. **Use full augmentation**:
   ```bash
   python train.py --aug-level full
   ```

---

## 📊 Performance

### Validation Results

| Configuration | Val Accuracy | Parameters | Training Time* |
|---------------|--------------|------------|----------------|
| CRNN (no STN) | 74.45% | ~25M | ~1.5h |
| CRNN + STN | 75.65% | ~26M | ~1.7h |
| ResTran (no STN) | 75.80% | ~30M | ~2.0h |
| **ResTran + STN** | **77.90%** ✓ | **31M** | **~2.2h** |

*On NVIDIA GTX 1650, 30 epochs, batch size 64

### Inference Speed

| Hardware | Batch Size | Throughput |
|----------|------------|------------|
| GTX 1650 | 1 | ~50-65 FPS |
| GTX 1650 | 32 | ~130-160 samples/s |
| RTX 3080 | 1 | ~120-150 FPS |
| RTX 3080 | 32 | ~400-500 samples/s |

### Memory Usage

- **Training**: ~4-6GB VRAM (batch size 64)
- **Inference**: ~2-3GB VRAM (batch size 32)
- **Model Size**: ~120MB (FP32), ~60MB (FP16)

---

## 📚 Documentation

- **Architecture Guide**: [explain_model.md](explain_model.md) - Comprehensive model explanation
- **Function Reference**: [tutorial.md](tutorial.md) - Complete API documentation
- **Test Results**: [TEST_RESULTS.md](TEST_RESULTS.md) - Testing output and results

---

## 🎯 Tips & Best Practices

### Training Tips

1. **Start with default settings** to establish baseline
2. **Monitor validation accuracy** to detect overfitting
3. **Save checkpoints frequently** in case of interruption
4. **Use full augmentation** for small datasets
5. **Experiment with learning rates** (5e-4 is good starting point)

### Data Preparation Tips

1. **Ensure consistent naming**: lr-001.png to lr-005.png
2. **Validate annotations**: Check plate_text format
3. **Balance scenarios**: Include both Scenario-A and Scenario-B
4. **Check image quality**: Avoid corrupted or empty images

### Inference Tips

1. **Use batch inference** for speed (batch size 32)
2. **Enable mixed precision** for memory efficiency
3. **Monitor confidence scores** to filter low-quality predictions
4. **Ensemble predictions** from multiple checkpoints

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **ICPR 2026 Challenge** for providing the dataset and benchmark
- **PyTorch Team** for the deep learning framework
- **Albumentations** for the augmentation library
- Research papers: STN, ResNet, Transformer, CTC

---

## 📧 Contact

For questions or issues:

- **GitHub Issues**: [Create an issue](https://github.com/yourusername/MultiFrame-LPR/issues)
- **Email**: your.email@example.com

---

## 🔗 Citation

If you use this code in your research, please cite:

```bibtex
@misc{multiframe-lpr-2026,
  title={MultiFrame-LPR: Multi-Frame License Plate Recognition with ResTranOCR},
  author={Your Name},
  year={2026},
  publisher={GitHub},
  url={https://github.com/yourusername/MultiFrame-LPR}
}
```

---

## 📈 Changelog

### Version 1.0.0 (2026-02-08)

- ✅ Initial release
- ✅ ResTranOCR model (ResNet34 + Transformer + STN)
- ✅ Multi-frame processing (5 frames)
- ✅ Attention-based fusion
- ✅ CTC loss training
- ✅ Mixed precision support
- ✅ Comprehensive documentation
- ✅ 77.90% validation accuracy

---

**Built with ❤️ for the ICPR 2026 Challenge**
