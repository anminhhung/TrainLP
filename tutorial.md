# MultiFrame-LPR Tutorial: Complete Function Reference

This tutorial provides a comprehensive reference for all functions, classes, and modules in the MultiFrame-LPR project for license plate recognition.

---

## Table of Contents

1. [Configuration](#1-configuration)
2. [Data Pipeline](#2-data-pipeline)
3. [Model Architecture](#3-model-architecture)
4. [Training Pipeline](#4-training-pipeline)
5. [Utility Functions](#5-utility-functions)
6. [Main Scripts](#6-main-scripts)
7. [Testing & Evaluation](#7-testing--evaluation)

---

## 1. Configuration

### File: `configs/config.py`

#### Class: `Config`

A dataclass containing all hyperparameters and configuration settings for the training pipeline.

**Key Attributes:**
- `MODEL_TYPE`: Model architecture (fixed to "restran")
- `EXPERIMENT_NAME`: Name for tracking experiments
- `AUGMENTATION_LEVEL`: "full" or "light" augmentation
- `USE_STN`: Spatial Transformer Network enable/disable (always True)
- `DATA_ROOT`: Path to training data
- `IMG_HEIGHT`, `IMG_WIDTH`: Image dimensions (32x128)
- `CHARS`: Character set for recognition (0-9, A-Z)
- `BATCH_SIZE`: Batch size for training (default: 64)
- `LEARNING_RATE`: Initial learning rate (default: 5e-4)
- `EPOCHS`: Number of training epochs (default: 30)
- `TRANSFORMER_HEADS`: Number of attention heads (default: 8)
- `TRANSFORMER_LAYERS`: Number of transformer layers (default: 3)

**Methods:**

##### `__post_init__(self) -> None`
Computes derived attributes after initialization.
- Creates `CHAR2IDX`: Character to index mapping
- Creates `IDX2CHAR`: Index to character mapping
- Calculates `NUM_CLASSES`: Total character classes (+1 for blank)

**Example:**
```python
from configs.config import Config

config = Config()
print(f"Number of classes: {config.NUM_CLASSES}")
print(f"Character 'A' maps to index: {config.CHAR2IDX['A']}")
```

---

#### Function: `get_default_config() -> Config`

Returns a default configuration instance.

**Returns:**
- `Config`: Default configuration object

**Example:**
```python
config = get_default_config()
```

---

## 2. Data Pipeline

### File: `src/data/dataset.py`

#### Class: `MultiFrameDataset`

Dataset class for multi-frame license plate recognition with support for real and synthetic LR images.

**Key Features:**
- Loads 5 frames per track (lr-001.png to lr-005.png)
- Supports synthetic LR generation from HR images
- Implements Scenario-B aware validation splitting
- Handles both training and test data

**Constructor Parameters:**

##### `__init__(self, root_dir, mode='train', split_ratio=0.9, img_height=32, img_width=128, char2idx=None, val_split_file="data/val_tracks.json", seed=42, augmentation_level="full", is_test=False, full_train=False)`

**Args:**
- `root_dir` (str): Root directory (e.g., 'data/train')
- `mode` (str): 'train' or 'val'
- `split_ratio` (float): Train/val split ratio
- `img_height` (int): Target image height
- `img_width` (int): Target image width
- `char2idx` (Dict[str, int]): Character to index mapping
- `val_split_file` (str): Path to save/load validation track IDs
- `seed` (int): Random seed for reproducibility
- `augmentation_level` (str): 'full' or 'light' augmentation
- `is_test` (bool): If True, load test data without labels
- `full_train` (bool): If True, use all tracks for training (no validation split)

**Methods:**

##### `_load_or_create_split(self, all_tracks, split_ratio) -> Tuple[List[str], List[str]]`

Loads existing train/val split or creates a new one with Scenario-B priority.

**Args:**
- `all_tracks` (List[str]): All available track paths
- `split_ratio` (float): Train/val split ratio

**Returns:**
- Tuple of (train_tracks, val_tracks)

**Behavior:**
- If `full_train=True`, returns all tracks as training
- Loads split from file if exists and valid
- Creates new split taking validation only from Scenario-B
- Saves split to JSON file

---

##### `_index_samples(self, tracks) -> None`

Indexes all samples from selected tracks.

**Args:**
- `tracks` (List[str]): List of track directory paths

**Process:**
1. Reads annotations.json from each track
2. Extracts plate_text label
3. Creates real LR sample from lr-*.png files
4. Creates synthetic LR sample from hr-*.png files (training only)

**Data Format:**
Each sample contains:
- `paths`: List of 5 image file paths
- `label`: Ground truth text
- `is_synthetic`: Boolean flag
- `track_id`: Track identifier
- `plate_layout`: "Brazilian" or "Mercosur"

---

##### `_index_test_samples(self, tracks) -> None`

Indexes test samples without labels for inference.

**Args:**
- `tracks` (List[str]): List of track directory paths

**Creates samples with:**
- `paths`: 5 LR image paths
- `label`: Empty string
- `is_synthetic`: False
- `track_id`: Track name

---

##### `__len__(self) -> int`

Returns total number of samples in dataset.

---

##### `__getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor, int, str, str]`

Loads and processes a single sample.

**Args:**
- `idx` (int): Sample index

**Returns:**
Tuple of:
- `images` (torch.Tensor): Stacked frames (5, C, H, W)
- `target` (torch.Tensor): Encoded label indices
- `target_len` (int): Length of target sequence
- `label` (str): Original text label
- `track_id` (str): Track identifier

**Pipeline:**
1. Load 5 frames as RGB images
2. Apply degradation transform if synthetic
3. Apply train/val transform (augmentation + normalization)
4. Stack frames into tensor
5. Encode label using char2idx

**Example:**
```python
dataset = MultiFrameDataset(root_dir="data/train", mode="train", char2idx=config.CHAR2IDX)
images, target, target_len, label, track_id = dataset[0]
print(f"Images shape: {images.shape}")  # (5, 3, 32, 128)
print(f"Label: {label}")
```

---

##### `print_statistics(self) -> None`

Prints comprehensive dataset statistics.

**Displays:**
- Total samples count
- Real vs synthetic LR counts
- Plate layout distribution
- Label length statistics (min, max, average)

---

##### `@staticmethod collate_fn(batch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple, Tuple]`

Custom collate function for DataLoader to handle variable-length labels.

**Args:**
- `batch` (List[Tuple]): List of samples from `__getitem__`

**Returns:**
Tuple of:
- `images` (torch.Tensor): Batched images (B, 5, C, H, W)
- `targets` (torch.Tensor): Concatenated targets (sum of target_lens)
- `target_lengths` (torch.Tensor): Lengths for each sample (B,)
- `labels_text` (Tuple[str]): Original text labels
- `track_ids` (Tuple[str]): Track identifiers

**Example:**
```python
from torch.utils.data import DataLoader

loader = DataLoader(dataset, batch_size=32, collate_fn=MultiFrameDataset.collate_fn)
for images, targets, target_lengths, labels, track_ids in loader:
    print(f"Batch images shape: {images.shape}")
    break
```

---

### File: `src/data/transforms.py`

Augmentation pipelines using Albumentations library.

#### Function: `get_train_transforms(img_height=32, img_width=128) -> A.Compose`

Creates training augmentation pipeline with geometric and color transforms.

**Args:**
- `img_height` (int): Target height
- `img_width` (int): Target width

**Returns:**
- `A.Compose`: Albumentations transform pipeline

**Transformations:**
1. Resize to target dimensions
2. Affine (scale, translate, rotate)
3. Perspective distortion
4. Brightness/Contrast adjustment
5. Hue/Saturation/Value shifts
6. Rotation
7. Channel shuffle
8. Coarse dropout (cutout)
9. Normalize to [-1, 1]
10. Convert to tensor

**Example:**
```python
transform = get_train_transforms(32, 128)
transformed = transform(image=image)
image_tensor = transformed['image']
```

---

#### Function: `get_light_transforms(img_height=32, img_width=128) -> A.Compose`

Creates minimal training pipeline with only resize and normalize.

**Args:**
- `img_height` (int): Target height
- `img_width` (int): Target width

**Returns:**
- `A.Compose`: Transform pipeline

**Use case:** When aggressive augmentation causes overfitting or for faster training.

---

#### Function: `get_degradation_transforms() -> A.Compose`

Creates pipeline to convert HR images to synthetic LR.

**Returns:**
- `A.Compose`: Degradation pipeline

**Transformations:**
1. Blur (Gaussian or Motion)
2. Noise (Gauss or Multiplicative)
3. JPEG compression artifacts
4. Downscaling

**Purpose:** Generate synthetic low-resolution training data from high-resolution images.

---

#### Function: `get_val_transforms(img_height=32, img_width=128) -> A.Compose`

Creates validation transform pipeline (resize + normalize only).

**Args:**
- `img_height` (int): Target height
- `img_width` (int): Target width

**Returns:**
- `A.Compose`: Transform pipeline

**Note:** No augmentation is applied during validation/testing.

---

## 3. Model Architecture

### File: `src/models/components.py`

Reusable model components for multi-frame OCR.

#### Class: `STNBlock`

Spatial Transformer Network for image alignment and rectification.

**Purpose:** Learns to crop and rectify license plate images before feature extraction.

##### `__init__(self, in_channels=3)`

**Args:**
- `in_channels` (int): Number of input channels (default: 3 for RGB)

**Architecture:**
- **Localization network**: Conv layers to process input
- **Regressor**: FC layers to predict 6 affine parameters
- Initialized to identity transformation

---

##### `forward(self, x) -> torch.Tensor`

Computes affine transformation matrix for input images.

**Args:**
- `x` (torch.Tensor): Input images [Batch, C, H, W]

**Returns:**
- `theta` (torch.Tensor): Affine matrix [Batch, 2, 3]

**Example:**
```python
stn = STNBlock(in_channels=3)
theta = stn(images)  # [B, 2, 3]
grid = F.affine_grid(theta, images.size())
aligned = F.grid_sample(images, grid)
```

---

#### Class: `AttentionFusion`

Attention-based fusion module for combining multi-frame features.

**Purpose:** Learns to weight and fuse features from 5 frames based on quality.

##### `__init__(self, channels)`

**Args:**
- `channels` (int): Number of feature channels

**Architecture:**
- Small CNN to predict attention scores per frame
- Channel reduction for efficiency

---

##### `forward(self, x) -> torch.Tensor`

Fuses multi-frame features using learned attention weights.

**Args:**
- `x` (torch.Tensor): Features from all frames [Batch*Frames, C, H, W]

**Returns:**
- Fused features [Batch, C, H, W]

**Process:**
1. Reshape to [Batch, Frames, C, H, W]
2. Compute attention scores for each frame
3. Apply softmax to normalize weights
4. Weighted sum fusion

**Example:**
```python
fusion = AttentionFusion(channels=512)
# features: [B*5, 512, H, W]
fused = fusion(features)  # [B, 512, H, W]
```

---

#### Class: `ResNetFeatureExtractor`

ResNet-34 backbone customized for OCR with modified strides.

**Purpose:** Extract visual features while preserving sequence length (width).

##### `__init__(self, pretrained=False)`

**Args:**
- `pretrained` (bool): Whether to use ImageNet pretrained weights

**Architecture:**
- ResNet-34 with modified strides in layers 3 and 4
- Stride changed to (2, 1) to reduce height but preserve width
- Final adaptive pooling to collapse height to 1

---

##### `forward(self, x) -> torch.Tensor`

Extracts visual features from input images.

**Args:**
- `x` (torch.Tensor): Input images [Batch, 3, H, W]

**Returns:**
- Features [Batch, 512, 1, W']

**Downsampling:**
- Height: H → H/16 → 1 (via adaptive pooling)
- Width: W → W/2 (approximately)

---

#### Class: `PositionalEncoding`

Sinusoidal positional encoding for Transformer.

**Purpose:** Inject sequence position information into features.

##### `__init__(self, d_model, max_len=5000, dropout=0.1)`

**Args:**
- `d_model` (int): Feature dimension
- `max_len` (int): Maximum sequence length
- `dropout` (float): Dropout probability

**Implementation:** Standard sinusoidal encoding from "Attention Is All You Need".

---

##### `forward(self, x) -> torch.Tensor`

Adds positional encoding to input sequence.

**Args:**
- `x` (torch.Tensor): Input sequence [Batch, Seq_Len, Dim]

**Returns:**
- Encoded sequence [Batch, Seq_Len, Dim]

---

### File: `src/models/restran.py`

#### Class: `ResTranOCR`

Complete OCR architecture using ResNet-34 + Transformer + STN.

**Architecture Pipeline:**
```
Input (5 frames) → STN → ResNet-34 → Attention Fusion → Transformer → CTC Head
```

##### `__init__(self, num_classes, transformer_heads=8, transformer_layers=3, transformer_ff_dim=2048, dropout=0.1)`

**Args:**
- `num_classes` (int): Number of output classes (37 = 36 chars + blank)
- `transformer_heads` (int): Number of attention heads
- `transformer_layers` (int): Number of transformer encoder layers
- `transformer_ff_dim` (int): Feedforward dimension
- `dropout` (float): Dropout rate

**Components:**
1. **STN**: Spatial transformer for alignment
2. **Backbone**: ResNet-34 feature extractor
3. **Fusion**: Attention-based multi-frame fusion
4. **Transformer**: Encoder for sequence modeling
5. **Head**: Linear layer for character classification

**Example:**
```python
model = ResTranOCR(
    num_classes=37,
    transformer_heads=8,
    transformer_layers=3,
    transformer_ff_dim=2048,
    dropout=0.1
)
```

---

##### `forward(self, x) -> torch.Tensor`

Processes multi-frame input through the complete pipeline.

**Args:**
- `x` (torch.Tensor): Multi-frame input [Batch, Frames, 3, H, W]

**Returns:**
- Log-softmax predictions [Batch, Seq_Len, Num_Classes]

**Process:**
1. Flatten batch and frames: [B*F, 3, H, W]
2. STN alignment
3. Extract features per frame
4. Fuse frames using attention
5. Reshape for transformer: [B, W', C]
6. Add positional encoding
7. Transformer encoding
8. Classification head
9. Log-softmax

**Example:**
```python
images = torch.randn(8, 5, 3, 32, 128)  # Batch=8, Frames=5
predictions = model(images)  # [8, Seq_Len, 37]
```

---

## 4. Training Pipeline

### File: `src/training/trainer.py`

#### Class: `Trainer`

Encapsulates training, validation, and inference logic.

##### `__init__(self, model, train_loader, val_loader, config, idx2char)`

**Args:**
- `model` (nn.Module): The neural network model
- `train_loader` (DataLoader): Training data loader
- `val_loader` (DataLoader): Validation data loader (can be None)
- `config`: Configuration object
- `idx2char` (Dict[int, str]): Index to character mapping

**Initializes:**
- CTC loss criterion (blank=0)
- AdamW optimizer
- OneCycleLR scheduler
- Mixed precision scaler
- Best accuracy tracker

---

##### `_get_output_path(self, filename) -> str`

Gets full path for output file in configured directory.

**Args:**
- `filename` (str): Output filename

**Returns:**
- Full path in OUTPUT_DIR

---

##### `_get_exp_name(self) -> str`

Gets experiment name from config.

**Returns:**
- Experiment name string

---

##### `train_one_epoch(self) -> float`

Trains the model for one epoch.

**Returns:**
- Average training loss

**Process:**
1. Set model to training mode
2. Iterate through batches
3. Forward pass with mixed precision
4. Compute CTC loss
5. Backward pass with gradient scaling
6. Gradient clipping (max norm 5.0)
7. Optimizer step
8. Scheduler step

**Features:**
- Mixed precision training (AMP)
- Gradient clipping for stability
- Progress bar with loss and learning rate
- Handles scaler updates correctly

---

##### `validate(self) -> Tuple[Dict[str, float], List[str]]`

Runs validation and generates submission data.

**Returns:**
Tuple of:
- `metrics_dict`: Contains 'loss', 'acc'
- `submission_data`: List of formatted predictions

**Process:**
1. Set model to eval mode
2. Iterate through validation batches
3. Compute predictions and loss
4. Decode predictions using CTC
5. Calculate accuracy metrics
6. Format submission data

**Metrics Computed:**
- Validation loss
- Exact match accuracy (%)
- Per-sample predictions with confidence

---

##### `save_submission(self, submission_data) -> None`

Saves submission file with experiment name.

**Args:**
- `submission_data` (List[str]): Formatted prediction strings

**Format:** `track_id,predicted_text;confidence`

---

##### `save_model(self, path=None) -> None`

Saves model checkpoint.

**Args:**
- `path` (str, optional): Custom save path

**Default:** `{experiment_name}_best.pth` in OUTPUT_DIR

---

##### `fit(self) -> None`

Runs the complete training loop.

**Process:**
1. Print training configuration
2. For each epoch:
   - Train one epoch
   - Run validation
   - Log metrics (loss, accuracy, LR)
   - Save best model if accuracy improved
   - Save submission file
3. Print final results

**Output:**
- Progress bars for training
- Epoch metrics logging
- Best model checkpoint
- Submission files

**Example:**
```python
trainer = Trainer(model, train_loader, val_loader, config, config.IDX2CHAR)
trainer.fit()  # Train for config.EPOCHS
```

---

##### `predict(self, loader) -> List[Tuple[str, str, float]]`

Runs inference on a data loader.

**Args:**
- `loader` (DataLoader): Data loader for inference

**Returns:**
- List of (track_id, predicted_text, confidence) tuples

---

##### `predict_test(self, test_loader, output_filename="submission_final.txt") -> None`

Runs inference on test data and saves submission file.

**Args:**
- `test_loader` (DataLoader): Test data loader
- `output_filename` (str): Submission filename

**Process:**
1. Run inference on all test samples
2. Decode predictions with confidence
3. Format as submission file
4. Save to OUTPUT_DIR

---

## 5. Utility Functions

### File: `src/utils/common.py`

#### Function: `seed_everything(seed=42, benchmark=False) -> None`

Sets random seeds for reproducibility across all libraries.

**Args:**
- `seed` (int): Random seed value
- `benchmark` (bool): If True, enables CUDNN benchmark for speed

**Sets seeds for:**
- Python random
- NumPy
- PyTorch CPU
- PyTorch CUDA

**Modes:**
- `benchmark=False`: Deterministic mode (reproducible, slower)
- `benchmark=True`: Benchmark mode (faster, non-deterministic)

**Example:**
```python
seed_everything(42, benchmark=False)  # Reproducible
seed_everything(42, benchmark=True)   # Faster
```

---

### File: `src/utils/postprocess.py`

#### Function: `decode_with_confidence(preds, idx2char) -> List[Tuple[str, float]]`

CTC decodes predictions with confidence scores using greedy decoding.

**Args:**
- `preds` (torch.Tensor): Log-softmax predictions [batch_size, time_steps, num_classes]
- `idx2char` (Dict[int, str]): Index to character mapping

**Returns:**
- List of (predicted_string, confidence_score) tuples

**Algorithm:**
1. Convert log-probs to probabilities
2. Take argmax at each timestep (greedy)
3. Group consecutive identical characters
4. Remove blank tokens (index 0)
5. Compute confidence as mean of max probabilities

**Example:**
```python
predictions = model(images)  # [B, T, C]
decoded = decode_with_confidence(predictions, config.IDX2CHAR)
for text, conf in decoded:
    print(f"Predicted: '{text}' (confidence: {conf:.4f})")
```

---

## 6. Main Scripts

### File: `train.py`

Main training script with CLI interface.

#### Function: `parse_args() -> argparse.Namespace`

Parses command line arguments for training.

**Arguments:**
- `-n, --experiment-name`: Experiment name
- `--epochs`: Number of training epochs
- `--batch-size`: Batch size
- `--lr, --learning-rate`: Learning rate
- `--data-root`: Training data directory
- `--seed`: Random seed
- `--num-workers`: DataLoader workers
- `--transformer-heads`: Transformer attention heads
- `--transformer-layers`: Transformer encoder layers
- `--aug-level`: Augmentation level ("full" or "light")
- `--output-dir`: Output directory for checkpoints
- `--submission-mode`: Train on full dataset and generate test predictions

**Example:**
```bash
python train.py -n my_experiment --epochs 50 --batch-size 32 --lr 0.001
```

---

#### Function: `main()`

Main training entry point.

**Process:**
1. Parse CLI arguments
2. Initialize config with overrides
3. Set random seeds
4. Validate data paths
5. Create datasets (train/val or full train)
6. Create data loaders
7. Initialize ResTranOCR model
8. Initialize trainer
9. Run training
10. Generate test predictions (if submission mode)

**Modes:**

**Normal mode:**
```bash
python train.py
```
- Creates train/val split
- Saves best model based on validation accuracy

**Submission mode:**
```bash
python train.py --submission-mode -n submission_1
```
- Trains on full dataset (no validation split)
- Generates predictions for test data
- Saves final submission file

---

### File: `run_ablation.py`

Simplified training script for the best configuration.

#### Function: `main() -> None`

Runs training with the best performing configuration (ResTranOCR + STN).

**Configuration:**
- Model: ResTranOCR with STN
- Augmentation: Full
- Output: experiments/ directory
- Logs: experiments/restran34_with_stn.log

**Example:**
```bash
python run_ablation.py
```

**Note:** This was previously used for ablation studies. Now simplified to run only the best config (77.90% val accuracy).

---

## 7. Testing & Evaluation

### File: `test/test_model.py`

Comprehensive model testing script.

#### Function: `parse_args() -> argparse.Namespace`

Parses command line arguments for testing.

**Arguments:**
- `--checkpoint`: Path to model checkpoint (.pth)
- `--data-root`: Test data directory
- `--output-file`: Output predictions file
- `--batch-size`: Batch size for inference
- `--has-labels`: Set if test data has labels (for evaluation)
- `--visualize`: Generate visualizations
- `--num-workers`: DataLoader workers

---

#### Class: `ModelTester`

Test ResTranOCR model on test data.

##### `__init__(self, checkpoint_path, config)`

**Args:**
- `checkpoint_path` (str): Path to checkpoint file
- `config`: Configuration object

**Process:**
1. Initialize model
2. Load checkpoint
3. Set to evaluation mode
4. Print model info

---

##### `predict(self, data_loader, has_labels=False) -> Tuple[List, Dict]`

Runs inference on data loader.

**Args:**
- `data_loader` (DataLoader): Test data loader
- `has_labels` (bool): Whether data has ground truth

**Returns:**
Tuple of:
- `predictions_list`: List of (track_id, predicted_text, confidence)
- `metrics_dict`: Accuracy metrics if has_labels=True

**Metrics (if has_labels):**
- Total samples
- Correct predictions
- Accuracy (%)
- Character-level accuracy

---

##### `save_predictions(self, predictions, output_file) -> None`

Saves predictions to file in submission format.

**Format:** `track_id,predicted_text;confidence`

---

##### `print_sample_predictions(self, predictions, num_samples=10) -> None`

Prints sample predictions for inspection.

---

##### `print_metrics(self, metrics) -> None`

Prints evaluation metrics in formatted table.

---

#### Function: `visualize_predictions(predictions, output_dir="test/visualizations") -> None`

Creates visualizations of predictions.

**Args:**
- `predictions`: List of (track_id, text, confidence)
- `output_dir`: Directory to save plots

**Generates:**
1. Confidence distribution histogram
2. Confidence statistics bar chart
3. Prediction length distribution

**Requires:** matplotlib

---

#### Function: `main()`

Main testing function.

**Process:**
1. Parse arguments
2. Load checkpoint
3. Create test dataset
4. Run inference
5. Print/save results
6. Generate visualizations (optional)

**Example:**
```bash
python test/test_model.py \
  --checkpoint results/restran_best.pth \
  --data-root data/public_test \
  --output-file predictions.txt \
  --visualize
```

---

### File: `test/evaluate.py`

Evaluate predictions against ground truth.

#### Function: `parse_args() -> argparse.Namespace`

Parses command line arguments.

**Arguments:**
- `--predictions`: Path to predictions file
- `--ground-truth`: Path to ground truth directory
- `--output-errors`: Output file for error analysis
- `--verbose`: Print detailed error analysis

---

#### Function: `load_predictions(pred_file) -> Dict[str, Tuple[str, float]]`

Loads predictions from file.

**Args:**
- `pred_file` (str): Path to predictions file

**Returns:**
- Dictionary mapping track_id to (predicted_text, confidence)

**Format:** `track_id,predicted_text;confidence`

---

#### Function: `load_ground_truth(gt_dir) -> Dict[str, str]`

Loads ground truth labels from directory.

**Args:**
- `gt_dir` (str): Directory with track folders

**Returns:**
- Dictionary mapping track_id to ground_truth_text

**Searches for:** `annotations.json` in each track folder

---

#### Function: `compute_edit_distance(s1, s2) -> int`

Computes Levenshtein edit distance between two strings.

**Args:**
- `s1` (str): First string
- `s2` (str): Second string

**Returns:**
- Edit distance (int)

**Algorithm:** Dynamic programming implementation

---

#### Function: `analyze_errors(predictions, ground_truth, verbose=False) -> Tuple[Dict, List]`

Analyzes prediction errors in detail.

**Args:**
- `predictions`: Dictionary of predictions
- `ground_truth`: Dictionary of ground truth
- `verbose` (bool): Print detailed analysis

**Returns:**
Tuple of:
- `metrics`: Dictionary with evaluation metrics
- `error_list`: List of error details

**Metrics Computed:**
- Total samples
- Correct predictions
- Accuracy (%)
- Character-level accuracy
- Average edit distance
- Average confidence (overall, correct, wrong)

---

#### Function: `print_metrics(metrics) -> None`

Prints evaluation metrics in formatted table.

---

#### Function: `print_error_analysis(error_list, max_errors=20) -> None`

Prints detailed error analysis table.

**Shows:**
- Track ID
- Predicted text
- Ground truth
- Confidence
- Edit distance

**Sorted by:** Edit distance (descending), then confidence (ascending)

---

#### Function: `save_error_analysis(error_list, output_file) -> None`

Saves error analysis to CSV file.

---

#### Function: `main()`

Main evaluation function.

**Process:**
1. Load predictions and ground truth
2. Find matching tracks
3. Analyze errors
4. Print metrics
5. Save error analysis (optional)

**Example:**
```bash
python test/evaluate.py \
  --predictions results/submission.txt \
  --ground-truth data/train \
  --output-errors errors.csv \
  --verbose
```

---

### File: `test/quick_test.py`

Quick sanity tests for model.

#### Function: `test_model_initialization()`

Tests model initialization.

**Returns:**
- model, config

**Checks:**
- Model can be created
- Parameters are initialized
- Prints total parameter count

---

#### Function: `test_forward_pass(model, config)`

Tests forward pass with dummy input.

**Args:**
- model: ResTranOCR model
- config: Configuration

**Returns:**
- output tensor

**Checks:**
- Forward pass runs without errors
- Output shape is correct [B, T, C]
- Dimensions match expectations

---

#### Function: `test_ctc_decoding(output, config)`

Tests CTC decoding.

**Args:**
- output: Model predictions
- config: Configuration

**Returns:**
- decoded_list

**Checks:**
- Decoding runs without errors
- Returns list of (text, confidence) tuples

---

#### Function: `test_checkpoint_loading(model, checkpoint_path=None)`

Tests checkpoint loading (if checkpoint exists).

**Args:**
- model: ResTranOCR model
- checkpoint_path: Path to checkpoint file

---

#### Function: `test_device_compatibility()`

Tests CUDA availability and GPU forward pass.

**Checks:**
- CUDA availability
- GPU device name
- GPU forward pass

---

#### Function: `main()`

Runs all quick tests.

**Tests:**
1. Model initialization
2. Forward pass
3. CTC decoding
4. Device compatibility
5. Checkpoint loading (optional)

**Example:**
```bash
python test/quick_test.py
```

---

### File: `test/test_dataset.py`

Tests dataset loading with actual data.

#### Function: `test_dataset_loading()`

Comprehensive dataset loading tests.

**Tests:**
1. Load training set
2. Load validation set
3. Load and verify sample
4. Check scenario distribution

**Verifies:**
- Dataset can load data
- Sample shapes are correct
- Data types are correct
- Target length matches label length

**Example:**
```bash
python test/test_dataset.py
```

---

## Summary of Key Workflows

### Training Workflow

```python
# 1. Create config
config = Config()

# 2. Create datasets
train_ds = MultiFrameDataset(
    root_dir="data/train",
    mode='train',
    char2idx=config.CHAR2IDX
)

val_ds = MultiFrameDataset(
    root_dir="data/train",
    mode='val',
    char2idx=config.CHAR2IDX
)

# 3. Create data loaders
train_loader = DataLoader(
    train_ds,
    batch_size=config.BATCH_SIZE,
    collate_fn=MultiFrameDataset.collate_fn
)

val_loader = DataLoader(
    val_ds,
    batch_size=config.BATCH_SIZE,
    collate_fn=MultiFrameDataset.collate_fn
)

# 4. Create model
model = ResTranOCR(
    num_classes=config.NUM_CLASSES,
    transformer_heads=config.TRANSFORMER_HEADS,
    transformer_layers=config.TRANSFORMER_LAYERS
).to(config.DEVICE)

# 5. Create trainer and train
trainer = Trainer(model, train_loader, val_loader, config, config.IDX2CHAR)
trainer.fit()
```

### Inference Workflow

```python
# 1. Load config and model
config = Config()
model = ResTranOCR(num_classes=config.NUM_CLASSES).to(config.DEVICE)
model.load_state_dict(torch.load("checkpoint.pth"))
model.eval()

# 2. Create test dataset
test_ds = MultiFrameDataset(
    root_dir="data/test",
    mode='val',
    is_test=True,
    char2idx=config.CHAR2IDX
)

test_loader = DataLoader(
    test_ds,
    batch_size=32,
    collate_fn=MultiFrameDataset.collate_fn
)

# 3. Run inference
with torch.no_grad():
    for images, _, _, _, track_ids in test_loader:
        images = images.to(config.DEVICE)
        preds = model(images)
        decoded = decode_with_confidence(preds, config.IDX2CHAR)

        for (text, conf), track_id in zip(decoded, track_ids):
            print(f"{track_id}: {text} ({conf:.4f})")
```

---

## Architecture Summary

### ResTranOCR Pipeline

```
Input: [B, 5, 3, 32, 128]  # Batch, Frames, Channels, Height, Width
   ↓
STN: Spatial alignment of each frame
   ↓
ResNet-34: Feature extraction → [B*5, 512, 1, W']
   ↓
AttentionFusion: Fuse 5 frames → [B, 512, 1, W']
   ↓
Reshape: → [B, W', 512]
   ↓
PositionalEncoding: Add position info
   ↓
Transformer: Sequence modeling
   ↓
Linear: Classification → [B, W', 37]
   ↓
LogSoftmax: → [B, W', 37]
   ↓
CTC Decoding: → Predicted text
```

### Data Flow

```
Raw Images (lr-001.png to lr-005.png)
   ↓
Albumentations Transforms (augmentation + normalization)
   ↓
Tensor [5, 3, 32, 128]
   ↓
DataLoader with collate_fn
   ↓
Batch [B, 5, 3, 32, 128]
   ↓
ResTranOCR Model
   ↓
Predictions [B, T, 37]
   ↓
CTC Loss / Decoding
   ↓
Predicted Text
```

---

## File Structure Reference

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
│   ├── evaluate.py        # Evaluation script
│   ├── quick_test.py      # Quick sanity tests
│   ├── test_dataset.py    # Dataset testing
│   └── __init__.py
├── train.py               # Main training script
├── run_ablation.py        # Best config training
└── tutorial.md            # This file
```

---

## Quick Reference: Common Tasks

### Train with default settings
```bash
python train.py
```

### Train with custom hyperparameters
```bash
python train.py --epochs 50 --batch-size 32 --lr 0.001 --transformer-layers 6
```

### Submission mode (train on full dataset)
```bash
python train.py --submission-mode -n my_submission
```

### Test trained model
```bash
python test/test_model.py \
  --checkpoint results/restran_best.pth \
  --data-root data/public_test \
  --output-file predictions.txt
```

### Evaluate predictions
```bash
python test/evaluate.py \
  --predictions predictions.txt \
  --ground-truth data/train \
  --verbose
```

### Quick sanity check
```bash
python test/quick_test.py
```

---

## Best Practices

1. **Always set random seed** for reproducibility:
   ```python
   seed_everything(42, benchmark=False)
   ```

2. **Use appropriate augmentation level**:
   - `full`: Aggressive augmentation for small datasets
   - `light`: Minimal augmentation when overfitting

3. **Monitor validation accuracy** during training to detect overfitting

4. **Use mixed precision training** for faster training (enabled by default)

5. **Save checkpoints regularly** and keep best model based on validation accuracy

6. **Test on validation set** before generating final submissions

7. **Check data statistics** before training:
   ```python
   dataset.print_statistics()
   ```

8. **Verify model output shape** matches expectations:
   ```python
   assert output.shape == (batch_size, seq_len, num_classes)
   ```

---

This tutorial covers all major functions and workflows in the MultiFrame-LPR project. For implementation details, refer to the source code in each file.
