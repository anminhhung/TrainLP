# Testing Scripts

This folder contains comprehensive testing utilities for the ResTranOCR model.

---

## Scripts Overview

### 1. `test_model.py`
Main testing script for running model inference on test data.

**Features:**
- Load trained model checkpoint
- Run inference on test dataset
- Generate submission file
- Compute accuracy metrics (if labels available)
- Visualize prediction statistics

**Usage:**

```bash
# Basic testing (no labels)
python test/test_model.py \
    --checkpoint results/restran_best.pth \
    --data-root data/public_test \
    --output-file test_predictions.txt

# Testing with labels and evaluation
python test/test_model.py \
    --checkpoint results/restran_best.pth \
    --data-root data/train \
    --output-file test_predictions.txt \
    --has-labels

# Testing with visualization
python test/test_model.py \
    --checkpoint results/restran_best.pth \
    --data-root data/public_test \
    --output-file test_predictions.txt \
    --visualize
```

**Arguments:**
- `--checkpoint`: Path to model checkpoint (.pth file) **[required]**
- `--data-root`: Root directory containing test data **[required]**
- `--output-file`: Output file for predictions (default: `test_predictions.txt`)
- `--batch-size`: Batch size for inference (default: 32)
- `--has-labels`: Set this flag if test data has labels (for evaluation)
- `--visualize`: Generate visualization plots (requires matplotlib)
- `--num-workers`: Number of data loader workers (default: 4)

**Output:**
- Prediction file in format: `track_id,predicted_text;confidence`
- Console output with sample predictions and metrics
- Visualizations in `test/visualizations/` (if `--visualize` flag set):
  - `confidence_distribution.png`: Histogram of confidence scores
  - `confidence_statistics.png`: Bar chart of confidence statistics
  - `length_distribution.png`: Distribution of predicted text lengths

---

### 2. `evaluate.py`
Detailed evaluation script for comparing predictions with ground truth.

**Features:**
- Load predictions and ground truth labels
- Compute exact match accuracy and character-level accuracy
- Calculate edit distance metrics
- Analyze confidence scores for correct vs. wrong predictions
- Generate detailed error analysis report

**Usage:**

```bash
# Basic evaluation
python test/evaluate.py \
    --predictions test_predictions.txt \
    --ground-truth data/train

# Verbose evaluation with error analysis
python test/evaluate.py \
    --predictions test_predictions.txt \
    --ground-truth data/train \
    --verbose

# Save error analysis to file
python test/evaluate.py \
    --predictions test_predictions.txt \
    --ground-truth data/train \
    --output-errors error_analysis.csv \
    --verbose
```

**Arguments:**
- `--predictions`: Path to predictions file **[required]**
- `--ground-truth`: Path to directory containing ground truth annotations **[required]**
- `--output-errors`: Output file for error analysis (CSV format)
- `--verbose`: Print detailed error analysis

**Output:**
- Console output with comprehensive metrics:
  - Exact match accuracy
  - Character-level accuracy
  - Average edit distance
  - Average confidence (overall, correct, wrong)
- Error analysis table showing worst predictions
- CSV file with error details (if `--output-errors` specified)

---

## Example Workflows

### Workflow 1: Test on Public Test Set

```bash
# Step 1: Run inference
python test/test_model.py \
    --checkpoint experiments/restran34_with_stn_best.pth \
    --data-root data/public_test \
    --output-file submissions/public_test_predictions.txt \
    --batch-size 64 \
    --visualize

# Step 2: Inspect results
cat submissions/public_test_predictions.txt | head -20
```

---

### Workflow 2: Validate on Training Data

```bash
# Step 1: Run inference with labels
python test/test_model.py \
    --checkpoint results/restran_best.pth \
    --data-root data/train \
    --output-file validation_predictions.txt \
    --has-labels \
    --batch-size 32

# Step 2: Detailed evaluation
python test/evaluate.py \
    --predictions validation_predictions.txt \
    --ground-truth data/train \
    --output-errors validation_errors.csv \
    --verbose
```

---

### Workflow 3: Compare Multiple Checkpoints

```bash
# Test checkpoint 1
python test/test_model.py \
    --checkpoint experiments/epoch_10_best.pth \
    --data-root data/train \
    --output-file results_epoch10.txt \
    --has-labels

# Test checkpoint 2
python test/test_model.py \
    --checkpoint experiments/epoch_20_best.pth \
    --data-root data/train \
    --output-file results_epoch20.txt \
    --has-labels

# Compare results
python test/evaluate.py --predictions results_epoch10.txt --ground-truth data/train
python test/evaluate.py --predictions results_epoch20.txt --ground-truth data/train
```

---

## Output Formats

### Prediction File Format
```
track_001,ABC1234;0.9876
track_002,XYZ5678;0.9543
track_003,DEF9012;0.8912
...
```

Format: `{track_id},{predicted_text};{confidence}`

### Error Analysis CSV Format
```
Track ID,Predicted,Ground Truth,Confidence,Edit Distance
track_005,ABD1234,ABC1234,0.9123,1
track_012,XY5678,XYZ5678,0.8745,1
track_023,DE012,DEF9012,0.7891,4
...
```

---

## Metrics Explained

### Exact Match Accuracy
Percentage of predictions that exactly match the ground truth.
```
Accuracy = (Correct Predictions / Total Predictions) × 100%
```

### Character-Level Accuracy
Percentage of individual characters correctly predicted.
```
Char Accuracy = (Correct Characters / Total Characters) × 100%
```

### Edit Distance (Levenshtein Distance)
Minimum number of single-character edits (insertions, deletions, substitutions) needed to change predicted text to ground truth.

Lower is better (0 = perfect match).

### Confidence Score
Model's confidence in its prediction (0.0 to 1.0).

Higher is better. Useful for:
- Identifying low-confidence predictions for manual review
- Comparing correct vs. wrong prediction confidence
- Setting thresholds for automatic rejection

---

## Troubleshooting

### Issue: "Checkpoint not found"
**Solution:** Verify checkpoint path is correct:
```bash
ls -la results/*.pth
ls -la experiments/*.pth
```

### Issue: "Test dataset is empty"
**Solution:** Check data directory structure:
```bash
ls -la data/public_test/
# Should contain track_001, track_002, etc.
```

### Issue: "No matching tracks found" in evaluate.py
**Solution:** Ensure track IDs in predictions match ground truth folder names:
```bash
head predictions.txt
ls data/train/ | grep track
```

### Issue: Visualization fails
**Solution:** Install matplotlib:
```bash
pip install matplotlib
```

---

## Requirements

All testing scripts use dependencies already installed for training:
- torch
- torchvision
- numpy
- tqdm

Optional for visualization:
- matplotlib (for `--visualize` flag)

---

## Tips

1. **Use larger batch sizes for faster inference** (e.g., `--batch-size 128`)
2. **Always visualize predictions** to understand model behavior
3. **Check confidence distribution** - low average confidence may indicate issues
4. **Analyze errors by edit distance** - helps identify systematic problems
5. **Compare confidence of correct vs. wrong predictions** - should be significantly different

---

## Integration with Training

These scripts can be used during training for validation:

```bash
# After training completes
python test/test_model.py \
    --checkpoint results/restran_best.pth \
    --data-root data/train \
    --output-file final_validation.txt \
    --has-labels \
    --visualize

python test/evaluate.py \
    --predictions final_validation.txt \
    --ground-truth data/train \
    --output-errors final_errors.csv \
    --verbose
```

Expected accuracy: **~77.90%** (matching ablation study results)
