# Complete Testing Guide for ResTranOCR

This guide provides comprehensive documentation for testing the ResTranOCR model.

---

## Table of Contents
1. [Quick Start](#quick-start)
2. [Testing Scripts Overview](#testing-scripts-overview)
3. [Common Testing Workflows](#common-testing-workflows)
4. [Understanding Metrics](#understanding-metrics)
5. [Troubleshooting](#troubleshooting)

---

## Quick Start

### 1. Verify Installation
```bash
# Run quick sanity test
python test/quick_test.py
```

This will verify:
- Model initialization works
- Forward pass executes correctly
- CTC decoding functions properly
- CUDA is available (if applicable)

### 2. Test on Real Data
```bash
# Run inference on test data
python test/test_model.py \
    --checkpoint results/restran_best.pth \
    --data-root data/public_test \
    --output-file predictions.txt
```

### 3. Evaluate Performance (if labels available)
```bash
# Generate predictions
python test/test_model.py \
    --checkpoint results/restran_best.pth \
    --data-root data/train \
    --output-file val_predictions.txt \
    --has-labels

# Evaluate predictions
python test/evaluate.py \
    --predictions val_predictions.txt \
    --ground-truth data/train \
    --verbose
```

---

## Testing Scripts Overview

### Script 1: `quick_test.py` - Sanity Check

**Purpose:** Verify model and dependencies are working correctly.

**What it tests:**
- ✅ Model initialization
- ✅ Forward pass computation
- ✅ Output shape validation
- ✅ CTC decoding
- ✅ CUDA compatibility

**Usage:**
```bash
python test/quick_test.py
```

**Expected output:**
```
🧪 ResTranOCR Quick Sanity Test
============================================================
🔧 Testing model initialization...
   ✅ Model initialized successfully
   Total parameters: 25,234,853

🔄 Testing forward pass...
   Input shape: [2, 5, 3, 32, 128]
   Output shape: [2, 32, 37]
   ✅ Forward pass successful

🔍 Testing CTC decoding...
   Number of decoded samples: 2
   Sample 1: 'ABC123' (confidence: 0.3245)
   Sample 2: 'XYZ789' (confidence: 0.2876)
   ✅ CTC decoding successful

🖥️ Testing device compatibility...
   ✅ CUDA available
   GPU: NVIDIA GeForce RTX 3090
   ✅ GPU forward pass successful

✅ All tests passed successfully!
```

**When to use:**
- After installing dependencies
- After modifying model code
- Before running full training/testing

---

### Script 2: `test_model.py` - Full Model Testing

**Purpose:** Run complete inference pipeline on test dataset.

**Features:**
- Load trained checkpoint
- Process entire test dataset
- Generate predictions with confidence scores
- Compute accuracy metrics (if labels available)
- Create visualizations

**Usage Examples:**

**A. Basic inference (no labels):**
```bash
python test/test_model.py \
    --checkpoint results/restran_best.pth \
    --data-root data/public_test \
    --output-file submissions/final_predictions.txt \
    --batch-size 64
```

**B. Inference with evaluation (has labels):**
```bash
python test/test_model.py \
    --checkpoint results/restran_best.pth \
    --data-root data/train \
    --output-file validation_predictions.txt \
    --has-labels \
    --batch-size 32
```

**C. Inference with visualization:**
```bash
python test/test_model.py \
    --checkpoint experiments/restran34_with_stn_best.pth \
    --data-root data/public_test \
    --output-file test_predictions.txt \
    --visualize
```

**Output Files:**
- `{output_file}`: Predictions in format `track_id,predicted_text;confidence`
- `test/visualizations/confidence_distribution.png`: Confidence score histogram
- `test/visualizations/confidence_statistics.png`: Confidence statistics bar chart
- `test/visualizations/length_distribution.png`: Predicted length distribution

**Console Output Example:**
```
🧪 ResTranOCR Model Testing
============================================================
Checkpoint:  results/restran_best.pth
Data root:   data/train
Output file: validation_predictions.txt
Has labels:  True
Batch size:  32
============================================================

📦 Loading checkpoint: results/restran_best.pth
✅ Model loaded successfully!
   Total parameters: 25,234,853
   Device: cuda

📁 Loading test data from: data/train
✅ Loaded 1500 test samples

🔮 Running inference...
Testing: 100%|████████████████████| 47/47 [00:25<00:00,  1.85it/s]

📋 Sample Predictions (first 10):
------------------------------------------------------------
Track ID             Predicted       Confidence
------------------------------------------------------------
track_001            ABC1234         0.9876
track_002            XYZ5678         0.9543
track_003            DEF9012         0.8912
...

📊 Evaluation Metrics:
------------------------------------------------------------
Total samples:        1500
Correct predictions:  1168
Accuracy:             77.87%
Character accuracy:   92.34%
------------------------------------------------------------

💾 Saving predictions to: validation_predictions.txt
✅ Saved 1500 predictions

✅ Testing completed successfully!
```

**Arguments:**
| Argument | Type | Required | Default | Description |
|----------|------|----------|---------|-------------|
| `--checkpoint` | str | ✅ | - | Path to model checkpoint (.pth) |
| `--data-root` | str | ✅ | - | Root directory with test data |
| `--output-file` | str | ❌ | `test_predictions.txt` | Output predictions file |
| `--batch-size` | int | ❌ | 32 | Batch size for inference |
| `--has-labels` | flag | ❌ | False | Enable if test data has labels |
| `--visualize` | flag | ❌ | False | Generate visualization plots |
| `--num-workers` | int | ❌ | 4 | DataLoader workers |

---

### Script 3: `evaluate.py` - Detailed Evaluation

**Purpose:** Deep analysis of predictions vs. ground truth.

**Features:**
- Exact match accuracy
- Character-level accuracy
- Edit distance computation
- Confidence score analysis
- Error categorization
- Detailed error reports

**Usage Examples:**

**A. Basic evaluation:**
```bash
python test/evaluate.py \
    --predictions validation_predictions.txt \
    --ground-truth data/train
```

**B. Verbose evaluation with error analysis:**
```bash
python test/evaluate.py \
    --predictions validation_predictions.txt \
    --ground-truth data/train \
    --verbose
```

**C. Save error analysis:**
```bash
python test/evaluate.py \
    --predictions validation_predictions.txt \
    --ground-truth data/train \
    --output-errors errors.csv \
    --verbose
```

**Console Output Example:**
```
🔍 Prediction Evaluation
============================================================
Predictions:   validation_predictions.txt
Ground truth:  data/train
============================================================

📂 Loading predictions...
✅ Loaded 1500 predictions

📂 Loading ground truth...
✅ Loaded 1500 ground truth labels

🔗 Found 1500 matching tracks

🔬 Analyzing predictions...

============================================================
📊 EVALUATION METRICS
============================================================
Total samples:              1500
Correct predictions:        1168
Wrong predictions:          332

Accuracy Metrics:
  Exact match accuracy:     77.87%
  Character-level accuracy: 92.34%
  Avg edit distance:        1.23

Confidence Scores:
  Overall avg confidence:   0.9124
  Correct avg confidence:   0.9456
  Wrong avg confidence:     0.7982
============================================================

❌ ERROR ANALYSIS (showing first 20 errors):
================================================================================
Track ID             Predicted       Ground Truth    Conf     Edit Dist
--------------------------------------------------------------------------------
track_0234           AB1234          ABC1234         0.7854          1
track_0567           XY5678          XYZ5678         0.8123          1
track_0891           D9012           DEF9012         0.6234          2
...
================================================================================

💾 Error analysis saved to: errors.csv
✅ Evaluation completed!
```

**Error CSV Format:**
```csv
Track ID,Predicted,Ground Truth,Confidence,Edit Distance
track_0234,AB1234,ABC1234,0.7854,1
track_0567,XY5678,XYZ5678,0.8123,1
track_0891,D9012,DEF9012,0.6234,2
```

**Arguments:**
| Argument | Type | Required | Default | Description |
|----------|------|----------|---------|-------------|
| `--predictions` | str | ✅ | - | Predictions file path |
| `--ground-truth` | str | ✅ | - | Ground truth directory |
| `--output-errors` | str | ❌ | None | Save error analysis to CSV |
| `--verbose` | flag | ❌ | False | Print detailed error analysis |

---

## Common Testing Workflows

### Workflow 1: Competition Submission

```bash
# Step 1: Train model
python train.py --submission-mode -n final_model

# Step 2: Run inference on public test
python test/test_model.py \
    --checkpoint results/final_model_best.pth \
    --data-root data/public_test \
    --output-file submissions/public_test.txt \
    --batch-size 128 \
    --visualize

# Step 3: Check prediction statistics
cat submissions/public_test.txt | wc -l
head -20 submissions/public_test.txt

# Step 4: Submit to competition
# Upload submissions/public_test.txt
```

---

### Workflow 2: Model Validation

```bash
# Step 1: Generate predictions on validation set
python test/test_model.py \
    --checkpoint results/restran_best.pth \
    --data-root data/train \
    --output-file validation_preds.txt \
    --has-labels \
    --visualize

# Step 2: Detailed evaluation
python test/evaluate.py \
    --predictions validation_preds.txt \
    --ground-truth data/train \
    --output-errors validation_errors.csv \
    --verbose

# Step 3: Analyze visualizations
ls test/visualizations/
# Check confidence_distribution.png, etc.

# Step 4: Review worst errors
head -50 validation_errors.csv
```

**Expected Results:**
- Accuracy: ~77.90% (matching ablation study)
- Character accuracy: ~92-94%
- Average confidence: >0.90

---

### Workflow 3: Checkpoint Comparison

Compare multiple checkpoints to find the best one:

```bash
# Test epoch 10
python test/test_model.py \
    --checkpoint checkpoints/epoch_10.pth \
    --data-root data/train \
    --output-file results_ep10.txt \
    --has-labels

# Test epoch 20
python test/test_model.py \
    --checkpoint checkpoints/epoch_20.pth \
    --data-root data/train \
    --output-file results_ep20.txt \
    --has-labels

# Test best checkpoint
python test/test_model.py \
    --checkpoint results/restran_best.pth \
    --data-root data/train \
    --output-file results_best.txt \
    --has-labels

# Compare all
echo "Epoch 10:"
python test/evaluate.py --predictions results_ep10.txt --ground-truth data/train | grep "Exact match"

echo "Epoch 20:"
python test/evaluate.py --predictions results_ep20.txt --ground-truth data/train | grep "Exact match"

echo "Best:"
python test/evaluate.py --predictions results_best.txt --ground-truth data/train | grep "Exact match"
```

---

### Workflow 4: Error Analysis Deep Dive

Identify and fix systematic errors:

```bash
# Step 1: Generate predictions with full evaluation
python test/test_model.py \
    --checkpoint results/restran_best.pth \
    --data-root data/train \
    --output-file analysis_preds.txt \
    --has-labels

# Step 2: Get detailed error analysis
python test/evaluate.py \
    --predictions analysis_preds.txt \
    --ground-truth data/train \
    --output-errors detailed_errors.csv \
    --verbose

# Step 3: Analyze error patterns
# Sort by edit distance
cat detailed_errors.csv | sort -t',' -k5 -nr | head -20

# Step 4: Filter low-confidence errors
cat detailed_errors.csv | awk -F',' '$4 < 0.8' > low_conf_errors.csv

# Step 5: Identify common error types
# (Manual inspection or custom script)
```

---

## Understanding Metrics

### 1. Exact Match Accuracy

**Definition:** Percentage of predictions that exactly match ground truth.

**Formula:**
```
Accuracy = (Correct Predictions / Total Predictions) × 100%
```

**Example:**
- Total: 1500
- Correct: 1168
- **Accuracy: 77.87%**

**When to use:**
- Primary metric for license plate recognition
- Competition leaderboards typically use this
- Reflects real-world deployment performance

**Limitations:**
- Treats "ABC123" and "ABC124" as equally wrong (both 0% correct)
- Doesn't capture partial correctness

---

### 2. Character-Level Accuracy

**Definition:** Percentage of individual characters correctly predicted.

**Formula:**
```
Char Accuracy = (Σ Correct Characters / Σ Total Characters) × 100%
```

**Example:**
- Predicted: "ABC123"
- Ground truth: "ABC124"
- Correct chars: 5/6
- **Character accuracy: 83.33%** for this sample

**When to use:**
- Understanding partial correctness
- Identifying if errors are catastrophic or minor
- Fine-grained error analysis

**Interpretation:**
- 90-95%: Minor errors (1-2 chars wrong)
- 80-90%: Moderate errors
- <80%: Significant recognition issues

---

### 3. Edit Distance (Levenshtein Distance)

**Definition:** Minimum number of single-character edits (insert, delete, substitute) to transform predicted to ground truth.

**Examples:**
- "ABC123" → "ABC124": distance = 1 (substitute 3→4)
- "ABC123" → "AB123": distance = 1 (delete C)
- "ABC123" → "XYZ789": distance = 6 (all substitutions)

**Average edit distance interpretation:**
- 0.0-1.0: Excellent (mostly perfect or 1-char errors)
- 1.0-2.0: Good (minor errors)
- 2.0-3.0: Fair (moderate errors)
- >3.0: Poor (major errors)

**When to use:**
- Quantifying error severity
- Comparing different models
- Identifying systematic vs. random errors

---

### 4. Confidence Scores

**Definition:** Model's probability estimate for its prediction (0.0 to 1.0).

**How it's computed:**
```python
# Mean of max probabilities for predicted characters
confidence = mean([max_prob_char1, max_prob_char2, ...])
```

**Key insights:**

**A. Confidence Distribution**
- Well-calibrated model: High confidence for correct, low for wrong
- Check visualization: `confidence_distribution.png`

**B. Confidence Comparison**
```
Correct avg confidence: 0.9456
Wrong avg confidence:   0.7982
Difference:             0.1474  (Good separation!)
```

**Interpretation:**
- Large gap (>0.10): Model knows when it's uncertain ✅
- Small gap (<0.05): Poor calibration ⚠️

**C. Confidence Thresholding**
```
# Filter high-confidence predictions for automatic processing
high_conf = [pred for pred in predictions if pred[2] > 0.95]

# Flag low-confidence predictions for manual review
low_conf = [pred for pred in predictions if pred[2] < 0.80]
```

**When to use:**
- Automatic rejection/flagging systems
- Identifying difficult samples
- Active learning (select uncertain samples for annotation)
- Model calibration analysis

---

## Troubleshooting

### Issue 1: CUDA Out of Memory

**Symptom:**
```
RuntimeError: CUDA out of memory
```

**Solutions:**
```bash
# Reduce batch size
python test/test_model.py --checkpoint ... --batch-size 16

# Or use CPU
export CUDA_VISIBLE_DEVICES=""
python test/test_model.py --checkpoint ...
```

---

### Issue 2: Checkpoint Loading Fails

**Symptom:**
```
RuntimeError: Error(s) in loading state_dict
```

**Solutions:**
1. Verify checkpoint was trained with same model architecture
2. Check if checkpoint is corrupted:
   ```bash
   python -c "import torch; print(torch.load('results/restran_best.pth').keys())"
   ```
3. Retrain if necessary

---

### Issue 3: Low Accuracy

**Expected:** ~77.90% (from ablation study)
**Actual:** Significantly lower

**Debugging steps:**
```bash
# 1. Check if using correct checkpoint
ls -lh results/*.pth

# 2. Verify test data format
ls data/train/track_001/
# Should have: lr-001.png to lr-005.png, annotations.json

# 3. Check predictions format
head predictions.txt
# Format: track_id,text;confidence

# 4. Run evaluation with verbose
python test/evaluate.py --predictions ... --ground-truth ... --verbose

# 5. Check confidence scores
# Low avg confidence (<0.8) may indicate underfitting
```

---

### Issue 4: Predictions All Empty or Same

**Symptom:** All predictions are blank or identical

**Solutions:**
1. Check if model is in eval mode (handled by test script)
2. Verify checkpoint is not randomly initialized
3. Check data loading:
   ```bash
   python test/quick_test.py  # Should produce random but diverse outputs
   ```

---

### Issue 5: Visualization Fails

**Symptom:**
```
ImportError: No module named 'matplotlib'
```

**Solution:**
```bash
pip install matplotlib

# Or skip visualization
python test/test_model.py --checkpoint ... --data-root ... (without --visualize)
```

---

## Best Practices

1. **Always run quick_test.py first** after setup or code changes
2. **Use larger batch sizes** for inference (e.g., 128) - faster than training
3. **Always visualize** to understand model behavior
4. **Keep error CSVs** for analysis and comparison
5. **Compare confidence scores** - correct vs. wrong should be well-separated
6. **Set confidence thresholds** based on your use case:
   - High precision: threshold >0.95
   - Balanced: threshold >0.85
   - High recall: threshold >0.70

---

## Integration with CI/CD

Example GitHub Actions workflow:

```yaml
name: Model Testing
on: [push]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Setup Python
        uses: actions/setup-python@v2
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: |
          pip install -r requirements.txt

      - name: Quick sanity test
        run: python test/quick_test.py

      - name: Full model test
        run: |
          python test/test_model.py \
            --checkpoint results/restran_best.pth \
            --data-root data/train \
            --output-file ci_predictions.txt \
            --has-labels

      - name: Evaluate
        run: |
          python test/evaluate.py \
            --predictions ci_predictions.txt \
            --ground-truth data/train \
            --output-errors ci_errors.csv

      - name: Upload artifacts
        uses: actions/upload-artifact@v2
        with:
          name: test-results
          path: |
            ci_predictions.txt
            ci_errors.csv
            test/visualizations/
```

---

## Summary

The testing suite provides:
- ✅ **Quick validation** via `quick_test.py`
- ✅ **Full inference pipeline** via `test_model.py`
- ✅ **Detailed evaluation** via `evaluate.py`
- ✅ **Comprehensive metrics** (accuracy, edit distance, confidence)
- ✅ **Visualization** of prediction statistics
- ✅ **Error analysis** for debugging

**Expected Performance:**
- Exact match accuracy: ~77.90%
- Character accuracy: ~92-94%
- Average confidence: >0.90

Happy testing! 🧪
