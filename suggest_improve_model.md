# Model Improvement Suggestions for ResTranOCR

## Executive Summary

Current model: **ResTranOCR (ResNet34 + Transformer + STN)** achieving **77.90% validation accuracy**.

This document provides **actionable improvements** organized by difficulty and expected impact. Each suggestion includes implementation details and estimated accuracy gains.

---

## Table of Contents

1. [Quick Wins (Easy, High Impact)](#quick-wins-easy-high-impact)
2. [Advanced Decoding Strategies](#advanced-decoding-strategies)
3. [Architecture Enhancements](#architecture-enhancements)
4. [Training Improvements](#training-improvements)
5. [Data Augmentation Upgrades](#data-augmentation-upgrades)
6. [Ensemble Methods](#ensemble-methods)
7. [Advanced Techniques](#advanced-techniques)
8. [Implementation Roadmap](#implementation-roadmap)

---

## Quick Wins (Easy, High Impact)

### 1. Beam Search CTC Decoding ⭐⭐⭐

**Current**: Greedy decoding (argmax at each timestep)

**Problem**: Greedy decoding only considers the most likely character at each position independently, missing better global sequences.

**Improvement**: Beam search with width 5-10

**Expected Gain**: +1-2% accuracy

**Implementation**:

```python
def beam_search_decode(log_probs, beam_width=5, idx2char=None):
    """
    Beam search CTC decoding.

    Args:
        log_probs: [Seq_Len, Num_Classes] log probabilities
        beam_width: Number of hypotheses to maintain
        idx2char: Index to character mapping

    Returns:
        text: Decoded text
        confidence: Confidence score
    """
    from collections import defaultdict
    import numpy as np

    # Initialize beam with blank
    beams = [([], 0.0)]  # (prefix, score)

    for t, probs in enumerate(log_probs):
        new_beams = defaultdict(lambda: float('-inf'))

        for prefix, score in beams:
            # Blank
            blank_score = score + probs[0].item()
            new_beams[tuple(prefix)] = max(new_beams[tuple(prefix)], blank_score)

            # Characters
            for c in range(1, len(probs)):
                char_score = score + probs[c].item()

                # Extend with new character
                if len(prefix) == 0 or prefix[-1] != c:
                    new_prefix = prefix + [c]
                    new_beams[tuple(new_prefix)] = max(
                        new_beams[tuple(new_prefix)],
                        char_score
                    )

                # Repeat last character
                if len(prefix) > 0 and prefix[-1] == c:
                    new_beams[tuple(prefix)] = max(
                        new_beams[tuple(prefix)],
                        char_score
                    )

        # Keep top-k beams
        beams = sorted(new_beams.items(), key=lambda x: x[1], reverse=True)[:beam_width]
        beams = [(list(k), v) for k, v in beams]

    # Return best beam
    best_prefix, best_score = beams[0]
    text = ''.join([idx2char[i] for i in best_prefix if i > 0])
    confidence = np.exp(best_score / len(best_prefix)) if best_prefix else 0.0

    return text, confidence
```

**Where to add**: `src/utils/postprocess.py`

**Effort**: 2-3 hours | **Impact**: High

---

### 2. Label Smoothing ⭐⭐⭐

**Current**: Hard targets (one-hot encoding)

**Problem**: Model becomes overconfident, leading to poor calibration and overfitting.

**Improvement**: Smooth labels with ε=0.1

**Expected Gain**: +0.5-1% accuracy, better generalization

**Implementation**:

```python
class LabelSmoothingCTCLoss(nn.Module):
    """CTC Loss with label smoothing."""

    def __init__(self, num_classes, blank=0, smoothing=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.blank = blank
        self.smoothing = smoothing
        self.ctc_loss = nn.CTCLoss(blank=blank, zero_infinity=True)

    def forward(self, log_probs, targets, input_lengths, target_lengths):
        """
        Apply label smoothing to CTC loss.

        Args:
            log_probs: [Seq_Len, Batch, Num_Classes]
            targets: [Sum of target lengths]
            input_lengths: [Batch]
            target_lengths: [Batch]
        """
        # Standard CTC loss
        ctc_loss = self.ctc_loss(log_probs, targets, input_lengths, target_lengths)

        # Smoothing penalty: encourage uniform distribution
        smooth_loss = -log_probs.mean()

        # Combine
        loss = (1 - self.smoothing) * ctc_loss + self.smoothing * smooth_loss

        return loss
```

**Where to modify**: `src/training/trainer.py` - replace `nn.CTCLoss`

**Effort**: 1 hour | **Impact**: Medium-High

---

### 3. Test-Time Augmentation (TTA) ⭐⭐

**Current**: Single forward pass at inference

**Problem**: Model prediction is sensitive to minor variations.

**Improvement**: Average predictions over multiple augmented versions

**Expected Gain**: +0.5-1.5% accuracy

**Implementation**:

```python
def predict_with_tta(model, images, num_augments=5):
    """
    Test-time augmentation for robust predictions.

    Args:
        model: Trained model
        images: [Batch, 5, 3, 32, 128]
        num_augments: Number of augmented versions

    Returns:
        text: Decoded text
        confidence: Average confidence
    """
    model.eval()
    all_log_probs = []

    with torch.no_grad():
        # Original
        log_probs = model(images)
        all_log_probs.append(log_probs)

        # Augmented versions
        for _ in range(num_augments - 1):
            # Slight brightness/contrast variations
            augmented = images + torch.randn_like(images) * 0.02
            augmented = torch.clamp(augmented, -1, 1)

            log_probs_aug = model(augmented)
            all_log_probs.append(log_probs_aug)

        # Average log probabilities
        avg_log_probs = torch.stack(all_log_probs).mean(dim=0)

    # Decode
    text, confidence = decode_with_confidence(avg_log_probs, idx2char)
    return text, confidence
```

**Where to add**: `src/utils/postprocess.py`

**Effort**: 2 hours | **Impact**: Medium

---

### 4. Larger Transformer (More Layers/Heads) ⭐⭐

**Current**: 3 layers, 8 heads

**Problem**: Limited capacity for complex patterns

**Improvement**: 6 layers, 12 heads

**Expected Gain**: +1-2% accuracy (with proper training)

**Implementation**:

```python
# In configs/config.py
TRANSFORMER_LAYERS: int = 6  # Increase from 3
TRANSFORMER_HEADS: int = 12   # Increase from 8
TRANSFORMER_FF_DIM: int = 2048
```

**Trade-offs**:
- ⚠️ More parameters (~45M total)
- ⚠️ Slower training/inference (~1.5x)
- ✅ Better capacity
- ✅ Better long-range dependencies

**Effort**: 5 minutes (config change) | **Impact**: Medium-High

---

## Advanced Decoding Strategies

### 5. Language Model Integration ⭐⭐⭐

**Current**: No language constraints

**Problem**: Model can output invalid sequences (e.g., "111111A" for Brazilian plates)

**Improvement**: Add character n-gram language model

**Expected Gain**: +2-3% accuracy

**Implementation**:

```python
class LanguageModel:
    """Character-level n-gram language model for license plates."""

    def __init__(self, n=2):
        self.n = n
        self.probs = {}  # Store n-gram probabilities

    def train(self, texts):
        """Train on ground truth license plates."""
        from collections import Counter
        counts = Counter()

        for text in texts:
            # Add start/end tokens
            text = '^' * (self.n - 1) + text + '$'

            for i in range(len(text) - self.n + 1):
                ngram = text[i:i+self.n]
                counts[ngram] += 1

        # Convert to probabilities
        context_counts = Counter()
        for ngram in counts:
            context = ngram[:-1]
            context_counts[context] += counts[ngram]

        for ngram, count in counts.items():
            context = ngram[:-1]
            self.probs[ngram] = count / context_counts[context]

    def score(self, text):
        """Score a text sequence."""
        text = '^' * (self.n - 1) + text + '$'
        score = 0.0

        for i in range(len(text) - self.n + 1):
            ngram = text[i:i+self.n]
            score += np.log(self.probs.get(ngram, 1e-5))

        return score

# Use in beam search
def beam_search_with_lm(log_probs, lm, alpha=0.3):
    """
    Beam search with language model scoring.

    Score = CTC_score + alpha * LM_score
    """
    # ... combine CTC and LM scores in beam search ...
```

**Data needed**: Train on all ground truth license plates

**Effort**: 4-6 hours | **Impact**: High

---

### 6. Two-Stage Decoding ⭐⭐

**Current**: Single-pass decoding

**Improvement**:
1. First pass: Generate top-K candidates with beam search
2. Second pass: Re-rank with deeper model or ensemble

**Expected Gain**: +0.5-1% accuracy

**Effort**: 6-8 hours | **Impact**: Medium

---

## Architecture Enhancements

### 7. Squeeze-and-Excitation (SE) Blocks ⭐⭐⭐

**Current**: Standard ResNet blocks

**Improvement**: Add SE blocks for channel attention

**Expected Gain**: +0.5-1% accuracy

**Implementation**:

```python
class SEBlock(nn.Module):
    """Squeeze-and-Excitation block."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # Squeeze
        y = self.squeeze(x).view(b, c)
        # Excitation
        y = self.excitation(y).view(b, c, 1, 1)
        # Scale
        return x * y.expand_as(x)

# Add to ResNet blocks
class ResNetBlockWithSE(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels)  # Add SE

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)  # Apply SE
        out += identity
        out = F.relu(out)
        return out
```

**Where to modify**: `src/models/components.py` - add to ResNetFeatureExtractor

**Effort**: 4-6 hours | **Impact**: Medium-High

---

### 8. Multi-Scale Feature Fusion ⭐⭐

**Current**: Only final layer features from ResNet

**Improvement**: Fuse features from multiple ResNet layers (FPN-style)

**Expected Gain**: +1-1.5% accuracy

**Implementation**:

```python
class FeaturePyramid(nn.Module):
    """Feature Pyramid Network for multi-scale fusion."""

    def __init__(self):
        super().__init__()
        # Lateral connections from different layers
        self.lateral4 = nn.Conv2d(512, 256, 1)
        self.lateral3 = nn.Conv2d(256, 256, 1)
        self.lateral2 = nn.Conv2d(128, 256, 1)

        # Output projection
        self.output = nn.Conv2d(256*3, 512, 1)

    def forward(self, layer2, layer3, layer4):
        # Top-down pathway
        p4 = self.lateral4(layer4)

        p3 = self.lateral3(layer3)
        p3 = p3 + F.interpolate(p4, size=p3.shape[2:], mode='bilinear')

        p2 = self.lateral2(layer2)
        p2 = p2 + F.interpolate(p3, size=p2.shape[2:], mode='bilinear')

        # Resize to same size and concatenate
        p4_up = F.interpolate(p4, size=p2.shape[2:], mode='bilinear')
        p3_up = F.interpolate(p3, size=p2.shape[2:], mode='bilinear')

        fused = torch.cat([p2, p3_up, p4_up], dim=1)
        output = self.output(fused)

        return output
```

**Where to modify**: `src/models/restran.py` - modify backbone to return multiple layers

**Effort**: 8-10 hours | **Impact**: Medium-High

---

### 9. Bidirectional Transformer ⭐⭐

**Current**: Unidirectional transformer (left-to-right)

**Improvement**: Bidirectional encoding (like BERT)

**Expected Gain**: +0.5-1% accuracy

**Implementation**: Already using standard Transformer encoder (which is bidirectional). **Already implemented!**

---

### 10. Attention Refinement in Fusion ⭐⭐

**Current**: Simple softmax attention across frames

**Improvement**: Multi-head attention fusion with learned queries

**Expected Gain**: +0.3-0.8% accuracy

**Implementation**:

```python
class MultiHeadAttentionFusion(nn.Module):
    """Multi-head attention for frame fusion."""

    def __init__(self, channels=512, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.query = nn.Linear(channels, channels)
        self.key = nn.Linear(channels, channels)
        self.value = nn.Linear(channels, channels)
        self.output = nn.Linear(channels, channels)

    def forward(self, features):
        """
        Args:
            features: [Batch*5, 512, 1, W]
        Returns:
            fused: [Batch, 512, 1, W]
        """
        B5, C, H, W = features.shape
        B = B5 // 5

        # Reshape: [Batch, 5, 512, 1, W]
        features = features.view(B, 5, C, H, W)

        # Flatten spatial: [Batch, 5, 512*W]
        features_flat = features.flatten(2)

        # Multi-head attention
        Q = self.query(features_flat.transpose(1, 2))  # [B, 512*W, C]
        K = self.key(features_flat)                     # [B, 5, C]
        V = self.value(features_flat)                   # [B, 5, C]

        # Attention: [B, 512*W, 5] @ [B, 5, C] -> [B, 512*W, C]
        attn_weights = F.softmax(Q @ K.transpose(1, 2) / np.sqrt(self.head_dim), dim=-1)
        output = attn_weights @ V

        # Project and reshape
        output = self.output(output).transpose(1, 2)
        output = output.view(B, C, H, W)

        return output
```

**Where to modify**: `src/models/components.py` - replace AttentionFusion

**Effort**: 6-8 hours | **Impact**: Medium

---

## Training Improvements

### 11. Cosine Annealing with Warm Restarts ⭐⭐⭐

**Current**: OneCycleLR (single cycle)

**Problem**: May get stuck in local minima

**Improvement**: Cosine annealing with restarts (SGDR)

**Expected Gain**: +0.5-1% accuracy

**Implementation**:

```python
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer,
    T_0=10,      # Restart every 10 epochs
    T_mult=2,    # Double period after each restart
    eta_min=1e-6 # Minimum learning rate
)
```

**Where to modify**: `src/training/trainer.py`

**Effort**: 30 minutes | **Impact**: Medium

---

### 12. Focal Loss for Hard Examples ⭐⭐

**Current**: Standard CTC loss (all examples weighted equally)

**Improvement**: Focus on hard examples

**Expected Gain**: +0.3-0.7% accuracy

**Implementation**:

```python
class FocalCTCLoss(nn.Module):
    """Focal loss for CTC to focus on hard examples."""

    def __init__(self, blank=0, gamma=2.0, alpha=0.25):
        super().__init__()
        self.ctc_loss = nn.CTCLoss(blank=blank, reduction='none')
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, log_probs, targets, input_lengths, target_lengths):
        # Compute per-sample CTC loss
        losses = self.ctc_loss(log_probs, targets, input_lengths, target_lengths)

        # Focal weight: (1 - p)^gamma
        # Higher loss = lower p = higher weight
        p = torch.exp(-losses)
        focal_weight = (1 - p) ** self.gamma

        # Apply focal weight
        focal_loss = self.alpha * focal_weight * losses

        return focal_loss.mean()
```

**Where to modify**: `src/training/trainer.py`

**Effort**: 2-3 hours | **Impact**: Medium

---

### 13. Mixup/CutMix Augmentation ⭐⭐⭐

**Current**: Standard image augmentation

**Improvement**: Mix training samples for better regularization

**Expected Gain**: +0.5-1.5% accuracy

**Implementation**:

```python
def mixup_data(x, y, alpha=0.2):
    """
    Mixup augmentation.

    Args:
        x: [Batch, 5, 3, 32, 128]
        y: labels
        alpha: Mixup parameter
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam

# In training loop
images, targets_a, targets_b, lam = mixup_data(images, targets)
loss = lam * criterion(outputs, targets_a) + (1 - lam) * criterion(outputs, targets_b)
```

**Where to modify**: `src/training/trainer.py` - training loop

**Effort**: 3-4 hours | **Impact**: High

---

### 14. Curriculum Learning ⭐⭐

**Current**: Random sample order

**Improvement**: Start with easy examples, gradually increase difficulty

**Expected Gain**: +0.3-0.8% accuracy, faster convergence

**Implementation**:

```python
class CurriculumSampler:
    """Curriculum learning sampler."""

    def __init__(self, dataset, difficulty_scores):
        """
        Args:
            dataset: Training dataset
            difficulty_scores: Difficulty score per sample (0=easy, 1=hard)
        """
        self.dataset = dataset
        self.difficulty = difficulty_scores
        self.epoch = 0

    def __iter__(self):
        # Start with easier examples, gradually add harder ones
        threshold = min(1.0, 0.3 + 0.7 * (self.epoch / 30))

        # Sample based on difficulty
        easy_indices = [i for i, d in enumerate(self.difficulty) if d < threshold]

        # Shuffle and return
        indices = torch.randperm(len(easy_indices))
        return iter([easy_indices[i] for i in indices])

    def __len__(self):
        return len(self.dataset)

    def set_epoch(self, epoch):
        self.epoch = epoch

# Compute difficulty: image blur, occlusion, etc.
def compute_difficulty(image):
    # Example: Laplacian variance (blur detection)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    difficulty = 1.0 / (1.0 + laplacian_var / 100)  # Lower var = higher difficulty
    return difficulty
```

**Where to modify**: `src/data/dataset.py`, `train.py`

**Effort**: 6-8 hours | **Impact**: Medium

---

## Data Augmentation Upgrades

### 15. RandAugment ⭐⭐⭐

**Current**: Fixed augmentation pipeline

**Improvement**: Random augmentation strategy

**Expected Gain**: +1-2% accuracy

**Implementation**:

```python
from albumentations import RandAugment

def get_randaugment_transforms(img_height, img_width):
    """RandAugment transforms."""
    return A.Compose([
        A.Resize(img_height, img_width),
        A.RandAugment(
            n=2,        # Number of augmentations to apply
            m=9,        # Magnitude of augmentations (0-30)
        ),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2()
    ])
```

**Where to modify**: `src/data/transforms.py`

**Effort**: 2-3 hours | **Impact**: High

---

### 16. Super-Resolution Pre-processing ⭐⭐

**Current**: Direct use of LR images

**Improvement**: Apply SR model before main model

**Expected Gain**: +1-2% accuracy (for very low-res images)

**Implementation**:

```python
from torchvision.models import ESRGAN

class SuperResolutionPreprocessor:
    """Super-resolution preprocessing."""

    def __init__(self):
        # Use lightweight SR model (ESRGAN, EDSR, etc.)
        self.sr_model = load_pretrained_sr_model()
        self.sr_model.eval()

    def forward(self, lr_images):
        """
        Args:
            lr_images: [Batch, 5, 3, 32, 128] low-res
        Returns:
            hr_images: [Batch, 5, 3, 64, 256] high-res
        """
        with torch.no_grad():
            B, F, C, H, W = lr_images.shape
            lr_flat = lr_images.view(B*F, C, H, W)
            hr_flat = self.sr_model(lr_flat)
            hr_images = hr_flat.view(B, F, C, H*2, W*2)
        return hr_images
```

**Where to add**: `src/models/restran.py` - as preprocessing step

**Effort**: 10-15 hours (including SR model training) | **Impact**: Medium-High

---

### 17. Synthetic Data Generation with GANs ⭐⭐

**Current**: Simple degradation (blur, noise, JPEG)

**Improvement**: GAN-based realistic degradation

**Expected Gain**: +0.5-1.5% accuracy

**Effort**: 20-30 hours (complex) | **Impact**: High

---

## Ensemble Methods

### 18. Model Ensemble ⭐⭐⭐

**Current**: Single model

**Improvement**: Average predictions from 3-5 models

**Expected Gain**: +1-3% accuracy

**Implementation**:

```python
def ensemble_predict(models, images):
    """Ensemble prediction from multiple models."""
    all_log_probs = []

    for model in models:
        model.eval()
        with torch.no_grad():
            log_probs = model(images)
            all_log_probs.append(log_probs)

    # Average log probabilities
    avg_log_probs = torch.stack(all_log_probs).mean(dim=0)

    # Decode
    text, confidence = decode_with_confidence(avg_log_probs, idx2char)
    return text, confidence

# Train multiple models
models = []
for seed in [42, 123, 456, 789, 999]:
    set_seed(seed)
    model = train_model(seed=seed)
    models.append(model)

# Ensemble at inference
result = ensemble_predict(models, test_images)
```

**Where to add**: New script `ensemble_inference.py`

**Effort**: 4-6 hours (excluding training time) | **Impact**: High

---

### 19. Snapshot Ensemble ⭐⭐

**Current**: Single final model

**Improvement**: Save models at different training points and ensemble

**Expected Gain**: +0.5-1.5% accuracy

**Implementation**:

```python
# During training, save models at specific epochs
snapshot_epochs = [10, 15, 20, 25, 30]

for epoch in range(EPOCHS):
    train_one_epoch(model, train_loader)

    if epoch in snapshot_epochs:
        save_checkpoint(model, f"snapshot_epoch_{epoch}.pth")

# Ensemble at inference
models = [load_checkpoint(f"snapshot_epoch_{e}.pth") for e in snapshot_epochs]
result = ensemble_predict(models, test_images)
```

**Effort**: 3-4 hours | **Impact**: Medium

---

## Advanced Techniques

### 20. Neural Architecture Search (NAS) ⭐

**Current**: Manually designed architecture

**Improvement**: Automated architecture optimization

**Expected Gain**: +2-5% accuracy (potentially)

**Effort**: 40-80 hours (very complex) | **Impact**: Very High (uncertain)

---

### 21. Knowledge Distillation ⭐⭐

**Current**: Single model training

**Improvement**: Train smaller model with large model as teacher

**Expected Gain**: Better accuracy/speed trade-off

**Implementation**:

```python
def distillation_loss(student_logits, teacher_logits, targets, temperature=3.0, alpha=0.5):
    """
    Knowledge distillation loss.

    Args:
        student_logits: Student model outputs
        teacher_logits: Teacher model outputs (frozen)
        targets: Ground truth
        temperature: Softening temperature
        alpha: Weight between KD loss and CE loss
    """
    # Distillation loss (KL divergence)
    kd_loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        F.softmax(teacher_logits / temperature, dim=-1),
        reduction='batchmean'
    ) * (temperature ** 2)

    # Standard CTC loss
    ctc_loss = criterion(student_logits, targets)

    # Combined loss
    loss = alpha * kd_loss + (1 - alpha) * ctc_loss
    return loss
```

**Use case**: Deploy smaller, faster model with similar accuracy

**Effort**: 10-15 hours | **Impact**: High (for deployment)

---

### 22. Attention Visualization & Debugging ⭐⭐

**Current**: Black-box model

**Improvement**: Visualize what model attends to

**Expected Gain**: Insights for further improvements

**Implementation**:

```python
def visualize_attention(model, images):
    """Visualize attention weights."""
    model.eval()

    # Hook to capture attention weights
    attention_weights = {}

    def hook_fn(module, input, output):
        attention_weights['fusion'] = output

    # Register hook
    model.fusion.register_forward_hook(hook_fn)

    # Forward pass
    with torch.no_grad():
        _ = model(images)

    # Visualize
    import matplotlib.pyplot as plt

    weights = attention_weights['fusion']  # [Batch, 5, ...]
    weights = weights[0].cpu().numpy()  # First sample

    plt.figure(figsize=(10, 2))
    plt.bar(range(5), weights.mean(axis=(1,2)))
    plt.xlabel('Frame')
    plt.ylabel('Attention Weight')
    plt.title('Frame Attention Weights')
    plt.show()
```

**Where to add**: `test/visualize_attention.py`

**Effort**: 4-6 hours | **Impact**: Medium (for analysis)

---

## Implementation Roadmap

### Phase 1: Quick Wins (1-2 weeks)

**Target: +2-4% accuracy improvement**

1. ✅ Beam search decoding (2-3 hours)
2. ✅ Label smoothing (1 hour)
3. ✅ Test-time augmentation (2 hours)
4. ✅ Larger transformer (5 minutes)
5. ✅ Cosine annealing scheduler (30 minutes)

**Estimated effort**: 1-2 weeks

**Expected gain**: 77.90% → **80-82%**

---

### Phase 2: Architecture Enhancements (2-4 weeks)

**Target: +1-3% additional improvement**

1. ✅ SE blocks in ResNet (4-6 hours)
2. ✅ Multi-head attention fusion (6-8 hours)
3. ✅ Multi-scale feature fusion (8-10 hours)
4. ✅ Language model integration (4-6 hours)

**Estimated effort**: 2-4 weeks

**Expected gain**: 80-82% → **81-85%**

---

### Phase 3: Training & Data Upgrades (2-3 weeks)

**Target: +1-2% additional improvement**

1. ✅ Focal loss (2-3 hours)
2. ✅ Mixup/CutMix (3-4 hours)
3. ✅ RandAugment (2-3 hours)
4. ✅ Curriculum learning (6-8 hours)

**Estimated effort**: 2-3 weeks

**Expected gain**: 81-85% → **82-87%**

---

### Phase 4: Ensemble & Advanced (2-4 weeks)

**Target: +1-3% additional improvement**

1. ✅ Model ensemble (4-6 hours + training time)
2. ✅ Snapshot ensemble (3-4 hours)
3. ✅ Super-resolution preprocessing (10-15 hours)

**Estimated effort**: 2-4 weeks

**Expected gain**: 82-87% → **84-90%**

---

## Priority Matrix

### High Priority (Do First)

| Technique | Effort | Impact | Gain |
|-----------|--------|--------|------|
| Beam search | Low | High | +1-2% |
| Label smoothing | Low | High | +0.5-1% |
| Larger transformer | Very Low | High | +1-2% |
| Language model | Medium | High | +2-3% |
| RandAugment | Low | High | +1-2% |
| Model ensemble | Medium | High | +1-3% |

### Medium Priority (Do Next)

| Technique | Effort | Impact | Gain |
|-----------|--------|--------|------|
| TTA | Low | Medium | +0.5-1.5% |
| SE blocks | Medium | Medium-High | +0.5-1% |
| Focal loss | Low | Medium | +0.3-0.7% |
| Mixup | Low | High | +0.5-1.5% |
| Multi-scale fusion | High | Medium-High | +1-1.5% |

### Low Priority (Consider Later)

| Technique | Effort | Impact | Gain |
|-----------|--------|--------|------|
| Curriculum learning | High | Medium | +0.3-0.8% |
| Super-resolution | Very High | Medium-High | +1-2% |
| NAS | Very High | Very High | +2-5% |
| GAN synthesis | Very High | High | +0.5-1.5% |

---

## Expected Final Performance

**Current**: 77.90% validation accuracy

**After Phase 1**: ~80-82% (+2-4%)

**After Phase 2**: ~81-85% (+1-3% additional)

**After Phase 3**: ~82-87% (+1-2% additional)

**After Phase 4**: ~84-90% (+2-3% additional)

**Best case (all techniques)**: **85-92% validation accuracy**

---

## Summary

### Top 5 Recommendations (by ROI)

1. **Beam Search Decoding** - Easy, high impact (+1-2%)
2. **Label Smoothing** - Very easy, medium-high impact (+0.5-1%)
3. **Language Model Integration** - Medium effort, high impact (+2-3%)
4. **RandAugment** - Easy, high impact (+1-2%)
5. **Model Ensemble** - Medium effort, high impact (+1-3%)

**Total expected gain from top 5**: **+5-11% accuracy**

**Realistic target**: **83-88% validation accuracy** (current: 77.90%)

---

## References

1. **Beam Search CTC**: "Towards End-to-End Speech Recognition with Deep Convolutional Neural Networks"
2. **Label Smoothing**: "Rethinking the Inception Architecture for Computer Vision" (Szegedy et al.)
3. **SE Blocks**: "Squeeze-and-Excitation Networks" (Hu et al., 2018)
4. **RandAugment**: "RandAugment: Practical automated data augmentation" (Cubuk et al., 2020)
5. **Knowledge Distillation**: "Distilling the Knowledge in a Neural Network" (Hinton et al., 2015)
6. **Focal Loss**: "Focal Loss for Dense Object Detection" (Lin et al., 2017)
7. **Mixup**: "mixup: Beyond Empirical Risk Minimization" (Zhang et al., 2018)

---

**Good luck improving your model! Start with Phase 1 for quick wins!** 🚀
