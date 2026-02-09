"""Post-processing utilities for OCR decoding."""
from collections import defaultdict
from itertools import groupby
from typing import Dict, List, Tuple

import numpy as np
import torch


def decode_with_confidence(
    preds: torch.Tensor,
    idx2char: Dict[int, str]
) -> List[Tuple[str, float]]:
    """CTC decode predictions with confidence scores using greedy decoding.
    
    Args:
        preds: Log-softmax predictions of shape [batch_size, time_steps, num_classes].
        idx2char: Index to character mapping.
    
    Returns:
        List of (predicted_string, confidence_score) tuples.
    """
    probs = preds.exp()
    max_probs, indices = probs.max(dim=2)
    indices_np = indices.detach().cpu().numpy()
    max_probs_np = max_probs.detach().cpu().numpy()
    
    batch_size, time_steps = indices_np.shape
    results: List[Tuple[str, float]] = []
    
    for batch_idx in range(batch_size):
        path = indices_np[batch_idx]
        probs_b = max_probs_np[batch_idx]
        
        # Group consecutive identical characters and filter blanks
        # groupby returns (key, group_iterator) pairs
        pred_chars = []
        confidences = []
        time_idx = 0
        
        for char_idx, group in groupby(path):
            group_list = list(group)
            group_size = len(group_list)
            
            if char_idx != 0:  # Skip blank
                pred_chars.append(idx2char.get(char_idx, ''))
                # Get maximum probability from this group
                group_probs = probs_b[time_idx:time_idx + group_size]
                confidences.append(float(np.max(group_probs)))
            
            time_idx += group_size
        
        pred_str = "".join(pred_chars)
        confidence = float(np.mean(confidences)) if confidences else 0.0
        results.append((pred_str, confidence))

    return results


def beam_search_decode(
    preds: torch.Tensor,
    idx2char: Dict[int, str],
    beam_width: int = 5
) -> List[Tuple[str, float]]:
    """CTC decode predictions using beam search for better accuracy.

    Beam search maintains multiple hypotheses and selects the best global sequence,
    unlike greedy decoding which makes locally optimal choices.

    Args:
        preds: Log-softmax predictions of shape [batch_size, time_steps, num_classes].
        idx2char: Index to character mapping.
        beam_width: Number of hypotheses to maintain (default: 5).

    Returns:
        List of (predicted_string, confidence_score) tuples.
    """
    log_probs = preds.detach().cpu().numpy()
    batch_size, time_steps, num_classes = log_probs.shape
    results: List[Tuple[str, float]] = []

    for batch_idx in range(batch_size):
        # Get log probabilities for this sample
        sample_log_probs = log_probs[batch_idx]  # [time_steps, num_classes]

        # Initialize beam with blank token
        beams = [([], 0.0)]  # (prefix, score)

        for t in range(time_steps):
            probs = sample_log_probs[t]
            new_beams = defaultdict(lambda: float('-inf'))

            for prefix, score in beams:
                # Option 1: Emit blank token
                blank_score = score + probs[0]
                new_beams[tuple(prefix)] = max(new_beams[tuple(prefix)], blank_score)

                # Option 2: Emit character tokens
                for c in range(1, num_classes):
                    char_score = score + probs[c]

                    # Extend with new character (if different from last)
                    if len(prefix) == 0 or prefix[-1] != c:
                        new_prefix = prefix + [c]
                        new_beams[tuple(new_prefix)] = max(
                            new_beams[tuple(new_prefix)],
                            char_score
                        )

                    # Repeat last character (after blank or different char)
                    if len(prefix) > 0 and prefix[-1] == c:
                        new_beams[tuple(prefix)] = max(
                            new_beams[tuple(prefix)],
                            char_score
                        )

            # Keep top-k beams
            beams = sorted(new_beams.items(), key=lambda x: x[1], reverse=True)[:beam_width]
            beams = [(list(k), v) for k, v in beams]

        # Return best beam
        if beams:
            best_prefix, best_score = beams[0]
            text = ''.join([idx2char.get(i, '') for i in best_prefix if i > 0])

            # Compute confidence: normalized exp score
            confidence = float(np.exp(best_score / max(len(best_prefix), 1)))
            results.append((text, confidence))
        else:
            results.append(('', 0.0))

    return results


def predict_with_tta(
    model,
    images: torch.Tensor,
    idx2char: Dict[int, str],
    num_augments: int = 5,
    use_beam_search: bool = True,
    beam_width: int = 5
) -> List[Tuple[str, float]]:
    """Test-time augmentation for robust predictions.

    Applies multiple slight variations to the input and averages predictions
    for more stable and accurate results.

    Args:
        model: Trained model (must be in eval mode).
        images: Input images [Batch, 5, 3, 32, 128].
        idx2char: Index to character mapping.
        num_augments: Number of augmented versions (default: 5).
        use_beam_search: Use beam search instead of greedy (default: True).
        beam_width: Beam width if using beam search (default: 5).

    Returns:
        List of (predicted_string, confidence_score) tuples.
    """
    model.eval()
    device = next(model.parameters()).device
    images = images.to(device)
    all_log_probs = []

    with torch.no_grad():
        # Original prediction
        log_probs = model(images)
        all_log_probs.append(log_probs)

        # Augmented versions
        for _ in range(num_augments - 1):
            # Slight brightness/contrast variations
            noise = torch.randn_like(images) * 0.02
            augmented = images + noise
            augmented = torch.clamp(augmented, -1, 1)

            log_probs_aug = model(augmented)
            all_log_probs.append(log_probs_aug)

        # Average log probabilities across all augmentations
        avg_log_probs = torch.stack(all_log_probs).mean(dim=0)

    # Decode using beam search or greedy
    if use_beam_search:
        results = beam_search_decode(avg_log_probs, idx2char, beam_width)
    else:
        results = decode_with_confidence(avg_log_probs, idx2char)

    return results
