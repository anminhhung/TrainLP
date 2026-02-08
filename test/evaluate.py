#!/usr/bin/env python3
"""
Evaluate predictions against ground truth labels.

This script compares prediction files with ground truth annotations
and computes detailed metrics.
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate predictions against ground truth"
    )
    parser.add_argument(
        "--predictions", type=str, required=True,
        help="Path to predictions file (format: track_id,predicted_text;confidence)"
    )
    parser.add_argument(
        "--ground-truth", type=str, required=True,
        help="Path to directory containing ground truth annotations"
    )
    parser.add_argument(
        "--output-errors", type=str, default=None,
        help="Output file for error analysis (optional)"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print detailed error analysis"
    )
    return parser.parse_args()


def load_predictions(pred_file: str) -> Dict[str, Tuple[str, float]]:
    """
    Load predictions from file.

    Args:
        pred_file: Path to predictions file.

    Returns:
        Dictionary mapping track_id to (predicted_text, confidence).
    """
    predictions = {}

    with open(pred_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                # Format: track_id,predicted_text;confidence
                track_part, conf_part = line.split(';')
                track_id, pred_text = track_part.split(',')
                confidence = float(conf_part)

                predictions[track_id] = (pred_text, confidence)
            except ValueError as e:
                print(f"⚠️ Warning: Skipping malformed line {line_num}: {line}")
                continue

    return predictions


def load_ground_truth(gt_dir: str) -> Dict[str, str]:
    """
    Load ground truth labels from directory.

    Args:
        gt_dir: Directory containing track folders with annotations.json.

    Returns:
        Dictionary mapping track_id to ground_truth_text.
    """
    ground_truth = {}

    # Find all track directories
    for track_path in Path(gt_dir).glob("**/track_*"):
        track_id = track_path.name
        json_path = track_path / "annotations.json"

        if json_path.exists():
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)

                # Handle both list and dict formats
                if isinstance(data, list):
                    data = data[0]

                # Try different possible keys
                label = data.get('plate_text') or data.get('license_plate') or data.get('text', '')

                if label:
                    ground_truth[track_id] = label
            except Exception as e:
                print(f"⚠️ Warning: Failed to load {json_path}: {e}")

    return ground_truth


def compute_edit_distance(s1: str, s2: str) -> int:
    """
    Compute Levenshtein edit distance between two strings.

    Args:
        s1: First string.
        s2: Second string.

    Returns:
        Edit distance.
    """
    if len(s1) < len(s2):
        return compute_edit_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            # j+1 instead of j since previous_row and current_row are one character longer than s2
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def analyze_errors(
    predictions: Dict[str, Tuple[str, float]],
    ground_truth: Dict[str, str],
    verbose: bool = False
) -> Tuple[Dict[str, any], List[Dict[str, any]]]:
    """
    Analyze prediction errors.

    Args:
        predictions: Dictionary of predictions.
        ground_truth: Dictionary of ground truth labels.
        verbose: Whether to print detailed analysis.

    Returns:
        Tuple of (metrics, error_list).
    """
    metrics = {
        "total": 0,
        "correct": 0,
        "accuracy": 0.0,
        "char_accuracy": 0.0,
        "avg_edit_distance": 0.0,
        "avg_confidence": 0.0,
        "correct_avg_confidence": 0.0,
        "wrong_avg_confidence": 0.0,
    }

    error_list = []
    total_chars = 0
    correct_chars = 0
    total_edit_distance = 0
    correct_confidences = []
    wrong_confidences = []

    # Analyze each prediction
    for track_id in sorted(predictions.keys()):
        if track_id not in ground_truth:
            continue

        pred_text, confidence = predictions[track_id]
        gt_text = ground_truth[track_id]

        metrics["total"] += 1
        metrics["avg_confidence"] += confidence

        is_correct = (pred_text == gt_text)

        if is_correct:
            metrics["correct"] += 1
            correct_confidences.append(confidence)
        else:
            wrong_confidences.append(confidence)

            # Record error
            edit_dist = compute_edit_distance(pred_text, gt_text)
            total_edit_distance += edit_dist

            error_info = {
                "track_id": track_id,
                "predicted": pred_text,
                "ground_truth": gt_text,
                "confidence": confidence,
                "edit_distance": edit_dist,
            }
            error_list.append(error_info)

        # Character-level accuracy
        total_chars += len(gt_text)
        for i in range(min(len(pred_text), len(gt_text))):
            if pred_text[i] == gt_text[i]:
                correct_chars += 1

    # Calculate final metrics
    if metrics["total"] > 0:
        metrics["accuracy"] = (metrics["correct"] / metrics["total"]) * 100
        metrics["avg_confidence"] /= metrics["total"]
        metrics["char_accuracy"] = (correct_chars / total_chars * 100) if total_chars > 0 else 0.0

        num_errors = metrics["total"] - metrics["correct"]
        if num_errors > 0:
            metrics["avg_edit_distance"] = total_edit_distance / num_errors

        if correct_confidences:
            metrics["correct_avg_confidence"] = sum(correct_confidences) / len(correct_confidences)
        if wrong_confidences:
            metrics["wrong_avg_confidence"] = sum(wrong_confidences) / len(wrong_confidences)

    return metrics, error_list


def print_metrics(metrics: Dict[str, any]) -> None:
    """Print evaluation metrics."""
    print("\n" + "=" * 60)
    print("📊 EVALUATION METRICS")
    print("=" * 60)
    print(f"Total samples:              {metrics['total']}")
    print(f"Correct predictions:        {metrics['correct']}")
    print(f"Wrong predictions:          {metrics['total'] - metrics['correct']}")
    print(f"\n{'Accuracy Metrics:':<30}")
    print(f"  Exact match accuracy:     {metrics['accuracy']:.2f}%")
    print(f"  Character-level accuracy: {metrics['char_accuracy']:.2f}%")
    print(f"  Avg edit distance:        {metrics['avg_edit_distance']:.2f}")
    print(f"\n{'Confidence Scores:':<30}")
    print(f"  Overall avg confidence:   {metrics['avg_confidence']:.4f}")
    print(f"  Correct avg confidence:   {metrics['correct_avg_confidence']:.4f}")
    print(f"  Wrong avg confidence:     {metrics['wrong_avg_confidence']:.4f}")
    print("=" * 60)


def print_error_analysis(error_list: List[Dict[str, any]], max_errors: int = 20) -> None:
    """Print detailed error analysis."""
    if not error_list:
        print("\n✅ No errors found!")
        return

    print(f"\n❌ ERROR ANALYSIS (showing first {max_errors} errors):")
    print("=" * 80)
    print(f"{'Track ID':<20} {'Predicted':<15} {'Ground Truth':<15} {'Conf':<8} {'Edit Dist':<10}")
    print("-" * 80)

    # Sort by edit distance (descending) then confidence (ascending)
    sorted_errors = sorted(error_list, key=lambda x: (-x['edit_distance'], x['confidence']))

    for error in sorted_errors[:max_errors]:
        print(f"{error['track_id']:<20} {error['predicted']:<15} {error['ground_truth']:<15} "
              f"{error['confidence']:>7.4f} {error['edit_distance']:>10}")

    if len(error_list) > max_errors:
        print(f"... and {len(error_list) - max_errors} more errors")

    print("=" * 80)


def save_error_analysis(error_list: List[Dict[str, any]], output_file: str) -> None:
    """Save error analysis to file."""
    with open(output_file, 'w') as f:
        f.write("Track ID,Predicted,Ground Truth,Confidence,Edit Distance\n")
        for error in sorted(error_list, key=lambda x: -x['edit_distance']):
            f.write(f"{error['track_id']},{error['predicted']},{error['ground_truth']},"
                   f"{error['confidence']:.4f},{error['edit_distance']}\n")

    print(f"\n💾 Error analysis saved to: {output_file}")


def main():
    """Main evaluation function."""
    args = parse_args()

    print("=" * 60)
    print("🔍 Prediction Evaluation")
    print("=" * 60)
    print(f"Predictions:   {args.predictions}")
    print(f"Ground truth:  {args.ground_truth}")
    print("=" * 60)

    # Load predictions
    print("\n📂 Loading predictions...")
    predictions = load_predictions(args.predictions)
    print(f"✅ Loaded {len(predictions)} predictions")

    # Load ground truth
    print("\n📂 Loading ground truth...")
    ground_truth = load_ground_truth(args.ground_truth)
    print(f"✅ Loaded {len(ground_truth)} ground truth labels")

    # Find common tracks
    common_tracks = set(predictions.keys()) & set(ground_truth.keys())
    print(f"\n🔗 Found {len(common_tracks)} matching tracks")

    if len(common_tracks) == 0:
        print("❌ Error: No matching tracks found!")
        return

    # Filter to common tracks
    predictions = {k: v for k, v in predictions.items() if k in common_tracks}
    ground_truth = {k: v for k, v in ground_truth.items() if k in common_tracks}

    # Analyze errors
    print("\n🔬 Analyzing predictions...")
    metrics, error_list = analyze_errors(predictions, ground_truth, verbose=args.verbose)

    # Print results
    print_metrics(metrics)

    if args.verbose or len(error_list) <= 50:
        print_error_analysis(error_list, max_errors=50 if args.verbose else 20)

    # Save error analysis
    if args.output_errors:
        save_error_analysis(error_list, args.output_errors)

    print("\n✅ Evaluation completed!")


if __name__ == "__main__":
    main()
