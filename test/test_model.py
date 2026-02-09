#!/usr/bin/env python3
"""
Test script for ResTranOCR model.

This script provides comprehensive testing functionality:
1. Load trained model checkpoint
2. Run inference on test data
3. Evaluate performance metrics (if labels available)
4. Generate submission file
5. Visualize predictions (optional)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from src.data.dataset import MultiFrameDataset
from src.models.restran import ResTranOCR
from src.utils.postprocess import decode_with_confidence


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Test ResTranOCR model on license plate recognition"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to model checkpoint (.pth file)"
    )
    parser.add_argument(
        "--data-root", type=str, required=True,
        help="Root directory containing test data"
    )
    parser.add_argument(
        "--output-file", type=str, default="test_predictions.txt",
        help="Output file for predictions (default: test_predictions.txt)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Batch size for inference (default: 32)"
    )
    parser.add_argument(
        "--has-labels", action="store_true",
        help="Set this if test data has labels (for evaluation)"
    )
    parser.add_argument(
        "--visualize", action="store_true",
        help="Generate visualization of predictions (requires matplotlib)"
    )
    parser.add_argument(
        "--num-workers", type=int, default=4,
        help="Number of data loader workers (default: 4)"
    )
    return parser.parse_args()


class ModelTester:
    """Test ResTranOCR model on test data."""

    def __init__(self, checkpoint_path: str, config: Config):
        """
        Initialize tester with model checkpoint.

        Args:
            checkpoint_path: Path to model checkpoint file.
            config: Configuration object.
        """
        self.config = config
        self.device = config.DEVICE
        self.idx2char = config.IDX2CHAR

        # Initialize model
        print(f"🔧 Initializing ResTranOCR model...")
        self.model = ResTranOCR(
            num_classes=config.NUM_CLASSES,
            embedding_dim=config.EMBEDDING_DIM,
            transformer_heads=config.TRANSFORMER_HEADS,
            transformer_layers=config.TRANSFORMER_LAYERS,
            transformer_ff_dim=config.TRANSFORMER_FF_DIM,
            dropout=config.TRANSFORMER_DROPOUT,
        ).to(self.device)

        # Load checkpoint
        print(f"📦 Loading checkpoint: {checkpoint_path}")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint)
        self.model.eval()

        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"✅ Model loaded successfully!")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Device: {self.device}")

    def predict(
        self,
        data_loader: DataLoader,
        has_labels: bool = False
    ) -> Tuple[List[Tuple[str, str, float]], Dict[str, float]]:
        """
        Run inference on data loader.

        Args:
            data_loader: DataLoader for test data.
            has_labels: Whether data has ground truth labels.

        Returns:
            Tuple of (predictions_list, metrics_dict).
            predictions_list: List of (track_id, predicted_text, confidence).
            metrics_dict: Dictionary with accuracy metrics (if has_labels=True).
        """
        print(f"\n🔮 Running inference...")
        predictions: List[Tuple[str, str, float]] = []
        metrics = {"total": 0, "correct": 0, "accuracy": 0.0}

        if has_labels:
            all_gt = []
            all_pred = []

        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Testing"):
                images, targets, target_lengths, labels_text, track_ids = batch
                images = images.to(self.device)

                # Forward pass
                preds = self.model(images)

                # Decode predictions
                decoded_list = decode_with_confidence(preds, self.idx2char)

                # Store predictions
                for i, (pred_text, conf) in enumerate(decoded_list):
                    track_id = track_ids[i]
                    predictions.append((track_id, pred_text, conf))

                    # Compute accuracy if labels available
                    if has_labels:
                        gt_text = labels_text[i]
                        all_gt.append(gt_text)
                        all_pred.append(pred_text)

                        metrics["total"] += 1
                        if pred_text == gt_text:
                            metrics["correct"] += 1

        # Calculate metrics
        if has_labels and metrics["total"] > 0:
            metrics["accuracy"] = (metrics["correct"] / metrics["total"]) * 100

            # Calculate character-level metrics
            total_chars = 0
            correct_chars = 0
            for gt, pred in zip(all_gt, all_pred):
                total_chars += len(gt)
                for i in range(min(len(gt), len(pred))):
                    if gt[i] == pred[i]:
                        correct_chars += 1

            metrics["char_accuracy"] = (correct_chars / total_chars * 100) if total_chars > 0 else 0.0

        return predictions, metrics

    def save_predictions(
        self,
        predictions: List[Tuple[str, str, float]],
        output_file: str
    ) -> None:
        """
        Save predictions to file in submission format.

        Args:
            predictions: List of (track_id, predicted_text, confidence).
            output_file: Output file path.
        """
        print(f"\n💾 Saving predictions to: {output_file}")

        # Create output directory if needed
        os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)

        # Write predictions
        with open(output_file, 'w') as f:
            for track_id, pred_text, conf in predictions:
                f.write(f"{track_id},{pred_text};{conf:.4f}\n")

        print(f"✅ Saved {len(predictions)} predictions")

    def print_sample_predictions(
        self,
        predictions: List[Tuple[str, str, float]],
        num_samples: int = 10
    ) -> None:
        """
        Print sample predictions for inspection.

        Args:
            predictions: List of (track_id, predicted_text, confidence).
            num_samples: Number of samples to print.
        """
        print(f"\n📋 Sample Predictions (first {num_samples}):")
        print("-" * 60)
        print(f"{'Track ID':<20} {'Predicted':<15} {'Confidence':<10}")
        print("-" * 60)

        for track_id, pred_text, conf in predictions[:num_samples]:
            print(f"{track_id:<20} {pred_text:<15} {conf:>9.4f}")

        if len(predictions) > num_samples:
            print(f"... and {len(predictions) - num_samples} more")

    def print_metrics(self, metrics: Dict[str, float]) -> None:
        """
        Print evaluation metrics.

        Args:
            metrics: Dictionary with accuracy metrics.
        """
        if metrics["total"] > 0:
            print(f"\n📊 Evaluation Metrics:")
            print("-" * 60)
            print(f"Total samples:        {metrics['total']}")
            print(f"Correct predictions:  {metrics['correct']}")
            print(f"Accuracy:             {metrics['accuracy']:.2f}%")
            if "char_accuracy" in metrics:
                print(f"Character accuracy:   {metrics['char_accuracy']:.2f}%")
            print("-" * 60)


def visualize_predictions(
    predictions: List[Tuple[str, str, float]],
    output_dir: str = "test/visualizations"
) -> None:
    """
    Create visualizations of predictions.

    Args:
        predictions: List of (track_id, predicted_text, confidence).
        output_dir: Directory to save visualizations.
    """
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("⚠️ Matplotlib not installed. Skipping visualization.")
        return

    print(f"\n📊 Generating visualizations...")
    os.makedirs(output_dir, exist_ok=True)

    # Extract confidence scores
    confidences = [conf for _, _, conf in predictions]

    # Plot 1: Confidence distribution
    plt.figure(figsize=(10, 6))
    plt.hist(confidences, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Confidence Score', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Prediction Confidence Scores', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)

    # Add statistics
    mean_conf = np.mean(confidences)
    median_conf = np.median(confidences)
    plt.axvline(mean_conf, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_conf:.3f}')
    plt.axvline(median_conf, color='green', linestyle='--', linewidth=2, label=f'Median: {median_conf:.3f}')
    plt.legend()

    conf_dist_path = os.path.join(output_dir, "confidence_distribution.png")
    plt.savefig(conf_dist_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Saved: {conf_dist_path}")

    # Plot 2: Confidence statistics
    plt.figure(figsize=(10, 6))

    stats = {
        'Mean': np.mean(confidences),
        'Median': np.median(confidences),
        'Min': np.min(confidences),
        'Max': np.max(confidences),
        'Std Dev': np.std(confidences)
    }

    bars = plt.bar(stats.keys(), stats.values(), color=['blue', 'green', 'red', 'orange', 'purple'])
    plt.ylabel('Confidence Score', fontsize=12)
    plt.title('Confidence Score Statistics', fontsize=14, fontweight='bold')
    plt.ylim(0, 1.0)
    plt.grid(True, axis='y', alpha=0.3)

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10)

    stats_path = os.path.join(output_dir, "confidence_statistics.png")
    plt.savefig(stats_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Saved: {stats_path}")

    # Plot 3: Prediction length distribution
    pred_lengths = [len(pred_text) for _, pred_text, _ in predictions]

    plt.figure(figsize=(10, 6))
    plt.hist(pred_lengths, bins=range(min(pred_lengths), max(pred_lengths) + 2),
             edgecolor='black', alpha=0.7, align='left')
    plt.xlabel('Predicted Text Length', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Predicted License Plate Lengths', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)

    length_dist_path = os.path.join(output_dir, "length_distribution.png")
    plt.savefig(length_dist_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Saved: {length_dist_path}")

    print(f"✅ Visualizations saved to: {output_dir}")


def main():
    """Main testing function."""
    args = parse_args()

    # Initialize config
    config = Config()
    config.BATCH_SIZE = args.batch_size
    config.NUM_WORKERS = args.num_workers

    print("=" * 60)
    print("🧪 ResTranOCR Model Testing")
    print("=" * 60)
    print(f"Checkpoint:  {args.checkpoint}")
    print(f"Data root:   {args.data_root}")
    print(f"Output file: {args.output_file}")
    print(f"Has labels:  {args.has_labels}")
    print(f"Batch size:  {args.batch_size}")
    print("=" * 60)

    # Validate inputs
    if not os.path.exists(args.checkpoint):
        print(f"❌ Error: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    if not os.path.exists(args.data_root):
        print(f"❌ Error: Data root not found: {args.data_root}")
        sys.exit(1)

    # Initialize tester
    tester = ModelTester(args.checkpoint, config)

    # Create test dataset
    print(f"\n📁 Loading test data from: {args.data_root}")
    test_dataset = MultiFrameDataset(
        root_dir=args.data_root,
        mode='val',  # Use val mode for clean transforms
        img_height=config.IMG_HEIGHT,
        img_width=config.IMG_WIDTH,
        char2idx=config.CHAR2IDX,
        seed=config.SEED,
        is_test=not args.has_labels,  # is_test=True if no labels
    )

    if len(test_dataset) == 0:
        print("❌ Error: Test dataset is empty!")
        sys.exit(1)

    print(f"✅ Loaded {len(test_dataset)} test samples")

    # Create data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=MultiFrameDataset.collate_fn,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # Run inference
    predictions, metrics = tester.predict(test_loader, has_labels=args.has_labels)

    # Print results
    tester.print_sample_predictions(predictions, num_samples=10)

    if args.has_labels:
        tester.print_metrics(metrics)

    # Save predictions
    tester.save_predictions(predictions, args.output_file)

    # Generate visualizations
    if args.visualize:
        visualize_predictions(predictions, output_dir="test/visualizations")

    print("\n" + "=" * 60)
    print("✅ Testing completed successfully!")
    print("=" * 60)

    # Print summary
    print(f"\n📌 Summary:")
    print(f"   Total predictions: {len(predictions)}")
    if args.has_labels and metrics["total"] > 0:
        print(f"   Accuracy: {metrics['accuracy']:.2f}%")
    print(f"   Output file: {args.output_file}")
    if args.visualize:
        print(f"   Visualizations: test/visualizations/")


if __name__ == "__main__":
    main()
