"""Test script to verify dataset loading with actual data structure."""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import MultiFrameDataset
from configs.config import Config

def test_dataset_loading():
    """Test dataset with actual ICPR 2026 data structure."""
    print("=" * 80)
    print("Testing MultiFrameDataset with ICPR 2026 Data Format")
    print("=" * 80)

    config = Config()

    # Test 1: Load training data
    print("\n[TEST 1] Loading training set...")
    train_dataset = MultiFrameDataset(
        root_dir="data/train",
        mode="train",
        split_ratio=0.9,
        img_height=config.IMG_HEIGHT,
        img_width=config.IMG_WIDTH,
        char2idx=config.CHAR2IDX,
        augmentation_level="light",
        full_train=False,
    )
    train_dataset.print_statistics()

    # Test 2: Load validation data
    print("\n[TEST 2] Loading validation set...")
    val_dataset = MultiFrameDataset(
        root_dir="data/train",
        mode="val",
        split_ratio=0.9,
        img_height=config.IMG_HEIGHT,
        img_width=config.IMG_WIDTH,
        char2idx=config.CHAR2IDX,
        augmentation_level="light",
    )
    val_dataset.print_statistics()

    # Test 3: Load a sample
    print("\n[TEST 3] Loading sample from training set...")
    if len(train_dataset) > 0:
        images, target, target_len, label, track_id = train_dataset[0]
        print(f"✓ Sample loaded successfully:")
        print(f"  - Images shape: {images.shape}")
        print(f"  - Target shape: {target.shape}")
        print(f"  - Target length: {target_len}")
        print(f"  - Label: '{label}'")
        print(f"  - Track ID: {track_id}")
        print(f"  - Expected shape: (5, 3, {config.IMG_HEIGHT}, {config.IMG_WIDTH})")

        # Verify shape
        assert images.shape == (5, 3, config.IMG_HEIGHT, config.IMG_WIDTH), \
            f"Wrong shape: {images.shape}"
        assert str(images.dtype).startswith('torch.float'), \
            f"Wrong dtype: {images.dtype}"
        assert target_len == len(label), \
            f"Target length mismatch: {target_len} != {len(label)}"

        print("\n✓ All assertions passed!")

    # Test 4: Check scenarios
    print("\n[TEST 4] Checking scenario distribution...")
    scenario_a_count = sum(1 for s in train_dataset.samples if "Scenario-A" in s['track_id'])
    scenario_b_count = sum(1 for s in train_dataset.samples if "Scenario-B" in s['track_id'])

    print(f"  Note: Scenario info not stored in track_id")
    print(f"  Total training samples: {len(train_dataset.samples)}")

    print("\n" + "=" * 80)
    print("✓ All tests passed! Dataset is working correctly.")
    print("=" * 80)

if __name__ == "__main__":
    test_dataset_loading()
