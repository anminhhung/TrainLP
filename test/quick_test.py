#!/usr/bin/env python3
"""
Quick sanity test for ResTranOCR model.

This script performs a quick test to verify:
1. Model can be loaded successfully
2. Forward pass works correctly
3. Output shape is correct
4. CTC decoding works
"""

import os
import sys

import torch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from src.models.restran import ResTranOCR
from src.utils.postprocess import decode_with_confidence


def test_model_initialization():
    """Test model initialization."""
    print("🔧 Testing model initialization...")

    config = Config()
    model = ResTranOCR(
        num_classes=config.NUM_CLASSES,
        embedding_dim=config.EMBEDDING_DIM,
        transformer_heads=config.TRANSFORMER_HEADS,
        transformer_layers=config.TRANSFORMER_LAYERS,
        transformer_ff_dim=config.TRANSFORMER_FF_DIM,
        dropout=config.TRANSFORMER_DROPOUT,
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"   ✅ Model initialized successfully")
    print(f"   Total parameters: {total_params:,}")

    return model, config


def test_forward_pass(model, config):
    """Test forward pass."""
    print("\n🔄 Testing forward pass...")

    # Create dummy input: [batch_size, num_frames, channels, height, width]
    batch_size = 2
    num_frames = 5
    channels = 3
    height = config.IMG_HEIGHT
    width = config.IMG_WIDTH

    dummy_input = torch.randn(batch_size, num_frames, channels, height, width)
    print(f"   Input shape: {list(dummy_input.shape)}")

    # Forward pass
    model.eval()
    with torch.no_grad():
        output = model(dummy_input)

    print(f"   Output shape: {list(output.shape)}")
    print(f"   ✅ Forward pass successful")

    # Verify output shape
    assert output.dim() == 3, f"Expected 3D output, got {output.dim()}D"
    assert output.size(0) == batch_size, f"Batch size mismatch"
    assert output.size(2) == config.NUM_CLASSES, f"Num classes mismatch"

    return output


def test_ctc_decoding(output, config):
    """Test CTC decoding."""
    print("\n🔍 Testing CTC decoding...")

    decoded_list = decode_with_confidence(output, config.IDX2CHAR)

    print(f"   Number of decoded samples: {len(decoded_list)}")
    for i, (pred_text, confidence) in enumerate(decoded_list):
        print(f"   Sample {i+1}: '{pred_text}' (confidence: {confidence:.4f})")

    print(f"   ✅ CTC decoding successful")

    return decoded_list


def test_checkpoint_loading(model, checkpoint_path=None):
    """Test checkpoint loading (if checkpoint exists)."""
    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        print("\n⚠️ Skipping checkpoint test (no checkpoint specified)")
        return

    print(f"\n📦 Testing checkpoint loading...")
    print(f"   Checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint)

    print(f"   ✅ Checkpoint loaded successfully")


def test_device_compatibility():
    """Test CUDA availability and device compatibility."""
    print("\n🖥️ Testing device compatibility...")

    if torch.cuda.is_available():
        print(f"   ✅ CUDA available")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA version: {torch.version.cuda}")

        # Test GPU forward pass
        config = Config()
        model = ResTranOCR(
            num_classes=config.NUM_CLASSES,
            embedding_dim=config.EMBEDDING_DIM,
            transformer_heads=config.TRANSFORMER_HEADS,
            transformer_layers=config.TRANSFORMER_LAYERS,
            transformer_ff_dim=config.TRANSFORMER_FF_DIM,
            dropout=config.TRANSFORMER_DROPOUT,
        ).cuda()

        dummy_input = torch.randn(1, 5, 3, 32, 128).cuda()

        with torch.no_grad():
            output = model(dummy_input)

        print(f"   ✅ GPU forward pass successful")
        print(f"   Output device: {output.device}")
    else:
        print(f"   ⚠️ CUDA not available (CPU only)")


def main():
    """Run all tests."""
    print("=" * 60)
    print("🧪 ResTranOCR Quick Sanity Test")
    print("=" * 60)

    try:
        # Test 1: Model initialization
        model, config = test_model_initialization()

        # Test 2: Forward pass
        output = test_forward_pass(model, config)

        # Test 3: CTC decoding
        decoded_list = test_ctc_decoding(output, config)

        # Test 4: Device compatibility
        test_device_compatibility()

        # Test 5: Checkpoint loading (optional)
        # Uncomment and provide checkpoint path to test
        # test_checkpoint_loading(model, checkpoint_path="results/restran_best.pth")

        print("\n" + "=" * 60)
        print("✅ All tests passed successfully!")
        print("=" * 60)
        print("\n📌 Next steps:")
        print("   1. Train the model: python train.py")
        print("   2. Test on real data: python test/test_model.py --checkpoint <path> --data-root <path>")

    except Exception as e:
        print("\n" + "=" * 60)
        print(f"❌ Test failed with error:")
        print(f"   {type(e).__name__}: {e}")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
