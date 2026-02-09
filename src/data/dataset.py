"""MultiFrameDataset for ICPR 2026 Low-Resolution License Plate Recognition Challenge.

Data Structure:
    data/train/
        Scenario-A/
            Brazilian/track_XXXXX/
            Mercosur/track_XXXXX/
        Scenario-B/
            Brazilian/track_XXXXX/
            Mercosur/track_XXXXX/

    Each track contains:
        - lr-001.png to lr-005.png (low-resolution frames)
        - hr-001.png to hr-005.png (high-resolution frames)
        - annotations.json with format:
            {
                "plate_text": "ABC1234",
                "plate_layout": "Brazilian" or "Mercosur",
                "corners": {...}  # bounding box corners (empty in Scenario-B)
            }
"""
import glob
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from src.data.transforms import (
    get_train_transforms,
    get_val_transforms,
    get_degradation_transforms,
    get_light_transforms,
)


class MultiFrameDataset(Dataset):
    """Dataset for multi-frame license plate recognition.
    
    Handles both real LR images and synthetic LR (degraded HR) images.
    Implements Scenario-B specific validation splitting logic.
    """
    
    def __init__(
        self,
        root_dir: str,
        mode: str = 'train',
        split_ratio: float = 0.9,
        img_height: int = 32,
        img_width: int = 128,
        char2idx: Dict[str, int] = None,
        val_split_file: str = "data/val_tracks.json",
        seed: int = 42,
        augmentation_level: str = "full",
        is_test: bool = False,
        full_train: bool = False,
    ):
        """Initialize MultiFrame dataset for ICPR 2026 Challenge.

        Args:
            root_dir: Root directory (e.g., 'data/train' or 'data/test').
                     Expects structure: Scenario-{A|B}/{Brazilian|Mercosur}/track_XXXXX/
            mode: 'train' or 'val'.
            split_ratio: Train/val split ratio (default 0.9).
            img_height: Target image height (default 32).
            img_width: Target image width (default 128).
            char2idx: Character to index mapping for CTC.
            val_split_file: Path to save/load validation track IDs.
            seed: Random seed for reproducible splitting.
            augmentation_level: 'full' (aggressive) or 'light' (minimal) augmentation.
            is_test: If True, load test data without labels (for inference).
            full_train: If True, use all tracks for training (no validation split).
        """
        self.mode = mode
        self.samples: List[Dict[str, Any]] = []
        self.img_height = img_height
        self.img_width = img_width
        self.char2idx = char2idx or {}
        self.val_split_file = val_split_file
        self.seed = seed
        self.augmentation_level = augmentation_level
        self.is_test = is_test
        self.full_train = full_train
        
        if mode == 'train':
            # Training: apply augmentation on the fly
            if augmentation_level == "light":
                self.transform = get_light_transforms(img_height, img_width)
            else:
                self.transform = get_train_transforms(img_height, img_width)
            self.degrade = get_degradation_transforms()
        else:
            # Validation or test: only resize and normalize
            self.transform = get_val_transforms(img_height, img_width)
            self.degrade = None

        print(f"[{mode.upper()}] Scanning: {root_dir}")
        abs_root = os.path.abspath(root_dir)
        search_path = os.path.join(abs_root, "**", "track_*")
        all_tracks = sorted(glob.glob(search_path, recursive=True))
        
        if not all_tracks:
            print("❌ ERROR: No data found.")
            return

        # Handle test mode differently
        if is_test:
            print(f"[TEST] Loaded {len(all_tracks)} tracks.")
            self._index_test_samples(all_tracks)
            print(f"-> Total: {len(self.samples)} test samples.")
        else:
            train_tracks, val_tracks = self._load_or_create_split(all_tracks, split_ratio)
            
            selected_tracks = train_tracks if mode == 'train' else val_tracks
            print(f"[{mode.upper()}] Loaded {len(selected_tracks)} tracks.")
            
            self._index_samples(selected_tracks)
            print(f"-> Total: {len(self.samples)} samples.")

    def _load_or_create_split(
        self,
        all_tracks: List[str],
        split_ratio: float
    ) -> Tuple[List[str], List[str]]:
        """Load existing split or create new one with Scenario-B priority."""
        # If full_train mode, return all tracks as training
        if self.full_train:
            print("📌 FULL TRAIN MODE: Using all tracks for training (no validation split).")
            return all_tracks, []
        
        train_tracks, val_tracks = [], []
        
        # 1. Load split file if exists
        if os.path.exists(self.val_split_file):
            print(f"📂 Loading split from '{self.val_split_file}'...")
            try:
                with open(self.val_split_file, 'r') as f:
                    val_ids = set(json.load(f))
            except Exception:
                val_ids = set()

            for t in all_tracks:
                if os.path.basename(t) in val_ids:
                    val_tracks.append(t)
                else:
                    train_tracks.append(t)
            
            # Check consistency: If val empty or no Scenario-B, recreate
            scenario_b_in_val = any("Scenario-B" in t for t in val_tracks)
            if not val_tracks or (not scenario_b_in_val and len(all_tracks) > 100):
                print("⚠️ Split file invalid or missing Scenario-B. Recreating...")
                val_tracks = []  # Reset to trigger new split logic

        # 2. Create new split if needed
        if not val_tracks:
            print("⚠️ Creating new split (Taking Val from all tracks)...")

            # Calculate validation size from ALL tracks
            val_size = max(1, int(len(all_tracks) * (1 - split_ratio)))

            # Shuffle all tracks and take validation from the beginning
            shuffled_tracks = all_tracks.copy()
            random.Random(self.seed).shuffle(shuffled_tracks)
            val_tracks = shuffled_tracks[:val_size]

            # Train = (All) - (Val)
            val_set = set(val_tracks)
            train_tracks = [t for t in all_tracks if t not in val_set]
            
            # Save track IDs (folder names)
            os.makedirs(os.path.dirname(self.val_split_file), exist_ok=True)
            with open(self.val_split_file, 'w') as f:
                json.dump([os.path.basename(t) for t in val_tracks], f, indent=2)

        return train_tracks, val_tracks

    def _index_samples(self, tracks: List[str]) -> None:
        """Index all samples from selected tracks.

        Loads from annotations.json format:
            {
                "plate_text": "ABC1234",
                "plate_layout": "Brazilian" | "Mercosur",
                "corners": {...}
            }

        For each track, creates:
            1. Real LR sample from lr-001.png to lr-005.png
            2. Synthetic LR sample from hr-001.png to hr-005.png (training only)
        """
        for track_path in tqdm(tracks, desc=f"Indexing {self.mode}"):
            json_path = os.path.join(track_path, "annotations.json")
            if not os.path.exists(json_path):
                continue

            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    annotation = json.load(f)

                # Extract plate text from standard format
                label = annotation.get('plate_text', '').strip()
                if not label:
                    continue

                track_id = os.path.basename(track_path)
                plate_layout = annotation.get('plate_layout', 'Unknown')

                # Load exactly 5 frames per track (lr-001.png/.jpg to lr-005.png/.jpg)
                lr_files = sorted(glob.glob(os.path.join(track_path, "lr-*.png")))
                lr_files += sorted(glob.glob(os.path.join(track_path, "lr-*.jpg")))
                lr_files = sorted(lr_files)  # Resort after combining

                hr_files = sorted(glob.glob(os.path.join(track_path, "hr-*.png")))
                hr_files += sorted(glob.glob(os.path.join(track_path, "hr-*.jpg")))
                hr_files = sorted(hr_files)  # Resort after combining

                if len(lr_files) != 5:
                    continue  # Skip tracks with missing frames

                # Real LR samples (always included)
                self.samples.append({
                    'paths': lr_files,
                    'label': label,
                    'is_synthetic': False,
                    'track_id': track_id,
                    'plate_layout': plate_layout
                })

                # Synthetic LR samples (degraded HR, training only)
                if self.mode == 'train' and len(hr_files) == 5:
                    self.samples.append({
                        'paths': hr_files,
                        'label': label,
                        'is_synthetic': True,
                        'track_id': track_id + '_synth',
                        'plate_layout': plate_layout
                    })
            except Exception as e:
                # Skip corrupted annotations
                continue

    def _index_test_samples(self, tracks: List[str]) -> None:
        """Index test samples without labels (for inference/submission).

        Test data should have the same structure but without annotations.json
        or with annotations.json containing no plate_text.
        """
        for track_path in tqdm(tracks, desc="Indexing test"):
            track_id = os.path.basename(track_path)

            # Load exactly 5 LR frames (lr-001.png/.jpg to lr-005.png/.jpg)
            lr_files = sorted(glob.glob(os.path.join(track_path, "lr-*.png")))
            lr_files += sorted(glob.glob(os.path.join(track_path, "lr-*.jpg")))
            lr_files = sorted(lr_files)  # Resort after combining

            if len(lr_files) == 5:
                self.samples.append({
                    'paths': lr_files,
                    'label': '',  # No label for test data
                    'is_synthetic': False,
                    'track_id': track_id,
                    'plate_layout': 'Unknown'
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int, str, str]:
        """Load exactly 5 frames per track.

        Pipeline:
            1. Read 5 frames (lr-001 to lr-005 or hr-001 to hr-005)
            2. If synthetic (HR): apply degradation transform
            3. Apply train/val transform (augmentation or resize+normalize)
            4. Stack into (5, C, H, W) tensor

        Returns:
            images: (5, C, H, W) tensor
            target: Encoded label indices
            target_len: Length of target sequence
            label: Original text label
            track_id: Track identifier
        """
        item = self.samples[idx]
        img_paths = item['paths']
        label = item['label']
        is_synthetic = item['is_synthetic']
        track_id = item['track_id']

        images_list = []
        for img_path in img_paths:
            # Load image as RGB
            image = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Cannot load image: {img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Step 1: Apply degradation (if synthetic HR → LR)
            if is_synthetic and self.degrade:
                image = self.degrade(image=image)['image']

            # Step 2: Apply train/val transform
            image = self.transform(image=image)['image']
            images_list.append(image)

        # Stack 5 frames: (5, C, H, W)
        images_tensor = torch.stack(images_list, dim=0)

        # Encode label for CTC loss
        if self.is_test:
            target = [0]  # Dummy target for test mode
            target_len = 1
        else:
            target = [self.char2idx[c] for c in label if c in self.char2idx]
            if len(target) == 0:
                target = [0]  # Fallback for empty labels
            target_len = len(target)

        return (
            images_tensor,
            torch.tensor(target, dtype=torch.long),
            target_len,
            label,
            track_id
        )

    def print_statistics(self) -> None:
        """Print dataset statistics."""
        print(f"\n{'='*60}")
        print(f"Dataset Statistics ({self.mode.upper()} mode)")
        print(f"{'='*60}")
        print(f"Total samples: {len(self.samples)}")

        if not self.is_test:
            # Count real vs synthetic
            real_count = sum(1 for s in self.samples if not s['is_synthetic'])
            synth_count = sum(1 for s in self.samples if s['is_synthetic'])
            print(f"  - Real LR: {real_count}")
            print(f"  - Synthetic LR: {synth_count}")

            # Count by plate layout
            layout_counts = {}
            for s in self.samples:
                layout = s.get('plate_layout', 'Unknown')
                layout_counts[layout] = layout_counts.get(layout, 0) + 1

            print(f"\nBy plate layout:")
            for layout, count in sorted(layout_counts.items()):
                print(f"  - {layout}: {count}")

            # Label length distribution
            label_lengths = [len(s['label']) for s in self.samples if not s['is_synthetic']]
            if label_lengths:
                print(f"\nLabel lengths (real samples only):")
                print(f"  - Min: {min(label_lengths)}, Max: {max(label_lengths)}")
                print(f"  - Average: {sum(label_lengths) / len(label_lengths):.1f}")

        print(f"{'='*60}\n")

    @staticmethod
    def collate_fn(batch: List[Tuple]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[str, ...], Tuple[str, ...]]:
        """Custom collate function for variable-length labels.

        Args:
            batch: List of (images, target, target_len, label, track_id)

        Returns:
            images: (B, 5, C, H, W) stacked frames
            targets: (sum of target_lens) concatenated targets
            target_lengths: (B,) lengths for CTC loss
            labels_text: Tuple of original text labels
            track_ids: Tuple of track identifiers
        """
        images, targets, target_lengths, labels_text, track_ids = zip(*batch)
        images = torch.stack(images, 0)
        targets = torch.cat(targets)
        target_lengths = torch.tensor(target_lengths, dtype=torch.long)
        return images, targets, target_lengths, labels_text, track_ids
