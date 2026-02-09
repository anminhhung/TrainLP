"""Configuration dataclass for the training pipeline."""
from dataclasses import dataclass, field
from typing import Dict
import torch


@dataclass
class Config:
    """Training configuration with all hyperparameters."""
    
    # Experiment tracking
    MODEL_TYPE: str = "restran"  # Fixed: ResTranOCR (best performing model)
    EXPERIMENT_NAME: str = MODEL_TYPE
    AUGMENTATION_LEVEL: str = "full"  # "full" or "light"
    USE_STN: bool = True  # Fixed: Always enabled (best performing configuration)
    
    # Data paths
    DATA_ROOT: str = "data/train"
    TEST_DATA_ROOT: str = "data/public_test"
    VAL_SPLIT_FILE: str = "data/val_tracks.json"
    SUBMISSION_FILE: str = "submission.txt"

    IMG_HEIGHT: int = 32
    IMG_WIDTH: int = 128

    # Character set
    CHARS: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    # Training hyperparameters
    BATCH_SIZE: int = 64
    LEARNING_RATE: float = 5e-4
    EPOCHS: int = 30
    SEED: int = 42
    NUM_WORKERS: int = 10
    WEIGHT_DECAY: float = 1e-4
    GRAD_CLIP: float = 5.0
    SPLIT_RATIO: float = 0.7  # 70% train, 30% validation
    USE_CUDNN_BENCHMARK: bool = False
    
    # ResTranOCR model hyperparameters (Phase 1: Larger Transformer)
    EMBEDDING_DIM: int = 768         # Must be divisible by TRANSFORMER_HEADS (768 ÷ 12 = 64 per head)
    TRANSFORMER_HEADS: int = 12      # Increased from 8 to 12
    TRANSFORMER_LAYERS: int = 6      # Increased from 3 to 6
    TRANSFORMER_FF_DIM: int = 2048
    TRANSFORMER_DROPOUT: float = 0.1
    
    DEVICE: torch.device = field(default_factory=lambda: torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    OUTPUT_DIR: str = "results"

    # Phase 1 Improvements
    # 1. Label Smoothing
    USE_LABEL_SMOOTHING: bool = True
    LABEL_SMOOTHING: float = 0.1  # Smoothing factor (0 to 1)

    # 2. Beam Search Decoding
    USE_BEAM_SEARCH: bool = True
    BEAM_WIDTH: int = 5  # Number of beams to maintain

    # 3. Cosine Annealing Scheduler
    USE_COSINE_ANNEALING: bool = True
    T_0: int = 10        # Restart every 10 epochs
    T_MULT: int = 2      # Double period after each restart
    ETA_MIN: float = 1e-6  # Minimum learning rate
    
    # Derived attributes (computed in __post_init__)
    CHAR2IDX: Dict[str, int] = field(default_factory=dict, init=False)
    IDX2CHAR: Dict[int, str] = field(default_factory=dict, init=False)
    NUM_CLASSES: int = field(default=0, init=False)
    
    def __post_init__(self):
        """Compute derived attributes after initialization."""
        self.CHAR2IDX = {char: idx + 1 for idx, char in enumerate(self.CHARS)}
        self.IDX2CHAR = {idx + 1: char for idx, char in enumerate(self.CHARS)}
        self.NUM_CLASSES = len(self.CHARS) + 1  # +1 for blank


def get_default_config() -> Config:
    """Returns the default configuration."""
    return Config()
