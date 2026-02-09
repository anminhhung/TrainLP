"""ResTranOCR: ResNet34 + Transformer architecture (Advanced) with STN."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.components import ResNetFeatureExtractor, AttentionFusion, PositionalEncoding, STNBlock

class ResTranOCR(nn.Module):
    """
    Modern OCR architecture using STN, ResNet34 and Transformer.
    Pipeline: Input (5 frames) -> STN -> ResNet34 -> Attention Fusion -> Transformer -> CTC Head
    """
    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 512,
        transformer_heads: int = 8,
        transformer_layers: int = 3,
        transformer_ff_dim: int = 2048,
        dropout: float = 0.1
    ):
        super().__init__()
        # Validate embedding_dim is divisible by transformer_heads
        assert embedding_dim % transformer_heads == 0, \
            f"embedding_dim ({embedding_dim}) must be divisible by transformer_heads ({transformer_heads})"

        self.resnet_channels = 512  # ResNet34 output channels
        self.embedding_dim = embedding_dim

        # 1. Spatial Transformer Network (always enabled)
        self.stn = STNBlock(in_channels=3)

        # 2. Backbone: ResNet34
        self.backbone = ResNetFeatureExtractor(pretrained=False)

        # 3. Attention Fusion (works with ResNet output channels)
        self.fusion = AttentionFusion(channels=self.resnet_channels)

        # 3.5. Projection layer to map ResNet channels to embedding_dim
        if self.resnet_channels != self.embedding_dim:
            self.projection = nn.Conv2d(self.resnet_channels, self.embedding_dim, kernel_size=1)
        else:
            self.projection = nn.Identity()

        # 4. Transformer Encoder
        self.pos_encoder = PositionalEncoding(d_model=self.embedding_dim, dropout=dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_dim,
            nhead=transformer_heads,
            dim_feedforward=transformer_ff_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)

        # 5. Prediction Head
        self.head = nn.Linear(self.embedding_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [Batch, Frames, 3, H, W]
        Returns:
            Logits: [Batch, Seq_Len, Num_Classes]
        """
        b, f, c, h, w = x.size()
        x_flat = x.view(b * f, c, h, w)  # [B*F, C, H, W]

        # STN alignment
        theta = self.stn(x_flat)  # [B*F, 2, 3]
        grid = F.affine_grid(theta, x_flat.size(), align_corners=False)
        x_aligned = F.grid_sample(x_flat, grid, align_corners=False)

        features = self.backbone(x_aligned)  # [B*F, 512, 1, W']
        fused = self.fusion(features)       # [B, 512, 1, W']

        # Project to embedding dimension
        fused = self.projection(fused)      # [B, embedding_dim, 1, W']

        # Prepare for Transformer: [B, embedding_dim, 1, W'] -> [B, W', embedding_dim]
        seq_input = fused.squeeze(2).permute(0, 2, 1)
        
        # Add Positional Encoding and pass through Transformer
        seq_input = self.pos_encoder(seq_input)
        seq_out = self.transformer(seq_input) # [B, W', C]
        
        out = self.head(seq_out)              # [B, W', Num_Classes]
        return out.log_softmax(2)