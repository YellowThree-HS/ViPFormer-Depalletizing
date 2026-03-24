"""
Shared model components for ViPFormer architecture.

Includes: PatchEmbedding, PositionalEncoding, TransformerBlock, TransformerEncoder,
          ClassificationHead, SegmentationHead (SegFromEncoded, no skip connections).
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ViPFormerConfig:
    """Base configuration for ViPFormer (N=4 Transformer blocks)."""
    img_height: int = 480
    img_width: int = 640

    pretrained: bool = True
    freeze_bn: bool = False

    hidden_dim: int = 384
    num_heads: int = 6
    num_layers: int = 4
    mlp_dim: int = 1536
    dropout: float = 0.1
    attention_dropout: float = 0.0

    num_classes: int = 1
    cls_hidden_dim: int = 256
    seg_classes: int = 1

    seg_decoder_channels: Tuple[int, ...] = (256, 128, 64, 32)


# ---------------------------------------------------------------------------
# Patch Embedding
# ---------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    """Project CNN feature maps into transformer token sequences."""

    def __init__(self, in_channels: int, hidden_dim: int, patch_size: int = 1):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


# ---------------------------------------------------------------------------
# Positional Encoding
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """Learnable positional encoding."""

    def __init__(self, hidden_dim: int, max_len: int = 10000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_len, hidden_dim))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        x = x + self.pos_embedding[:, :seq_len, :]
        return self.dropout(x)


# ---------------------------------------------------------------------------
# Transformer
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, mlp_dim: int,
                 dropout: float = 0.1, attention_dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = MultiHeadAttention(hidden_dim, num_heads, attention_dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    """Stack of Transformer blocks – the core reasoning body."""

    def __init__(self, config: ViPFormerConfig):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(
                hidden_dim=config.hidden_dim,
                num_heads=config.num_heads,
                mlp_dim=config.mlp_dim,
                dropout=config.dropout,
                attention_dropout=config.attention_dropout,
            )
            for _ in range(config.num_layers)
        ])
        self.norm = nn.LayerNorm(config.hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


# ---------------------------------------------------------------------------
# Classification Head
# ---------------------------------------------------------------------------

class ClassificationHead(nn.Module):
    """Global Stability Head (Sec. III-D-1).

    Aggregates all token representations via global average pooling then
    predicts stability through an MLP.
    """

    def __init__(self, hidden_dim: int, cls_hidden_dim: int, num_classes: int,
                 dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, cls_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(cls_hidden_dim, cls_hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(cls_hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.mean(dim=1)
        return self.mlp(x)


# ---------------------------------------------------------------------------
# Segmentation Head (SegFromEncoded – no skip connections)
# ---------------------------------------------------------------------------

class UpBlockNoSkip(nn.Module):
    """Bilinear upsample followed by two conv-BN-ReLU layers."""

    def __init__(self, in_channels: int, out_channels: int, scale_factor: int = 2):
        super().__init__()
        self.scale_factor = scale_factor
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
        return self.conv(x)


class SegmentationHead(nn.Module):
    """Affected Mask Prediction Head (Sec. III-D-2).

    Reshapes patch tokens to 2-D then applies a lightweight upsampling decoder
    *without* skip connections from the CNN encoder.
    """

    def __init__(self, config: ViPFormerConfig):
        super().__init__()
        dec_ch = config.seg_decoder_channels

        self.reshape_proj = nn.Conv2d(config.hidden_dim, dec_ch[0], 1)

        self.up_blocks = nn.ModuleList([
            UpBlockNoSkip(dec_ch[0], dec_ch[1]),
            UpBlockNoSkip(dec_ch[1], dec_ch[2]),
            UpBlockNoSkip(dec_ch[2], dec_ch[3]),
            UpBlockNoSkip(dec_ch[3], dec_ch[3]),
        ])

        self.final_conv = nn.Sequential(
            nn.Conv2d(dec_ch[3], 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, config.seg_classes, 1),
        )

    def forward(self, x: torch.Tensor, feat_h: int, feat_w: int) -> torch.Tensor:
        """
        Args:
            x: patch tokens ``(B, L, D)`` where ``L = feat_h * feat_w``.
            feat_h, feat_w: spatial dimensions of the feature map (H/16, W/16).
        Returns:
            Segmentation logits ``(B, seg_classes, ~H, ~W)``.
        """
        B = x.shape[0]
        x = x.transpose(1, 2).reshape(B, -1, feat_h, feat_w)
        x = self.reshape_proj(x)
        for up in self.up_blocks:
            x = up(x)
        return self.final_conv(x)
