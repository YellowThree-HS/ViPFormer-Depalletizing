"""
ViPFormer-RGB: Visual-Physics Transformer for Safe Depalletizing.

Primary variant that processes RGB image + target mask (4-channel input)
through a single ResNet-50 backbone, a Transformer reasoning body, and
dual prediction heads (stability classification + affected-area segmentation).

Setting ``enable_segmentation=False`` removes the segmentation head for the
classification-only ablation experiment.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

from .components import (
    ViPFormerConfig,
    PatchEmbedding,
    PositionalEncoding,
    TransformerEncoder,
    ClassificationHead,
    SegmentationHead,
)


@dataclass
class ViPFormerRGBConfig(ViPFormerConfig):
    """Configuration for ViPFormer-RGB."""
    in_channels: int = 4  # RGB (3) + Target Mask (1)


# ---------------------------------------------------------------------------
# ResNet-50 Encoder (modified first conv for 4-channel input)
# ---------------------------------------------------------------------------

class ResNetEncoder(nn.Module):
    """ResNet-50 visual encoding stream (Sec. III-B-1).

    The first convolutional layer is modified to accept ``in_channels``
    inputs.  Pre-trained ImageNet weights are preserved for the RGB channels
    and the extra mask channel is zero-initialised.
    """

    def __init__(self, config: ViPFormerRGBConfig):
        super().__init__()

        resnet = resnet50(
            weights=ResNet50_Weights.IMAGENET1K_V2 if config.pretrained else None,
        )

        original_conv1 = resnet.conv1
        self.conv1 = nn.Conv2d(
            config.in_channels, 64,
            kernel_size=7, stride=2, padding=3, bias=False,
        )
        with torch.no_grad():
            self.conv1.weight[:, :3] = original_conv1.weight
            self.conv1.weight[:, 3:] = 0.0

        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1  # /4,  256 ch
        self.layer2 = resnet.layer2  # /8,  512 ch
        self.layer3 = resnet.layer3  # /16, 1024 ch
        del resnet

        if config.freeze_bn:
            self._freeze_bn()

    def _freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                for p in m.parameters():
                    p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns ``(B, 1024, H/16, W/16)``."""
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x


# ---------------------------------------------------------------------------
# ViPFormer-RGB
# ---------------------------------------------------------------------------

class ViPFormerRGB(nn.Module):
    """ViPFormer-RGB model (Sec. III, Fig. 2 – single-stream variant).

    Args:
        config: Model hyper-parameters.
        enable_segmentation: When *True* the model outputs both stability
            logits **and** an affected-area segmentation mask.  Set to
            *False* to reproduce the *w/o Seg* ablation.
    """

    def __init__(
        self,
        config: Optional[ViPFormerRGBConfig] = None,
        enable_segmentation: bool = True,
    ):
        super().__init__()

        if config is None:
            config = ViPFormerRGBConfig()
        self.config = config
        self.enable_segmentation = enable_segmentation

        # --- Visual Encoding Stream ---
        self.cnn_encoder = ResNetEncoder(config)

        # --- Tokenisation ---
        self.patch_embed = PatchEmbedding(in_channels=1024, hidden_dim=config.hidden_dim)

        max_patches = (config.img_height // 16) * (config.img_width // 16)
        self.pos_encoding = PositionalEncoding(
            config.hidden_dim, max_len=max_patches + 1, dropout=config.dropout,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # --- Transformer Reasoning Body ---
        self.transformer = TransformerEncoder(config)

        # --- Prediction Heads ---
        self.cls_head = ClassificationHead(
            config.hidden_dim, config.cls_hidden_dim,
            config.num_classes, config.dropout,
        )
        if enable_segmentation:
            self.seg_head = SegmentationHead(config)

        self._init_weights()

    # ---- helpers ----------------------------------------------------------

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def get_num_params(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    # ---- forward ----------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: ``(B, 4, H, W)`` – RGB (3) concatenated with target mask (1).
        Returns:
            * ``cls_logits (B, 1)`` when ``enable_segmentation`` is False.
            * ``(cls_logits, seg_mask)`` when ``enable_segmentation`` is True,
              where ``seg_mask`` has shape ``(B, 1, H, W)``.
        """
        B, C, H, W = x.shape

        cnn_features = self.cnn_encoder(x)

        patch_embeds, feat_h, feat_w = self.patch_embed(cnn_features)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls_tokens, patch_embeds], dim=1)
        tokens = self.pos_encoding(tokens)

        encoded = self.transformer(tokens)

        cls_logits = self.cls_head(encoded)

        if not self.enable_segmentation:
            return cls_logits

        patch_tokens = encoded[:, 1:, :]
        seg_mask = self.seg_head(patch_tokens, feat_h, feat_w)
        if seg_mask.shape[2:] != (H, W):
            seg_mask = F.interpolate(seg_mask, size=(H, W), mode='bilinear', align_corners=False)

        return cls_logits, seg_mask


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def create_vipformer_rgb(
    pretrained: bool = True,
    enable_segmentation: bool = True,
    **overrides,
) -> ViPFormerRGB:
    """Convenience factory for ViPFormer-RGB.

    Args:
        pretrained: Use ImageNet-pretrained ResNet-50 weights.
        enable_segmentation: Include the segmentation head.
        **overrides: Additional fields forwarded to :class:`ViPFormerRGBConfig`.
    """
    config = ViPFormerRGBConfig(pretrained=pretrained, **overrides)
    return ViPFormerRGB(config, enable_segmentation=enable_segmentation)


if __name__ == '__main__':
    for seg in [True, False]:
        tag = 'cls+seg' if seg else 'cls-only'
        model = create_vipformer_rgb(enable_segmentation=seg)
        print(f'ViPFormer-RGB ({tag}): {model.get_num_params() / 1e6:.2f}M params')
        x = torch.randn(2, 4, 480, 640)
        out = model(x)
        if seg:
            cls_logits, seg_mask = out
            print(f'  cls: {cls_logits.shape}, seg: {seg_mask.shape}')
        else:
            print(f'  cls: {out.shape}')
