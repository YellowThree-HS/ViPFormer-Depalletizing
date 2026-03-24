"""
ViPFormer model zoo.

Four experiment configurations matching the paper:

    1. ViPFormer-RGB        (cls + seg)   – ``create_vipformer_rgb(..., enable_segmentation=True)``
    2. ViPFormer-RGB w/o Seg (cls only)   – ``create_vipformer_rgb(..., enable_segmentation=False)``
    3. ViPFormer-RGBD       (cls + seg)   – ``create_vipformer_rgbd(..., enable_segmentation=True)``
    4. ViPFormer-RGBD w/o Seg (cls only)  – ``create_vipformer_rgbd(..., enable_segmentation=False)``
"""

from .vipformer_rgb import (
    ViPFormerRGB,
    ViPFormerRGBConfig,
    create_vipformer_rgb,
)
from .vipformer_rgbd import (
    ViPFormerRGBD,
    ViPFormerRGBDConfig,
    create_vipformer_rgbd,
)
from .components import ViPFormerConfig

__all__ = [
    'ViPFormerConfig',
    'ViPFormerRGB',
    'ViPFormerRGBConfig',
    'create_vipformer_rgb',
    'ViPFormerRGBD',
    'ViPFormerRGBDConfig',
    'create_vipformer_rgbd',
]
