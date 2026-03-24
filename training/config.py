"""
Training configuration.

All paths and hyper-parameters can be overridden via CLI arguments in ``train.py``.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    data_root: str = './data'
    train_dirs: List[str] = field(default_factory=lambda: ['train'])
    val_dirs: Optional[List[str]] = field(default_factory=lambda: ['val'])
    test_dirs: Optional[List[str]] = field(default_factory=lambda: ['test'])

    img_height: int = 480
    img_width: int = 640
    batch_size: int = 8
    num_workers: int = 4
    val_split: float = 0.2
    use_weighted_sampler: bool = True

    def get_full_paths(self, dirs: List[str]) -> List[str]:
        return [
            d if os.path.isabs(d) else os.path.join(self.data_root, d)
            for d in dirs
        ]


@dataclass
class ModelConfig:
    model_type: str = 'rgb'         # 'rgb' or 'rgbd'
    enable_segmentation: bool = True
    pretrained: bool = True
    freeze_bn: bool = False
    dropout: float = 0.1
    cls_weight: float = 1.0
    seg_weight: float = 0.8         # λ_aux in Eq. 6


@dataclass
class TrainConfig:
    epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 1e-4

    scheduler: str = 'cosine'       # 'cosine', 'step', 'plateau'
    warmup_epochs: int = 5
    min_lr: float = 1e-6
    optimizer: str = 'adamw'

    grad_clip: float = 1.0
    use_amp: bool = True

    early_stopping_patience: int = 15
    save_dir: str = 'checkpoints'
    save_freq: int = 5
    seed: int = 42


@dataclass
class LossConfig:
    cls_loss: str = 'bce'           # 'bce' or 'focal'
    seg_loss: str = 'dice_bce'
    pos_weight: float = 2.0
    seg_pos_weight: float = 10.0


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    exp_name: str = 'vipformer'
    device: str = 'cuda'
