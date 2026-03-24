"""
Training utilities: loss functions, metrics, optimizers, schedulers,
checkpoint management, and miscellaneous helpers.
"""

import os
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler


# ===================================================================
# Reproducibility
# ===================================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str: str = 'cuda') -> torch.device:
    if device_str == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'Using GPU: {torch.cuda.get_device_name(0)}')
    else:
        device = torch.device('cpu')
        print('Using CPU')
    return device


# ===================================================================
# Loss Functions
# ===================================================================

class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = targets * torch.sigmoid(inputs) + (1 - targets) * (1 - torch.sigmoid(inputs))
        w = (1 - pt) ** self.gamma
        alpha_w = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        return (alpha_w * w * bce).mean()


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        inputs = torch.sigmoid(inputs.float()).view(-1)
        targets = targets.float().view(-1)
        inter = (inputs * targets).sum()
        denom = inputs.sum() + targets.sum() + self.smooth
        return 1 - (2.0 * inter + self.smooth) / denom


class CombinedLoss(nn.Module):
    """L_total = L_cls + λ_aux * L_seg  (Eq. 6).

    Segmentation loss is computed **only** on unstable samples.
    """

    def __init__(
        self,
        cls_loss: str = 'bce',
        seg_loss: str = 'dice_bce',
        cls_weight: float = 1.0,
        seg_weight: float = 0.8,
        pos_weight: float = 2.0,
        seg_pos_weight: float = 10.0,
    ):
        super().__init__()
        self.cls_weight = cls_weight
        self.seg_weight = seg_weight

        if cls_loss == 'bce':
            self.cls_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        else:
            self.cls_criterion = FocalLoss()

        self.seg_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([seg_pos_weight])) \
            if seg_loss in ('bce', 'dice_bce') else None
        self.seg_dice = DiceLoss() if seg_loss in ('dice', 'dice_bce') else None

    def forward(self, cls_logits, seg_logits, cls_targets, seg_targets):
        if hasattr(self.cls_criterion, 'pos_weight'):
            self.cls_criterion.pos_weight = self.cls_criterion.pos_weight.to(cls_logits.device)
        if self.seg_bce is not None:
            self.seg_bce.pos_weight = self.seg_bce.pos_weight.to(seg_logits.device)

        cls_loss = self.cls_criterion(cls_logits.squeeze(-1), cls_targets)

        unstable = cls_targets == 0
        n_unstable = unstable.sum().item()

        if n_unstable > 0:
            sl, st = seg_logits[unstable], seg_targets[unstable]
            parts = []
            if self.seg_bce is not None:
                parts.append(self.seg_bce(sl, st))
            if self.seg_dice is not None:
                parts.append(self.seg_dice(sl, st))
            seg_loss = sum(parts) / len(parts)
        else:
            seg_loss = torch.tensor(0.0, device=seg_logits.device, requires_grad=True)

        total = self.cls_weight * cls_loss + self.seg_weight * seg_loss
        return total, {
            'cls_loss': cls_loss.item(),
            'seg_loss': seg_loss.item(),
            'total_loss': total.item(),
        }


class ClassificationOnlyLoss(nn.Module):
    """BCE loss for the cls-only ablation."""

    def __init__(self, pos_weight: float = 2.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))

    def forward(self, cls_logits, cls_targets):
        self.bce.pos_weight = self.bce.pos_weight.to(cls_logits.device)
        loss = self.bce(cls_logits.squeeze(-1), cls_targets.float())
        return loss, {'cls_loss': loss.item(), 'total_loss': loss.item()}


# ===================================================================
# Metrics
# ===================================================================

class MetricCalculator:
    """Computes classification + segmentation metrics.

    Segmentation metrics are computed only on **unstable** samples.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.cls_tp = self.cls_fp = self.cls_tn = self.cls_fn = 0
        self.seg_inter = self.seg_union = 0.0
        self.seg_pred_sum = self.seg_target_sum = 0.0
        self.n_samples = 0

    @torch.no_grad()
    def update(self, cls_logits, seg_logits, cls_targets, seg_targets):
        preds = (torch.sigmoid(cls_logits.squeeze(-1)) > self.threshold).float()
        self.cls_tp += ((preds == 1) & (cls_targets == 1)).sum().item()
        self.cls_fp += ((preds == 1) & (cls_targets == 0)).sum().item()
        self.cls_tn += ((preds == 0) & (cls_targets == 0)).sum().item()
        self.cls_fn += ((preds == 0) & (cls_targets == 1)).sum().item()

        unstable = cls_targets == 0
        if unstable.any():
            sp = (torch.sigmoid(seg_logits[unstable]) > self.threshold).float()
            st = seg_targets[unstable]
            self.seg_inter += (sp * st).sum().item()
            self.seg_union += ((sp + st) > 0).float().sum().item()
            self.seg_pred_sum += sp.sum().item()
            self.seg_target_sum += st.sum().item()

        self.n_samples += cls_targets.size(0)

    def compute(self) -> Dict[str, float]:
        eps = 1e-7
        acc = (self.cls_tp + self.cls_tn) / (self.n_samples + eps)
        prec = self.cls_tp / (self.cls_tp + self.cls_fp + eps)
        rec = self.cls_tp / (self.cls_tp + self.cls_fn + eps)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        iou = self.seg_inter / (self.seg_union + eps)
        dice = 2 * self.seg_inter / (self.seg_pred_sum + self.seg_target_sum + eps)
        return {
            'cls_accuracy': acc, 'cls_precision': prec,
            'cls_recall': rec, 'cls_f1': f1,
            'seg_iou': iou, 'seg_dice': dice,
        }


class ClassificationMetricCalculator:
    """Lightweight metrics for cls-only ablation."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.preds, self.targets = [], []

    @torch.no_grad()
    def update(self, cls_logits, cls_targets):
        p = (torch.sigmoid(cls_logits.squeeze(-1)) > 0.5).float()
        self.preds.append(p.cpu())
        self.targets.append(cls_targets.cpu())

    def compute(self) -> Dict[str, float]:
        p = torch.cat(self.preds)
        t = torch.cat(self.targets)
        acc = (p == t).float().mean().item()
        tp = ((p == 1) & (t == 1)).sum().item()
        fp = ((p == 1) & (t == 0)).sum().item()
        fn = ((p == 0) & (t == 1)).sum().item()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        self.reset()
        return {'cls_accuracy': acc, 'cls_precision': prec, 'cls_recall': rec, 'cls_f1': f1}


# ===================================================================
# Optimizer & Scheduler
# ===================================================================

class WarmupCosineScheduler(_LRScheduler):
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            alpha = (self.last_epoch + 1) / max(1, self.warmup_epochs)
            return [self.min_lr + (lr - self.min_lr) * alpha for lr in self.base_lrs]
        progress = (self.last_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
        decay = 0.5 * (1 + np.cos(np.pi * progress))
        return [self.min_lr + (lr - self.min_lr) * decay for lr in self.base_lrs]


def create_optimizer(model: nn.Module, config) -> Optimizer:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if ('bias' in name or 'norm' in name or 'bn' in name) else decay).append(p)
    groups = [
        {'params': decay, 'weight_decay': config.train.weight_decay},
        {'params': no_decay, 'weight_decay': 0.0},
    ]
    if config.train.optimizer == 'adamw':
        return torch.optim.AdamW(groups, lr=config.train.lr)
    elif config.train.optimizer == 'sgd':
        return torch.optim.SGD(groups, lr=config.train.lr, momentum=0.9)
    return torch.optim.Adam(groups, lr=config.train.lr)


def create_scheduler(optimizer, config):
    if config.train.scheduler == 'cosine':
        return WarmupCosineScheduler(optimizer, config.train.warmup_epochs,
                                     config.train.epochs, config.train.min_lr)
    elif config.train.scheduler == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)


# ===================================================================
# Checkpoint
# ===================================================================

def save_checkpoint(model, optimizer, scheduler, epoch, metrics, save_path, is_best=False):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'metrics': metrics,
    }
    torch.save(ckpt, save_path)
    if is_best:
        best = str(Path(save_path).with_suffix('')) + '_best.pth'
        torch.save(ckpt, best)


def load_checkpoint(model, path, optimizer=None, scheduler=None, device='cuda'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    if optimizer and 'optimizer_state_dict' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    if scheduler and ckpt.get('scheduler_state_dict'):
        try:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        except Exception:
            pass
    return ckpt


# ===================================================================
# Misc
# ===================================================================

class AverageMeter:
    def __init__(self, name: str = ''):
        self.name = name
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        improved = (score > self.best_score + self.min_delta) if self.mode == 'max' \
            else (score < self.best_score - self.min_delta)
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop
