"""
Unified training script for ViPFormer.

Supports all four experiment configurations from the paper::

    # ViPFormer-RGB with segmentation (main result)
    python train.py --model rgb --enable_seg

    # ViPFormer-RGB without segmentation (ablation)
    python train.py --model rgb

    # ViPFormer-RGBD with segmentation (main result)
    python train.py --model rgbd --enable_seg

    # ViPFormer-RGBD without segmentation (ablation)
    python train.py --model rgbd
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.amp import autocast
from tqdm import tqdm

from config import Config, DataConfig, ModelConfig, TrainConfig, LossConfig
from dataset import create_dataloaders
from models import create_vipformer_rgb, create_vipformer_rgbd
from utils import (
    set_seed, get_device,
    CombinedLoss, ClassificationOnlyLoss,
    MetricCalculator, ClassificationMetricCalculator,
    create_optimizer, create_scheduler,
    save_checkpoint, load_checkpoint,
    AverageMeter, EarlyStopping,
)


# ===================================================================
# Model creation
# ===================================================================

def build_model(config: Config, device: torch.device) -> nn.Module:
    mc = config.model
    factory = create_vipformer_rgb if mc.model_type == 'rgb' else create_vipformer_rgbd
    model = factory(
        pretrained=mc.pretrained,
        enable_segmentation=mc.enable_segmentation,
        dropout=mc.dropout,
        img_height=config.data.img_height,
        img_width=config.data.img_width,
    )
    model = model.to(device)
    tag = 'cls+seg' if mc.enable_segmentation else 'cls-only'
    n = model.get_num_params() / 1e6
    print(f'Model : ViPFormer-{mc.model_type.upper()} ({tag})')
    print(f'Params: {n:.2f}M')
    return model


# ===================================================================
# Training loop (cls + seg)
# ===================================================================

def train_epoch_dual(model, loader, criterion, optimizer, device, config, scaler, epoch):
    model.train()
    loss_m, cls_m, seg_m = AverageMeter(), AverageMeter(), AverageMeter()
    mc = MetricCalculator()

    for batch in tqdm(loader, desc=f'Train {epoch}', leave=False):
        images = batch['input'].to(device)
        cls_t = batch['stability_label'].to(device)
        seg_t = batch['affected_mask'].to(device)

        optimizer.zero_grad()
        if config.train.use_amp and scaler:
            with autocast(device_type='cuda'):
                cls_out, seg_out = model(images)
                loss, ld = criterion(cls_out, seg_out, cls_t, seg_t)
        else:
            cls_out, seg_out = model(images)
            loss, ld = criterion(cls_out, seg_out, cls_t, seg_t)

        if config.train.use_amp and scaler:
            scaler.scale(loss).backward()
            if config.train.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if config.train.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
            optimizer.step()

        bs = images.size(0)
        loss_m.update(loss.item(), bs)
        cls_m.update(ld['cls_loss'], bs)
        seg_m.update(ld['seg_loss'], bs)
        mc.update(cls_out, seg_out, cls_t, seg_t)

    metrics = mc.compute()
    metrics.update(loss=loss_m.avg, cls_loss=cls_m.avg, seg_loss=seg_m.avg)
    return metrics


@torch.no_grad()
def val_epoch_dual(model, loader, criterion, device, config):
    model.eval()
    loss_m = AverageMeter()
    mc = MetricCalculator()

    for batch in tqdm(loader, desc='Val', leave=False):
        images = batch['input'].to(device)
        cls_t = batch['stability_label'].to(device)
        seg_t = batch['affected_mask'].to(device)

        if config.train.use_amp:
            with autocast(device_type='cuda'):
                cls_out, seg_out = model(images)
                loss, _ = criterion(cls_out, seg_out, cls_t, seg_t)
        else:
            cls_out, seg_out = model(images)
            loss, _ = criterion(cls_out, seg_out, cls_t, seg_t)

        loss_m.update(loss.item(), images.size(0))
        mc.update(cls_out, seg_out, cls_t, seg_t)

    metrics = mc.compute()
    metrics['loss'] = loss_m.avg
    return metrics


# ===================================================================
# Training loop (cls only)
# ===================================================================

def train_epoch_cls(model, loader, criterion, optimizer, device, config, scaler, epoch):
    model.train()
    loss_m = AverageMeter()
    mc = ClassificationMetricCalculator()

    for batch in tqdm(loader, desc=f'Train {epoch}', leave=False):
        images = batch['input'].to(device)
        cls_t = batch['stability_label'].to(device)

        optimizer.zero_grad()
        if config.train.use_amp and scaler:
            with autocast(device_type='cuda'):
                cls_out = model(images)
                loss, ld = criterion(cls_out, cls_t)
        else:
            cls_out = model(images)
            loss, ld = criterion(cls_out, cls_t)

        if config.train.use_amp and scaler:
            scaler.scale(loss).backward()
            if config.train.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if config.train.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
            optimizer.step()

        loss_m.update(ld['total_loss'], images.size(0))
        mc.update(cls_out, cls_t)

    metrics = mc.compute()
    metrics['loss'] = loss_m.avg
    return metrics


@torch.no_grad()
def val_epoch_cls(model, loader, criterion, device, config):
    model.eval()
    loss_m = AverageMeter()
    mc = ClassificationMetricCalculator()

    for batch in tqdm(loader, desc='Val', leave=False):
        images = batch['input'].to(device)
        cls_t = batch['stability_label'].to(device)
        cls_out = model(images)
        loss, ld = criterion(cls_out, cls_t)
        loss_m.update(ld['total_loss'], images.size(0))
        mc.update(cls_out, cls_t)

    metrics = mc.compute()
    metrics['loss'] = loss_m.avg
    return metrics


# ===================================================================
# Main training driver
# ===================================================================

def train(config: Config):
    set_seed(config.train.seed)
    device = get_device(config.device)

    use_depth = config.model.model_type == 'rgbd'
    enable_seg = config.model.enable_segmentation

    train_dirs = config.data.get_full_paths(config.data.train_dirs)
    val_dirs = config.data.get_full_paths(config.data.val_dirs) if config.data.val_dirs else None
    test_dirs = config.data.get_full_paths(config.data.test_dirs) if config.data.test_dirs else None

    train_loader, val_loader, test_loader = create_dataloaders(
        train_dirs=train_dirs, val_dirs=val_dirs, test_dirs=test_dirs,
        batch_size=config.data.batch_size, num_workers=config.data.num_workers,
        img_size=(config.data.img_height, config.data.img_width),
        use_weighted_sampler=config.data.use_weighted_sampler,
        seed=config.train.seed, use_depth=use_depth,
    )
    print(f'Train: {len(train_loader.dataset)} samples  |  Val: {len(val_loader.dataset)} samples')

    model = build_model(config, device)

    if enable_seg:
        criterion = CombinedLoss(
            cls_loss=config.loss.cls_loss, seg_loss=config.loss.seg_loss,
            cls_weight=config.model.cls_weight, seg_weight=config.model.seg_weight,
            pos_weight=config.loss.pos_weight, seg_pos_weight=config.loss.seg_pos_weight,
        )
        train_fn, val_fn = train_epoch_dual, val_epoch_dual
    else:
        criterion = ClassificationOnlyLoss(pos_weight=config.loss.pos_weight)
        train_fn, val_fn = train_epoch_cls, val_epoch_cls

    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
    scaler = GradScaler() if config.train.use_amp else None
    early_stop = EarlyStopping(patience=config.train.early_stopping_patience, mode='max')

    save_dir = Path(config.train.save_dir) / config.exp_name
    save_dir.mkdir(parents=True, exist_ok=True)

    best_f1 = 0.0
    best_epoch = 0

    for epoch in range(1, config.train.epochs + 1):
        lr = optimizer.param_groups[0]['lr']
        print(f'\nEpoch {epoch}/{config.train.epochs}  (lr={lr:.2e})')

        t_metrics = train_fn(model, train_loader, criterion, optimizer, device, config, scaler, epoch)
        v_metrics = val_fn(model, val_loader, criterion, device, config)

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(v_metrics['loss'])
        else:
            scheduler.step()

        print(f'  Train: loss={t_metrics["loss"]:.4f}  F1={t_metrics["cls_f1"]:.4f}')
        print(f'  Val  : loss={v_metrics["loss"]:.4f}  F1={v_metrics["cls_f1"]:.4f}')

        is_best = v_metrics['cls_f1'] > best_f1
        if is_best:
            best_f1 = v_metrics['cls_f1']
            best_epoch = epoch
            print(f'  ** New best F1: {best_f1:.4f}')

        if is_best or epoch % config.train.save_freq == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch,
                {'train': t_metrics, 'val': v_metrics},
                str(save_dir / f'epoch_{epoch}.pth'), is_best=is_best,
            )

        if early_stop(v_metrics['cls_f1']):
            print(f'\nEarly stopping at epoch {epoch}.  Best F1={best_f1:.4f} (epoch {best_epoch})')
            break

    print(f'\nTraining complete.  Best F1={best_f1:.4f} (epoch {best_epoch})')
    print(f'Checkpoints saved to: {save_dir}')

    if test_loader is not None:
        best_path = save_dir / f'epoch_{best_epoch}_best.pth'
        if best_path.exists():
            load_checkpoint(model, str(best_path), device=config.device)
        test_m = val_fn(model, test_loader, criterion, device, config)
        print(f'Test : F1={test_m["cls_f1"]:.4f}  Acc={test_m["cls_accuracy"]:.4f}')


# ===================================================================
# CLI
# ===================================================================

def parse_args():
    p = argparse.ArgumentParser(description='ViPFormer Training')
    p.add_argument('--model', type=str, default='rgb', choices=['rgb', 'rgbd'],
                   help='Model type: rgb or rgbd')
    p.add_argument('--enable_seg', action='store_true',
                   help='Enable segmentation head (default: cls-only)')
    p.add_argument('--data_root', type=str, default=None, help='Dataset root directory')
    p.add_argument('--train_dirs', nargs='+', default=None)
    p.add_argument('--val_dirs', nargs='+', default=None)
    p.add_argument('--test_dirs', nargs='+', default=None)
    p.add_argument('--batch_size', type=int, default=None)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--seg_weight', type=float, default=None, help='Lambda_aux (Eq. 6)')
    p.add_argument('--save_dir', type=str, default=None)
    p.add_argument('--exp_name', type=str, default=None)
    p.add_argument('--num_workers', type=int, default=None)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--resume', type=str, default=None)
    p.add_argument('--no_amp', action='store_true')
    p.add_argument('--seed', type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()

    config = Config()
    config.model.model_type = args.model
    config.model.enable_segmentation = args.enable_seg

    if args.data_root:
        config.data.data_root = args.data_root
    if args.train_dirs:
        config.data.train_dirs = args.train_dirs
    if args.val_dirs:
        config.data.val_dirs = args.val_dirs
    if args.test_dirs:
        config.data.test_dirs = args.test_dirs
    if args.batch_size:
        config.data.batch_size = args.batch_size
    if args.epochs:
        config.train.epochs = args.epochs
    if args.lr:
        config.train.lr = args.lr
    if args.seg_weight is not None:
        config.model.seg_weight = args.seg_weight
    if args.save_dir:
        config.train.save_dir = args.save_dir
    if args.num_workers is not None:
        config.data.num_workers = args.num_workers
    if args.device:
        config.device = args.device
    if args.no_amp:
        config.train.use_amp = False
    if args.seed:
        config.train.seed = args.seed

    seg_tag = 'seg' if args.enable_seg else 'cls'
    config.exp_name = args.exp_name or f'vipformer_{args.model}_{seg_tag}'

    if args.resume:
        config.resume_path = args.resume

    print('=' * 60)
    print(f'Experiment : {config.exp_name}')
    print(f'Model      : ViPFormer-{args.model.upper()}')
    print(f'Seg Head   : {"Enabled" if args.enable_seg else "Disabled (ablation)"}')
    print(f'Data Root  : {config.data.data_root}')
    print(f'Batch Size : {config.data.batch_size}')
    print(f'Epochs     : {config.train.epochs}')
    print(f'LR         : {config.train.lr}')
    print(f'AMP        : {config.train.use_amp}')
    print('=' * 60)

    train(config)


if __name__ == '__main__':
    main()
