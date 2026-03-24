"""
Evaluation script for trained ViPFormer checkpoints.

Usage::

    python evaluate.py --checkpoint path/to/best.pth \\
                       --model rgb --enable_seg \\
                       --data_dirs /data/test
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import SafeDepalDataset, SafeDepalDatasetRGBD, ValTransform, ValTransformRGBD
from models import create_vipformer_rgb, create_vipformer_rgbd
from utils import get_device, MetricCalculator, ClassificationMetricCalculator, load_checkpoint


def build_model(args, device):
    factory = create_vipformer_rgb if args.model == 'rgb' else create_vipformer_rgbd
    model = factory(pretrained=False, enable_segmentation=args.enable_seg)
    load_checkpoint(model, args.checkpoint, device=device)
    model = model.to(device).eval()
    return model


@torch.no_grad()
def evaluate(model, loader, device, enable_seg):
    if enable_seg:
        mc = MetricCalculator()
        for batch in tqdm(loader, desc='Evaluating'):
            imgs = batch['input'].to(device)
            cls_t = batch['stability_label'].to(device)
            seg_t = batch['affected_mask'].to(device)
            cls_out, seg_out = model(imgs)
            mc.update(cls_out, seg_out, cls_t, seg_t)
    else:
        mc = ClassificationMetricCalculator()
        for batch in tqdm(loader, desc='Evaluating'):
            imgs = batch['input'].to(device)
            cls_t = batch['stability_label'].to(device)
            cls_out = model(imgs)
            mc.update(cls_out, cls_t)
    return mc.compute()


def main():
    p = argparse.ArgumentParser(description='ViPFormer Evaluation')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--model', default='rgb', choices=['rgb', 'rgbd'])
    p.add_argument('--enable_seg', action='store_true')
    p.add_argument('--data_dirs', nargs='+', required=True)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', default='eval_results.json')
    args = p.parse_args()

    device = get_device(args.device)
    model = build_model(args, device)

    use_depth = args.model == 'rgbd'
    img_size = (480, 640)
    if use_depth:
        dataset = SafeDepalDatasetRGBD(args.data_dirs, transform=ValTransformRGBD(img_size), img_size=img_size)
    else:
        dataset = SafeDepalDataset(args.data_dirs, transform=ValTransform(img_size), img_size=img_size)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    metrics = evaluate(model, loader, device, args.enable_seg)

    print('\n' + '=' * 50)
    print('Evaluation Results')
    print('=' * 50)
    for k, v in metrics.items():
        print(f'  {k}: {v:.4f}')

    with open(args.output, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f'\nSaved to {args.output}')


if __name__ == '__main__':
    main()
