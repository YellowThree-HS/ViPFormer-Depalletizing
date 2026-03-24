"""
Single-image inference for ViPFormer.

Usage::

    python inference.py --checkpoint best.pth \\
                        --image scene.png --mask target.png \\
                        --model rgb --enable_seg
"""

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from models import create_vipformer_rgb, create_vipformer_rgbd
from utils import get_device, load_checkpoint


def preprocess_rgb(rgb_path: str, mask_path: str,
                   img_size: Tuple[int, int] = (480, 640)) -> torch.Tensor:
    BILINEAR = getattr(Image.Resampling, 'BILINEAR', Image.BILINEAR)
    NEAREST = getattr(Image.Resampling, 'NEAREST', Image.NEAREST)

    rgb = Image.open(rgb_path).convert('RGB').resize((img_size[1], img_size[0]), BILINEAR)
    rgb = np.array(rgb, dtype=np.float32) / 255.0
    rgb = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]

    mask = Image.open(mask_path).convert('L').resize((img_size[1], img_size[0]), NEAREST)
    mask = (np.array(mask, dtype=np.float32) > 127).astype(np.float32)

    t = np.concatenate([rgb.transpose(2, 0, 1), mask[None]], axis=0)
    return torch.from_numpy(t).float().unsqueeze(0)


@torch.no_grad()
def predict(model, x, device, threshold=0.5):
    model.eval()
    x = x.to(device)
    out = model(x)
    if isinstance(out, tuple):
        cls_logits, seg_logits = out
        seg_mask = torch.sigmoid(seg_logits).squeeze().cpu().numpy()
    else:
        cls_logits = out
        seg_mask = None
    prob = torch.sigmoid(cls_logits).item()
    return int(prob > threshold), prob, seg_mask


def visualise(rgb_path, mask_path, cls_pred, prob, seg_mask, output, threshold=0.5):
    rgb = np.array(Image.open(rgb_path).convert('RGB'))
    removed = (np.array(Image.open(mask_path).convert('L')) > 127).astype(float)

    ncols = 4 if seg_mask is not None else 3
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))

    axes[0].imshow(rgb); axes[0].set_title('RGB'); axes[0].axis('off')
    axes[1].imshow(rgb); axes[1].imshow(removed, alpha=0.5, cmap='Greens')
    axes[1].set_title('Target Box'); axes[1].axis('off')

    label = 'Stable' if cls_pred else 'Unstable'
    color = 'green' if cls_pred else 'red'
    axes[2].text(0.5, 0.5, f'{label}\n{prob:.1%}', ha='center', va='center',
                 fontsize=20, color=color, transform=axes[2].transAxes,
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    axes[2].set_title('Prediction'); axes[2].axis('off')

    if seg_mask is not None:
        BILINEAR = getattr(Image.Resampling, 'BILINEAR', Image.BILINEAR)
        seg_resized = np.array(
            Image.fromarray((seg_mask * 255).astype(np.uint8)).resize(
                (rgb.shape[1], rgb.shape[0]), BILINEAR)
        ) / 255.0
        axes[3].imshow(rgb); axes[3].imshow(seg_resized, alpha=0.6, cmap='Reds')
        axes[3].set_title('Affected Area'); axes[3].axis('off')

    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Result saved to {output}')


def main():
    p = argparse.ArgumentParser(description='ViPFormer Inference')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--image', required=True, help='RGB image path')
    p.add_argument('--mask', required=True, help='Target mask path')
    p.add_argument('--model', default='rgb', choices=['rgb', 'rgbd'])
    p.add_argument('--enable_seg', action='store_true')
    p.add_argument('--output', default='prediction.png')
    p.add_argument('--device', default='cuda')
    p.add_argument('--threshold', type=float, default=0.5)
    args = p.parse_args()

    device = get_device(args.device)
    factory = create_vipformer_rgb if args.model == 'rgb' else create_vipformer_rgbd
    model = factory(pretrained=False, enable_segmentation=args.enable_seg)
    load_checkpoint(model, args.checkpoint, device=device)
    model = model.to(device)

    x = preprocess_rgb(args.image, args.mask)
    cls_pred, prob, seg_mask = predict(model, x, device, args.threshold)

    status = 'Stable' if cls_pred else 'Unstable'
    print(f'Prediction: {status} (confidence {prob:.2%})')

    visualise(args.image, args.mask, cls_pred, prob, seg_mask, args.output, args.threshold)


if __name__ == '__main__':
    main()
