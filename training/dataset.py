"""
SafeDepal-200k dataset loaders.

Two dataset classes are provided:

* :class:`SafeDepalDataset` – RGB + target mask  (4-channel input).
* :class:`SafeDepalDatasetRGBD` – RGB + depth + target mask  (5-channel input).

Both share identical on-disk layout::

    round_XXX/
    ├── rgb.png
    ├── depth.npy            (required only for RGBD)
    └── removals/
        └── box_YYY/
            ├── result.json
            ├── removed_mask.png
            └── affected_mask.png
"""

import json
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
import torchvision.transforms.functional as TF


# ===================================================================
# RGB dataset (4-channel: RGB + target mask)
# ===================================================================

class SafeDepalDataset(Dataset):
    """SafeDepal-200k dataset – RGB variant."""

    def __init__(
        self,
        data_dirs: List[str],
        transform: Optional[Callable] = None,
        img_size: Tuple[int, int] = (480, 640),
        max_samples: Optional[int] = None,
    ):
        self.data_dirs = [Path(d) for d in data_dirs]
        self.transform = transform
        self.img_size = img_size
        self.include_depth = False
        self.samples = self._collect_samples()
        if max_samples is not None:
            self.samples = self.samples[:max_samples]
        self._log_stats()

    # --- internal helpers ------------------------------------------------

    def _collect_samples(self) -> List[Dict]:
        samples: List[Dict] = []
        for data_dir in self.data_dirs:
            if not data_dir.exists():
                print(f'[Warning] Directory not found: {data_dir}')
                continue
            round_dirs = sorted(
                d for d in data_dir.iterdir()
                if d.is_dir() and d.name.startswith('round_')
            )
            for view_dir in round_dirs:
                rgb_path = view_dir / 'rgb.png'
                removals_dir = view_dir / 'removals'
                if not rgb_path.exists() or not removals_dir.exists():
                    continue
                for removal_dir in removals_dir.iterdir():
                    if not removal_dir.is_dir():
                        continue
                    result_path = removal_dir / 'result.json'
                    removed_mask_path = removal_dir / 'removed_mask.png'
                    affected_mask_path = removal_dir / 'affected_mask.png'
                    if not all(p.exists() for p in [result_path, removed_mask_path, affected_mask_path]):
                        continue
                    try:
                        with open(result_path) as f:
                            result = json.load(f)
                    except Exception:
                        continue
                    is_stable = result.get('is_stable', result.get('stability_label', 1) == 1)
                    samples.append({
                        'rgb_path': str(rgb_path),
                        'removed_mask_path': str(removed_mask_path),
                        'affected_mask_path': str(affected_mask_path),
                        'stability_label': 1 if is_stable else 0,
                        'removal_id': removal_dir.name,
                    })
        return samples

    def _log_stats(self):
        n = len(self.samples)
        if n == 0:
            print('[Warning] Dataset is empty!')
            return
        stable = sum(1 for s in self.samples if s['stability_label'] == 1)
        print(f'Loaded {n} samples  |  stable {stable} ({100*stable/n:.1f}%)  '
              f'unstable {n - stable} ({100*(n-stable)/n:.1f}%)')

    def get_sample_weights(self) -> List[float]:
        stable = sum(1 for s in self.samples if s['stability_label'] == 1)
        unstable = len(self.samples) - stable
        if stable == 0 or unstable == 0:
            return [1.0] * len(self.samples)
        total = len(self.samples)
        w = {0: total / (2 * unstable), 1: total / (2 * stable)}
        return [w[s['stability_label']] for s in self.samples]

    # --- Dataset interface -----------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        rgb_pil = Image.open(s['rgb_path']).convert('RGB')
        removed_pil = Image.open(s['removed_mask_path']).convert('L')
        affected_pil = Image.open(s['affected_mask_path']).convert('L')

        if self.transform is not None:
            rgb, [removed_mask, affected_mask] = self.transform(rgb_pil, [removed_pil, affected_pil])
        else:
            rgb = TF.normalize(TF.to_tensor(rgb_pil), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            removed_mask = torch.from_numpy(np.array(removed_pil)).float().div(255).unsqueeze(0)
            affected_mask = torch.from_numpy(np.array(affected_pil)).float().div(255).unsqueeze(0)

        return {
            'input': torch.cat([rgb, removed_mask], dim=0),
            'stability_label': torch.tensor(s['stability_label'], dtype=torch.float32),
            'affected_mask': affected_mask,
            'rgb_path': s['rgb_path'],
            'removal_id': s['removal_id'],
        }


# ===================================================================
# RGBD dataset (5-channel: RGB + depth + target mask)
# ===================================================================

class SafeDepalDatasetRGBD(Dataset):
    """SafeDepal-200k dataset – RGBD variant (requires ``depth.npy``)."""

    def __init__(
        self,
        data_dirs: List[str],
        transform: Optional[Callable] = None,
        img_size: Tuple[int, int] = (480, 640),
        max_samples: Optional[int] = None,
        depth_normalize: str = 'minmax',
    ):
        self.data_dirs = [Path(d) for d in data_dirs]
        self.transform = transform
        self.img_size = img_size
        self.depth_normalize = depth_normalize
        self.samples = self._collect_samples()
        if max_samples is not None:
            self.samples = self.samples[:max_samples]
        self._log_stats()

    def _collect_samples(self) -> List[Dict]:
        samples: List[Dict] = []
        for data_dir in self.data_dirs:
            if not data_dir.exists():
                print(f'[Warning] Directory not found: {data_dir}')
                continue
            round_dirs = sorted(
                d for d in data_dir.iterdir()
                if d.is_dir() and d.name.startswith('round_')
            )
            for view_dir in round_dirs:
                rgb_path = view_dir / 'rgb.png'
                depth_path = view_dir / 'depth.npy'
                removals_dir = view_dir / 'removals'
                if not rgb_path.exists() or not depth_path.exists() or not removals_dir.exists():
                    continue
                for removal_dir in removals_dir.iterdir():
                    if not removal_dir.is_dir():
                        continue
                    result_path = removal_dir / 'result.json'
                    removed_mask_path = removal_dir / 'removed_mask.png'
                    affected_mask_path = removal_dir / 'affected_mask.png'
                    if not all(p.exists() for p in [result_path, removed_mask_path, affected_mask_path]):
                        continue
                    try:
                        with open(result_path) as f:
                            result = json.load(f)
                    except Exception:
                        continue
                    is_stable = result.get('is_stable', result.get('stability_label', 1) == 1)
                    samples.append({
                        'rgb_path': str(rgb_path),
                        'depth_path': str(depth_path),
                        'removed_mask_path': str(removed_mask_path),
                        'affected_mask_path': str(affected_mask_path),
                        'stability_label': 1 if is_stable else 0,
                        'removal_id': removal_dir.name,
                    })
        return samples

    def _log_stats(self):
        n = len(self.samples)
        if n == 0:
            print('[Warning] RGBD dataset is empty!')
            return
        stable = sum(1 for s in self.samples if s['stability_label'] == 1)
        print(f'Loaded {n} RGBD samples  |  stable {stable} ({100*stable/n:.1f}%)  '
              f'unstable {n - stable} ({100*(n-stable)/n:.1f}%)')

    def get_sample_weights(self) -> List[float]:
        stable = sum(1 for s in self.samples if s['stability_label'] == 1)
        unstable = len(self.samples) - stable
        if stable == 0 or unstable == 0:
            return [1.0] * len(self.samples)
        total = len(self.samples)
        w = {0: total / (2 * unstable), 1: total / (2 * stable)}
        return [w[s['stability_label']] for s in self.samples]

    @staticmethod
    def _normalize_depth(depth: np.ndarray, mode: str = 'minmax') -> np.ndarray:
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        if mode == 'minmax':
            lo, hi = depth.min(), depth.max()
            if hi - lo > 1e-6:
                depth = (depth - lo) / (hi - lo)
            else:
                depth = np.zeros_like(depth)
        return depth.astype(np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        rgb_pil = Image.open(s['rgb_path']).convert('RGB')
        depth_raw = np.load(s['depth_path'])
        depth = self._normalize_depth(depth_raw, self.depth_normalize)
        removed_pil = Image.open(s['removed_mask_path']).convert('L')
        affected_pil = Image.open(s['affected_mask_path']).convert('L')

        if self.transform is not None:
            rgb, depth_t, [removed_mask, affected_mask] = self.transform(
                rgb_pil, depth, [removed_pil, affected_pil],
            )
        else:
            rgb = TF.normalize(TF.to_tensor(rgb_pil), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            depth_resized = cv2.resize(depth, (self.img_size[1], self.img_size[0]),
                                       interpolation=cv2.INTER_LINEAR)
            depth_t = torch.from_numpy(depth_resized).float().unsqueeze(0)
            removed_mask = torch.from_numpy(np.array(removed_pil)).float().div(255).unsqueeze(0)
            affected_mask = torch.from_numpy(np.array(affected_pil)).float().div(255).unsqueeze(0)

        # Channel order: RGB (3) + Depth (1) + Target Mask (1)
        return {
            'input': torch.cat([rgb, depth_t, removed_mask], dim=0),
            'stability_label': torch.tensor(s['stability_label'], dtype=torch.float32),
            'affected_mask': affected_mask,
            'rgb_path': s['rgb_path'],
            'removal_id': s['removal_id'],
        }


# ===================================================================
# Data augmentation transforms
# ===================================================================

class TrainTransform:
    """Training augmentation for RGB dataset."""

    def __init__(self, img_size: Tuple[int, int] = (480, 640)):
        self.img_size = img_size
        self.color_jitter = transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1,
        )

    def __call__(self, image, masks):
        if random.random() < 0.5:
            image = TF.hflip(image)
            masks = [TF.hflip(m) for m in masks]
        if random.random() < 0.5:
            angle = random.uniform(-15, 15)
            scale = random.uniform(0.85, 1.15)
            translate = (random.uniform(-0.1, 0.1), random.uniform(-0.1, 0.1))
            image = TF.affine(image, angle=angle, translate=translate, scale=scale, shear=0)
            masks = [TF.affine(m, angle=angle, translate=translate, scale=scale, shear=0) for m in masks]
        if random.random() < 0.5:
            image = self.color_jitter(image)
        image = TF.resize(image, self.img_size, Image.BILINEAR)
        masks = [TF.resize(m, self.img_size, Image.NEAREST) for m in masks]
        image = TF.normalize(TF.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        masks = [torch.from_numpy(np.array(m)).float().div(255).unsqueeze(0) for m in masks]
        return image, masks


class ValTransform:
    """Validation / test transform (no augmentation)."""

    def __init__(self, img_size: Tuple[int, int] = (480, 640)):
        self.img_size = img_size

    def __call__(self, image, masks):
        image = TF.resize(image, self.img_size, Image.BILINEAR)
        masks = [TF.resize(m, self.img_size, Image.NEAREST) for m in masks]
        image = TF.normalize(TF.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        masks = [torch.from_numpy(np.array(m)).float().div(255).unsqueeze(0) for m in masks]
        return image, masks


class TrainTransformRGBD:
    """Training augmentation for RGBD dataset."""

    def __init__(self, img_size: Tuple[int, int] = (480, 640)):
        self.img_size = img_size
        self.color_jitter = transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1,
        )

    def __call__(self, image, depth, masks):
        depth_pil = Image.fromarray((depth * 255).astype(np.uint8))
        if random.random() < 0.5:
            image = TF.hflip(image)
            depth_pil = TF.hflip(depth_pil)
            masks = [TF.hflip(m) for m in masks]
        if random.random() < 0.5:
            angle = random.uniform(-15, 15)
            scale = random.uniform(0.85, 1.15)
            translate = (random.uniform(-0.1, 0.1), random.uniform(-0.1, 0.1))
            image = TF.affine(image, angle=angle, translate=translate, scale=scale, shear=0)
            depth_pil = TF.affine(depth_pil, angle=angle, translate=translate, scale=scale, shear=0)
            masks = [TF.affine(m, angle=angle, translate=translate, scale=scale, shear=0) for m in masks]
        if random.random() < 0.5:
            image = self.color_jitter(image)
        image = TF.resize(image, self.img_size, Image.BILINEAR)
        depth_pil = TF.resize(depth_pil, self.img_size, Image.BILINEAR)
        masks = [TF.resize(m, self.img_size, Image.NEAREST) for m in masks]
        image = TF.normalize(TF.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        depth_t = torch.from_numpy(np.array(depth_pil)).float().div(255).unsqueeze(0)
        masks = [torch.from_numpy(np.array(m)).float().div(255).unsqueeze(0) for m in masks]
        return image, depth_t, masks


class ValTransformRGBD:
    """Validation / test transform for RGBD (no augmentation)."""

    def __init__(self, img_size: Tuple[int, int] = (480, 640)):
        self.img_size = img_size

    def __call__(self, image, depth, masks):
        depth_pil = Image.fromarray((depth * 255).astype(np.uint8))
        image = TF.resize(image, self.img_size, Image.BILINEAR)
        depth_pil = TF.resize(depth_pil, self.img_size, Image.BILINEAR)
        masks = [TF.resize(m, self.img_size, Image.NEAREST) for m in masks]
        image = TF.normalize(TF.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        depth_t = torch.from_numpy(np.array(depth_pil)).float().div(255).unsqueeze(0)
        masks = [torch.from_numpy(np.array(m)).float().div(255).unsqueeze(0) for m in masks]
        return image, depth_t, masks


# ===================================================================
# DataLoader factory
# ===================================================================

def create_dataloaders(
    train_dirs: List[str],
    val_dirs: Optional[List[str]] = None,
    test_dirs: Optional[List[str]] = None,
    batch_size: int = 8,
    num_workers: int = 4,
    img_size: Tuple[int, int] = (480, 640),
    use_weighted_sampler: bool = True,
    seed: int = 42,
    use_depth: bool = False,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Build train / val / test loaders.

    Args:
        use_depth: If True, use :class:`SafeDepalDatasetRGBD` (5-ch);
                   otherwise :class:`SafeDepalDataset` (4-ch).
    """
    if use_depth:
        DatasetClass = SafeDepalDatasetRGBD
        train_tf = TrainTransformRGBD(img_size)
        val_tf = ValTransformRGBD(img_size)
    else:
        DatasetClass = SafeDepalDataset
        train_tf = TrainTransform(img_size)
        val_tf = ValTransform(img_size)

    train_dataset = DatasetClass(train_dirs, transform=train_tf, img_size=img_size)
    val_dataset = DatasetClass(val_dirs, transform=val_tf, img_size=img_size) if val_dirs else None

    if val_dataset is None:
        raise ValueError('Validation directories must be provided.')

    train_sampler = None
    if use_weighted_sampler:
        weights = train_dataset.get_sample_weights()
        train_sampler = WeightedRandomSampler(weights, len(train_dataset), replacement=True)

    loader_kw = dict(
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else 2,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        sampler=train_sampler, shuffle=(train_sampler is None),
        num_workers=num_workers, drop_last=True, **loader_kw,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, **loader_kw,
    )

    test_loader = None
    if test_dirs:
        test_dataset = DatasetClass(test_dirs, transform=val_tf, img_size=img_size)
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size,
            shuffle=False, num_workers=num_workers, **loader_kw,
        )

    return train_loader, val_loader, test_loader
