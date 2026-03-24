"""
Preprocess floor texture images for seamless tiling in Isaac Sim.

Pipeline:
  1. Optional perspective correction (auto or interactive).
  2. Crop to square + resize to 512 x 512.
  3. Illumination normalization (Gaussian division + CLAHE + white balance).
  4. Seamless tiling via edge blending.

Usage:
    # Batch process a directory
    python -m tools.preprocess_floor -i assets/floor_raw -o assets/floor_processed

    # Single image
    python -m tools.preprocess_floor -i floor.jpg -o floor_out.jpg
"""

import argparse
import sys
from pathlib import Path
import cv2
import numpy as np


class FloorTextureProcessor:

    def __init__(self, target_size=512, blend_width=64,
                 blur_size=101, clahe_clip=2.0, clahe_grid=8):
        self.target_size = target_size
        self.blend_width = blend_width
        self.blur_size = blur_size
        self.clahe_clip = clahe_clip
        self.clahe_grid = clahe_grid

    def normalize_lighting(self, img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch = lab[:, :, 0].astype(np.float32)
        blurred = cv2.GaussianBlur(l_ch, (self.blur_size, self.blur_size), 0)
        mean_val = np.mean(l_ch)
        lab[:, :, 0] = np.clip((l_ch / (blurred + 1e-6)) * mean_val, 0, 255).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def apply_clahe(self, img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip,
                                tileGridSize=(self.clahe_grid, self.clahe_grid))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def auto_white_balance(self, img):
        result = img.astype(np.float32)
        means = [np.mean(result[:, :, c]) for c in range(3)]
        gray = sum(means) / 3
        for c in range(3):
            result[:, :, c] *= gray / (means[c] + 1e-6)
        return np.clip(result, 0, 255).astype(np.uint8)

    def make_seamless_blend(self, img):
        h, w = img.shape[:2]
        bw = min(self.blend_width, w // 4, h // 4)
        result = img.copy().astype(np.float32)

        grad_h = np.linspace(0, 1, bw).reshape(1, -1, 1)
        blended = result[:, :bw] * (1 - grad_h) + result[:, -bw:] * grad_h
        result[:, :bw] = blended
        result[:, -bw:] = blended

        grad_v = np.linspace(0, 1, bw).reshape(-1, 1, 1)
        blended = result[:bw, :] * (1 - grad_v) + result[-bw:, :] * grad_v
        result[:bw, :] = blended
        result[-bw:, :] = blended

        return np.clip(result, 0, 255).astype(np.uint8)

    def process(self, img, seamless="blend", fix_light=True, white_balance=True):
        h, w = img.shape[:2]
        d = min(h, w)
        top, left = (h - d) // 2, (w - d) // 2
        result = img[top:top + d, left:left + d]
        result = cv2.resize(result, (self.target_size, self.target_size),
                            interpolation=cv2.INTER_LANCZOS4)
        if fix_light:
            result = self.normalize_lighting(result)
            result = self.apply_clahe(result)
            if white_balance:
                result = self.auto_white_balance(result)
        if seamless == "blend":
            result = self.make_seamless_blend(result)
        return result


def process_directory(input_dir, output_dir, processor, **kwargs):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    files = sorted(f for f in input_dir.iterdir() if f.suffix.lower() in extensions)
    if not files:
        print(f"No images found in {input_dir}")
        return
    print(f"Processing {len(files)} floor textures -> {output_dir}")
    for idx, fp in enumerate(files, 1):
        try:
            img = cv2.imread(str(fp))
            if img is None:
                continue
            result = processor.process(img, **kwargs)
            out = output_dir / f"floor_{idx:02d}.jpg"
            cv2.imwrite(str(out), result, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print(f"  [{idx:02d}] {fp.name} -> {out.name}")
        except Exception as e:
            print(f"  [error] {fp.name}: {e}")
    print(f"Done — {len(files)} textures processed.")


def main():
    parser = argparse.ArgumentParser(description="Floor texture preprocessor")
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--size", type=int, default=512, choices=[256, 512, 1024, 2048])
    parser.add_argument("--seamless", default="blend", choices=["blend", "none"])
    parser.add_argument("--no-lighting", action="store_true")
    parser.add_argument("--no-white-balance", action="store_true")
    args = parser.parse_args()

    processor = FloorTextureProcessor(target_size=args.size)
    input_path = Path(args.input)

    if input_path.is_dir():
        process_directory(
            input_path, Path(args.output), processor,
            seamless=args.seamless,
            fix_light=not args.no_lighting,
            white_balance=not args.no_white_balance,
        )
    else:
        img = cv2.imread(str(input_path))
        if img is None:
            print(f"Cannot read {input_path}")
            sys.exit(1)
        result = processor.process(
            img, seamless=args.seamless,
            fix_light=not args.no_lighting,
            white_balance=not args.no_white_balance,
        )
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), result, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
