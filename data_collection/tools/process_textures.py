"""
Preprocess cardboard box texture images.

* Crop to square and resize to 512 x 512.
* Normalize illumination (Gaussian division + CLAHE).
* Rename to ``cardboard_01.jpg``, ``cardboard_02.jpg``, ...

Usage:
    python -m tools.process_textures assets/cardboard_textures assets/cardboard_textures_processed
"""

import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

TARGET_SIZE = (512, 512)


def normalize_lighting(img, blur_size=101):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)
    blurred = cv2.GaussianBlur(l_ch, (blur_size, blur_size), 0)
    mean_val = np.mean(l_ch)
    lab[:, :, 0] = np.clip((l_ch / (blurred + 1e-6)) * mean_val, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_clahe(img, clip_limit=2.0, grid_size=8):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit,
                            tileGridSize=(grid_size, grid_size))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def process_textures(input_dir, output_dir):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = sorted(f for f in input_dir.iterdir() if f.suffix.lower() in extensions)
    if not image_files:
        print(f"No images found in {input_dir}")
        return

    print(f"Processing {len(image_files)} textures -> {output_dir}")
    for idx, img_path in enumerate(image_files, 1):
        try:
            pil_img = Image.open(img_path).convert("RGB")
            w, h = pil_img.size
            d = min(w, h)
            left, top = (w - d) // 2, (h - d) // 2
            pil_img = pil_img.crop((left, top, left + d, top + d)).resize(
                TARGET_SIZE, Image.LANCZOS
            )
            cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            cv_img = apply_clahe(normalize_lighting(cv_img))
            out_path = output_dir / f"cardboard_{idx:02d}.jpg"
            cv2.imwrite(str(out_path), cv_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print(f"  [{idx:02d}] {img_path.name} -> {out_path.name}")
        except Exception as e:
            print(f"  [error] {img_path.name}: {e}")

    print(f"Done — {len(image_files)} textures processed.")


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        process_textures(sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 2:
        inp = Path(sys.argv[1])
        process_textures(inp, inp.parent / (inp.name + "_processed"))
    else:
        process_textures("assets/cardboard_textures",
                         "assets/cardboard_textures_processed")
