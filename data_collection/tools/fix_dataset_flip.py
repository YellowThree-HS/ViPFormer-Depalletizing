"""
Post-hoc fix for datasets collected with inverted camera views.

Vertically flips all images, numpy arrays, and corrects bounding-box
coordinates in ``visible_boxes.json``.

Usage:
    python -m tools.fix_dataset_flip --dataset-dir /path/to/dataset
"""

import argparse
import os
import json
import cv2
import numpy as np
from pathlib import Path

IMAGE_HEIGHT = 480


def flip_bbox_y(bbox: dict) -> dict:
    y1, y2 = bbox["y1"], bbox["y2"]
    bbox["y1"] = IMAGE_HEIGHT - 1 - y2
    bbox["y2"] = IMAGE_HEIGHT - 1 - y1
    return bbox


def process_view_folder(view_dir: Path) -> int:
    fixed = 0

    for name in ["rgb.png", "depth.png", "visible_mask.png", "summary.png"]:
        fp = view_dir / name
        if fp.exists():
            img = cv2.imread(str(fp))
            if img is not None:
                cv2.imwrite(str(fp), cv2.flip(img, 0))
                fixed += 1

    for name in ["depth.npy", "mask.npy"]:
        fp = view_dir / name
        if fp.exists():
            arr = np.load(str(fp))
            np.save(str(fp), np.flip(arr, axis=0))
            fixed += 1

    vb_path = view_dir / "visible_boxes.json"
    if vb_path.exists():
        with open(vb_path) as f:
            data = json.load(f)
        modified = False
        for item in data:
            if "bbox" in item:
                item["bbox"] = flip_bbox_y(item["bbox"])
                modified = True
        if modified:
            with open(vb_path, "w") as f:
                json.dump(data, f, indent=2)
            fixed += 1

    removals_dir = view_dir / "removals"
    if removals_dir.exists():
        for entry in removals_dir.iterdir():
            if not entry.is_dir():
                continue
            for name in ["affected_mask.png", "removed_mask.png", "annotated.png"]:
                fp = entry / name
                if fp.exists():
                    img = cv2.imread(str(fp))
                    if img is not None:
                        cv2.imwrite(str(fp), cv2.flip(img, 0))
                        fixed += 1

    return fixed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True)
    args = parser.parse_args()

    dataset_path = Path(args.dataset_dir)
    folders = sorted(d for d in dataset_path.iterdir()
                     if d.is_dir() and d.name.startswith("round_"))

    print(f"Dataset: {dataset_path}")
    print(f"Found {len(folders)} view folders\n")

    total = 0
    for folder in folders:
        n = process_view_folder(folder)
        total += n
        print(f"  {folder.name}: {n} files fixed")

    print(f"\nTotal: {total} files fixed")


if __name__ == "__main__":
    main()
