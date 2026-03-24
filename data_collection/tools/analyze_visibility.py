"""
Analyze visibility statistics across a collected dataset.

Reads ``visibility_stats.json`` files and computes distributions of
visibility ratios and pixel counts, helping to calibrate the visibility
threshold used during collection.

Usage:
    python -m tools.analyze_visibility --dataset-dir dataset
"""

import json
import glob
import argparse
import numpy as np


def load_all_stats(dataset_dir: str):
    all_data = []
    pattern = f"{dataset_dir}/**/visibility_stats.json"
    for f in glob.glob(pattern, recursive=True):
        with open(f) as fp:
            data = json.load(fp)
            for item in data:
                item["source_file"] = f
            all_data.extend(data)
    return all_data


def analyze(data):
    ratios = [d["visibility_ratio"] for d in data]
    pixels = [d["actual_pixels"] for d in data]

    print("=" * 60)
    print("Visibility Statistics Analysis")
    print("=" * 60)
    print(f"Total entries: {len(data)}\n")

    print("[visibility_ratio distribution]")
    print(f"  min={min(ratios):.4f}  max={max(ratios):.4f}")
    print(f"  mean={np.mean(ratios):.4f}  median={np.median(ratios):.4f}  std={np.std(ratios):.4f}\n")

    print("[actual_pixels distribution]")
    print(f"  min={min(pixels)}  max={max(pixels)}")
    print(f"  mean={np.mean(pixels):.1f}  median={np.median(pixels):.1f}\n")

    print("[Threshold sweep — ratio]")
    for t in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
        n = sum(1 for r in ratios if r >= t)
        print(f"  ratio >= {t:.2f}: {n:5d} ({n / len(data) * 100:.1f}%)")
    print()

    print("[Threshold sweep — pixels]")
    for pt in [0, 10, 20, 50, 100, 200, 300]:
        n = sum(1 for p in pixels if p >= pt)
        print(f"  pixels >= {pt:4d}: {n:5d} ({n / len(data) * 100:.1f}%)")
    print()

    print("[Combined thresholds]")
    for rt, pt in [(0.15, 200), (0.2, 300), (0.2, 200), (0.25, 300)]:
        n = sum(1 for d in data
                if d["visibility_ratio"] >= rt and d["actual_pixels"] >= pt)
        print(f"  ratio >= {rt:.2f} AND pixels >= {pt:3d}: "
              f"{n:5d} ({n / len(data) * 100:.1f}%)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default="dataset")
    args = parser.parse_args()

    data = load_all_stats(args.dataset_dir)
    if data:
        analyze(data)
    else:
        print("No visibility_stats.json files found.")


if __name__ == "__main__":
    main()
