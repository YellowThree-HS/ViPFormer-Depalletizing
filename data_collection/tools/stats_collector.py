"""
Compute aggregate statistics for a SafeDepal-200K dataset directory.

Two modes:
  * ``pairs``  – count every (viewpoint, removal) as one sample.
  * ``unique`` – count unique boxes across all 9 viewpoints per round.

Usage:
    python -m tools.stats_collector --dataset-dir dataset
    python -m tools.stats_collector --dataset-dirs dataset_messy,dataset_neat --mode unique
"""

import os
import json
import argparse

VIEWS = [
    "top", "north", "south", "east", "west",
    "northeast", "northwest", "southeast", "southwest",
]


def get_all_rounds(dataset_dir: str):
    rounds = []
    if not os.path.exists(dataset_dir):
        return rounds
    for name in sorted(os.listdir(dataset_dir)):
        if name.startswith("round_") and "_" in name:
            parts = name.rsplit("_", 1)
            if len(parts) == 2 and parts[1] in VIEWS:
                base_name = name.rsplit("_", 1)[0]
                if base_name not in rounds:
                    rounds.append(base_name)
    return sorted(rounds)


def count_unique_boxes(dataset_dir, round_name):
    unique_visible, unique_stable, unique_unstable = set(), set(), set()
    for view in VIEWS:
        view_path = os.path.join(dataset_dir, f"{round_name}_{view}")
        vb_file = os.path.join(view_path, "visible_boxes.json")
        if os.path.exists(vb_file):
            with open(vb_file) as f:
                for box in json.load(f):
                    unique_visible.add(box["prim_path"])

        removals_dir = os.path.join(view_path, "removals")
        if os.path.exists(removals_dir):
            for i in range(200):
                rf = os.path.join(removals_dir, str(i), "result.json")
                if os.path.exists(rf):
                    with open(rf) as f:
                        result = json.load(f)
                        bp = result.get("removed_box", {}).get("prim_path", "")
                        if bp:
                            (unique_stable if result.get("is_stable") else unique_unstable).add(bp)
    return len(unique_visible), len(unique_stable), len(unique_unstable)


def count_pairs(dataset_dir, round_name):
    total, stable, unstable = 0, 0, 0
    per_view = {v: 0 for v in VIEWS}
    for view in VIEWS:
        removals_dir = os.path.join(dataset_dir, f"{round_name}_{view}", "removals")
        if not os.path.exists(removals_dir):
            continue
        for entry in os.listdir(removals_dir):
            rf = os.path.join(removals_dir, entry, "result.json")
            if not os.path.exists(rf):
                continue
            per_view[view] += 1
            total += 1
            try:
                with open(rf) as f:
                    r = json.load(f)
                if r.get("is_stable"):
                    stable += 1
                else:
                    unstable += 1
            except Exception:
                pass
    return total, stable, unstable, per_view


def main():
    parser = argparse.ArgumentParser(description="SafeDepal-200K dataset statistics")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--dataset-dirs", type=str, default=None,
                        help="Comma-separated list of dataset directories")
    parser.add_argument("--mode", type=str, default="pairs",
                        choices=["pairs", "unique"])
    args = parser.parse_args()

    if args.dataset_dirs:
        dirs = [d.strip() for d in args.dataset_dirs.split(",") if d.strip()]
    else:
        dirs = [args.dataset_dir or "dataset"]

    g_rounds = g_pairs = g_stable = g_unstable = 0
    g_uvis = g_ustab = g_uunstab = 0
    g_per_view = {v: 0 for v in VIEWS}

    print(f"Directories: {', '.join(dirs)}\n")

    for ddir in dirs:
        rounds = get_all_rounds(ddir)
        if not rounds:
            print(f"[skip] No rounds found in {ddir}\n")
            continue
        print(f"[{ddir}] {len(rounds)} rounds")

        if args.mode == "unique":
            tv, ts, tu = 0, 0, 0
            for rn in rounds:
                v, s, u = count_unique_boxes(ddir, rn)
                tv += v; ts += s; tu += u
            g_rounds += len(rounds); g_uvis += tv; g_ustab += ts; g_uunstab += tu
            print(f"  unique_visible={tv}, stable={ts}, unstable={tu}\n")
        else:
            tp, tsp, tup = 0, 0, 0
            tpv = {v: 0 for v in VIEWS}
            for rn in rounds:
                p, sp, up, pv = count_pairs(ddir, rn)
                tp += p; tsp += sp; tup += up
                for v in VIEWS:
                    tpv[v] += pv[v]
            g_rounds += len(rounds); g_pairs += tp; g_stable += tsp; g_unstable += tup
            for v in VIEWS:
                g_per_view[v] += tpv[v]
            print(f"  pairs={tp}, stable={tsp}, unstable={tup}\n")

    print("=" * 50)
    if args.mode == "unique":
        print(f"Rounds: {g_rounds}")
        print(f"Unique visible: {g_uvis}")
        print(f"Unique stable:  {g_ustab}")
        print(f"Unique unstable: {g_uunstab}")
    else:
        print(f"Rounds:    {g_rounds}")
        print(f"Pairs:     {g_pairs}")
        print(f"Stable:    {g_stable}")
        print(f"Unstable:  {g_unstable}")
        print("-" * 50)
        print("Per-view sample counts:")
        for v in VIEWS:
            print(f"  {v:<12s}: {g_per_view[v]}")
    print("=" * 50)


if __name__ == "__main__":
    main()
