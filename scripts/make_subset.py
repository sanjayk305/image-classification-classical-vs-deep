"""Copy the 15-class TinyImageNet subset used by notebook 2.

    python scripts/make_subset.py --source data/TinyImageNet100 --dest data/TinyImageNet15

Takes 400 random training images and 100 random validation images per class
(seed 42), from the source's `train/<wnid>/` and `val/<wnid>/` folders.
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

SELECTED_CLASSES = [
    "n03400231", "n03404251", "n03617480", "n03649909", "n03662601",
    "n03733131", "n03930313", "n03976657", "n03992509", "n04328186",
    "n04532670", "n06596364", "n07711569", "n07749582", "n09246464",
]


def copy_split(source: Path, dest: Path, split: str, per_class: int) -> None:
    for cls in SELECTED_CLASSES:
        images = sorted((source / split / cls).glob("*.JPEG"))
        if len(images) < per_class:
            print(f"[warn] {split}/{cls} has only {len(images)} images, wanted {per_class}")
            chosen = images
        else:
            chosen = random.sample(images, per_class)
        out = dest / split / cls
        out.mkdir(parents=True, exist_ok=True)
        for img in chosen:
            shutil.copy2(img, out / img.name)
        print(f"{split}: {cls} -> {len(chosen)} images")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=Path("data/TinyImageNet100"))
    ap.add_argument("--dest", type=Path, default=Path("data/TinyImageNet15"))
    ap.add_argument("--train-per-class", type=int, default=400)
    ap.add_argument("--val-per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    copy_split(args.source, args.dest, "train", args.train_per_class)
    copy_split(args.source, args.dest, "val", args.val_per_class)
    print("done:", args.dest)


if __name__ == "__main__":
    main()
