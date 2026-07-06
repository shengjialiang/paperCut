"""Prepare K12 exam paper dataset for YOLO fine-tuning.

Scans a directory of original images, normalizes filenames, splits into
train/val (80/20 by default), and emits the YOLO directory structure plus
a ready-to-use data.yaml.

Usage:
    python prepare_dataset.py --source D:/photos --output ./dataset

After this script finishes, open LabelImg and annotate every image in
images/train and images/val. Save labels in YOLO format into the matching
labels/<split>/ folder. See ../PROGRESS.md and ../training/README.md.

The script does NOT delete or modify the originals — it copies them.
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

# File extensions we treat as images.
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Defaults match the project guidance in training/README.md.
MIN_WIDTH_DEFAULT = 1500
MIN_HEIGHT_DEFAULT = 2000
TRAIN_RATIO_DEFAULT = 0.8
PREFIX_DEFAULT = "paper"
SEED_DEFAULT = 42


def collect_images(source: Path):
    """Return a sorted list of image paths under ``source``.

    Skips files that don't open. Prints a warning for unreadable files.
    """
    images = []
    for p in sorted(source.iterdir()):
        if p.is_dir():
            continue
        if p.suffix.lower() not in IMG_EXTS:
            continue
        try:
            with Image.open(p) as im:
                im.verify()  # cheap structural check
            images.append(p)
        except Exception as exc:
            print(f"[WARN] skip {p.name}: cannot open as image ({exc})", file=sys.stderr)
    return images


def check_resolution(images, min_w, min_h, strict):
    """Filter by minimum resolution.

    If ``strict`` is True, drop images below the threshold and print a
    [DROP] message. Otherwise, keep them and print a [WARN].
    Returns the kept list.
    """
    kept = []
    dropped = 0
    for p in images:
        try:
            with Image.open(p) as im:
                w, h = im.size
        except Exception:
            continue
        if w < min_w or h < min_h:
            if strict:
                print(f"[DROP] {p.name}: {w}x{h} below {min_w}x{min_h}")
                dropped += 1
            else:
                print(f"[WARN] {p.name}: {w}x{h} is below {min_w}x{min_h}")
                kept.append(p)
        else:
            kept.append(p)
    if strict:
        print(f"      dropped {dropped} image(s) below threshold.")
    return kept


def split_train_val(images, ratio, seed):
    """Split deterministically. Returns (train_list, val_list)."""
    rng = random.Random(seed)
    shuffled = list(images)
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * ratio)
    return shuffled[:cut], shuffled[cut:]


def copy_to_split(images, split_dir: Path, prefix: str, start_idx: int = 1):
    """Copy images into ``split_dir`` with normalized names.

    Filenames look like ``{prefix}_{seq:03d}.jpg``. The numeric sequence
    continues across splits so labels and images share the same index
    (e.g. ``paper_042.jpg`` and ``paper_042.txt``).

    Returns a list of (original_path, new_path) tuples for downstream
    reporting.
    """
    mapping = []
    for offset, src in enumerate(images):
        seq = start_idx + offset
        # Preserve the original extension so .png stays .png.
        dst = split_dir / f"{prefix}_{seq:03d}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        mapping.append((src, dst))
    return mapping


def write_data_yaml(output: Path, classes=("question",)):
    """Emit a YOLO-format data.yaml.

    Uses forward slashes in paths so the same file works on Windows, macOS,
    and Linux (also inside Colab).
    """
    rel = output.resolve().as_posix()
    lines = [
        f"path: {rel}",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]
    for idx, name in enumerate(classes):
        lines.append(f"  {idx}: {name}")
    lines.append("")  # trailing newline
    (output / "data.yaml").write_text("\n".join(lines), encoding="utf-8")


def build_layout(output: Path):
    """Create the YOLO directory structure (idempotent)."""
    for sub in (
        "images/train",
        "images/val",
        "labels/train",
        "labels/val",
    ):
        (output / sub).mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", required=True, help="directory of original images")
    parser.add_argument("--output", default="./dataset", help="output dataset root (default: ./dataset)")
    parser.add_argument("--prefix", default=PREFIX_DEFAULT, help=f"filename prefix (default: {PREFIX_DEFAULT})")
    parser.add_argument("--ratio", type=float, default=TRAIN_RATIO_DEFAULT, help=f"train ratio 0-1 (default: {TRAIN_RATIO_DEFAULT})")
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT, help=f"random seed (default: {SEED_DEFAULT})")
    parser.add_argument("--min-width", type=int, default=MIN_WIDTH_DEFAULT, help=f"warn if image width < this (default: {MIN_WIDTH_DEFAULT})")
    parser.add_argument("--min-height", type=int, default=MIN_HEIGHT_DEFAULT, help=f"warn if image height < this (default: {MIN_HEIGHT_DEFAULT})")
    parser.add_argument("--class-name", default="question", help="single class name (default: question)")
    parser.add_argument("--strict", action="store_true", help="drop images that fall below --min-width/--min-height (default: keep but warn)")
    args = parser.parse_args()

    source = Path(args.source).expanduser().resolve()
    if not source.is_dir():
        sys.exit(f"ERROR: source directory not found: {source}")

    output = Path(args.output).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        print(f"[WARN] output dir already exists and is non-empty: {output}")
        print("       existing files may be overwritten. Press Ctrl-C to abort.")
        try:
            input("       press Enter to continue... ")
        except EOFError:
            pass

    # Step 1 — collect & validate.
    print(f"[1/5] scanning {source} ...")
    images = collect_images(source)
    if not images:
        sys.exit("ERROR: no images found. Check --source path and file extensions.")
    print(f"      found {len(images)} images.")
    images = check_resolution(images, args.min_width, args.min_height, strict=args.strict)

    # Step 2 — split.
    print(f"[2/5] splitting {len(images)} images at ratio {args.ratio} (seed={args.seed}) ...")
    train_imgs, val_imgs = split_train_val(images, args.ratio, args.seed)
    print(f"      train={len(train_imgs)}  val={len(val_imgs)}")

    # Step 3 — build layout.
    print(f"[3/5] creating directory structure under {output} ...")
    build_layout(output)

    # Step 4 — copy.
    print("[4/5] copying + renaming ...")
    train_maps = copy_to_split(train_imgs, output / "images/train", args.prefix, start_idx=1)
    # Keep numbering monotonic across train/val so a given index appears in
    # only one split; this prevents index reuse from confusing the model.
    val_maps = copy_to_split(val_imgs, output / "images/val", args.prefix, start_idx=len(train_imgs) + 1)

    # Step 5 — write data.yaml.
    print("[5/5] writing data.yaml ...")
    write_data_yaml(output, classes=(args.class_name,))

    # Summary.
    print()
    print("=== Done ===")
    print(f"  output:   {output}")
    print(f"  train:    {len(train_maps)} images -> {output / 'images/train'}")
    print(f"  val:      {len(val_maps)} images   -> {output / 'images/val'}")
    print(f"  data.yaml: {output / 'data.yaml'}")
    print()
    print("Next:")
    print("  1. Open LabelImg (already in YOLO mode).")
    print(f"  2. Open Dir    -> {output / 'images/train'}   (label, Ctrl+S, D for next)")
    print(f"     when done, Change Save Dir -> {output / 'labels/train'}")
    print(f"  3. Repeat for {output / 'images/val'} / {output / 'labels/val'}.")
    print(f"  4. cd .. && python train.py --data {output / 'data.yaml'}")


if __name__ == "__main__":
    main()
