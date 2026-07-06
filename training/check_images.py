"""Quick quality report for an image directory.

Reports:
- count of total files vs valid images
- per-image resolution
- distribution by resolution bucket
- any files that failed to open

Usage:
    python check_images.py <dir> [--min-w 1500] [--min-h 2000]
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dir", help="directory to scan")
    parser.add_argument("--min-w", type=int, default=1500)
    parser.add_argument("--min-h", type=int, default=2000)
    args = parser.parse_args()

    root = Path(args.dir).expanduser().resolve()
    if not root.is_dir():
        sys.exit(f"ERROR: {root} is not a directory")

    files = sorted(p for p in root.iterdir()
                   if p.is_file() and p.suffix.lower() in IMG_EXTS)
    print(f"Scanning: {root}")
    print(f"Found {len(files)} image files (.jpg/.png/.webp/.bmp).\n")

    bad = []
    sizes = []
    buckets = Counter()

    for p in files:
        try:
            with Image.open(p) as im:
                w, h = im.size
        except Exception as exc:
            bad.append((p.name, str(exc)))
            continue
        sizes.append((p.name, w, h))
        # bucket by total pixels
        total = w * h
        if total >= 1500 * 2000:
            buckets["ok_ge_1500x2000"] += 1
        elif total >= 1080 * 1440:
            buckets["medium_1080x1440+"] += 1
        elif total >= 720 * 960:
            buckets["low_720x960+"] += 1
        else:
            buckets["tiny_lt_720x960"] += 1

    # Summary
    print("=== Resolution distribution ===")
    for k, v in sorted(buckets.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<22} {v:>4}  ({v * 100 // max(len(sizes), 1):>3}%)")

    above_min = sum(1 for _, w, h in sizes if w >= args.min_w and h >= args.min_h)
    print(f"\n>= {args.min_w}x{args.min_h}: {above_min}/{len(sizes)} "
          f"({above_min * 100 // max(len(sizes), 1)}%)")

    if bad:
        print(f"\n=== Unreadable files: {len(bad)} ===")
        for name, err in bad[:10]:
            print(f"  {name}: {err}")
        if len(bad) > 10:
            print(f"  ... and {len(bad) - 10} more")
    else:
        print("\nAll files opened successfully.")

    # List the low-res ones so user can decide to drop them
    tiny = [(n, w, h) for n, w, h in sizes
            if not (w >= args.min_w and h >= args.min_h)]
    if tiny:
        print(f"\n=== Below threshold ({len(tiny)} files) ===")
        for n, w, h in tiny[:30]:
            print(f"  {n}: {w}x{h}")
        if len(tiny) > 30:
            print(f"  ... and {len(tiny) - 30} more")


if __name__ == "__main__":
    main()
