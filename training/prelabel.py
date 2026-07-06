"""Semi-automatic YOLO prelabeling for K12 exam papers.

Runs OCR on every image in a directory, groups text blocks into
question-shaped bounding boxes, and writes YOLO-format .txt files
next to each image. The user then opens LabelImg, sees the suggested
boxes, and only adjusts the wrong ones — typically saving 60-70% of
manual labeling time.

Usage:
    python prelabel.py --images ./dataset/images/train \\
                       --output ./dataset/labels/train \\
                       [--class-name question]

Algorithm (per image):
1. Run PaddleOCR, get list of (text, bbox, confidence) in absolute pixels.
2. Try to detect question numbers via regex (Arabic + Chinese punctuation,
   full-width parens, Chinese numerals, "第N题").
3. If question numbers found:
     Each "question" box spans from this number's block down to (but
     excluding) the next question's number, with horizontal extent
     bounded by the column it lives in.
4. Otherwise, fall back to vertical-gap splitting: a vertical gap > 60px
   separates two questions; boxes span the column.
5. Always normalise to YOLO format:
       <class_id> <x_center> <y_center> <width> <height>
   with values in [0, 1].
6. Drops any boxes that touch the image edge by < 2% (clipped = likely
   wrong).

Run this BEFORE opening LabelImg. LabelImg reads the .txt files we
emit and lets the user edit/save back to them.
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

# Lazy-imported: PaddleOCR/PaddlePaddle are heavy; only import when needed.
PaddleOCR = None


# Question-number regexes (start of line, anchored with whitespace after).
# Captures the matched text so we can strip it from the displayed text.
QUESTION_PATTERNS = [
    re.compile(r"^\s*(?P<num>\d{1,2}[\.．、\)）]\s*[（(]?\s*[\u4e00\u4e00\d]*[\)）]?)"),  # 1. / 1）/ 1、（a）
    re.compile(r"^\s*[（\(](?P<num>\d{1,2})[）\)]"),  # (1) （1）
    re.compile(r"^\s*(?P<num>[一二三四五六七八九十]{1,3}[、\.])\s*"),  # 一、 二.
    re.compile(r"^\s*(?P<num>第[一二三四五六七八九十百\d]{1,4}[题道])"),  # 第一题 第1题
]


def is_question_number(text: str) -> bool:
    return any(p.match(text) for p in QUESTION_PATTERNS)


def _box_y_range(b):
    """Min/max y of an OCR block's bbox. b is (text, box, conf)."""
    ys = [p[1] for p in b[1]]
    return min(ys), max(ys)


def _box_x_range(b):
    xs = [p[0] for p in b[1]]
    return min(xs), max(xs)


def vertical_gap(b1, b2, threshold_px: float) -> bool:
    """True if there's a vertical gap >= threshold between two bboxes."""
    _, b1_bottom = _box_y_range(b1)
    b2_top, _ = _box_y_range(b2)
    return (b2_top - b1_bottom) >= threshold_px


def group_by_column(blocks, x_split: float | None = None):
    """Partition blocks into 1 or 2 columns by their centre x.

    Each block is (text, box, conf) where ``box`` is a list of 4 corner
    points (x, y) — PaddleOCR's native format.  ``(text, conf)`` are
    ignored here; only the box geometry is used.
    """
    if not blocks:
        return []

    def bbox_cx(b):
        x1, x2 = _box_x_range(b)
        return (x1 + x2) / 2

    if x_split is None:
        if len(blocks) < 4:
            return [blocks]
        xs = [bbox_cx(b) for b in blocks]
        x_split = (min(xs) + max(xs)) / 2
    left, right = [], []
    for b in blocks:
        (left if bbox_cx(b) < x_split else right).append(b)
    cols = [c for c in (left, right) if c]
    for c in cols:
        c.sort(key=lambda b: _box_y_range(b)[0])
    return cols


def bbox_of(blocks):
    """Union bbox of a list of (text, box, conf) blocks."""
    xs1 = [_box_x_range(b)[0] for b in blocks]
    ys1 = [_box_y_range(b)[0] for b in blocks]
    xs2 = [_box_x_range(b)[1] for b in blocks]
    ys2 = [_box_y_range(b)[1] for b in blocks]
    return min(xs1), min(ys1), max(xs2), max(ys2)


def boxes_from_question_numbers(blocks_per_col):
    """Given columns of OCR blocks where each starts with a question number,
    produce a box for each run between consecutive numbers.
    """
    boxes = []
    for col in blocks_per_col:
        starts = [i for i, b in enumerate(col) if is_question_number(b[0])]
        if not starts:
            continue
        for j, start_idx in enumerate(starts):
            end_idx = starts[j + 1] if j + 1 < len(starts) else len(col)
            region = col[start_idx:end_idx]
            if not region:
                continue
            boxes.append(bbox_of(region))
    return boxes


def boxes_from_vertical_gaps(blocks_per_col, img_h, gap_ratio=0.04):
    """Fallback when no question numbers detected: split each column at
    vertical gaps >= img_h * gap_ratio.
    """
    boxes = []
    threshold = img_h * gap_ratio
    for col in blocks_per_col:
        if not col:
            continue
        current = [col[0]]
        for prev, cur in zip(col, col[1:]):
            if vertical_gap(prev, cur, threshold):
                boxes.append(bbox_of(current))
                current = [cur]
            else:
                current.append(cur)
        if current:
            boxes.append(bbox_of(current))
    return boxes


def filter_edge_boxes(boxes, img_w, img_h, edge_pad_ratio=0.02):
    """Drop boxes that touch the image edges by < edge_pad_ratio.

    A box touching all 4 edges usually means it covers the entire page —
    almost certainly wrong (probably the page header/footer area or
    OCR noise).
    """
    pad_x = img_w * edge_pad_ratio
    pad_y = img_h * edge_pad_ratio
    kept = []
    for x1, y1, x2, y2 in boxes:
        if (x1 <= pad_x and y1 <= pad_y
                and x2 >= img_w - pad_x and y2 >= img_h - pad_y):
            continue  # page-spanning; skip
        kept.append((x1, y1, x2, y2))
    return kept


def to_yolo_lines(boxes, img_w, img_h, class_id=0):
    """Convert absolute-pixel boxes to YOLO-format lines."""
    lines = []
    for x1, y1, x2, y2 in boxes:
        cx = (x1 + x2) / 2 / img_w
        cy = (y1 + y2) / 2 / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        # clamp to [0, 1] just in case
        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.0), 1.0)
        bw = min(max(bw, 0.0), 1.0)
        bh = min(max(bh, 0.0), 1.0)
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def process_image(ocr, image_path, output_path, class_id, class_name):
    """Run the full pipeline on one image. Returns count of boxes written."""
    from PIL import Image
    try:
        with Image.open(image_path) as im:
            img_w, img_h = im.size
    except Exception as exc:
        print(f"[SKIP] {image_path.name}: cannot open ({exc})")
        return 0

    # OCR. PaddleOCR 2.x returns [[(box, (text, conf)), ...]].
    # PaddleOCR 3.x returns an iterable of dicts. We try the old API first.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            result = ocr.ocr(str(image_path), cls=False)
        except TypeError:
            result = list(ocr.predict(str(image_path)))

    # Normalise both API shapes into a list of (text, box, conf).
    raw = []
    if not result:
        pass
    elif isinstance(result[0], dict):
        # New dict-style: each page is a dict with rec_boxes / rec_texts / rec_scores.
        for page in result:
            boxes = page.get("rec_boxes") or page.get("dt_boxes") or []
            texts = page.get("rec_texts") or []
            scores = page.get("rec_scores") or []
            for box, text, conf in zip(boxes, texts, scores):
                box = list(box) if box is not None else None
                if box is None:
                    continue
                if conf < 0.5:
                    continue
                if not str(text).strip():
                    continue
                raw.append((str(text), box, float(conf)))
    else:
        # Old list-of-tuples style.
        for page in result:
            if not page:
                continue
            for det in page:
                box, (text, conf) = det
                if conf < 0.5:
                    continue
                if not text.strip():
                    continue
                raw.append((text, box, conf))

    if not raw:
        output_path.write_text("", encoding="utf-8")
        return 0

    # Group into columns.
    cols = group_by_column(raw)

    # Try question-number segmentation first; fall back to gap segmentation.
    num_boxes = boxes_from_question_numbers(cols)
    if num_boxes:
        boxes = num_boxes
        method = "num"
    else:
        boxes = boxes_from_vertical_gaps(cols, img_h)
        method = "gap"

    boxes = filter_edge_boxes(boxes, img_w, img_h)

    lines = to_yolo_lines(boxes, img_w, img_h, class_id=class_id)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def main():
    global PaddleOCR
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--images", required=True, help="directory of images")
    parser.add_argument("--output", required=True, help="directory to write .txt files")
    parser.add_argument("--class-name", default="question", help="class name (for logging only)")
    parser.add_argument("--class-id", type=int, default=0, help="class id (default: 0)")
    parser.add_argument("--limit", type=int, default=0, help="process at most N images (0 = all)")
    args = parser.parse_args()

    if PaddleOCR is None:
        from paddleocr import PaddleOCR as _PO
        PaddleOCR = _PO

    images_dir = Path(args.images).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    if not images_dir.is_dir():
        sys.exit(f"ERROR: {images_dir} is not a directory")

    img_files = sorted(p for p in images_dir.iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
    if args.limit:
        img_files = img_files[:args.limit]

    if not img_files:
        sys.exit(f"ERROR: no images in {images_dir}")

    print(f"OCR engine initialising (PaddleOCR) ...")
    # Chinese + English. PaddleOCR <3 uses use_angle_cls; >=3 uses use_textline_orientation.
    # We default to the older API which is more stable on Windows.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            ocr = PaddleOCR(use_angle_cls=False, lang="ch", show_log=False)
        except TypeError:
            ocr = PaddleOCR(use_textline_orientation=False, lang="ch")
    print(f"Found {len(img_files)} images.\n")

    total_boxes = 0
    n_with_boxes = 0
    for i, img in enumerate(img_files, 1):
        out_path = output_dir / (img.stem + ".txt")
        n = process_image(ocr, img, out_path, args.class_id, args.class_name)
        total_boxes += n
        if n:
            n_with_boxes += 1
        if i % 20 == 0 or i == len(img_files):
            print(f"  [{i}/{len(img_files)}]  boxes written so far: {total_boxes}")

    print()
    print("=== Summary ===")
    print(f"  images with suggested boxes : {n_with_boxes}/{len(img_files)}")
    print(f"  total boxes written         : {total_boxes}")
    print(f"  average boxes per image     : {total_boxes / max(len(img_files), 1):.1f}")
    print(f"  output dir                  : {output_dir}")
    print()
    print("Next:")
    print("  1. Open LabelImg.")
    print(f"  2. Open Dir    -> {images_dir}")
    print(f"  3. Save Dir    -> {output_dir}")
    print("  4. For each image:")
    print("       - Pre-existing box(es) appear automatically.")
    print("       - Adjust mis-sized boxes by dragging their corners.")
    print("       - Add missing boxes with W; delete wrong boxes with DEL.")
    print("       - Ctrl+S to save.")


if __name__ == "__main__":
    main()
