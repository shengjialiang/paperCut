"""Export trained YOLO model to ONNX and create versioned model directory.

Usage:
    python training/export_onnx.py \
        --weights runs/question/v1/weights/best.pt \
        --version v1.0.0

Output:
    models/v1.0.0/model.onnx
    models/v1.0.0/metadata.json
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--models-root", default="models")
    args = p.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"ERROR: {weights} not found")

    out_dir = Path(args.models_root) / args.version
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"

    cmd = [
        "yolo", "export",
        f"model={weights}",
        f"format=onnx",
        f"imgsz={args.imgsz}",
    ]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)

    exported = weights.with_suffix(".onnx")
    if not exported.exists():
        raise SystemExit(f"ERROR: expected {exported} not produced")
    shutil.move(str(exported), str(onnx_path))

    metadata = {
        "version": args.version,
        "exported_at": dt.datetime.utcnow().isoformat() + "Z",
        "imgsz": args.imgsz,
        "onnx_sha256": file_sha256(onnx_path),
        "source_weights": str(weights),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nExported: {onnx_path}")
    print(f"Metadata: {out_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
