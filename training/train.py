"""Fine-tune DocLayout-YOLO on K12 exam paper dataset.

Usage:
    pip install -r requirements.txt
    yolo detect train model=doclayout-yolo-base.pt data=dataset/data.yaml \
        epochs=80 imgsz=640 batch=16 patience=15 \
        project=runs/question name=v1

This script is a thin wrapper that:
- Verifies dataset structure
- Runs training
- Prints the path to the best checkpoint

For full control, call `yolo` directly. This wrapper exists so users
have a single canonical command to run.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset/data.yaml")
    parser.add_argument("--base-model", default="doclayout-yolo-base.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--project", default="runs/question")
    parser.add_argument("--name", default="v1")
    args = parser.parse_args()

    if not Path(args.data).exists():
        sys.exit(f"ERROR: {args.data} not found. Copy data.yaml.example and edit it.")
    images_dir = Path(args.data).parent / "images"
    if not (images_dir / "train").exists():
        sys.exit(f"ERROR: {images_dir}/train not found. Create dataset structure first.")
    if not (images_dir / "val").exists():
        sys.exit(f"ERROR: {images_dir}/val not found. Create dataset structure first.")

    cmd = [
        "yolo", "detect", "train",
        f"model={args.base_model}",
        f"data={args.data}",
        f"epochs={args.epochs}",
        f"imgsz={args.imgsz}",
        f"batch={args.batch}",
        f"patience={args.patience}",
        f"project={args.project}",
        f"name={args.name}",
    ]
    print("Running:", " ".join(cmd))
    rc = subprocess.call(cmd)
    sys.exit(rc)


if __name__ == "__main__":
    main()
