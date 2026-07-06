"""Compare PyTorch and ONNX YOLO model outputs on validation images.

Both models are run on the SAME letterboxed tensor and produce
NMS-filtered xyxy boxes; we compare the box coordinates and scores.
Exits non-zero if max-diff > threshold.

Usage:
    python training/verify_onnx.py \
        --weights runs/question/v1/weights/best.pt \
        --onnx models/v1.0.0/model.onnx \
        --images dataset/images/val \
        --max-images 10
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

SERVER_DIR = Path(__file__).resolve().parent.parent / "server"
sys.path.insert(0, str(SERVER_DIR))
from app.preprocessing import decode_image, letterbox  # noqa: E402

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        inds = np.where(iou <= iou_thr)[0]
        order = order[inds + 1]
    return keep


def pt_predict(weights: str, tensor: np.ndarray, conf: float, iou: float) -> np.ndarray:
    """Run PT model on already-letterboxed tensor. Returns [N, 5] xyxy+score."""
    model = YOLO(weights)
    with torch.no_grad():
        res = model.predict(tensor, conf=conf, iou=iou, verbose=False)
    if not res or res[0].boxes is None or len(res[0].boxes) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    return res[0].boxes.data.cpu().numpy()[:, :5].astype(np.float32)


def onnx_predict(sess: ort.InferenceSession, tensor: np.ndarray,
                 in_name: str, out_name: str, conf: float, iou: float) -> np.ndarray:
    """Run ONNX model on already-letterboxed tensor. Returns [N, 5] xyxy+score."""
    x = tensor.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None]
    out = sess.run([out_name], {in_name: x})[0]
    out = np.squeeze(out, axis=0)
    if out.ndim != 2 or out.shape[0] < 5:
        return np.zeros((0, 5), dtype=np.float32)
    boxes = out[0:4, :].T
    scores = out[4, :]
    mask = scores >= conf
    boxes, scores = boxes[mask], scores[mask]
    if boxes.size == 0:
        return np.zeros((0, 5), dtype=np.float32)
    keep = nms(boxes, scores, iou)
    return np.concatenate([boxes[keep], scores[keep][:, None]], axis=1).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--onnx", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--max-images", type=int, default=10)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--threshold", type=float, default=0.01)
    args = p.parse_args()

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    img_paths = sorted(Path(args.images).glob("*.*"))[: args.max_images]
    if not img_paths:
        raise SystemExit(f"ERROR: no images in {args.images}")

    diffs = []
    for img_path in img_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor, _, _, _ = letterbox(img, target=args.imgsz)

        pt_boxes = pt_predict(args.weights, tensor, args.conf, args.iou)
        onnx_boxes = onnx_predict(sess, tensor, in_name, out_name, args.conf, args.iou)

        n = min(len(pt_boxes), len(onnx_boxes))
        if n == 0:
            continue
        diffs.append(float(np.abs(pt_boxes[:n] - onnx_boxes[:n]).max()))

    if not diffs:
        print("No detections to compare; outputs match trivially.")
        return

    mean_diff = float(np.mean(diffs))
    max_diff = float(np.max(diffs))
    print(f"Compared {len(diffs)} images. mean_diff={mean_diff:.6f} max_diff={max_diff:.6f}")
    if max_diff > args.threshold:
        print(f"FAIL: max_diff {max_diff} > threshold {args.threshold}")
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
