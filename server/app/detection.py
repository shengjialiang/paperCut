import time
from dataclasses import dataclass, field

import numpy as np

from app.coordinates import scale_boxes_to_original, sort_boxes
from app.inference import ModelInterface
from app.preprocessing import decode_image, letterbox


@dataclass
class DetectionResult:
    image_width: int
    image_height: int
    model_version: str
    questions: list[dict] = field(default_factory=list)
    elapsed_ms: int = 0


def detect(
    image_bytes: bytes,
    model: ModelInterface,
    model_version: str,
    min_image_dim: int,
    conf_threshold: float,
    iou_threshold: float,
) -> DetectionResult:
    started = time.perf_counter()

    img = decode_image(image_bytes, min_dim=min_image_dim)
    h, w = img.shape[:2]

    padded, scale, pad_x, pad_y = letterbox(img)
    detections = model.predict(padded, conf_threshold, iou_threshold)

    if detections:
        boxes = np.array([d.bbox for d in detections], dtype=np.float32)
        boxes = scale_boxes_to_original(boxes, scale, pad_x, pad_y, img_w=w, img_h=h)
        raw = [
            {
                "id": 0,
                "bbox": boxes[i].tolist(),
                "score": detections[i].score,
                "category": detections[i].category,
            }
            for i in range(len(detections))
        ]
    else:
        raw = []

    raw = sort_boxes(raw)
    for idx, q in enumerate(raw, start=1):
        q["id"] = idx

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return DetectionResult(
        image_width=w,
        image_height=h,
        model_version=model_version,
        questions=raw,
        elapsed_ms=elapsed_ms,
    )