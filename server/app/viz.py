import base64
import io

import cv2
import numpy as np

COLOR_PALETTE = [
    (255, 56, 56), (255, 157, 51), (255, 221, 51), (51, 255, 87),
    (51, 199, 255), (88, 51, 255), (221, 51, 255), (255, 51, 187),
    (102, 255, 204), (255, 102, 102),
]


def _line_thickness(img_shape: tuple[int, int, int]) -> int:
    h = max(img_shape[:2])
    return max(3, min(8, h // 800))


def _font_scale(img_shape: tuple[int, int, int]) -> float:
    h = max(img_shape[:2])
    return max(0.6, min(2.0, h / 1500.0))


def draw_boxes(img: np.ndarray, questions: list[dict]) -> np.ndarray:
    out = img.copy()
    thickness = _line_thickness(out.shape)
    font_scale = _font_scale(out.shape)
    for q in questions:
        color = COLOR_PALETTE[(q["id"] - 1) % len(COLOR_PALETTE)]
        x1, y1, x2, y2 = q["bbox"]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)
        label = str(q["id"])
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        ty1 = max(0, y1 - th - baseline - 4)
        tx1 = x1
        cv2.rectangle(out, (tx1, ty1), (tx1 + tw + 6, ty1 + th + baseline + 4), color, -1)
        cv2.putText(
            out,
            label,
            (tx1 + 3, ty1 + th + baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return out


def encode_image_b64(img: np.ndarray, quality: int = 90) -> str:
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"
