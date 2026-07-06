import numpy as np


def scale_boxes_to_original(
    boxes: np.ndarray,
    scale: float,
    pad_x: int,
    pad_y: int,
    img_w: int | None = None,
    img_h: int | None = None,
) -> np.ndarray:
    if scale == 0:
        return boxes.copy()
    out = boxes.copy().astype(np.float32)
    out[:, [0, 2]] = (out[:, [0, 2]] - pad_x) / scale
    out[:, [1, 3]] = (out[:, [1, 3]] - pad_y) / scale
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, img_w) if img_w else np.clip(out[:, [0, 2]], 0, None)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, img_h) if img_h else np.clip(out[:, [1, 3]], 0, None)
    return out.astype(np.int32)


def sort_boxes(boxes: list[dict], row_tolerance: int = 30) -> list[dict]:
    def key(b):
        y1 = b["bbox"][1]
        x1 = b["bbox"][0]
        return (y1 // row_tolerance, x1)

    return sorted(boxes, key=key)
