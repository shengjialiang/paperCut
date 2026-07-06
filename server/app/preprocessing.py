import cv2
import numpy as np

TARGET_SIZE = 640
GRAY_FILL = 114


class ImageDecodeError(Exception):
    pass


class ImageTooSmallError(Exception):
    pass


def decode_image(data: bytes, min_dim: int) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageDecodeError("图像解码失败，请检查文件格式")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    if h < min_dim or w < min_dim:
        raise ImageTooSmallError(f"图像尺寸 {w}x{h} 小于最小要求 {min_dim}px")
    return img


def letterbox(
    img: np.ndarray, target: int = TARGET_SIZE, fill: int = GRAY_FILL
) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    scale = min(target / w, target / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (target - new_w) // 2
    pad_y = (target - new_h) // 2
    pad_x2 = target - new_w - pad_x
    pad_y2 = target - new_h - pad_y
    padded = cv2.copyMakeBorder(
        resized,
        pad_y,
        pad_y2,
        pad_x,
        pad_x2,
        borderType=cv2.BORDER_CONSTANT,
        value=[fill, fill, fill],
    )
    return padded, scale, pad_x, pad_y
