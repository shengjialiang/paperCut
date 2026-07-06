import numpy as np
import pytest
from app.preprocessing import (
    decode_image,
    letterbox,
    ImageDecodeError,
    ImageTooSmallError,
    TARGET_SIZE,
)


def test_decode_image_valid(sample_image_bytes):
    arr = decode_image(sample_image_bytes, min_dim=200)
    assert arr.shape == (3508, 2480, 3)
    assert arr.dtype == np.uint8


def test_decode_image_invalid_bytes():
    with pytest.raises(ImageDecodeError):
        decode_image(b"not an image", min_dim=200)


def test_decode_image_too_small(small_image_array):
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(small_image_array).save(buf, format="JPEG")
    with pytest.raises(ImageTooSmallError):
        decode_image(buf.getvalue(), min_dim=200)


def test_letterbox_square():
    arr = np.zeros((100, 200, 3), dtype=np.uint8)
    padded, scale, pad_x, pad_y = letterbox(arr, TARGET_SIZE)
    assert padded.shape == (TARGET_SIZE, TARGET_SIZE, 3)
    assert scale == TARGET_SIZE / 200.0
    assert pad_x == 0
    assert pad_y == (TARGET_SIZE - 100 * scale) // 2


def test_letterbox_tall_image():
    arr = np.zeros((400, 200, 3), dtype=np.uint8)
    padded, scale, pad_x, pad_y = letterbox(arr, TARGET_SIZE)
    assert padded.shape == (TARGET_SIZE, TARGET_SIZE, 3)
    assert scale == TARGET_SIZE / 400.0
    assert pad_y == 0
    assert pad_x == (TARGET_SIZE - 200 * scale) // 2


def test_letterbox_fill_value_is_gray():
    arr = np.zeros((100, 200, 3), dtype=np.uint8)
    padded, _, _, _ = letterbox(arr, TARGET_SIZE)
    gray_value = 114
    assert (padded[0, 0] == [gray_value, gray_value, gray_value]).all()
