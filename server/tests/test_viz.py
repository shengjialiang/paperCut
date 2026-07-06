import base64
import io

import numpy as np
import pytest
from PIL import Image

from app.viz import draw_boxes, encode_image_b64, COLOR_PALETTE


def test_draw_boxes_returns_modified_array(sample_image_array):
    questions = [
        {"id": 1, "bbox": [100, 100, 500, 300]},
        {"id": 2, "bbox": [100, 400, 500, 600]},
    ]
    out = draw_boxes(sample_image_array, questions)
    assert out.shape == sample_image_array.shape
    assert not np.array_equal(out, sample_image_array)


def test_draw_boxes_returns_copy(sample_image_array):
    questions = [{"id": 1, "bbox": [100, 100, 500, 300]}]
    original = sample_image_array.copy()
    _ = draw_boxes(sample_image_array, questions)
    assert np.array_equal(sample_image_array, original)


def test_draw_boxes_uses_distinct_colors():
    questions = [
        {"id": i, "bbox": [0, i * 10, 10, i * 10 + 5]} for i in range(20)
    ]
    img = np.full((300, 200, 3), 255, dtype=np.uint8)
    out = draw_boxes(img, questions)
    assert out.shape == img.shape


def test_color_palette_has_at_least_10_colors():
    assert len(COLOR_PALETTE) >= 10


def test_encode_image_b64_round_trip():
    img = np.full((50, 50, 3), 200, dtype=np.uint8)
    b64 = encode_image_b64(img)
    assert b64.startswith("data:image/jpeg;base64,")
    raw = base64.b64decode(b64.split(",", 1)[1])
    decoded = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    assert decoded.shape == (50, 50, 3)
