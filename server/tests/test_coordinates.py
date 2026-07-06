import numpy as np
import pytest
from app.coordinates import scale_boxes_to_original, sort_boxes


def test_scale_box_round_trip():
    boxes = np.array([[100, 100, 300, 200]], dtype=np.float32)
    scale = 0.25
    pad_x, pad_y = 0, 20
    out = scale_boxes_to_original(boxes, scale, pad_x, pad_y)
    assert out.shape == (1, 4)
    assert out[0, 0] == 400
    assert out[0, 1] == (100 - 20) / 0.25
    assert out[0, 2] == 1200
    assert out[0, 3] == (200 - 20) / 0.25


def test_scale_box_clip_to_image():
    boxes = np.array([[-10, -10, 1000, 1000]], dtype=np.float32)
    out = scale_boxes_to_original(boxes, scale=0.5, pad_x=0, pad_y=0, img_w=400, img_h=400)
    assert out[0, 0] == 0
    assert out[0, 1] == 0
    assert out[0, 2] == 400
    assert out[0, 3] == 400


def test_sort_boxes_top_to_bottom():
    boxes = [
        {"id": 1, "bbox": [10, 300, 100, 400]},
        {"id": 2, "bbox": [10, 100, 100, 200]},
        {"id": 3, "bbox": [10, 500, 100, 600]},
    ]
    sorted_boxes = sort_boxes(boxes)
    assert [b["id"] for b in sorted_boxes] == [2, 1, 3]


def test_sort_boxes_left_to_right_within_row():
    boxes = [
        {"id": 1, "bbox": [300, 100, 400, 200]},
        {"id": 2, "bbox": [10, 100, 100, 200]},
    ]
    sorted_boxes = sort_boxes(boxes, row_tolerance=20)
    assert [b["id"] for b in sorted_boxes] == [2, 1]
