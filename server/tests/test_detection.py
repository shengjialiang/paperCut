import io

import numpy as np
import pytest
from PIL import Image

from app.detection import detect, DetectionResult
from app.inference import MockModel


@pytest.fixture
def model():
    return MockModel()


@pytest.fixture
def sample_bytes() -> bytes:
    img = Image.new("RGB", (2480, 3508), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_detect_returns_detection_result(model, sample_bytes):
    result = detect(
        image_bytes=sample_bytes,
        model=model,
        model_version="v1.0.0",
        min_image_dim=200,
        conf_threshold=0.25,
        iou_threshold=0.5,
    )
    assert isinstance(result, DetectionResult)
    assert result.image_width == 2480
    assert result.image_height == 3508
    assert result.model_version == "v1.0.0"
    assert result.elapsed_ms >= 0


def test_detect_questions_have_increasing_ids(model, sample_bytes):
    result = detect(
        image_bytes=sample_bytes,
        model=model,
        model_version="v1.0.0",
        min_image_dim=200,
        conf_threshold=0.25,
        iou_threshold=0.5,
    )
    if len(result.questions) > 1:
        ids = [q["id"] for q in result.questions]
        assert ids == sorted(ids)


def test_detect_rejects_invalid_bytes(model):
    from app.preprocessing import ImageDecodeError

    with pytest.raises(ImageDecodeError):
        detect(
            image_bytes=b"garbage",
            model=model,
            model_version="v1.0.0",
            min_image_dim=200,
            conf_threshold=0.25,
            iou_threshold=0.5,
        )