import numpy as np
import pytest

from app.inference import Detection, ModelInterface, MockModel


def test_detection_dataclass():
    d = Detection(bbox=(10, 20, 100, 200), score=0.9, category="question")
    assert d.bbox == (10, 20, 100, 200)
    assert d.score == 0.9
    assert d.category == "question"


def test_mock_model_predict_returns_list():
    model = MockModel()
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    detections = model.predict(img, conf_threshold=0.25, iou_threshold=0.5)
    assert isinstance(detections, list)


def test_mock_model_predict_filters_by_confidence():
    model = MockModel()
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    detections = model.predict(img, conf_threshold=0.99, iou_threshold=0.5)
    assert all(d.score >= 0.99 for d in detections)


def test_mock_model_implements_interface():
    model = MockModel()
    assert isinstance(model, ModelInterface)


def test_model_interface_is_abstract():
    with pytest.raises(TypeError):
        ModelInterface()
