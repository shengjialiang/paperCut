import pytest
from pydantic import ValidationError
from app.schemas import DetectResponse, Question, ImageSize, ErrorResponse


def test_question_valid():
    q = Question(id=1, bbox=[10, 20, 100, 200], score=0.9, category="question")
    assert q.id == 1
    assert q.bbox == [10, 20, 100, 200]
    assert q.score == 0.9


def test_question_invalid_bbox_length():
    with pytest.raises(ValidationError):
        Question(id=1, bbox=[10, 20, 100], score=0.9, category="question")


def test_question_invalid_score():
    with pytest.raises(ValidationError):
        Question(id=1, bbox=[10, 20, 100, 200], score=1.5, category="question")


def test_image_size():
    s = ImageSize(width=2480, height=3508)
    assert s.width == 2480


def test_detect_response_round_trip():
    r = DetectResponse(
        request_id="abc",
        model_version="v1.0.0",
        image=ImageSize(width=100, height=200),
        questions=[Question(id=1, bbox=[0, 0, 50, 50], score=0.9, category="question")],
        elapsed_ms=123,
    )
    d = r.model_dump()
    assert d["questions"][0]["bbox"] == [0, 0, 50, 50]
    assert d["elapsed_ms"] == 123
    assert "annotated_image" not in d


def test_detect_response_with_image():
    r = DetectResponse(
        request_id="abc",
        model_version="v1.0.0",
        image=ImageSize(width=100, height=200),
        questions=[],
        elapsed_ms=10,
        annotated_image="data:image/jpeg;base64,XXX",
    )
    assert r.annotated_image is not None


def test_error_response():
    e = ErrorResponse(error={"code": "INVALID_IMAGE", "message": "bad", "request_id": "r"})
    d = e.model_dump()
    assert d["error"]["code"] == "INVALID_IMAGE"
