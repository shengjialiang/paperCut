import io
import os
import tempfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

os.environ.setdefault("API_KEY", "test-key")
os.environ.setdefault("MODEL_VERSION", "v1.0.0")
os.environ.setdefault("MODELS_DIR", "/tmp/nonexistent_for_test")

from app.config import get_settings
from app.main import app
from app.inference import MockModel


@pytest.fixture(autouse=True)
def _patch_model(monkeypatch):
    get_settings.cache_clear() if hasattr(get_settings, "cache_clear") else None
    app.dependency_overrides = {}

    def fake_load(settings):
        return MockModel(), "v1.0.0"

    monkeypatch.setattr("app.main.load_model", fake_load)
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def sample_image_bytes() -> bytes:
    img = Image.new("RGB", (2000, 2800), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/v1/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_version(client):
    r = client.get("/v1/version")
    assert r.status_code == 200
    data = r.json()
    assert "model_version" in data
    assert "service_version" in data


def test_detect_missing_api_key(client, sample_image_bytes):
    r = client.post(
        "/v1/detect",
        files={"file": ("p.jpg", sample_image_bytes, "image/jpeg")},
        data={"format": "json"},
    )
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "UNAUTHORIZED"


def test_detect_wrong_api_key(client, sample_image_bytes):
    r = client.post(
        "/v1/detect",
        files={"file": ("p.jpg", sample_image_bytes, "image/jpeg")},
        data={"format": "json"},
        headers={"X-API-Key": "wrong"},
    )
    assert r.status_code == 401


def test_detect_json_format(client, sample_image_bytes):
    r = client.post(
        "/v1/detect",
        files={"file": ("p.jpg", sample_image_bytes, "image/jpeg")},
        data={"format": "json"},
        headers={"X-API-Key": "test-key"},
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert "questions" in data
    assert "annotated_image" not in data
    assert data["image"]["width"] == 2000
    assert data["image"]["height"] == 2800


def test_detect_both_format(client, sample_image_bytes):
    r = client.post(
        "/v1/detect",
        files={"file": ("p.jpg", sample_image_bytes, "image/jpeg")},
        data={"format": "both"},
        headers={"X-API-Key": "test-key"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["annotated_image"].startswith("data:image/jpeg;base64,")


def test_detect_image_format(client, sample_image_bytes):
    r = client.post(
        "/v1/detect",
        files={"file": ("p.jpg", sample_image_bytes, "image/jpeg")},
        data={"format": "image"},
        headers={"X-API-Key": "test-key"},
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/jpeg")


def test_detect_invalid_image(client):
    r = client.post(
        "/v1/detect",
        files={"file": ("p.jpg", b"not an image", "image/jpeg")},
        data={"format": "json"},
        headers={"X-API-Key": "test-key"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INVALID_IMAGE"


def test_detect_image_too_small(client):
    img = Image.new("RGB", (100, 100), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    r = client.post(
        "/v1/detect",
        files={"file": ("p.jpg", buf.getvalue(), "image/jpeg")},
        data={"format": "json"},
        headers={"X-API-Key": "test-key"},
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "IMAGE_TOO_SMALL"
