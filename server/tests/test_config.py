import pytest
from pydantic import ValidationError
from app.config import Settings


def test_settings_loads_from_env(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key-123")
    monkeypatch.setenv("MODEL_VERSION", "v1.2.3")
    monkeypatch.setenv("MODELS_DIR", "/data/models")
    monkeypatch.setenv("MAX_UPLOAD_MB", "10")

    s = Settings()

    assert s.api_key == "test-key-123"
    assert s.model_version == "v1.2.3"
    assert s.models_dir == "/data/models"
    assert s.max_upload_mb == 10


def test_settings_default_values(monkeypatch):
    monkeypatch.setenv("API_KEY", "k")
    s = Settings()
    assert s.host == "0.0.0.0"
    assert s.port == 8000
    assert s.log_level == "INFO"
    assert s.max_upload_mb == 20
    assert s.min_image_dim == 200
    assert s.rate_limit_per_minute == 60
    assert s.default_conf_threshold == 0.25
    assert s.default_iou_threshold == 0.5


def test_settings_invalid_max_upload_raises(monkeypatch):
    monkeypatch.setenv("API_KEY", "k")
    monkeypatch.setenv("MAX_UPLOAD_MB", "0")
    with pytest.raises(ValidationError):
        Settings()
