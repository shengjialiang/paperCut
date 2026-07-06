import io
import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def sample_image_bytes() -> bytes:
    img = Image.new("RGB", (2480, 3508), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def sample_image_array() -> np.ndarray:
    return np.full((3508, 2480, 3), 255, dtype=np.uint8)


@pytest.fixture
def small_image_array() -> np.ndarray:
    return np.full((100, 100, 3), 128, dtype=np.uint8)
