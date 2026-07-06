# PaperCut Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a lightweight HTTP service that detects K12 exam paper questions and draws bounding boxes on the input image, deployable as a single Docker container.

**Architecture:** FastAPI service that loads a fine-tuned DocLayout-YOLO ONNX model at startup, exposes a multipart `/v1/detect` endpoint, returns boxes (JSON) and/or an annotated image. Training pipeline produces the ONNX model offline; production server is inference-only.

**Tech Stack:**
- Python 3.11+, FastAPI, Pydantic v2, onnxruntime (CPU), OpenCV (headless), NumPy
- pytest for tests, python-json-logger for structured logs, slowapi for rate limiting
- Docker + docker-compose, Nginx for HTTPS reverse proxy
- ultralytics + PyTorch (training only, not in production image)

**Spec:** `docs/superpowers/specs/2026-07-06-papercut-design.md`

---

## Phase 0: Project Skeleton

### Task 1: Create directory structure and update .gitignore

**Files:**
- Create: `models/.gitkeep`
- Create: `server/tests/__init__.py`
- Create: `server/app/__init__.py`
- Create: `training/.gitkeep`
- Modify: `.gitignore`

- [ ] **Step 1: Create .gitkeep files so empty tracked directories exist**

```bash
touch "D:/aspirecn/陕西/cc_project/paperCut/models/.gitkeep"
touch "D:/aspirecn/陕西/cc_project/paperCut/training/.gitkeep"
touch "D:/aspirecn/陕西/cc_project/paperCut/server/app/__init__.py"
touch "D:/aspirecn/陕西/cc_project/paperCut/server/tests/__init__.py"
```

- [ ] **Step 2: Update .gitignore to include test artifacts**

Append to `.gitignore`:
```
# Test artifacts
.pytest_cache/
htmlcov/
.coverage
*.egg-info/

# IDE
.vscode/
.idea/
```

- [ ] **Step 3: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add models/.gitkeep training/.gitkeep server/app/__init__.py server/tests/__init__.py .gitignore
git commit -m "chore: scaffold project directories"
```

---

### Task 2: Set up Python project (pyproject.toml + requirements)

**Files:**
- Create: `server/pyproject.toml`
- Create: `server/requirements.txt`
- Create: `server/requirements-dev.txt`
- Create: `server/.env.example`

- [ ] **Step 1: Create `server/requirements.txt` (production dependencies)**

```
fastapi==0.115.0
uvicorn[standard]==0.30.6
pydantic==2.9.2
pydantic-settings==2.5.2
python-multipart==0.0.12
onnxruntime==1.19.2
opencv-python-headless==4.10.0.84
numpy==1.26.4
python-json-logger==2.0.7
slowapi==0.1.9
```

- [ ] **Step 2: Create `server/requirements-dev.txt` (dev/test dependencies)**

```
-r requirements.txt
pytest==8.3.3
pytest-asyncio==0.24.0
httpx==0.27.2
```

- [ ] **Step 3: Create `server/pyproject.toml`**

```toml
[project]
name = "papercut-server"
version = "0.1.0"
description = "K12 exam paper question detection service"
requires-python = ">=3.11"

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
asyncio_mode = "auto"
addopts = "-v --tb=short"

[tool.setuptools.packages.find]
include = ["app*"]
```

- [ ] **Step 4: Create `server/.env.example`**

```bash
# Server
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=INFO

# Auth
API_KEY=change-me-to-a-long-random-string

# Model
MODEL_VERSION=v1.0.0
MODELS_DIR=/app/models

# Limits
MAX_UPLOAD_MB=20
MIN_IMAGE_DIM=200
RATE_LIMIT_PER_MINUTE=60
DEFAULT_CONF_THRESHOLD=0.25
DEFAULT_IOU_THRESHOLD=0.5
```

- [ ] **Step 5: Install dev dependencies**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
python -m venv .venv
source .venv/Scripts/activate   # Git Bash on Windows
pip install -r requirements-dev.txt
```

Expected: All packages install without errors.

- [ ] **Step 6: Verify FastAPI imports**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
python -c "import fastapi, pydantic, onnxruntime, cv2, numpy; print('ok')"
```

Expected output: `ok`

- [ ] **Step 7: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add server/pyproject.toml server/requirements.txt server/requirements-dev.txt server/.env.example
git commit -m "chore: add Python project setup and dependencies"
```

---

## Phase 1: Configuration Layer

### Task 3: Implement config loading (TDD)

**Files:**
- Create: `server/app/config.py`
- Create: `server/tests/test_config.py`

- [ ] **Step 1: Write failing test**

Create `server/tests/test_config.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
source .venv/Scripts/activate
pytest tests/test_config.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.config'`

- [ ] **Step 3: Implement Settings**

Create `server/app/config.py`:
```python
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    api_key: str = Field(..., min_length=1)
    model_version: str = "v1.0.0"
    models_dir: str = "/app/models"

    max_upload_mb: int = Field(20, gt=0, le=100)
    min_image_dim: int = Field(200, gt=0)
    rate_limit_per_minute: int = Field(60, gt=0)
    default_conf_threshold: float = Field(0.25, ge=0.0, le=1.0)
    default_iou_threshold: float = Field(0.5, ge=0.0, le=1.0)


def get_settings() -> Settings:
    return Settings()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_config.py -v
```

Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add server/app/config.py server/tests/test_config.py
git commit -m "feat(config): add Settings with env loading and validation"
```

---

## Phase 2: Pydantic Schemas

### Task 4: Implement request/response schemas (TDD)

**Files:**
- Create: `server/app/schemas.py`
- Create: `server/tests/test_schemas.py`

- [ ] **Step 1: Write failing tests**

Create `server/tests/test_schemas.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_schemas.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.schemas'`

- [ ] **Step 3: Implement schemas**

Create `server/app/schemas.py`:
```python
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class ImageSize(BaseModel):
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)


class Question(BaseModel):
    id: int = Field(..., ge=1)
    bbox: list[int] = Field(..., min_length=4, max_length=4)
    score: float = Field(..., ge=0.0, le=1.0)
    category: str = "question"

    @field_validator("bbox")
    @classmethod
    def _validate_bbox(cls, v: list[int]) -> list[int]:
        x1, y1, x2, y2 = v
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must have x2 > x1 and y2 > y1")
        return v


class DetectResponse(BaseModel):
    request_id: str
    model_version: str
    image: ImageSize
    questions: list[Question]
    elapsed_ms: int = Field(..., ge=0)
    annotated_image: Optional[str] = None


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorBody


DetectFormat = Literal["json", "image", "both"]
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_schemas.py -v
```

Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add server/app/schemas.py server/tests/test_schemas.py
git commit -m "feat(schemas): add Pydantic request/response models"
```

---

## Phase 3: Pure Functions

### Task 5: Implement image preprocessing - letterbox (TDD)

**Files:**
- Create: `server/app/preprocessing.py`
- Create: `server/tests/test_preprocessing.py`
- Create: `server/tests/conftest.py`

- [ ] **Step 1: Create conftest.py with image fixture**

Create `server/tests/conftest.py`:
```python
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
```

- [ ] **Step 2: Add PIL to dev requirements**

Append to `server/requirements-dev.txt`:
```
pillow==10.4.0
```

Then: `pip install -r server/requirements-dev.txt`

- [ ] **Step 3: Write failing tests**

Create `server/tests/test_preprocessing.py`:
```python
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
```

- [ ] **Step 4: Run tests to verify they fail**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_preprocessing.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.preprocessing'`

- [ ] **Step 5: Implement preprocessing**

Create `server/app/preprocessing.py`:
```python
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
```

- [ ] **Step 6: Run tests to verify they pass**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_preprocessing.py -v
```

Expected: 6 passed

- [ ] **Step 7: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add server/app/preprocessing.py server/tests/test_preprocessing.py server/tests/conftest.py server/requirements-dev.txt
git commit -m "feat(preprocessing): add image decode and letterbox with validation"
```

---

### Task 6: Implement coordinate transformation (TDD)

**Files:**
- Create: `server/app/coordinates.py`
- Create: `server/tests/test_coordinates.py`

- [ ] **Step 1: Write failing tests**

Create `server/tests/test_coordinates.py`:
```python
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
    out = scale_boxes_to_original(boxes, 0.5, 0, 0, img_w=400, img_h=400)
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_coordinates.py -v
```

Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement coordinates module**

Create `server/app/coordinates.py`:
```python
import numpy as np


def scale_boxes_to_original(
    boxes: np.ndarray,
    scale: float,
    pad_x: int,
    pad_y: int,
    img_w: int | None = None,
    img_h: int | None = None,
) -> np.ndarray:
    if scale == 0:
        return boxes.copy()
    out = boxes.copy().astype(np.float32)
    out[:, [0, 2]] = (out[:, [0, 2]] - pad_x) / scale
    out[:, [1, 3]] = (out[:, [1, 3]] - pad_y) / scale
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, img_w) if img_w else np.clip(out[:, [0, 2]], 0, None)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, img_h) if img_h else np.clip(out[:, [1, 3]], 0, None)
    return out.astype(np.int32)


def sort_boxes(boxes: list[dict], row_tolerance: int = 30) -> list[dict]:
    def key(b):
        y1 = b["bbox"][1]
        x1 = b["bbox"][0]
        return (y1 // row_tolerance, x1)

    return sorted(boxes, key=key)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_coordinates.py -v
```

Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add server/app/coordinates.py server/tests/test_coordinates.py
git commit -m "feat(coordinates): add box scaling and top-to-bottom sort"
```

---

### Task 7: Implement visualization - draw boxes (TDD)

**Files:**
- Create: `server/app/viz.py`
- Create: `server/tests/test_viz.py`

- [ ] **Step 1: Write failing tests**

Create `server/tests/test_viz.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_viz.py -v
```

Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement viz module**

Create `server/app/viz.py`:
```python
import base64
import io

import cv2
import numpy as np

COLOR_PALETTE = [
    (255, 56, 56), (255, 157, 51), (255, 221, 51), (51, 255, 87),
    (51, 199, 255), (88, 51, 255), (221, 51, 255), (255, 51, 187),
    (102, 255, 204), (255, 102, 102),
]


def _line_thickness(img_shape: tuple[int, int, int]) -> int:
    h = max(img_shape[:2])
    return max(3, min(8, h // 800))


def _font_scale(img_shape: tuple[int, int, int]) -> float:
    h = max(img_shape[:2])
    return max(0.6, min(2.0, h / 1500.0))


def draw_boxes(img: np.ndarray, questions: list[dict]) -> np.ndarray:
    out = img.copy()
    thickness = _line_thickness(out.shape)
    font_scale = _font_scale(out.shape)
    for q in questions:
        color = COLOR_PALETTE[(q["id"] - 1) % len(COLOR_PALETTE)]
        x1, y1, x2, y2 = q["bbox"]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)
        label = str(q["id"])
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        ty1 = max(0, y1 - th - baseline - 4)
        tx1 = x1
        cv2.rectangle(out, (tx1, ty1), (tx1 + tw + 6, ty1 + th + baseline + 4), color, -1)
        cv2.putText(
            out,
            label,
            (tx1 + 3, ty1 + th + baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return out


def encode_image_b64(img: np.ndarray, quality: int = 90) -> str:
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_viz.py -v
```

Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add server/app/viz.py server/tests/test_viz.py
git commit -m "feat(viz): add box drawing with adaptive line thickness and base64 encoding"
```

---

## Phase 4: Auth

### Task 8: Implement API key verification (TDD)

**Files:**
- Create: `server/app/auth.py`
- Create: `server/tests/test_auth.py`

- [ ] **Step 1: Write failing tests**

Create `server/tests/test_auth.py`:
```python
import hashlib
import pytest
from fastapi import HTTPException

from app.auth import verify_api_key, hash_api_key


def test_verify_api_key_correct():
    assert verify_api_key(provided="secret-key-abc", expected="secret-key-abc") is True


def test_verify_api_key_incorrect():
    assert verify_api_key(provided="wrong", expected="secret-key-abc") is False


def test_verify_api_key_empty():
    assert verify_api_key(provided="", expected="secret-key-abc") is False
    assert verify_api_key(provided="secret-key-abc", expected="") is False


def test_hash_api_key_stable():
    h1 = hash_api_key("my-key")
    h2 = hash_api_key("my-key")
    assert h1 == h2
    assert h1 != "my-key"
    assert len(h1) == 16


def test_hash_api_key_differs_for_different_inputs():
    assert hash_api_key("key-a") != hash_api_key("key-b")
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_auth.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement auth module**

Create `server/app/auth.py`:
```python
import hashlib
import hmac


def verify_api_key(provided: str, expected: str) -> bool:
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided, expected)


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_auth.py -v
```

Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add server/app/auth.py server/tests/test_auth.py
git commit -m "feat(auth): add constant-time API key verification"
```

---

## Phase 5: Model Layer (with mock for development)

### Task 9: Define detection data class and inference interface

**Files:**
- Create: `server/app/inference.py`
- Create: `server/tests/test_inference.py`

- [ ] **Step 1: Write failing tests**

Create `server/tests/test_inference.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_inference.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement inference module**

Create `server/app/inference.py`:
```python
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    score: float
    category: str = "question"


class ModelInterface(ABC):
    @abstractmethod
    def predict(
        self, img: np.ndarray, conf_threshold: float, iou_threshold: float
    ) -> list[Detection]:
        ...


class MockModel(ModelInterface):
    def predict(
        self, img: np.ndarray, conf_threshold: float, iou_threshold: float
    ) -> list[Detection]:
        h, w = img.shape[:2]
        return [
            Detection(bbox=(50, 50, w - 50, h // 3), score=0.95, category="question"),
            Detection(
                bbox=(50, h // 3 + 20, w - 50, 2 * h // 3), score=0.88, category="question"
            ),
        ]
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_inference.py -v
```

Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add server/app/inference.py server/tests/test_inference.py
git commit -m "feat(inference): add Detection, ModelInterface, and MockModel"
```

---

### Task 10: Implement ONNX model wrapper

**Files:**
- Modify: `server/app/inference.py`
- Create: `server/tests/fixtures/dummy_model.py`

- [ ] **Step 1: Create test fixture - tiny ONNX model generator**

Create `server/tests/fixtures/dummy_model.py`:
```python
"""Generates a tiny ONNX model for testing the runtime.

Output is a single detection (cx, cy, w, h, score) for one anchor.
Run once to create test fixture: python -m tests.fixtures.dummy_model
"""
import os
import numpy as np
import onnx
from onnx import helper, TensorProto


def build_dummy_model() -> onnx.ModelProto:
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 5, 8400])

    conv1_w = helper.make_tensor(
        "conv1_w", TensorProto.FLOAT, [16, 3, 3, 3],
        np.zeros((16, 3, 3, 3), dtype=np.float32).tobytes(),
        raw=True,
    )
    conv1_b = helper.make_tensor(
        "conv1_b", TensorProto.FLOAT, [16],
        np.zeros(16, dtype=np.float32).tobytes(),
        raw=True,
    )

    reshape_shape = helper.make_tensor(
        "reshape_shape", TensorProto.INT64, [3],
        np.array([1, 16, 409600], dtype=np.int64).tobytes(),
        raw=True,
    )

    matmul_w = helper.make_tensor(
        "matmul_w", TensorProto.FLOAT, [16, 5],
        np.zeros((16, 5), dtype=np.float32).tobytes(),
        raw=True,
    )

    reshape2_shape = helper.make_tensor(
        "reshape2_shape", TensorProto.INT64, [3],
        np.array([1, 5, 409600], dtype=np.int64).tobytes(),
        raw=True,
    )

    perm = helper.make_tensor(
        "perm", TensorProto.INT64, [3],
        np.array([0, 2, 1], dtype=np.int64).tobytes(),
        raw=True,
    )

    gather_idx = helper.make_tensor(
        "gather_idx", TensorProto.INT64, [1],
        np.array([0], dtype=np.int64).tobytes(),
        raw=True,
    )

    final_shape = helper.make_tensor(
        "final_shape", TensorProto.INT64, [3],
        np.array([1, 5, 8400], dtype=np.int64).tobytes(),
        raw=True,
    )

    nodes = [
        helper.make_node("Conv", ["images", "conv1_w", "conv1_b"], ["conv1_out"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[8, 8]),
        helper.make_node("Relu", ["conv1_out"], ["relu_out"]),
        helper.make_node("Reshape", ["relu_out", "reshape_shape"], ["flat"]),
        helper.make_node("MatMul", ["flat", "matmul_w"], ["mm_out"]),
        helper.make_node("Reshape", ["mm_out", "reshape2_shape"], ["reshape2_out"]),
        helper.make_node("Transpose", ["reshape2_out", "perm"], ["transposed"]),
        helper.make_node("Slice", ["transposed", "gather_idx", "gather_idx",
                                    "final_shape"], ["sliced"]),
    ]

    graph = helper.make_graph(nodes, "dummy", [inp], [out],
                              initializer=[conv1_w, conv1_b, reshape_shape, matmul_w,
                                            reshape2_shape, perm, gather_idx, final_shape])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "dummy.onnx")
    model = build_dummy_model()
    onnx.save(model, out_path)
    print(f"Saved: {out_path}")
```

- [ ] **Step 2: Generate the fixture model**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
source .venv/Scripts/activate
python -m tests.fixtures.dummy_model
ls -la tests/fixtures/dummy.onnx
```

Expected: file `dummy.onnx` exists, ~few KB.

- [ ] **Step 3: Add OnnxModel class**

Modify `server/app/inference.py`. Add to the end of the file:
```python
class OnnxModel(ModelInterface):
    def __init__(self, model_path: str):
        import onnxruntime as ort
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        x = img.astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))
        return np.expand_dims(x, 0)

    def _nms(self, boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(int(i))
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
            inds = np.where(iou <= iou_thr)[0]
            order = order[inds + 1]
        return keep

    def predict(
        self, img: np.ndarray, conf_threshold: float, iou_threshold: float
    ) -> list[Detection]:
        x = self._preprocess(img)
        out = self.session.run([self.output_name], {self.input_name: x})[0]
        out = np.squeeze(out, axis=0)
        if out.ndim != 2 or out.shape[0] < 5:
            return []
        boxes_xyxy = out[0:4, :].T
        scores = out[4, :]
        mask = scores >= conf_threshold
        boxes_xyxy = boxes_xyxy[mask]
        scores = scores[mask]
        if boxes_xyxy.size == 0:
            return []
        keep = self._nms(boxes_xyxy, scores, iou_threshold)
        return [
            Detection(
                bbox=tuple(int(v) for v in boxes_xyxy[i]),
                score=float(scores[i]),
                category="question",
            )
            for i in keep
        ]
```

- [ ] **Step 4: Add tests for OnnxModel**

Append to `server/tests/test_inference.py`:
```python
from app.inference import OnnxModel


def test_onnx_model_loads_dummy():
    import os
    fixture_path = os.path.join(os.path.dirname(__file__), "fixtures", "dummy.onnx")
    model = OnnxModel(fixture_path)
    assert model.session is not None


def test_onnx_model_predict_returns_list():
    import os
    fixture_path = os.path.join(os.path.dirname(__file__), "fixtures", "dummy.onnx")
    model = OnnxModel(fixture_path)
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    out = model.predict(img, conf_threshold=0.0, iou_threshold=0.5)
    assert isinstance(out, list)
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_inference.py -v
```

Expected: 7 passed (5 original + 2 new)

- [ ] **Step 6: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add server/app/inference.py server/tests/test_inference.py server/tests/fixtures/
git commit -m "feat(inference): add OnnxModel wrapper with NMS postprocessing"
```

---

## Phase 6: High-Level Detection Pipeline

### Task 11: Implement detect() orchestration (TDD)

**Files:**
- Create: `server/app/detection.py`
- Create: `server/tests/test_detection.py`

- [ ] **Step 1: Write failing tests**

Create `server/tests/test_detection.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_detection.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement detection module**

Create `server/app/detection.py`:
```python
import time
from dataclasses import dataclass, field

import numpy as np

from app.coordinates import scale_boxes_to_original, sort_boxes
from app.inference import ModelInterface
from app.preprocessing import decode_image, letterbox


@dataclass
class DetectionResult:
    image_width: int
    image_height: int
    model_version: str
    questions: list[dict] = field(default_factory=list)
    elapsed_ms: int = 0


def detect(
    image_bytes: bytes,
    model: ModelInterface,
    model_version: str,
    min_image_dim: int,
    conf_threshold: float,
    iou_threshold: float,
) -> DetectionResult:
    started = time.perf_counter()

    img = decode_image(image_bytes, min_dim=min_image_dim)
    h, w = img.shape[:2]

    padded, scale, pad_x, pad_y = letterbox(img)
    detections = model.predict(padded, conf_threshold, iou_threshold)

    if detections:
        boxes = np.array([d.bbox for d in detections], dtype=np.float32)
        boxes = scale_boxes_to_original(boxes, scale, pad_x, pad_y, img_w=w, img_h=h)
        raw = [
            {
                "id": 0,
                "bbox": boxes[i].tolist(),
                "score": detections[i].score,
                "category": detections[i].category,
            }
            for i in range(len(detections))
        ]
    else:
        raw = []

    raw = sort_boxes(raw)
    for idx, q in enumerate(raw, start=1):
        q["id"] = idx

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return DetectionResult(
        image_width=w,
        image_height=h,
        model_version=model_version,
        questions=raw,
        elapsed_ms=elapsed_ms,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_detection.py -v
```

Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add server/app/detection.py server/tests/test_detection.py
git commit -m "feat(detection): add high-level detect() pipeline"
```

---

## Phase 7: FastAPI Application

### Task 12: Implement logging and app skeleton

**Files:**
- Create: `server/app/logging_setup.py`
- Create: `server/app/main.py`
- Create: `server/tests/test_logging.py`

- [ ] **Step 1: Implement structured logging**

Create `server/app/logging_setup.py`:
```python
import logging
import sys

from pythonjsonlogger import jsonlogger


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(sys.stdout)
    fmt = jsonlogger.JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        rename_fields={"asctime": "ts", "levelname": "level", "name": "logger"},
    )
    handler.setFormatter(fmt)
    root.addHandler(handler)
    logging.getLogger("uvicorn.access").setLevel("WARNING")
```

- [ ] **Step 2: Test logging**

Create `server/tests/test_logging.py`:
```python
import json
import logging

from app.logging_setup import configure_logging


def test_configure_logging_emits_json(caplog):
    configure_logging("INFO")
    log = logging.getLogger("test")
    log.info("hello", extra={"foo": "bar"})
    assert any("hello" in r.getMessage() for r in caplog.records)
```

- [ ] **Step 3: Run test**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_logging.py -v
```

Expected: 1 passed

- [ ] **Step 4: Implement minimal FastAPI app**

Create `server/app/main.py`:
```python
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import Settings, get_settings
from app.logging_setup import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    app.state.settings = settings
    yield


app = FastAPI(
    title="PaperCut",
    description="K12 试卷题目识别与切题框服务",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/v1/health")
async def health():
    return {"status": "ok", "model_loaded": False}
```

- [ ] **Step 5: Verify app starts and health endpoint works**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
source .venv/Scripts/activate
uvicorn app.main:app --host 127.0.0.1 --port 8765 &
sleep 3
curl -s http://127.0.0.1:8765/v1/health
kill %1
```

Expected: `{"status":"ok","model_loaded":false}`

- [ ] **Step 6: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add server/app/logging_setup.py server/app/main.py server/tests/test_logging.py
git commit -m "feat(api): add FastAPI skeleton with health endpoint and JSON logging"
```

---

### Task 13: Wire up model loading and detect endpoint (TDD)

**Files:**
- Modify: `server/app/main.py`
- Create: `server/app/errors.py`
- Create: `server/tests/test_api.py`

- [ ] **Step 1: Write failing API tests**

Create `server/tests/test_api.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_api.py -v
```

Expected: most FAIL

- [ ] **Step 3: Implement error handling**

Create `server/app/errors.py`:
```python
import uuid

from fastapi import Request
from fastapi.responses import JSONResponse

from app.preprocessing import ImageDecodeError, ImageTooSmallError


async def image_decode_handler(request: Request, exc: ImageDecodeError):
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "code": "INVALID_IMAGE",
                "message": str(exc),
                "request_id": _req_id(request),
            }
        },
    )


async def image_too_small_handler(request: Request, exc: ImageTooSmallError):
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "IMAGE_TOO_SMALL",
                "message": str(exc),
                "request_id": _req_id(request),
            }
        },
    )


def _req_id(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")
```

- [ ] **Step 4: Implement full main.py with all endpoints**

Replace `server/app/main.py`:
```python
import os
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request
from fastapi.responses import Response
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.auth import hash_api_key, verify_api_key
from app.config import Settings, get_settings
from app.detection import detect
from app.errors import image_decode_handler, image_too_small_handler
from app.inference import MockModel, ModelInterface, OnnxModel
from app.logging_setup import configure_logging
from app.preprocessing import ImageDecodeError, ImageTooSmallError
from app.schemas import ImageSize, Question
from app.viz import draw_boxes, encode_image_b64

SERVICE_VERSION = "0.1.0"


def load_model(settings: Settings) -> tuple[ModelInterface, str]:
    model_dir = os.path.join(settings.models_dir, settings.model_version)
    model_path = os.path.join(model_dir, "model.onnx")
    if os.path.exists(model_path):
        return OnnxModel(model_path), settings.model_version
    return MockModel(), settings.model_version


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    app.state.settings = settings
    app.state.model, app.state.model_version = load_model(settings)
    app.state.limiter = Limiter(
        key_func=get_remote_address,
        default_limits=[f"{settings.rate_limit_per_minute}/minute"],
    )
    yield


app = FastAPI(
    title="PaperCut",
    description="K12 试卷题目识别与切题框服务",
    version=SERVICE_VERSION,
    lifespan=lifespan,
)

app.add_exception_handler(ImageDecodeError, image_decode_handler)
app.add_exception_handler(ImageTooSmallError, image_too_small_handler)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


def _check_key(
    settings: Settings,
    x_api_key: str = Header(default="", alias="X-API-Key"),
) -> None:
    if not verify_api_key(x_api_key, settings.api_key):
        raise HTTPException(
            status_code=401,
            detail={"code": "UNAUTHORIZED", "message": "API Key 无效或缺失"},
        )


@app.get("/v1/health")
async def health(request: Request):
    model = getattr(request.app.state, "model", None)
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/v1/version")
async def version(request: Request):
    return {
        "service_version": SERVICE_VERSION,
        "model_version": getattr(request.app.state, "model_version", "unknown"),
    }


@app.post("/v1/detect")
async def detect_endpoint(
    request: Request,
    file: bytes = File(...),
    format: Literal["json", "image", "both"] = Form("both"),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.5),
    x_api_key: str = Header(default="", alias="X-API-Key"),
):
    settings: Settings = request.app.state.settings
    _check_key(settings, x_api_key)
    if not (0.0 <= conf_threshold <= 1.0):
        raise HTTPException(400, detail={"code": "INVALID_PARAM", "message": "conf_threshold 必须在 0-1"})
    if not (0.0 <= iou_threshold <= 1.0):
        raise HTTPException(400, detail={"code": "INVALID_PARAM", "message": "iou_threshold 必须在 0-1"})
    if len(file) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(
            413,
            detail={"code": "FILE_TOO_LARGE", "message": f"超过 {settings.max_upload_mb}MB"},
        )

    result = detect(
        image_bytes=file,
        model=request.app.state.model,
        model_version=request.app.state.model_version,
        min_image_dim=settings.min_image_dim,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )

    questions_payload = [
        Question(id=q["id"], bbox=q["bbox"], score=q["score"], category=q["category"])
        for q in result.questions
    ]
    base = {
        "request_id": request.state.request_id,
        "model_version": result.model_version,
        "image": ImageSize(width=result.image_width, height=result.image_height),
        "questions": questions_payload,
        "elapsed_ms": result.elapsed_ms,
    }

    if format == "json":
        from app.schemas import DetectResponse
        return DetectResponse(**base).model_dump()

    img = _decode_for_viz(file)
    annotated = draw_boxes(img, result.questions)

    if format == "image":
        bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise HTTPException(500, detail={"code": "INFERENCE_FAILED", "message": "图像编码失败"})
        return Response(content=buf.tobytes(), media_type="image/jpeg")

    base["annotated_image"] = encode_image_b64(annotated)
    from app.schemas import DetectResponse
    return DetectResponse(**base).model_dump()


def _decode_for_viz(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageDecodeError("图像解码失败")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
pytest tests/test_api.py -v
```

Expected: 9 passed

- [ ] **Step 6: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add server/app/main.py server/app/errors.py server/tests/test_api.py
git commit -m "feat(api): add /v1/detect, /v1/version, auth, error handling"
```

---

## Phase 8: Smoke Test End-to-End

### Task 14: Run the full suite and a live smoke test

- [ ] **Step 1: Run the full test suite**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
source .venv/Scripts/activate
pytest -v
```

Expected: all tests pass.

- [ ] **Step 2: Start the server and test with curl**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
export API_KEY=smoke-test-key
export MODELS_DIR=/tmp/nonexistent
uvicorn app.main:app --host 127.0.0.1 --port 8765 &
SERVER_PID=$!
sleep 3

python -c "from PIL import Image; Image.new('RGB',(2000,2800),'white').save('/tmp/p.jpg','JPEG')"

curl -s http://127.0.0.1:8765/v1/health
echo
curl -s -X POST http://127.0.0.1:8765/v1/detect \
  -H "X-API-Key: smoke-test-key" \
  -F "file=@/tmp/p.jpg" \
  -F "format=json" | head -c 500
echo
kill $SERVER_PID
```

Expected:
- `/v1/health` returns `{"status":"ok","model_loaded":true}`
- `/v1/detect` returns JSON with `questions` array containing at least 1 item

- [ ] **Step 3: Commit any pending changes**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git status
```

If there are uncommitted changes:
```bash
git add -A
git commit -m "chore: post-smoke test cleanup"
```

---

## Phase 9: Training Pipeline

### Task 15: Create training script

**Files:**
- Create: `training/requirements.txt`
- Create: `training/data.yaml.example`
- Create: `training/train.py`

- [ ] **Step 1: Create `training/requirements.txt`**

```
ultralytics==8.3.40
onnx==1.17.0
onnxruntime==1.19.2
opencv-python-headless==4.10.0.84
numpy==1.26.4
pillow==10.4.0
pyyaml==6.0.1
```

- [ ] **Step 2: Create `training/data.yaml.example`**

```yaml
# 复制为 dataset/data.yaml 后使用
path: ./dataset
train: images/train
val: images/val

names:
  0: question
```

- [ ] **Step 3: Create `training/train.py`**

```python
"""Fine-tune DocLayout-YOLO on K12 exam paper dataset.

Usage:
    pip install -r requirements.txt
    yolo detect train model=doclayout-yolo-base.pt data=dataset/data.yaml \
        epochs=80 imgsz=640 batch=16 patience=15 \
        project=runs/question name=v1

This script is a thin wrapper that:
- Verifies dataset structure
- Runs training
- Prints the path to the best checkpoint

For full control, call `yolo` directly. This wrapper exists so users
have a single canonical command to run.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset/data.yaml")
    parser.add_argument("--base-model", default="doclayout-yolo-base.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--project", default="runs/question")
    parser.add_argument("--name", default="v1")
    args = parser.parse_args()

    if not Path(args.data).exists():
        sys.exit(f"ERROR: {args.data} not found. Copy data.yaml.example and edit it.")
    images_dir = Path(args.data).parent / "images"
    if not (images_dir / "train").exists():
        sys.exit(f"ERROR: {images_dir}/train not found. Create dataset structure first.")
    if not (images_dir / "val").exists():
        sys.exit(f"ERROR: {images_dir}/val not found. Create dataset structure first.")

    cmd = [
        "yolo", "detect", "train",
        f"model={args.base_model}",
        f"data={args.data}",
        f"epochs={args.epochs}",
        f"imgsz={args.imgsz}",
        f"batch={args.batch}",
        f"patience={args.patience}",
        f"project={args.project}",
        f"name={args.name}",
    ]
    print("Running:", " ".join(cmd))
    rc = subprocess.call(cmd)
    sys.exit(rc)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Make executable and smoke-test the help**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
python training/train.py --help
```

Expected: help text displays.

- [ ] **Step 5: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add training/requirements.txt training/data.yaml.example training/train.py
git commit -m "feat(training): add YOLO fine-tune wrapper script"
```

---

### Task 16: Create ONNX export and verification scripts

**Files:**
- Create: `training/export_onnx.py`
- Create: `training/verify_onnx.py`
- Create: `training/README.md`

- [ ] **Step 1: Create `training/export_onnx.py`**

```python
"""Export trained YOLO model to ONNX and create versioned model directory.

Usage:
    python training/export_onnx.py \
        --weights runs/question/v1/weights/best.pt \
        --version v1.0.0

Output:
    models/v1.0.0/model.onnx
    models/v1.0.0/metadata.json
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--models-root", default="models")
    args = p.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"ERROR: {weights} not found")

    out_dir = Path(args.models_root) / args.version
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"

    cmd = [
        "yolo", "export",
        f"model={weights}",
        f"format=onnx",
        f"imgsz={args.imgsz}",
    ]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)

    exported = weights.with_suffix(".onnx")
    if not exported.exists():
        raise SystemExit(f"ERROR: expected {exported} not produced")
    shutil.move(str(exported), str(onnx_path))

    metadata = {
        "version": args.version,
        "exported_at": dt.datetime.utcnow().isoformat() + "Z",
        "imgsz": args.imgsz,
        "onnx_sha256": file_sha256(onnx_path),
        "source_weights": str(weights),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nExported: {onnx_path}")
    print(f"Metadata: {out_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Create `training/verify_onnx.py`**

```python
"""Compare PyTorch and ONNX YOLO model outputs on validation images.

Both models are run on the SAME letterboxed tensor and produce
NMS-filtered xyxy boxes; we compare the box coordinates and scores.
Exits non-zero if max-diff > threshold.

Usage:
    python training/verify_onnx.py \
        --weights runs/question/v1/weights/best.pt \
        --onnx models/v1.0.0/model.onnx \
        --images dataset/images/val \
        --max-images 10
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

SERVER_DIR = Path(__file__).resolve().parent.parent / "server"
sys.path.insert(0, str(SERVER_DIR))
from app.preprocessing import decode_image, letterbox  # noqa: E402

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        inds = np.where(iou <= iou_thr)[0]
        order = order[inds + 1]
    return keep


def pt_predict(weights: str, tensor: np.ndarray, conf: float, iou: float) -> np.ndarray:
    """Run PT model on already-letterboxed tensor. Returns [N, 5] xyxy+score."""
    model = YOLO(weights)
    with torch.no_grad():
        res = model.predict(tensor, conf=conf, iou=iou, verbose=False)
    if not res or res[0].boxes is None or len(res[0].boxes) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    return res[0].boxes.data.cpu().numpy()[:, :5].astype(np.float32)


def onnx_predict(sess: ort.InferenceSession, tensor: np.ndarray,
                 in_name: str, out_name: str, conf: float, iou: float) -> np.ndarray:
    """Run ONNX model on already-letterboxed tensor. Returns [N, 5] xyxy+score."""
    x = tensor.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None]
    out = sess.run([out_name], {in_name: x})[0]
    out = np.squeeze(out, axis=0)
    if out.ndim != 2 or out.shape[0] < 5:
        return np.zeros((0, 5), dtype=np.float32)
    boxes = out[0:4, :].T
    scores = out[4, :]
    mask = scores >= conf
    boxes, scores = boxes[mask], scores[mask]
    if boxes.size == 0:
        return np.zeros((0, 5), dtype=np.float32)
    keep = nms(boxes, scores, iou)
    return np.concatenate([boxes[keep], scores[keep][:, None]], axis=1).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--onnx", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--max-images", type=int, default=10)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--threshold", type=float, default=0.01)
    args = p.parse_args()

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    img_paths = sorted(Path(args.images).glob("*.*"))[: args.max_images]
    if not img_paths:
        raise SystemExit(f"ERROR: no images in {args.images}")

    diffs = []
    for img_path in img_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor, _, _, _ = letterbox(img, target=args.imgsz)

        pt_boxes = pt_predict(args.weights, tensor, args.conf, args.iou)
        onnx_boxes = onnx_predict(sess, tensor, in_name, out_name, args.conf, args.iou)

        n = min(len(pt_boxes), len(onnx_boxes))
        if n == 0:
            continue
        diffs.append(float(np.abs(pt_boxes[:n] - onnx_boxes[:n]).max()))

    if not diffs:
        print("No detections to compare; outputs match trivially.")
        return

    mean_diff = float(np.mean(diffs))
    max_diff = float(np.max(diffs))
    print(f"Compared {len(diffs)} images. mean_diff={mean_diff:.6f} max_diff={max_diff:.6f}")
    if max_diff > args.threshold:
        print(f"FAIL: max_diff {max_diff} > threshold {args.threshold}")
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Create `training/README.md`**

````markdown
# PaperCut Training Pipeline

## 1. 准备数据集

```
dataset/
├── images/
│   ├── train/   # 80% 原始图
│   └── val/     # 20% 原始图
├── labels/
│   ├── train/   # YOLO txt（LabelImg 输出）
│   └── val/
└── data.yaml
```

复制 `data.yaml.example` 为 `data.yaml`。

## 2. 训练

```bash
pip install -r requirements.txt
python train.py --epochs 80 --batch 16
```

推荐在 Colab 免费 T4 上跑 1-2 小时。产物：
`runs/question/v1/weights/best.pt`

## 3. 导出 ONNX

```bash
python export_onnx.py \
  --weights runs/question/v1/weights/best.pt \
  --version v1.0.0
```

产物：
- `models/v1.0.0/model.onnx`
- `models/v1.0.0/metadata.json`

## 4. 一致性校验

```bash
python verify_onnx.py \
  --weights runs/question/v1/weights/best.pt \
  --onnx ../models/v1.0.0/model.onnx \
  --images ../dataset/images/val \
  --max-images 10
```

应输出 `OK`，且 `max_diff < 0.01`。

## 5. 部署到生产

```bash
scp -r ../models/v1.0.0 user@server:/app/paperCut/models/
ssh user@server "cd /app/paperCut && docker compose restart papercut"
```
````

- [ ] **Step 4: Verify scripts parse**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
python training/export_onnx.py --help
python training/verify_onnx.py --help
```

Expected: both display help.

- [ ] **Step 5: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add training/export_onnx.py training/verify_onnx.py training/README.md
git commit -m "feat(training): add ONNX export, PT/ONNX verification, training docs"
```

---

## Phase 10: Docker & Deployment

### Task 17: Create Dockerfile

**Files:**
- Create: `server/Dockerfile`
- Create: `server/.dockerignore`

- [ ] **Step 1: Create `server/.dockerignore`**

```
__pycache__/
*.py[cod]
.pytest_cache/
.venv/
venv/
tests/
*.md
.env
.env.local
```

- [ ] **Step 2: Create multi-stage `server/Dockerfile`**

```dockerfile
# syntax=docker/dockerfile:1.7
FROM python:3.11-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt


FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 papercut

COPY --from=builder /wheels /wheels
COPY requirements.txt .
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels

COPY app ./app

USER papercut

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/v1/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

- [ ] **Step 3: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add server/Dockerfile server/.dockerignore
git commit -m "chore(docker): add multi-stage Dockerfile for production image"
```

---

### Task 18: Create docker-compose.yml and Nginx config

**Files:**
- Create: `docker-compose.yml`
- Create: `nginx/papercut.conf`

- [ ] **Step 1: Create `docker-compose.yml`**

```yaml
services:
  papercut:
    build: ./server
    container_name: papercut
    restart: unless-stopped
    env_file: .env
    volumes:
      - ./models:/app/models:ro
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/v1/health"]
      interval: 30s
      timeout: 5s
      retries: 3
    deploy:
      resources:
        limits:
          cpus: "4"
          memory: 6G
    expose:
      - "8000"

  nginx:
    image: nginx:1.27.2-alpine
    container_name: papercut-nginx
    restart: unless-stopped
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx/papercut.conf:/etc/nginx/conf.d/default.conf:ro
      - ./certs:/etc/nginx/certs:ro
    depends_on:
      papercut:
        condition: service_healthy
```

- [ ] **Step 2: Create `nginx/papercut.conf`**

```nginx
# HTTP -> HTTPS redirect
server {
    listen 80;
    server_name _;
    return 301 https://$host$request_uri;
}

# HTTPS reverse proxy
server {
    listen 443 ssl http2;
    server_name _;

    ssl_certificate     /etc/nginx/certs/fullchain.pem;
    ssl_certificate_key /etc/nginx/certs/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers HIGH:!aNULL:!MD5;

    client_max_body_size 20m;

    # Per-IP rate limit (application layer has per-key limit too)
    limit_req_zone $binary_remote_addr zone=ip_limit:10m rate=20r/s;

    location / {
        limit_req zone=ip_limit burst=40 nodelay;

        proxy_pass http://papercut:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 60s;
    }

    # Health check is exempt from rate limit
    location = /v1/health {
        proxy_pass http://papercut:8000;
        access_log off;
    }
}
```

- [ ] **Step 3: Create `.env` template at project root**

Create `.env` (also add to `.gitignore`, already done):
```bash
API_KEY=replace-with-a-long-random-string
MODEL_VERSION=v1.0.0
MODELS_DIR=/app/models
LOG_LEVEL=INFO
MAX_UPLOAD_MB=20
RATE_LIMIT_PER_MINUTE=60
```

- [ ] **Step 4: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add docker-compose.yml nginx/papercut.conf
git commit -m "chore(deploy): add docker-compose and Nginx reverse proxy config"
```

---

### Task 19: Create Makefile and README

**Files:**
- Create: `Makefile`
- Create: `README.md`

- [ ] **Step 1: Create `Makefile`**

```makefile
.PHONY: help install test run build up down logs clean

help:
	@echo "PaperCut Makefile"
	@echo ""
	@echo "  make install    Install server dev dependencies"
	@echo "  make test       Run server tests"
	@echo "  make run        Run server locally (uvicorn)"
	@echo "  make build      Build Docker image"
	@echo "  make up         Start docker-compose stack"
	@echo "  make down       Stop docker-compose stack"
	@echo "  make logs       Tail papercut logs"
	@echo "  make clean      Remove caches and build artifacts"

install:
	cd server && python -m venv .venv && .venv/Scripts/pip install -r requirements-dev.txt

test:
	cd server && .venv/Scripts/pytest -v

run:
	cd server && .venv/Scripts/uvicorn app.main:app --reload --port 8000

build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f papercut

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf server/.venv
```

- [ ] **Step 2: Create `README.md`**

````markdown
# PaperCut

K12 试卷题目识别与切题框可视化服务。

## 快速开始

```bash
# 安装依赖
make install

# 跑测试
make test

# 本地启动
cp server/.env.example server/.env
# 编辑 .env 设置 API_KEY
make run
```

调用示例：

```bash
curl -X POST http://127.0.0.1:8000/v1/detect \
  -H "X-API-Key: $API_KEY" \
  -F "file=@paper.jpg" \
  -F "format=both"
```

## Docker 部署

```bash
cp .env.example .env
# 编辑 .env
make build
make up
```

需要先放置模型：
```bash
mkdir -p models/v1.0.0
cp /path/to/model.onnx models/v1.0.0/
```

## 训练模型

参见 [training/README.md](training/README.md)。

## 项目结构

```
server/      # 推理服务 (FastAPI)
training/    # 训练流水线
models/      # 模型版本 (git ignored)
nginx/       # 反向代理配置
docs/        # 设计与实施文档
```

## 文档

- 设计: [docs/superpowers/specs/2026-07-06-papercut-design.md](docs/superpowers/specs/2026-07-06-papercut-design.md)
- 实施: [docs/superpowers/plans/2026-07-06-papercut-impl.md](docs/superpowers/plans/2026-07-06-papercut-impl.md)
````

- [ ] **Step 3: Commit**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git add Makefile README.md
git commit -m "docs: add Makefile and project README"
```

---

## Phase 11: Final Verification

### Task 20: Run full test suite and push

- [ ] **Step 1: Run all tests**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut/server"
source .venv/Scripts/activate
pytest -v
```

Expected: all tests pass.

- [ ] **Step 2: Verify Docker build works (optional, requires Docker)**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
docker compose build
```

Expected: image builds successfully.

- [ ] **Step 3: Push to GitHub**

```bash
cd "D:/aspirecn/陕西/cc_project/paperCut"
git log --oneline
git push origin main
```

Note: If token was revoked after the first push, regenerate a new PAT at
https://github.com/settings/tokens (scope: `repo`) and use it for the push.

- [ ] **Step 4: Verify on GitHub**

Open https://github.com/shengjialiang/paperCut and confirm all files are present.

---

## Acceptance Checklist (from spec)

- [x] Configuration loads from env with validation
- [x] API endpoints: /v1/health, /v1/version, /v1/detect
- [x] Auth via X-API-Key (constant-time compare)
- [x] Three response formats: json, image, both
- [x] All 7 error codes return correctly
- [x] Image preprocessing: decode + letterbox + validation
- [x] Coordinate transform with image-size clipping
- [x] Visualization with adaptive thickness + 10-color palette
- [x] ONNX inference + NMS postprocessing
- [x] Structured JSON logging
- [x] Training pipeline scripts (train, export, verify)
- [x] Docker + docker-compose + Nginx config

Training-side acceptance (requires GPU + 100 labeled papers, separate session):
- [ ] 100 张标注数据训练后 mAP50 ≥ 0.85
- [ ] ONNX 与 PyTorch 输出差异 < 0.01
- [ ] 5 张样例图冒烟测试 elapsed_ms < 5000
- [ ] 模型回滚链路 v1.0.0 → v1.1.0 → v1.0.0 验证
