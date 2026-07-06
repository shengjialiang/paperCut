import os
import re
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
from app.errors import (
    http_exception_handler,
    image_decode_handler,
    image_too_small_handler,
)
from app.inference import MockModel, ModelInterface, OnnxModel
from app.logging_setup import configure_logging
from app.preprocessing import ImageDecodeError, ImageTooSmallError
from app.schemas import DetectResponse, ImageSize, Question
from app.viz import draw_boxes, encode_image_b64

SERVICE_VERSION = "0.1.0"
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._\-]{1,128}$")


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
app.add_exception_handler(HTTPException, http_exception_handler)


@app.middleware("http")
async def request_context(request: Request, call_next):
    incoming = request.headers.get("X-Request-ID", "")
    request_id = incoming if _REQUEST_ID_RE.match(incoming) else str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


def _check_key(
    x_api_key: str = Header(default="", alias="X-API-Key"),
) -> None:
    settings = get_settings()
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
    auth: None = Depends(_check_key),
):
    settings: Settings = request.app.state.settings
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
    return DetectResponse(**base).model_dump()


def _decode_for_viz(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageDecodeError("图像解码失败")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
