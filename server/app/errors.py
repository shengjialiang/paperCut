import uuid

from fastapi import HTTPException, Request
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


async def http_exception_handler(request: Request, exc: HTTPException):
    detail = exc.detail
    if isinstance(detail, dict) and "code" in detail:
        code = detail.get("code", "ERROR")
        message = detail.get("message", "")
    else:
        code_map = {401: "UNAUTHORIZED", 403: "FORBIDDEN", 404: "NOT_FOUND", 413: "FILE_TOO_LARGE", 400: "BAD_REQUEST"}
        code = code_map.get(exc.status_code, "ERROR")
        message = str(detail) if detail else ""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": _req_id(request),
            }
        },
    )


def _req_id(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")
