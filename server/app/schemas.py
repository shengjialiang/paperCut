from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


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
    model_config = ConfigDict(protected_namespaces=())
    request_id: str
    model_version: str
    image: ImageSize
    questions: list[Question]
    elapsed_ms: int = Field(..., ge=0)
    annotated_image: Optional[str] = None

    def model_dump(self, **kwargs):
        kwargs.setdefault("exclude_none", True)
        return super().model_dump(**kwargs)


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorBody


DetectFormat = Literal["json", "image", "both"]
