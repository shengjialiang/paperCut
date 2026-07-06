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
        all_detections = [
            Detection(bbox=(50, 50, w - 50, h // 3), score=0.95, category="question"),
            Detection(
                bbox=(50, h // 3 + 20, w - 50, 2 * h // 3), score=0.88, category="question"
            ),
        ]
        return [d for d in all_detections if d.score >= conf_threshold]
