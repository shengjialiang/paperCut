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
