"""Module 5: Object Detection (Multiple object detection and classification using Ultralytics YOLO)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np

from backend.config import YOLO_MODEL_PATH


@dataclass
class ObjectDetectionResult:
    """Container for YOLO annotated frame, detections list, and class counts."""

    annotated_frame: np.ndarray
    detections: list[dict[str, Any]]
    class_counts: dict[str, int]
    stats: dict[str, Any]


_CLASS_PALETTE = [
    (56, 224, 140),
    (255, 165, 50),
    (95, 180, 255),
    (240, 90, 170),
    (160, 120, 255),
    (80, 240, 240),
]


class YOLOObjectDetector:
    """Thread-safe wrapper around Ultralytics YOLOv8 for multi-object detection."""

    def __init__(self, model_path: str | Path = YOLO_MODEL_PATH) -> None:
        self.model_path = str(model_path)
        self._model = None
        self._lock = Lock()
        self._load_error: str | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._load_error is not None:
            return
        with self._lock:
            if self._model is not None or self._load_error is not None:
                return
            try:
                from ultralytics import YOLO

                self._model = YOLO(self.model_path)
            except Exception as exc:  # pragma: no cover - environment fallback
                self._load_error = str(exc)

    @property
    def is_available(self) -> bool:
        """Return True if the YOLO model is loaded and ready for inference."""
        self._ensure_loaded()
        return self._model is not None

    def detect(
        self,
        image: np.ndarray,
        conf: float = 0.35,
        iou: float = 0.45,
        draw: bool = True,
    ) -> ObjectDetectionResult:
        """Run YOLOv8 inference and return structured detections + annotated frame."""
        self._ensure_loaded()
        annotated = image.copy()

        if self._model is None:
            return ObjectDetectionResult(
                annotated_frame=annotated,
                detections=[],
                class_counts={},
                stats={
                    "available": False,
                    "detection_count": 0,
                    "error": self._load_error or "YOLO model failed to load.",
                },
            )

        with self._lock:
            results = self._model.predict(
                source=image,
                conf=max(0.05, min(0.95, float(conf))),
                iou=max(0.1, min(0.95, float(iou))),
                verbose=False,
            )

        detections: list[dict[str, Any]] = []
        counts: Counter[str] = Counter()

        if results:
            res = results[0]
            names = res.names or {}
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy().astype(int)

                for xyxy, score, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
                    label = str(names.get(int(cls_id), f"class_{cls_id}"))
                    confidence = float(score)
                    counts[label] += 1

                    detections.append(
                        {
                            "class_id": int(cls_id),
                            "label": label,
                            "confidence": round(confidence, 3),
                            "bbox_xyxy": [x1, y1, x2, y2],
                            "bbox": [x1, y1, max(1, x2 - x1), max(1, y2 - y1)],
                        }
                    )

                    if draw:
                        color = _CLASS_PALETTE[int(cls_id) % len(_CLASS_PALETTE)]
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                        text = f"{label} {confidence:.2f}"
                        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(annotated, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), color, -1)
                        cv2.putText(
                            annotated,
                            text,
                            (x1 + 4, max(14, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (12, 16, 22),
                            1,
                            cv2.LINE_AA,
                        )

        return ObjectDetectionResult(
            annotated_frame=annotated,
            detections=detections,
            class_counts=dict(counts),
            stats={
                "available": True,
                "model": Path(self.model_path).name,
                "detection_count": len(detections),
                "unique_classes": len(counts),
                "class_counts": dict(counts),
            },
        )
