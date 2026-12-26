"""YuNet face detector adapter (MIT license, OpenCV FaceDetectorYN)."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from app.ml import DetectedFace


class YuNetDetector:
    """Thread-safe wrapper around OpenCV's YuNet ONNX detector."""

    model_name = "yunet_2023mar"

    def __init__(
        self,
        model_path: Path,
        *,
        score_threshold: float = 0.75,
        nms_threshold: float = 0.3,
        top_k: int = 10,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"YuNet model not found at {model_path}. Run: python ml/models/download_models.py"
            )
        self._model_path = str(model_path)
        self._score_threshold = score_threshold
        self._nms_threshold = nms_threshold
        self._top_k = top_k
        self._lock = Lock()
        self._detector = cv2.FaceDetectorYN.create(
            self._model_path,
            "",
            (320, 320),
            self._score_threshold,
            self._nms_threshold,
            self._top_k,
        )

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        height, width = image_bgr.shape[:2]
        if height < 20 or width < 20:
            return []

        with self._lock:
            self._detector.setInputSize((width, height))
            _, raw_faces = self._detector.detect(image_bgr)

        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: list[DetectedFace] = []
        for row in raw_faces:
            row_f32 = np.asarray(row, dtype=np.float32)
            x, y, w, h = (
                float(row_f32[0]),
                float(row_f32[1]),
                float(row_f32[2]),
                float(row_f32[3]),
            )
            landmarks = row_f32[4:14].reshape(5, 2).copy()
            score = float(row_f32[14])
            results.append(
                DetectedFace(
                    bbox=(x, y, w, h), landmarks=landmarks, score=score, raw=row_f32.copy()
                )
            )
        results.sort(key=lambda f: f.score, reverse=True)
        return results
