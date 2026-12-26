"""SFace face embedding adapter (Apache 2.0 license, OpenCV FaceRecognizerSF)."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from app.ml import DetectedFace


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute safe cosine similarity in [-1, 1] between two 1D float vectors."""
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.shape != vb.shape or va.size == 0:
        raise ValueError(f"Embedding shape mismatch: {va.shape} vs {vb.shape}")
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12:
        return 0.0
    score = float(np.dot(va, vb) / denom)
    return float(np.clip(score, -1.0, 1.0))


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        return v
    return (v / norm).astype(np.float32)


class SFaceEmbedder:
    """Thread-safe wrapper around OpenCV's SFace ONNX model (128-D embeddings)."""

    model_name = "sface_2021dec_v1"
    embedding_dim = 128

    def __init__(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"SFace model not found at {model_path}. Run: python ml/models/download_models.py"
            )
        self._lock = Lock()
        self._recognizer = cv2.FaceRecognizerSF.create(str(model_path), "")

    def embed(self, image_bgr: np.ndarray, face: DetectedFace) -> np.ndarray:
        with self._lock:
            aligned = self._recognizer.alignCrop(image_bgr, face.raw)
            feature = self._recognizer.feature(aligned)
        return l2_normalize(feature)

    def similarity(self, embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
        return cosine_similarity(embedding_a, embedding_b)
