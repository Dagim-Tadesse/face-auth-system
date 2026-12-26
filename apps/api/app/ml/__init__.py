"""Swappable ML interfaces for detection, embedding, liveness, and quality."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

PoseLabel = Literal["front", "left", "right"]


@dataclass(frozen=True)
class DetectedFace:
    """Bounding box and 5 facial landmarks (right eye, left eye, nose, right mouth, left mouth)."""

    bbox: tuple[float, float, float, float]  # x, y, w, h
    landmarks: np.ndarray  # shape (5, 2) float32
    score: float
    raw: np.ndarray  # backend-specific row (e.g. YuNet 15-value detection vector)


@dataclass(frozen=True)
class QualityResult:
    ok: bool
    reasons: tuple[str, ...]
    sharpness: float
    brightness: float
    contrast: float
    face_area_ratio: float
    estimated_pose: PoseLabel
    yaw_ratio: float  # negative = turned right in image coords, positive = left


@dataclass(frozen=True)
class LivenessResult:
    is_live: bool
    score: float  # probability of real/live class in [0, 1]
    print_score: float
    replay_score: float
    model_name: str


class FaceDetector(Protocol):
    model_name: str

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        """Detect all faces in a BGR image."""
        ...


class FaceEmbedder(Protocol):
    model_name: str
    embedding_dim: int

    def embed(self, image_bgr: np.ndarray, face: DetectedFace) -> np.ndarray:
        """Align a detected face and return an L2-normalized float32 embedding."""
        ...

    def similarity(self, embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings."""
        ...


class LivenessDetector(Protocol):
    model_name: str

    def predict(self, image_bgr: np.ndarray, face: DetectedFace) -> LivenessResult:
        """Return passive anti-spoofing liveness prediction for a detected face."""
        ...
