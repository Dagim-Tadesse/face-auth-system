"""Unit tests for the modular ML pipeline (using deterministic fake adapters)."""

from __future__ import annotations

import numpy as np

from app.core.config import Settings
from app.ml import DetectedFace, LivenessResult
from app.ml.pipeline import FacePipeline, verify_head_turn_challenge
from app.ml.sface import cosine_similarity, l2_normalize


def _make_textured_frame() -> np.ndarray:
    rng = np.random.default_rng(42)
    base = rng.integers(80, 180, size=(240, 240, 3), dtype=np.uint8)
    # Add high-frequency checkerboard pattern inside face crop to pass sharpness/contrast gates
    base[::2, ::2] = 200
    base[1::2, 1::2] = 55
    return base


class FakeDetector:
    model_name = "fake_detector"

    def __init__(self, yaw_sequence: list[float], *, count: int = 1) -> None:
        self._yaws = list(yaw_sequence)
        self._idx = 0
        self._count = count

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        yaw = self._yaws[min(self._idx, len(self._yaws) - 1)]
        self._idx += 1
        # Inter-eye distance = 40 -> nose offset = yaw * 40
        landmarks = np.array(
            [
                [100.0, 100.0],
                [140.0, 100.0],
                [120.0 + yaw * 40.0, 125.0],
                [105.0, 150.0],
                [135.0, 150.0],
            ],
            dtype=np.float32,
        )
        face = DetectedFace(
            bbox=(60.0, 50.0, 120.0, 140.0),
            landmarks=landmarks,
            score=0.98,
            raw=np.zeros(15, dtype=np.float32),
        )
        return [face] * self._count


class FakeEmbedder:
    model_name = "fake_embedder_v1"
    embedding_dim = 128

    def __init__(self, embeddings: list[np.ndarray]) -> None:
        self._embeddings = embeddings
        self._idx = 0

    def embed(self, image_bgr: np.ndarray, face: DetectedFace) -> np.ndarray:
        emb = self._embeddings[min(self._idx, len(self._embeddings) - 1)]
        self._idx += 1
        return l2_normalize(emb)

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return cosine_similarity(a, b)


class FakeLiveness:
    model_name = "fake_liveness"

    def __init__(self, score: float) -> None:
        self._score = score

    def predict(self, image_bgr: np.ndarray, face: DetectedFace) -> LivenessResult:
        return LivenessResult(
            is_live=self._score >= 0.65,
            score=self._score,
            print_score=1.0 - self._score,
            replay_score=0.0,
            model_name=self.model_name,
        )


def test_head_turn_challenge_logic() -> None:
    assert verify_head_turn_challenge("turn_left", [0.02, -0.05, -0.24]) is True
    assert verify_head_turn_challenge("turn_left", [0.02, 0.05, 0.24]) is False
    assert verify_head_turn_challenge("turn_right", [0.01, 0.12, 0.25]) is True
    assert verify_head_turn_challenge("turn_right", [0.01, 0.02, 0.03]) is False


def test_pipeline_accepts_valid_live_matching_sequence() -> None:
    settings = Settings(app_env="test", liveness_threshold=0.65, cosine_match_threshold=0.363)
    rng = np.random.default_rng(7)
    base_vec = l2_normalize(rng.normal(size=128).astype(np.float32))
    frame = _make_textured_frame()

    pipeline = FacePipeline(
        detector=FakeDetector([0.0, -0.10, -0.25]),
        embedder=FakeEmbedder([base_vec, base_vec, base_vec]),
        liveness=FakeLiveness(0.92),
        settings=settings,
    )
    res = pipeline.evaluate_verification(
        [frame, frame, frame], [base_vec], expected_challenge="turn_left"
    )
    assert res.accepted is True
    assert res.reason == "verified"
    assert res.challenge_passed is True
    assert res.similarity is not None and res.similarity > 0.99


def test_pipeline_rejects_spoof_and_swapped_face() -> None:
    settings = Settings(app_env="test", liveness_threshold=0.65, cosine_match_threshold=0.363)
    rng = np.random.default_rng(11)
    v1 = l2_normalize(rng.normal(size=128).astype(np.float32))
    v2 = l2_normalize(-v1)
    frame = _make_textured_frame()

    # Spoof detected
    spoof_pipe = FacePipeline(
        detector=FakeDetector([0.0, -0.10, -0.25]),
        embedder=FakeEmbedder([v1, v1, v1]),
        liveness=FakeLiveness(0.12),
        settings=settings,
    )
    spoof_res = spoof_pipe.evaluate_verification(
        [frame, frame, frame], [v1], expected_challenge="turn_left"
    )
    assert spoof_res.accepted is False
    assert spoof_res.reason == "spoof_detected"

    # Face swapped mid-challenge
    swap_pipe = FacePipeline(
        detector=FakeDetector([0.0, -0.10, -0.25]),
        embedder=FakeEmbedder([v1, v2, v1]),
        liveness=FakeLiveness(0.95),
        settings=settings,
    )
    swap_res = swap_pipe.evaluate_verification(
        [frame, frame, frame], [v1], expected_challenge="turn_left"
    )
    assert swap_res.accepted is False
    assert swap_res.reason == "inconsistent_face_across_frames"

    # Multiple faces rejected
    multi_pipe = FacePipeline(
        detector=FakeDetector([0.0, -0.10, -0.25], count=2),
        embedder=FakeEmbedder([v1, v1, v1]),
        liveness=FakeLiveness(0.95),
        settings=settings,
    )
    multi_res = multi_pipe.evaluate_verification(
        [frame, frame, frame], [v1], expected_challenge="turn_left"
    )
    assert multi_res.accepted is False
    assert multi_res.reason == "multiple_faces_detected"
