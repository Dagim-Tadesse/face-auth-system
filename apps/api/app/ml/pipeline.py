"""Face verification & enrollment pipeline combining detector, quality, liveness, and embedder."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.core.config import Settings
from app.ml import (
    DetectedFace,
    FaceDetector,
    FaceEmbedder,
    LivenessDetector,
    LivenessResult,
    PoseLabel,
    QualityResult,
)
from app.ml.quality import assess_face_quality


class FrameDecodeError(ValueError):
    """Raised when uploaded bytes cannot be safely decoded as an image."""


def decode_image_bytes(
    data: bytes,
    *,
    max_bytes: int = 5 * 1024 * 1024,
    max_pixels: int = 4096 * 4096,
) -> np.ndarray:
    """Safely decode raw image bytes to a BGR ndarray with size guards."""
    if not data:
        raise FrameDecodeError("empty_image")
    if len(data) > max_bytes:
        raise FrameDecodeError("image_too_large")
    buf = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise FrameDecodeError("invalid_image")
    h, w = image.shape[:2]
    if h * w > max_pixels:
        raise FrameDecodeError("image_dimensions_too_large")
    return image


@dataclass(frozen=True)
class ProcessedFrame:
    face: DetectedFace
    quality: QualityResult
    liveness: LivenessResult | None
    embedding: np.ndarray


@dataclass(frozen=True)
class VerificationEvaluation:
    accepted: bool
    reason: str
    similarity: float | None
    liveness_score: float | None
    challenge_passed: bool
    same_face_min_similarity: float | None
    poses_seen: tuple[PoseLabel, ...]


def verify_head_turn_challenge(
    expected_direction: str,
    yaw_ratios: list[float],
    *,
    yaw_threshold: float = 0.18,
    min_delta: float = 0.14,
) -> bool:
    """Verify the user turned their head in the challenged direction across frames.

    Supports both mirrored (front webcam preview) and raw yaw movement checks by
    comparing the required sign and minimum total yaw excursion.
    """
    if len(yaw_ratios) < 2:
        return False
    min_y = min(yaw_ratios)
    max_y = max(yaw_ratios)
    excursion = max_y - min_y
    if excursion < min_delta:
        return False

    direction = expected_direction.lower().strip()
    if direction == "turn_left":
        return min_y <= -yaw_threshold
    if direction == "turn_right":
        return max_y >= yaw_threshold
    if direction == "nod_or_turn":
        return excursion >= yaw_threshold
    return False


class FacePipeline:
    """Orchestrates face processing behind swappable model adapters."""

    def __init__(
        self,
        *,
        detector: FaceDetector,
        embedder: FaceEmbedder,
        liveness: LivenessDetector | None,
        settings: Settings,
    ) -> None:
        self.detector = detector
        self.embedder = embedder
        self.liveness = liveness
        self.settings = settings

    @property
    def model_version(self) -> str:
        return self.embedder.model_name

    def process_single_frame(
        self,
        image_bgr: np.ndarray,
        *,
        check_liveness: bool = True,
        require_quality: bool = True,
    ) -> tuple[ProcessedFrame | None, str | None, QualityResult | None, LivenessResult | None]:
        """Process one BGR frame. Returns (processed, error_code, quality, liveness)."""
        faces = self.detector.detect(image_bgr)
        if len(faces) == 0:
            return None, "no_face_detected", None, None
        if len(faces) > 1:
            return None, "multiple_faces_detected", None, None

        face = faces[0]
        quality = assess_face_quality(
            image_bgr,
            face,
            min_score=self.settings.min_face_score,
            min_area_ratio=self.settings.min_face_area_ratio,
            min_sharpness=self.settings.min_sharpness_laplacian,
            min_brightness=self.settings.min_brightness,
            max_brightness=self.settings.max_brightness,
            min_contrast=self.settings.min_contrast,
            yaw_threshold=self.settings.head_turn_yaw_threshold,
        )
        if require_quality and not quality.ok:
            return None, quality.reasons[0] if quality.reasons else "low_quality", quality, None

        liveness_result: LivenessResult | None = None
        if check_liveness and self.liveness is not None:
            liveness_result = self.liveness.predict(image_bgr, face)

        embedding = self.embedder.embed(image_bgr, face)
        return (
            ProcessedFrame(
                face=face, quality=quality, liveness=liveness_result, embedding=embedding
            ),
            None,
            quality,
            liveness_result,
        )

    def evaluate_verification(
        self,
        frames_bgr: list[np.ndarray],
        reference_templates: list[np.ndarray],
        *,
        expected_challenge: str,
    ) -> VerificationEvaluation:
        """Execute ordered verification checks:
        1. Exactly one face + quality per frame
        2. Same face appears across all submitted frames
        3. Active head-turn challenge movement
        4. Passive anti-spoof score across frames
        5. 1:1 cosine similarity against the claimed user's templates
        """
        if not reference_templates:
            return VerificationEvaluation(
                accepted=False,
                reason="no_enrolled_templates",
                similarity=None,
                liveness_score=None,
                challenge_passed=False,
                same_face_min_similarity=None,
                poses_seen=(),
            )
        if len(frames_bgr) < self.settings.min_verify_frames:
            return VerificationEvaluation(
                accepted=False,
                reason="insufficient_frames",
                similarity=None,
                liveness_score=None,
                challenge_passed=False,
                same_face_min_similarity=None,
                poses_seen=(),
            )

        processed: list[ProcessedFrame] = []
        for frame in frames_bgr:
            item, err, _quality, _liveness = self.process_single_frame(
                frame, check_liveness=self.settings.liveness_enabled, require_quality=True
            )
            if err or item is None:
                return VerificationEvaluation(
                    accepted=False,
                    reason=err or "frame_rejected",
                    similarity=None,
                    liveness_score=None,
                    challenge_passed=False,
                    same_face_min_similarity=None,
                    poses_seen=tuple(p.quality.estimated_pose for p in processed),
                )
            processed.append(item)

        poses_seen = tuple(p.quality.estimated_pose for p in processed)

        # Cross-frame identity consistency check (blocks swapping a photo mid-challenge)
        ref_emb = processed[0].embedding
        pairwise_sims = [self.embedder.similarity(ref_emb, p.embedding) for p in processed[1:]]
        min_consistency = min(pairwise_sims) if pairwise_sims else 1.0
        if min_consistency < self.settings.same_face_consistency_threshold:
            return VerificationEvaluation(
                accepted=False,
                reason="inconsistent_face_across_frames",
                similarity=None,
                liveness_score=None,
                challenge_passed=False,
                same_face_min_similarity=min_consistency,
                poses_seen=poses_seen,
            )

        # Active head-turn challenge
        yaw_ratios = [p.quality.yaw_ratio for p in processed]
        challenge_passed = verify_head_turn_challenge(
            expected_challenge,
            yaw_ratios,
            yaw_threshold=self.settings.head_turn_yaw_threshold,
        )
        if not challenge_passed:
            return VerificationEvaluation(
                accepted=False,
                reason="challenge_failed",
                similarity=None,
                liveness_score=None,
                challenge_passed=False,
                same_face_min_similarity=min_consistency,
                poses_seen=poses_seen,
            )

        # Passive anti-spoofing check (require median & min stability)
        avg_liveness: float | None = None
        if self.settings.liveness_enabled and self.liveness is not None:
            scores = [p.liveness.score for p in processed if p.liveness is not None]
            avg_liveness = float(np.mean(scores)) if scores else 0.0
            min_liveness = float(np.min(scores)) if scores else 0.0
            if avg_liveness < self.settings.liveness_threshold or min_liveness < (
                self.settings.liveness_threshold - 0.15
            ):
                return VerificationEvaluation(
                    accepted=False,
                    reason="spoof_detected",
                    similarity=None,
                    liveness_score=avg_liveness,
                    challenge_passed=True,
                    same_face_min_similarity=min_consistency,
                    poses_seen=poses_seen,
                )

        # 1:1 Cosine similarity against claimed user's enrolled templates.
        # Use the most frontal frames for matching (better pose alignment with templates).
        sorted_by_front = sorted(processed, key=lambda p: abs(p.quality.yaw_ratio))
        matching_frames = sorted_by_front[: max(1, min(3, len(sorted_by_front)))]

        best_per_frame = [
            max(self.embedder.similarity(p.embedding, tpl) for tpl in reference_templates)
            for p in matching_frames
        ]
        similarity = float(np.mean(best_per_frame))

        if similarity < self.settings.cosine_match_threshold:
            return VerificationEvaluation(
                accepted=False,
                reason="similarity_below_threshold",
                similarity=similarity,
                liveness_score=avg_liveness,
                challenge_passed=True,
                same_face_min_similarity=min_consistency,
                poses_seen=poses_seen,
            )

        return VerificationEvaluation(
            accepted=True,
            reason="verified",
            similarity=similarity,
            liveness_score=avg_liveness,
            challenge_passed=True,
            same_face_min_similarity=min_consistency,
            poses_seen=poses_seen,
        )


def build_default_pipeline(settings: Settings) -> FacePipeline:
    """Instantiate default YuNet + SFace + optional MiniFASNet pipeline."""
    from app.ml.liveness import MiniFASNetLiveness
    from app.ml.sface import SFaceEmbedder
    from app.ml.yunet import YuNetDetector

    detector = YuNetDetector(settings.yunet_path, score_threshold=settings.min_face_score)
    embedder = SFaceEmbedder(settings.sface_path)
    liveness: LivenessDetector | None = None
    if settings.liveness_enabled and settings.liveness_path.exists():
        liveness = MiniFASNetLiveness(
            settings.liveness_path,
            threshold=settings.liveness_threshold,
            crop_scale=settings.liveness_crop_scale,
            real_class_index=settings.liveness_real_class_index,
            input_scale=settings.liveness_input_scale,
        )
    return FacePipeline(detector=detector, embedder=embedder, liveness=liveness, settings=settings)
