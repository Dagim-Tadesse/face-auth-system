"""Image quality checks and geometric head-pose estimation from 5 landmarks."""

from __future__ import annotations

import cv2
import numpy as np

from app.ml import DetectedFace, PoseLabel, QualityResult


def estimate_yaw_ratio(face: DetectedFace) -> float:
    """Estimate normalized horizontal head yaw from YuNet 5 landmarks.

    Landmarks order: [right_eye, left_eye, nose_tip, right_mouth, left_mouth] (image space).
    Returns ~0.0 when facing straight ahead.
    Turning the user's head to the viewer's left/right shifts the nose relative to the eye midpoint.
    """
    right_eye = face.landmarks[0]
    left_eye = face.landmarks[1]
    nose = face.landmarks[2]

    eye_mid_x = float(right_eye[0] + left_eye[0]) / 2.0
    inter_eye = max(float(abs(left_eye[0] - right_eye[0])), 1.0)
    return float((nose[0] - eye_mid_x) / inter_eye)


def classify_pose(yaw_ratio: float, *, yaw_threshold: float = 0.18) -> PoseLabel:
    if yaw_ratio >= yaw_threshold:
        return "right"
    if yaw_ratio <= -yaw_threshold:
        return "left"
    return "front"


def assess_face_quality(
    image_bgr: np.ndarray,
    face: DetectedFace,
    *,
    min_score: float = 0.75,
    min_area_ratio: float = 0.04,
    min_sharpness: float = 20.0,
    min_brightness: float = 40.0,
    max_brightness: float = 220.0,
    min_contrast: float = 18.0,
    yaw_threshold: float = 0.18,
) -> QualityResult:
    h, w = image_bgr.shape[:2]
    x, y, bw, bh = face.bbox
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(w, int(x + bw)), min(h, int(y + bh))

    crop = image_bgr[y1:y2, x1:x2]
    reasons: list[str] = []

    if face.score < min_score:
        reasons.append("low_detection_confidence")

    area_ratio = float(max(0, x2 - x1) * max(0, y2 - y1)) / float(max(1, w * h))
    if area_ratio < min_area_ratio:
        reasons.append("face_too_small")

    if crop.size == 0 or crop.shape[0] < 24 or crop.shape[1] < 24:
        return QualityResult(
            ok=False,
            reasons=("invalid_face_crop",),
            sharpness=0.0,
            brightness=0.0,
            contrast=0.0,
            face_area_ratio=area_ratio,
            estimated_pose="front",
            yaw_ratio=0.0,
        )

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    if sharpness < min_sharpness:
        reasons.append("too_blurry")
    if brightness < min_brightness:
        reasons.append("too_dark")
    elif brightness > max_brightness:
        reasons.append("too_bright")
    if contrast < min_contrast:
        reasons.append("low_contrast")

    # Check face isn't severely clipped at frame borders
    if x < -0.1 * bw or y < -0.1 * bh or (x + bw) > w + 0.1 * bw or (y + bh) > h + 0.1 * bh:
        reasons.append("face_out_of_frame")

    yaw_ratio = estimate_yaw_ratio(face)
    pose = classify_pose(yaw_ratio, yaw_threshold=yaw_threshold)

    return QualityResult(
        ok=len(reasons) == 0,
        reasons=tuple(reasons),
        sharpness=sharpness,
        brightness=brightness,
        contrast=contrast,
        face_area_ratio=area_ratio,
        estimated_pose=pose,
        yaw_ratio=yaw_ratio,
    )
