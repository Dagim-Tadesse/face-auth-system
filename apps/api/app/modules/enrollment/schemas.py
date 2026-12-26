"""Schemas for face enrollment."""

from __future__ import annotations

from pydantic import BaseModel


class FrameQualityFeedback(BaseModel):
    index: int
    ok: bool
    pose: str | None
    reason: str | None
    sharpness: float | None = None
    brightness: float | None = None
    contrast: float | None = None
    face_area_ratio: float | None = None


class EnrollmentResponse(BaseModel):
    enrolled_count: int
    model_version: str
    poses: list[str]
    frames: list[FrameQualityFeedback]


class DeleteEnrollmentResponse(BaseModel):
    deleted_templates: int
    status: str
