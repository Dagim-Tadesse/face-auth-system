"""Schemas for face verification challenge & frame submission."""

from __future__ import annotations

from pydantic import BaseModel, EmailStr

from app.modules.auth.schemas import UserResponse


class ChallengeRequest(BaseModel):
    email: EmailStr


class ChallengeResponse(BaseModel):
    challenge_id: str
    instruction: str  # turn_left | turn_right
    instruction_text: str
    expires_in_seconds: int
    min_frames: int
    max_frames: int


class VerifyResponse(BaseModel):
    verified: bool
    reason: str
    similarity: float | None = None
    liveness_score: float | None = None
    latency_ms: float
    user: UserResponse | None = None
    csrf_token: str | None = None
