"""Pydantic schemas for authentication and user profile."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, EmailStr, Field


class RegisterRequest(BaseModel):
    email: EmailStr
    display_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=10, max_length=128)
    consent_accepted: bool = Field(description="Must be true to record biometric consent.")
    consent_version: str = Field(default="1.0", max_length=32)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class UserResponse(BaseModel):
    id: str
    email: str
    display_name: str
    role: str
    has_face_enrolled: bool
    enrolled_poses: list[str]
    consent_version: str | None
    created_at: datetime


class AuthResponse(BaseModel):
    user: UserResponse
    csrf_token: str


class AttemptItem(BaseModel):
    id: str
    method: str
    result: str
    reason: str
    similarity: float | None
    liveness_score: float | None
    latency_ms: float | None
    ip_address: str | None
    created_at: datetime
