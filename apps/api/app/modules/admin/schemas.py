"""Admin metrics, audit events, and public anonymized benchmark schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class AdminUserSummary(BaseModel):
    id: str
    email: str
    display_name: str
    role: str
    is_active: bool
    has_face_enrolled: bool
    template_count: int
    created_at: datetime


class AdminAttemptSummary(BaseModel):
    id: str
    user_id: str | None
    method: str
    result: str
    reason: str
    similarity: float | None
    liveness_score: float | None
    latency_ms: float | None
    ip_address: str | None
    created_at: datetime


class AuditEventItem(BaseModel):
    id: str
    actor_id: str | None
    action: str
    target: str | None
    details: str | None
    ip_address: str | None
    created_at: datetime


class AdminMetricsResponse(BaseModel):
    total_users: int
    enrolled_users: int
    total_attempts: int
    successful_attempts: int
    failed_attempts: int
    spoof_rejections: int
    lockouts: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    recent_attempts: list[AdminAttemptSummary]
    recent_audit_events: list[AuditEventItem]
    users: list[AdminUserSummary]
