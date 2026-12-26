"""Admin HTTP routes and read-only benchmark endpoint."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.deps import require_admin
from app.db.models import AuditEvent, AuthAttempt, FaceTemplate, User
from app.db.session import get_db
from app.modules.admin.schemas import (
    AdminAttemptSummary,
    AdminMetricsResponse,
    AdminUserSummary,
    AuditEventItem,
)

router = APIRouter(tags=["admin"])

_PUBLIC_BENCHMARK_PATH = (
    Path(__file__).resolve().parents[5] / "ml" / "evaluation" / "reports" / "public_benchmark.json"
)


@router.get("/admin/metrics", response_model=AdminMetricsResponse)
async def get_admin_metrics(
    _admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> AdminMetricsResponse:
    total_users = int((await db.execute(select(func.count(User.id)))).scalar_one())
    enrolled_users = int(
        (await db.execute(select(func.count(func.distinct(FaceTemplate.user_id))))).scalar_one()
    )

    counts_rows = (
        await db.execute(
            select(AuthAttempt.result, func.count(AuthAttempt.id)).group_by(AuthAttempt.result)
        )
    ).all()
    counts = {str(res): int(cnt) for res, cnt in counts_rows}
    total_attempts = sum(counts.values())

    latencies = [
        float(v)
        for v in (
            await db.execute(
                select(AuthAttempt.latency_ms)
                .where(AuthAttempt.latency_ms.is_not(None))
                .order_by(desc(AuthAttempt.created_at))
                .limit(500)
            )
        )
        .scalars()
        .all()
        if v is not None
    ]
    p50 = round(float(np.percentile(latencies, 50)), 2) if latencies else None
    p95 = round(float(np.percentile(latencies, 95)), 2) if latencies else None

    recent_attempts_rows = (
        (await db.execute(select(AuthAttempt).order_by(desc(AuthAttempt.created_at)).limit(40)))
        .scalars()
        .all()
    )
    recent_audit_rows = (
        (await db.execute(select(AuditEvent).order_by(desc(AuditEvent.created_at)).limit(40)))
        .scalars()
        .all()
    )

    tpl_counts_rows = (
        await db.execute(
            select(FaceTemplate.user_id, func.count(FaceTemplate.id)).group_by(FaceTemplate.user_id)
        )
    ).all()
    tpl_counts = {str(uid): int(cnt) for uid, cnt in tpl_counts_rows}
    users_rows = (
        (await db.execute(select(User).order_by(desc(User.created_at)).limit(100))).scalars().all()
    )

    return AdminMetricsResponse(
        total_users=total_users,
        enrolled_users=enrolled_users,
        total_attempts=total_attempts,
        successful_attempts=counts.get("success", 0),
        failed_attempts=counts.get("failure", 0),
        spoof_rejections=counts.get("spoof", 0),
        lockouts=counts.get("lockout", 0),
        latency_p50_ms=p50,
        latency_p95_ms=p95,
        recent_attempts=[
            AdminAttemptSummary(
                id=a.id,
                user_id=a.user_id,
                method=a.method,
                result=a.result,
                reason=a.reason,
                similarity=round(a.similarity, 4) if a.similarity is not None else None,
                liveness_score=round(a.liveness_score, 4) if a.liveness_score is not None else None,
                latency_ms=round(a.latency_ms, 2) if a.latency_ms is not None else None,
                ip_address=a.ip_address,
                created_at=a.created_at,
            )
            for a in recent_attempts_rows
        ],
        recent_audit_events=[
            AuditEventItem(
                id=e.id,
                actor_id=e.actor_id,
                action=e.action,
                target=e.target,
                details=e.details,
                ip_address=e.ip_address,
                created_at=e.created_at,
            )
            for e in recent_audit_rows
        ],
        users=[
            AdminUserSummary(
                id=u.id,
                email=u.email,
                display_name=u.display_name,
                role=u.role,
                is_active=u.is_active,
                has_face_enrolled=tpl_counts.get(u.id, 0) > 0,
                template_count=tpl_counts.get(u.id, 0),
                created_at=u.created_at,
            )
            for u in users_rows
        ],
    )


@router.get("/metrics/benchmark")
async def get_public_benchmark() -> dict:
    """Return anonymized aggregate FAR/FRR evaluation metrics for the Threshold Lab UI."""
    if not _PUBLIC_BENCHMARK_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No published benchmark report found.",
        )
    return json.loads(_PUBLIC_BENCHMARK_PATH.read_text(encoding="utf-8"))  # type: ignore[no-any-return]
