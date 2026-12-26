"""Database repository for users, consents, sessions, attempts, and audit events."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AuditEvent, AuthAttempt, Consent, FaceTemplate, SessionRecord, User


class AuthRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def get_user_by_email(self, email: str) -> User | None:
        stmt = select(User).where(User.email == email)
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def get_user_by_id(self, user_id: str) -> User | None:
        stmt = select(User).where(User.id == user_id)
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def create_user(
        self,
        *,
        email: str,
        display_name: str,
        password_hash: str,
        role: str = "user",
    ) -> User:
        user = User(email=email, display_name=display_name, password_hash=password_hash, role=role)
        self.db.add(user)
        await self.db.flush()
        return user

    async def record_consent(self, *, user_id: str, version: str) -> Consent:
        consent = Consent(user_id=user_id, version=version)
        self.db.add(consent)
        await self.db.flush()
        return consent

    async def get_latest_active_consent(self, user_id: str) -> Consent | None:
        stmt = (
            select(Consent)
            .where(Consent.user_id == user_id, Consent.revoked_at.is_(None))
            .order_by(desc(Consent.granted_at))
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def get_enrolled_poses(self, user_id: str) -> list[str]:
        stmt = select(FaceTemplate.pose).where(FaceTemplate.user_id == user_id)
        rows = (await self.db.execute(stmt)).scalars().all()
        return sorted(set(rows))

    async def create_session(
        self,
        *,
        user_id: str,
        token_hash: str,
        auth_method: str,
        expires_at: datetime,
        user_agent: str | None,
        ip_address: str | None,
    ) -> SessionRecord:
        record = SessionRecord(
            user_id=user_id,
            token_hash=token_hash,
            auth_method=auth_method,
            authenticated_at=datetime.now(UTC),
            expires_at=expires_at,
            user_agent=(user_agent or "")[:255] or None,
            ip_address=(ip_address or "")[:64] or None,
        )
        self.db.add(record)
        await self.db.flush()
        return record

    async def revoke_session(self, session_record: SessionRecord) -> None:
        session_record.revoked_at = datetime.now(UTC)
        await self.db.flush()

    async def log_attempt(
        self,
        *,
        user_id: str | None,
        method: str,
        result: str,
        reason: str,
        similarity: float | None = None,
        liveness_score: float | None = None,
        latency_ms: float | None = None,
        ip_address: str | None = None,
    ) -> AuthAttempt:
        attempt = AuthAttempt(
            user_id=user_id,
            method=method,
            result=result,
            reason=reason,
            similarity=similarity,
            liveness_score=liveness_score,
            latency_ms=latency_ms,
            ip_address=ip_address,
        )
        self.db.add(attempt)
        await self.db.flush()
        return attempt

    async def log_audit(
        self,
        *,
        actor_id: str | None,
        action: str,
        target: str | None = None,
        details: str | None = None,
        ip_address: str | None = None,
    ) -> AuditEvent:
        event = AuditEvent(
            actor_id=actor_id,
            action=action,
            target=target,
            details=details,
            ip_address=ip_address,
        )
        self.db.add(event)
        await self.db.flush()
        return event

    async def list_user_attempts(self, user_id: str, limit: int = 50) -> list[AuthAttempt]:
        stmt = (
            select(AuthAttempt)
            .where(AuthAttempt.user_id == user_id)
            .order_by(desc(AuthAttempt.created_at))
            .limit(limit)
        )
        return list((await self.db.execute(stmt)).scalars().all())
