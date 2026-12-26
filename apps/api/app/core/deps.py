"""Shared FastAPI dependencies: session auth, CSRF protection, roles, recent auth, ML pipeline."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.rate_limit import EphemeralStore
from app.core.security import hash_token, verify_csrf_token
from app.db.models import SessionRecord, User
from app.db.session import get_db
from app.ml.pipeline import FacePipeline


def get_store(request: Request) -> EphemeralStore:
    return request.app.state.store  # type: ignore[no-any-return]


def get_pipeline(request: Request) -> FacePipeline:
    pipeline: FacePipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Face ML pipeline is not initialized. Download ONNX models first.",
        )
    return pipeline


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()[:64]
    if request.client:
        return str(request.client.host)[:64]
    return "unknown"


def require_csrf(request: Request, settings: Settings = Depends(get_settings)) -> None:
    """Enforce double-submit CSRF token check for cookie-authenticated unsafe requests."""
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return
    cookie_token = request.cookies.get(settings.csrf_cookie_name)
    header_token = request.headers.get(settings.csrf_header_name)
    if not verify_csrf_token(cookie_token, header_token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing CSRF token.",
        )


def _ensure_aware(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


async def get_current_session_and_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> tuple[SessionRecord, User]:
    raw_token = request.cookies.get(settings.session_cookie_name)
    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required."
        )

    token_digest = hash_token(raw_token)
    stmt = (
        select(SessionRecord, User)
        .join(User, User.id == SessionRecord.user_id)
        .where(SessionRecord.token_hash == token_digest)
    )
    row = (await db.execute(stmt)).first()
    if row is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid session.")

    sess, user = row
    now = datetime.now(UTC)
    if sess.revoked_at is not None or _ensure_aware(sess.expires_at) <= now or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Session expired or revoked."
        )
    return sess, user


async def get_current_user(
    ctx: tuple[SessionRecord, User] = Depends(get_current_session_and_user),
) -> User:
    return ctx[1]


async def require_recent_auth(
    ctx: tuple[SessionRecord, User] = Depends(get_current_session_and_user),
    settings: Settings = Depends(get_settings),
) -> User:
    """Require authentication within the re-auth window for sensitive biometric changes."""
    sess, user = ctx
    cutoff = datetime.now(UTC) - timedelta(seconds=settings.recent_auth_window_seconds)
    if _ensure_aware(sess.authenticated_at) < cutoff:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Recent authentication required before modifying biometric data.",
        )
    return user


async def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required.")
    return user
