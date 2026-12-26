"""Business logic for registration, password login, sessions, and audit trails."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi import HTTPException, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.rate_limit import EphemeralStore
from app.core.security import (
    generate_opaque_token,
    hash_password,
    hash_token,
    normalize_email,
    password_needs_rehash,
    verify_password,
)
from app.db.models import SessionRecord, User
from app.modules.auth.repository import AuthRepository
from app.modules.auth.schemas import AttemptItem, LoginRequest, RegisterRequest, UserResponse

# Precomputed Argon2 hash used to equalize timing when email does not exist.
_DUMMY_HASH = hash_password("facegate-timing-equalizer-not-a-real-password")


def set_auth_cookies(
    response: Response,
    *,
    session_token: str,
    csrf_token: str,
    settings: Settings,
) -> None:
    response.set_cookie(
        key=settings.session_cookie_name,
        value=session_token,
        max_age=settings.session_ttl_seconds,
        httponly=True,
        secure=settings.cookie_secure,
        samesite=settings.cookie_samesite,  # type: ignore[arg-type]
        domain=settings.cookie_domain,
        path="/",
    )
    response.set_cookie(
        key=settings.csrf_cookie_name,
        value=csrf_token,
        max_age=settings.session_ttl_seconds,
        httponly=False,  # double-submit cookie read by frontend JS
        secure=settings.cookie_secure,
        samesite=settings.cookie_samesite,  # type: ignore[arg-type]
        domain=settings.cookie_domain,
        path="/",
    )


def clear_auth_cookies(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=settings.session_cookie_name, path="/", domain=settings.cookie_domain
    )
    response.delete_cookie(key=settings.csrf_cookie_name, path="/", domain=settings.cookie_domain)


class AuthService:
    def __init__(self, db: AsyncSession, store: EphemeralStore, settings: Settings) -> None:
        self.db = db
        self.repo = AuthRepository(db)
        self.store = store
        self.settings = settings

    async def build_user_response(self, user: User) -> UserResponse:
        poses = await self.repo.get_enrolled_poses(user.id)
        consent = await self.repo.get_latest_active_consent(user.id)
        return UserResponse(
            id=user.id,
            email=user.email,
            display_name=user.display_name,
            role=user.role,
            has_face_enrolled=len(poses) > 0,
            enrolled_poses=poses,
            consent_version=consent.version if consent else None,
            created_at=user.created_at,
        )

    async def issue_session(
        self,
        user: User,
        *,
        auth_method: str,
        user_agent: str | None,
        ip_address: str | None,
    ) -> tuple[str, str]:
        raw_session = generate_opaque_token(32)
        csrf_token = generate_opaque_token(24)
        expires_at = datetime.now(UTC) + timedelta(seconds=self.settings.session_ttl_seconds)
        await self.repo.create_session(
            user_id=user.id,
            token_hash=hash_token(raw_session),
            auth_method=auth_method,
            expires_at=expires_at,
            user_agent=user_agent,
            ip_address=ip_address,
        )
        return raw_session, csrf_token

    async def register(
        self,
        payload: RegisterRequest,
        *,
        user_agent: str | None,
        ip_address: str,
    ) -> tuple[UserResponse, str, str]:
        if not payload.consent_accepted:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Biometric privacy consent must be accepted to create an account.",
            )

        email = normalize_email(payload.email)
        allowed, _ = await self.store.check_rate_limit(
            f"register:ip:{ip_address}",
            limit=self.settings.rate_limit_login_per_ip,
            window_seconds=self.settings.rate_limit_window_seconds,
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many registration attempts. Please try again later.",
            )

        existing = await self.repo.get_user_by_email(email)
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )

        user = await self.repo.create_user(
            email=email,
            display_name=payload.display_name.strip(),
            password_hash=hash_password(payload.password),
            role="user",
        )
        await self.repo.record_consent(user_id=user.id, version=payload.consent_version)
        await self.repo.log_audit(
            actor_id=user.id,
            action="account.registered",
            target=user.id,
            details=f"consent_version={payload.consent_version}",
            ip_address=ip_address,
        )
        session_token, csrf_token = await self.issue_session(
            user, auth_method="password", user_agent=user_agent, ip_address=ip_address
        )
        await self.db.commit()
        return await self.build_user_response(user), session_token, csrf_token

    async def login_password(
        self,
        payload: LoginRequest,
        *,
        user_agent: str | None,
        ip_address: str,
    ) -> tuple[UserResponse, str, str]:
        email = normalize_email(payload.email)

        ip_ok, _ = await self.store.check_rate_limit(
            f"login:ip:{ip_address}",
            limit=self.settings.rate_limit_login_per_ip,
            window_seconds=self.settings.rate_limit_window_seconds,
        )
        email_ok, _ = await self.store.check_rate_limit(
            f"login:email:{email}",
            limit=self.settings.rate_limit_login_per_email,
            window_seconds=self.settings.rate_limit_window_seconds,
        )
        if not ip_ok or not email_ok:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many login attempts. Please wait before trying again.",
            )

        user = await self.repo.get_user_by_email(email)
        if await self.store.is_locked(f"email:{email}"):
            await self.repo.log_attempt(
                user_id=user.id if user else None,
                method="password",
                result="lockout",
                reason="account_locked",
                ip_address=ip_address,
            )
            await self.db.commit()
            raise HTTPException(
                status_code=status.HTTP_423_LOCKED,
                detail="Account is temporarily locked due to repeated failed attempts.",
            )

        valid = verify_password(user.password_hash if user else _DUMMY_HASH, payload.password)
        if user is None or not valid or not user.is_active:
            _fails, locked = await self.store.record_failure(
                f"email:{email}",
                threshold=self.settings.lockout_failure_threshold,
                window_seconds=self.settings.rate_limit_window_seconds,
                lockout_seconds=self.settings.lockout_duration_seconds,
            )
            await self.repo.log_attempt(
                user_id=user.id if user else None,
                method="password",
                result="lockout" if locked else "failure",
                reason="invalid_credentials",
                ip_address=ip_address,
            )
            await self.db.commit()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password.",
            )

        if password_needs_rehash(user.password_hash):
            user.password_hash = hash_password(payload.password)

        await self.store.clear_failures(f"email:{email}")
        await self.repo.log_attempt(
            user_id=user.id,
            method="password",
            result="success",
            reason="password_verified",
            ip_address=ip_address,
        )
        await self.repo.log_audit(
            actor_id=user.id,
            action="auth.password_login",
            target=user.id,
            ip_address=ip_address,
        )
        session_token, csrf_token = await self.issue_session(
            user, auth_method="password", user_agent=user_agent, ip_address=ip_address
        )
        await self.db.commit()
        return await self.build_user_response(user), session_token, csrf_token

    async def logout(self, session_record: SessionRecord, user: User, *, ip_address: str) -> None:
        await self.repo.revoke_session(session_record)
        await self.repo.log_audit(
            actor_id=user.id, action="auth.logout", target=user.id, ip_address=ip_address
        )
        await self.db.commit()

    async def list_my_attempts(self, user: User, limit: int = 50) -> list[AttemptItem]:
        rows = await self.repo.list_user_attempts(user.id, limit=min(max(limit, 1), 100))
        return [
            AttemptItem(
                id=r.id,
                method=r.method,
                result=r.result,
                reason=r.reason,
                similarity=round(r.similarity, 4) if r.similarity is not None else None,
                liveness_score=round(r.liveness_score, 4) if r.liveness_score is not None else None,
                latency_ms=round(r.latency_ms, 2) if r.latency_ms is not None else None,
                ip_address=r.ip_address,
                created_at=r.created_at,
            )
            for r in rows
        ]
