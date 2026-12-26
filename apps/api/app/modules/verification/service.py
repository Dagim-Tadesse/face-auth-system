"""Face verification service: non-enumerating challenges, ordered checks, sessions."""

from __future__ import annotations

import secrets
import time

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_template_encryption_key
from app.core.rate_limit import EphemeralStore
from app.core.security import decrypt_embedding, generate_opaque_token, normalize_email
from app.ml.pipeline import FacePipeline, FrameDecodeError, decode_image_bytes
from app.modules.auth.repository import AuthRepository
from app.modules.auth.service import AuthService
from app.modules.enrollment.repository import EnrollmentRepository
from app.modules.verification.schemas import ChallengeRequest, ChallengeResponse, VerifyResponse

_CHALLENGES: tuple[tuple[str, str], ...] = (
    ("turn_left", "Look straight at the camera, then slowly turn your head to the left."),
    ("turn_right", "Look straight at the camera, then slowly turn your head to the right."),
)


class VerificationService:
    def __init__(
        self,
        db: AsyncSession,
        store: EphemeralStore,
        pipeline: FacePipeline,
        settings: Settings,
    ) -> None:
        self.db = db
        self.store = store
        self.pipeline = pipeline
        self.settings = settings
        self.auth_repo = AuthRepository(db)
        self.enroll_repo = EnrollmentRepository(db)
        self.auth_service = AuthService(db, store, settings)

    async def create_challenge(
        self, payload: ChallengeRequest, *, ip_address: str
    ) -> ChallengeResponse:
        """Issue a one-time random head-turn challenge.

        Response shape is identical whether or not the email exists or has enrolled templates
        to prevent account enumeration.
        """
        email = normalize_email(payload.email)
        ip_ok, _ = await self.store.check_rate_limit(
            f"face_ch:ip:{ip_address}",
            limit=self.settings.rate_limit_face_per_ip,
            window_seconds=self.settings.rate_limit_window_seconds,
        )
        email_ok, _ = await self.store.check_rate_limit(
            f"face_ch:email:{email}",
            limit=self.settings.rate_limit_face_per_email,
            window_seconds=self.settings.rate_limit_window_seconds,
        )
        if not ip_ok or not email_ok:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many verification requests. Please wait before trying again.",
            )

        challenge_id = generate_opaque_token(24)
        instruction, instruction_text = secrets.choice(_CHALLENGES)

        await self.store.set_json(
            f"ch:{challenge_id}",
            {"email": email, "instruction": instruction, "ip": ip_address},
            ttl_seconds=self.settings.challenge_ttl_seconds,
        )

        return ChallengeResponse(
            challenge_id=challenge_id,
            instruction=instruction,
            instruction_text=instruction_text,
            expires_in_seconds=self.settings.challenge_ttl_seconds,
            min_frames=self.settings.min_verify_frames,
            max_frames=self.settings.max_verify_frames,
        )

    async def verify_frames(
        self,
        *,
        challenge_id: str,
        raw_frames: list[tuple[str, bytes]],
        user_agent: str | None,
        ip_address: str,
    ) -> tuple[VerifyResponse, str | None, str | None]:
        t0 = time.perf_counter()

        challenge = await self.store.pop_json(f"ch:{challenge_id}")
        if challenge is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Challenge expired, invalid, or already used.",
            )

        email = str(challenge["email"])
        instruction = str(challenge["instruction"])

        if await self.store.is_locked(f"email:{email}"):
            user = await self.auth_repo.get_user_by_email(email)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            await self.auth_repo.log_attempt(
                user_id=user.id if user else None,
                method="face",
                result="lockout",
                reason="account_locked",
                latency_ms=latency_ms,
                ip_address=ip_address,
            )
            await self.db.commit()
            raise HTTPException(
                status_code=status.HTTP_423_LOCKED,
                detail="Account is temporarily locked due to repeated failed attempts.",
            )

        if len(raw_frames) < self.settings.min_verify_frames:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"At least {self.settings.min_verify_frames} frames are required.",
            )
        if len(raw_frames) > self.settings.max_verify_frames:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"At most {self.settings.max_verify_frames} frames are allowed.",
            )

        frames_bgr = []
        for content_type, data in raw_frames:
            if content_type not in self.settings.allowed_upload_types:
                raise HTTPException(
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail="Unsupported image format. Use JPEG, PNG, or WebP.",
                )
            try:
                frames_bgr.append(
                    decode_image_bytes(
                        data,
                        max_bytes=self.settings.max_upload_bytes,
                        max_pixels=self.settings.max_image_pixels,
                    )
                )
            except FrameDecodeError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid frame upload: {exc}",
                ) from exc

        user = await self.auth_repo.get_user_by_email(email)
        templates_raw = (
            await self.enroll_repo.get_templates_for_user(
                user.id, model_version=self.pipeline.model_version
            )
            if user is not None and user.is_active
            else []
        )

        # Decrypt only the claimed user's templates (1:1 verification)
        decrypted_templates = []
        if user is not None and templates_raw:
            key = get_template_encryption_key(self.settings)
            for tpl in templates_raw:
                decrypted_templates.append(
                    decrypt_embedding(
                        tpl.encrypted_embedding,
                        key=key,
                        user_id=user.id,
                        model_version=tpl.model_version,
                        pose=tpl.pose,
                    )
                )

        evaluation = self.pipeline.evaluate_verification(
            frames_bgr,
            decrypted_templates,
            expected_challenge=instruction,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if not evaluation.accepted or user is None:
            _fails, locked = await self.store.record_failure(
                f"email:{email}",
                threshold=self.settings.lockout_failure_threshold,
                window_seconds=self.settings.rate_limit_window_seconds,
                lockout_seconds=self.settings.lockout_duration_seconds,
            )
            if evaluation.reason == "spoof_detected":
                attempt_result = "spoof"
            elif locked:
                attempt_result = "lockout"
            else:
                attempt_result = "failure"

            # Return a neutral reason when user/enrollment doesn't exist to reduce enumeration
            public_reason = (
                "verification_failed"
                if evaluation.reason in {"no_enrolled_templates", "similarity_below_threshold"}
                else evaluation.reason
            )
            await self.auth_repo.log_attempt(
                user_id=user.id if user else None,
                method="face",
                result=attempt_result,
                reason=evaluation.reason,
                similarity=evaluation.similarity,
                liveness_score=evaluation.liveness_score,
                latency_ms=latency_ms,
                ip_address=ip_address,
            )
            if attempt_result in {"spoof", "lockout"}:
                await self.auth_repo.log_audit(
                    actor_id=user.id if user else None,
                    action=f"face.{attempt_result}",
                    target=user.id if user else None,
                    details=f"reason={evaluation.reason}",
                    ip_address=ip_address,
                )
            await self.db.commit()
            return (
                VerifyResponse(
                    verified=False,
                    reason=public_reason,
                    similarity=None,
                    liveness_score=(
                        round(evaluation.liveness_score, 4)
                        if evaluation.liveness_score is not None
                        else None
                    ),
                    latency_ms=round(latency_ms, 2),
                ),
                None,
                None,
            )

        await self.store.clear_failures(f"email:{email}")
        await self.auth_repo.log_attempt(
            user_id=user.id,
            method="face",
            result="success",
            reason="verified",
            similarity=evaluation.similarity,
            liveness_score=evaluation.liveness_score,
            latency_ms=latency_ms,
            ip_address=ip_address,
        )
        await self.auth_repo.log_audit(
            actor_id=user.id,
            action="auth.face_login",
            target=user.id,
            details="verified=true",
            ip_address=ip_address,
        )
        session_token, csrf_token = await self.auth_service.issue_session(
            user, auth_method="face", user_agent=user_agent, ip_address=ip_address
        )
        await self.db.commit()
        user_resp = await self.auth_service.build_user_response(user)
        return (
            VerifyResponse(
                verified=True,
                reason="verified",
                similarity=round(evaluation.similarity, 4)
                if evaluation.similarity is not None
                else None,
                liveness_score=(
                    round(evaluation.liveness_score, 4)
                    if evaluation.liveness_score is not None
                    else None
                ),
                latency_ms=round(latency_ms, 2),
                user=user_resp,
                csrf_token=csrf_token,
            ),
            session_token,
            csrf_token,
        )
