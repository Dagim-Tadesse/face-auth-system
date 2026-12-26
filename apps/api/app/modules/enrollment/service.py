"""Enrollment service: validate frames, encrypt embeddings, replace/delete templates."""

from __future__ import annotations

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_template_encryption_key
from app.core.security import encrypt_embedding
from app.db.models import User
from app.ml.pipeline import FacePipeline, FrameDecodeError, ProcessedFrame, decode_image_bytes
from app.modules.auth.repository import AuthRepository
from app.modules.enrollment.repository import EnrollmentRepository
from app.modules.enrollment.schemas import (
    DeleteEnrollmentResponse,
    EnrollmentResponse,
    FrameQualityFeedback,
)


class EnrollmentService:
    def __init__(self, db: AsyncSession, pipeline: FacePipeline, settings: Settings) -> None:
        self.db = db
        self.repo = EnrollmentRepository(db)
        self.audit_repo = AuthRepository(db)
        self.pipeline = pipeline
        self.settings = settings

    async def enroll(
        self,
        user: User,
        raw_frames: list[tuple[str, bytes]],
        *,
        ip_address: str,
    ) -> EnrollmentResponse:
        if len(raw_frames) < 2:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please submit at least 2 clear face frames to enroll.",
            )
        if len(raw_frames) > self.settings.max_enrollment_frames:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Maximum {self.settings.max_enrollment_frames} enrollment frames allowed.",
            )

        feedback: list[FrameQualityFeedback] = []
        accepted: list[tuple[str, ProcessedFrame]] = []
        embeddings = []

        for idx, (content_type, data) in enumerate(raw_frames):
            if content_type not in self.settings.allowed_upload_types:
                feedback.append(
                    FrameQualityFeedback(
                        index=idx, ok=False, pose=None, reason="unsupported_media_type"
                    )
                )
                continue
            try:
                bgr = decode_image_bytes(
                    data,
                    max_bytes=self.settings.max_upload_bytes,
                    max_pixels=self.settings.max_image_pixels,
                )
            except FrameDecodeError as exc:
                feedback.append(
                    FrameQualityFeedback(index=idx, ok=False, pose=None, reason=str(exc))
                )
                continue

            item, err, quality, _liveness = self.pipeline.process_single_frame(
                bgr, check_liveness=False, require_quality=True
            )
            if err or item is None:
                feedback.append(
                    FrameQualityFeedback(
                        index=idx,
                        ok=False,
                        pose=quality.estimated_pose if quality else None,
                        reason=err or "low_quality",
                        sharpness=round(quality.sharpness, 2) if quality else None,
                        brightness=round(quality.brightness, 2) if quality else None,
                        contrast=round(quality.contrast, 2) if quality else None,
                        face_area_ratio=round(quality.face_area_ratio, 4) if quality else None,
                    )
                )
                continue

            feedback.append(
                FrameQualityFeedback(
                    index=idx,
                    ok=True,
                    pose=item.quality.estimated_pose,
                    reason=None,
                    sharpness=round(item.quality.sharpness, 2),
                    brightness=round(item.quality.brightness, 2),
                    contrast=round(item.quality.contrast, 2),
                    face_area_ratio=round(item.quality.face_area_ratio, 4),
                )
            )
            accepted.append((item.quality.estimated_pose, item))
            embeddings.append(item.embedding)

        if len(accepted) < 2:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "message": "Not enough usable frames passed quality checks.",
                    "frames": [f.model_dump() for f in feedback],
                },
            )

        # Ensure all enrolled frames belong to the same person
        ref_emb = embeddings[0]
        for emb in embeddings[1:]:
            if (
                self.pipeline.embedder.similarity(ref_emb, emb)
                < self.settings.same_face_consistency_threshold
            ):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail={
                        "message": "Enrollment frames appear to contain different faces.",
                        "frames": [f.model_dump() for f in feedback],
                    },
                )

        # Replace existing templates atomically inside this transaction
        key = get_template_encryption_key(self.settings)
        await self.repo.delete_templates_for_user(user.id)

        poses_saved: list[str] = []
        for pose, accepted_item in accepted:
            encrypted = encrypt_embedding(
                accepted_item.embedding,
                key=key,
                user_id=user.id,
                model_version=self.pipeline.model_version,
                pose=pose,
            )
            await self.repo.add_template(
                user_id=user.id,
                encrypted_embedding=encrypted,
                model_version=self.pipeline.model_version,
                pose=pose,
            )
            poses_saved.append(pose)

        await self.audit_repo.log_audit(
            actor_id=user.id,
            action="enrollment.updated",
            target=user.id,
            details=f"templates={len(poses_saved)} model={self.pipeline.model_version}",
            ip_address=ip_address,
        )
        await self.db.commit()

        return EnrollmentResponse(
            enrolled_count=len(poses_saved),
            model_version=self.pipeline.model_version,
            poses=poses_saved,
            frames=feedback,
        )

    async def delete_face_data(self, user: User, *, ip_address: str) -> DeleteEnrollmentResponse:
        deleted = await self.repo.delete_templates_for_user(user.id)
        await self.audit_repo.log_audit(
            actor_id=user.id,
            action="enrollment.deleted",
            target=user.id,
            details=f"deleted_templates={deleted}",
            ip_address=ip_address,
        )
        await self.db.commit()
        return DeleteEnrollmentResponse(deleted_templates=deleted, status="deleted")
