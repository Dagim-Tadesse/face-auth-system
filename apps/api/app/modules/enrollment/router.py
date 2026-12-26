"""Enrollment HTTP routes (protected by session, recent auth, and CSRF)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Request, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.deps import get_client_ip, get_pipeline, require_csrf, require_recent_auth
from app.db.models import User
from app.db.session import get_db
from app.ml.pipeline import FacePipeline
from app.modules.enrollment.schemas import DeleteEnrollmentResponse, EnrollmentResponse
from app.modules.enrollment.service import EnrollmentService

router = APIRouter(tags=["enrollment"])


@router.post(
    "/enrollment",
    response_model=EnrollmentResponse,
    dependencies=[Depends(require_csrf)],
)
async def enroll_face(
    request: Request,
    frames: list[UploadFile] = File(...),
    user: User = Depends(require_recent_auth),
    db: AsyncSession = Depends(get_db),
    pipeline: FacePipeline = Depends(get_pipeline),
    settings: Settings = Depends(get_settings),
) -> EnrollmentResponse:
    raw_frames: list[tuple[str, bytes]] = []
    for upload in frames:
        data = await upload.read(settings.max_upload_bytes + 1)
        raw_frames.append((upload.content_type or "", data))

    service = EnrollmentService(db, pipeline, settings)
    return await service.enroll(user, raw_frames, ip_address=get_client_ip(request))


@router.delete(
    "/enrollment",
    response_model=DeleteEnrollmentResponse,
    dependencies=[Depends(require_csrf)],
)
async def delete_enrollment(
    request: Request,
    user: User = Depends(require_recent_auth),
    db: AsyncSession = Depends(get_db),
    pipeline: FacePipeline = Depends(get_pipeline),
    settings: Settings = Depends(get_settings),
) -> DeleteEnrollmentResponse:
    service = EnrollmentService(db, pipeline, settings)
    return await service.delete_face_data(user, ip_address=get_client_ip(request))
