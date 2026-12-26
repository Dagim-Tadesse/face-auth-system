"""Face verification HTTP routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, Request, Response, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.deps import get_client_ip, get_pipeline, get_store
from app.core.rate_limit import EphemeralStore
from app.db.session import get_db
from app.ml.pipeline import FacePipeline
from app.modules.auth.service import set_auth_cookies
from app.modules.verification.schemas import ChallengeRequest, ChallengeResponse, VerifyResponse
from app.modules.verification.service import VerificationService

router = APIRouter(tags=["verification"])


@router.post("/face/challenge", response_model=ChallengeResponse)
async def create_face_challenge(
    payload: ChallengeRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    store: EphemeralStore = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> ChallengeResponse:
    # Challenge issuance does not depend on ML inference; pass a placeholder-free call
    service = VerificationService(db, store, None, settings)  # type: ignore[arg-type]
    return await service.create_challenge(payload, ip_address=get_client_ip(request))


@router.post("/face/verify", response_model=VerifyResponse)
async def verify_face(
    request: Request,
    response: Response,
    challenge_id: str = Form(..., min_length=8, max_length=128),
    frames: list[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
    store: EphemeralStore = Depends(get_store),
    pipeline: FacePipeline = Depends(get_pipeline),
    settings: Settings = Depends(get_settings),
) -> VerifyResponse:
    raw_frames: list[tuple[str, bytes]] = []
    for upload in frames:
        data = await upload.read(settings.max_upload_bytes + 1)
        raw_frames.append((upload.content_type or "", data))

    service = VerificationService(db, store, pipeline, settings)
    result, session_token, csrf_token = await service.verify_frames(
        challenge_id=challenge_id,
        raw_frames=raw_frames,
        user_agent=request.headers.get("user-agent"),
        ip_address=get_client_ip(request),
    )
    if result.verified and session_token and csrf_token:
        set_auth_cookies(
            response, session_token=session_token, csrf_token=csrf_token, settings=settings
        )
    else:
        response.status_code = status.HTTP_401_UNAUTHORIZED
    return result
