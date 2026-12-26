"""Auth HTTP routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.deps import (
    get_client_ip,
    get_current_session_and_user,
    get_current_user,
    get_store,
    require_csrf,
)
from app.core.rate_limit import EphemeralStore
from app.db.models import SessionRecord, User
from app.db.session import get_db
from app.modules.auth.schemas import (
    AttemptItem,
    AuthResponse,
    LoginRequest,
    RegisterRequest,
    UserResponse,
)
from app.modules.auth.service import AuthService, clear_auth_cookies, set_auth_cookies

router = APIRouter(tags=["auth"])


@router.post("/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
    store: EphemeralStore = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> AuthResponse:
    service = AuthService(db, store, settings)
    user, session_token, csrf_token = await service.register(
        payload,
        user_agent=request.headers.get("user-agent"),
        ip_address=get_client_ip(request),
    )
    set_auth_cookies(
        response, session_token=session_token, csrf_token=csrf_token, settings=settings
    )
    return AuthResponse(user=user, csrf_token=csrf_token)


@router.post("/auth/login", response_model=AuthResponse)
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
    store: EphemeralStore = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> AuthResponse:
    service = AuthService(db, store, settings)
    user, session_token, csrf_token = await service.login_password(
        payload,
        user_agent=request.headers.get("user-agent"),
        ip_address=get_client_ip(request),
    )
    set_auth_cookies(
        response, session_token=session_token, csrf_token=csrf_token, settings=settings
    )
    return AuthResponse(user=user, csrf_token=csrf_token)


@router.post(
    "/auth/logout", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(require_csrf)]
)
async def logout(
    request: Request,
    response: Response,
    ctx: tuple[SessionRecord, User] = Depends(get_current_session_and_user),
    db: AsyncSession = Depends(get_db),
    store: EphemeralStore = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> None:
    session_record, user = ctx
    service = AuthService(db, store, settings)
    await service.logout(session_record, user, ip_address=get_client_ip(request))
    clear_auth_cookies(response, settings)


@router.get("/me", response_model=UserResponse)
async def get_me(
    request: Request,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    store: EphemeralStore = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> UserResponse:
    service = AuthService(db, store, settings)
    return await service.build_user_response(user)


@router.get("/me/attempts", response_model=list[AttemptItem])
async def get_my_attempts(
    limit: int = 50,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    store: EphemeralStore = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> list[AttemptItem]:
    service = AuthService(db, store, settings)
    return await service.list_my_attempts(user, limit=limit)
