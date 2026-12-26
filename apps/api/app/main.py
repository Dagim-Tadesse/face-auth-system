"""FastAPI application entrypoint for FaceGate."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.core.rate_limit import EphemeralStore
from app.core.security import hash_password, normalize_email
from app.db.models import User
from app.db.session import SessionLocal, init_db
from app.ml.pipeline import FacePipeline, build_default_pipeline
from app.modules.admin.router import router as admin_router
from app.modules.auth.router import router as auth_router
from app.modules.enrollment.router import router as enrollment_router
from app.modules.verification.router import router as verification_router

logger = logging.getLogger(__name__)


async def _ensure_bootstrap_admin(settings: Settings) -> None:
    if not settings.bootstrap_admin_email or not settings.bootstrap_admin_password:
        return
    email = normalize_email(settings.bootstrap_admin_email)
    async with SessionLocal() as db:
        existing = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
        if existing is None:
            admin = User(
                email=email,
                display_name="FaceGate Admin",
                password_hash=hash_password(settings.bootstrap_admin_password),
                role="admin",
            )
            db.add(admin)
            await db.commit()
            logger.info("Bootstrap admin account ensured", extra={"fields": {"role": "admin"}})


def create_app(
    *,
    settings: Settings | None = None,
    pipeline_override: FacePipeline | None = None,
    store_override: EphemeralStore | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(logging.DEBUG if cfg.debug else logging.INFO)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        await init_db()
        await _ensure_bootstrap_admin(cfg)

        store = store_override or EphemeralStore(
            cfg.redis_url, allow_memory_fallback=cfg.allow_memory_fallback
        )
        app.state.store = store

        if pipeline_override is not None:
            app.state.pipeline = pipeline_override
        else:
            try:
                app.state.pipeline = build_default_pipeline(cfg)
                logger.info(
                    "ML pipeline loaded",
                    extra={
                        "fields": {
                            "model_version": app.state.pipeline.model_version,
                            "liveness_enabled": app.state.pipeline.liveness is not None,
                        }
                    },
                )
            except FileNotFoundError as exc:
                app.state.pipeline = None
                logger.warning(
                    "ML models missing; face endpoints will return 503 until downloaded",
                    extra={"fields": {"error": str(exc)}},
                )

        yield
        if store_override is None:
            await store.close()

    app = FastAPI(
        title=cfg.app_name,
        version="2.0.0",
        description=(
            "API-first face verification platform with anti-spoofing, "
            "encrypted templates, and audit logs."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-CSRF-Token", "Authorization"],
    )

    @app.middleware("http")
    async def security_headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if cfg.app_env == "production":
            response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
        return response

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, object]:
        store: EphemeralStore = app.state.store
        store_mode = await store.ping()
        pipeline: FacePipeline | None = getattr(app.state, "pipeline", None)
        return {
            "status": "ok",
            "version": "2.0.0",
            "store": store_mode,
            "ml_ready": pipeline is not None,
            "liveness_ready": pipeline is not None and pipeline.liveness is not None,
            "model_version": pipeline.model_version if pipeline is not None else None,
        }

    app.include_router(auth_router, prefix=cfg.api_prefix)
    app.include_router(enrollment_router, prefix=cfg.api_prefix)
    app.include_router(verification_router, prefix=cfg.api_prefix)
    app.include_router(admin_router, prefix=cfg.api_prefix)
    return app


app = create_app()
