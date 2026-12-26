"""End-to-end API integration tests for FaceGate."""

from __future__ import annotations

import base64
import os
from collections.abc import AsyncGenerator
from pathlib import Path

import cv2
import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings, get_settings
from app.core.rate_limit import EphemeralStore
from app.db.models import Base
from app.db.session import get_db
from app.main import create_app
from app.ml import DetectedFace, LivenessResult
from app.ml.pipeline import FacePipeline
from app.ml.sface import cosine_similarity, l2_normalize


def _encode_png(seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(80, 180, size=(240, 240, 3), dtype=np.uint8)
    img[::2, ::2] = 205
    img[1::2, 1::2] = 55
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class ScriptedDetector:
    model_name = "scripted_detector"

    def __init__(self) -> None:
        self.yaws: list[float] = [0.0, -0.22, 0.22]
        self._i = 0

    def set_yaws(self, yaws: list[float]) -> None:
        self.yaws = yaws
        self._i = 0

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        yaw = self.yaws[min(self._i, len(self.yaws) - 1)]
        self._i += 1
        landmarks = np.array(
            [[100, 100], [140, 100], [120 + yaw * 40, 125], [105, 150], [135, 150]],
            dtype=np.float32,
        )
        return [
            DetectedFace(
                bbox=(60, 50, 120, 140),
                landmarks=landmarks,
                score=0.99,
                raw=np.zeros(15, dtype=np.float32),
            )
        ]


class ScriptedEmbedder:
    model_name = "sface_2021dec_v1"
    embedding_dim = 128

    def __init__(self) -> None:
        self.vec = l2_normalize(np.ones(128, dtype=np.float32))

    def embed(self, image_bgr: np.ndarray, face: DetectedFace) -> np.ndarray:
        return self.vec.copy()

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return cosine_similarity(a, b)


class ScriptedLiveness:
    model_name = "scripted_liveness"

    def __init__(self) -> None:
        self.score = 0.95

    def predict(self, image_bgr: np.ndarray, face: DetectedFace) -> LivenessResult:
        return LivenessResult(
            is_live=self.score >= 0.65,
            score=self.score,
            print_score=1.0 - self.score,
            replay_score=0.0,
            model_name=self.model_name,
        )


@pytest_asyncio.fixture
async def api_env(
    tmp_path: Path,
) -> AsyncGenerator[
    tuple[AsyncClient, ScriptedDetector, ScriptedEmbedder, ScriptedLiveness, Settings], None
]:
    db_file = tmp_path / "test_facegate.db"
    enc_key = base64.b64encode(os.urandom(32)).decode("ascii")
    settings = Settings(
        app_env="test",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        template_encryption_key=enc_key,
        allow_memory_fallback=True,
        lockout_failure_threshold=3,
        liveness_threshold=0.65,
        cosine_match_threshold=0.363,
    )

    test_engine = create_async_engine(
        settings.database_url, connect_args={"check_same_thread": False}
    )
    session_maker = async_sessionmaker(test_engine, expire_on_commit=False, class_=AsyncSession)
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    detector = ScriptedDetector()
    embedder = ScriptedEmbedder()
    liveness = ScriptedLiveness()
    pipeline = FacePipeline(
        detector=detector, embedder=embedder, liveness=liveness, settings=settings
    )
    store = EphemeralStore(redis_url="redis://invalid:6379/0", allow_memory_fallback=True)
    store._redis_failed = True

    app = create_app(settings=settings, pipeline_override=pipeline, store_override=store)

    async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
        async with session_maker() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: settings
    app.state.store = store
    app.state.pipeline = pipeline

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client, detector, embedder, liveness, settings

    await test_engine.dispose()


@pytest.mark.asyncio
async def test_full_auth_enroll_verify_delete_flow(api_env) -> None:
    client, detector, embedder, liveness, _settings = api_env
    png = _encode_png()

    # 1. Health check
    h = await client.get("/health")
    assert h.status_code == 200
    assert h.json()["ml_ready"] is True

    # 2. Register requires consent
    bad_reg = await client.post(
        "/v1/auth/register",
        json={
            "email": "alice@example.com",
            "display_name": "Alice Tester",
            "password": "StrongPassword!123",
            "consent_accepted": False,
        },
    )
    assert bad_reg.status_code == 400

    # 3. Register succeeds and sets session + CSRF cookies
    reg = await client.post(
        "/v1/auth/register",
        json={
            "email": "alice@example.com",
            "display_name": "Alice Tester",
            "password": "StrongPassword!123",
            "consent_accepted": True,
        },
    )
    assert reg.status_code == 201
    csrf = reg.json()["csrf_token"]
    assert reg.json()["user"]["has_face_enrolled"] is False

    # 4. Enrollment blocked without CSRF header
    no_csrf = await client.post(
        "/v1/enrollment",
        files=[("frames", ("f1.png", png, "image/png")), ("frames", ("f2.png", png, "image/png"))],
    )
    assert no_csrf.status_code == 403

    # 5. Enrollment succeeds with CSRF header
    detector.set_yaws([0.0, -0.22, 0.22])
    enroll = await client.post(
        "/v1/enrollment",
        headers={"X-CSRF-Token": csrf},
        files=[
            ("frames", ("f1.png", png, "image/png")),
            ("frames", ("f2.png", png, "image/png")),
            ("frames", ("f3.png", png, "image/png")),
        ],
    )
    assert enroll.status_code == 200
    assert enroll.json()["enrolled_count"] == 3

    # 6. Regular user denied admin metrics
    adm = await client.get("/v1/admin/metrics")
    assert adm.status_code == 403

    # 7. Non-enumerating challenge for unknown vs known email
    ch_unknown = await client.post("/v1/face/challenge", json={"email": "nobody@example.com"})
    ch_known = await client.post("/v1/face/challenge", json={"email": "alice@example.com"})
    assert ch_unknown.status_code == 200
    assert ch_known.status_code == 200
    assert set(ch_unknown.json().keys()) == set(ch_known.json().keys())

    # 8. Face verification succeeds with matching challenge movement
    instruction = ch_known.json()["instruction"]
    target_yaw = -0.25 if instruction == "turn_left" else 0.25
    detector.set_yaws([0.0, target_yaw / 2.0, target_yaw])
    liveness.score = 0.94

    verify_ok = await client.post(
        "/v1/face/verify",
        data={"challenge_id": ch_known.json()["challenge_id"]},
        files=[
            ("frames", ("v1.png", png, "image/png")),
            ("frames", ("v2.png", png, "image/png")),
            ("frames", ("v3.png", png, "image/png")),
        ],
    )
    assert verify_ok.status_code == 200
    assert verify_ok.json()["verified"] is True
    assert verify_ok.json()["similarity"] > 0.99

    # 9. Replaying the same challenge_id must fail
    replay = await client.post(
        "/v1/face/verify",
        data={"challenge_id": ch_known.json()["challenge_id"]},
        files=[
            ("frames", ("v1.png", png, "image/png")),
            ("frames", ("v2.png", png, "image/png")),
            ("frames", ("v3.png", png, "image/png")),
        ],
    )
    assert replay.status_code == 400

    # 10. Spoof rejection
    ch_spoof = await client.post("/v1/face/challenge", json={"email": "alice@example.com"})
    target_yaw2 = -0.25 if ch_spoof.json()["instruction"] == "turn_left" else 0.25
    detector.set_yaws([0.0, target_yaw2 / 2.0, target_yaw2])
    liveness.score = 0.08
    spoof = await client.post(
        "/v1/face/verify",
        data={"challenge_id": ch_spoof.json()["challenge_id"]},
        files=[
            ("frames", ("v1.png", png, "image/png")),
            ("frames", ("v2.png", png, "image/png")),
            ("frames", ("v3.png", png, "image/png")),
        ],
    )
    assert spoof.status_code == 401
    assert spoof.json()["reason"] == "spoof_detected"

    # 11. User sees login history & can delete face data
    attempts = await client.get("/v1/me/attempts")
    assert attempts.status_code == 200
    assert len(attempts.json()) >= 2

    deleted = await client.delete(
        "/v1/enrollment", headers={"X-CSRF-Token": verify_ok.json()["csrf_token"]}
    )
    assert deleted.status_code == 200
    assert deleted.json()["deleted_templates"] == 3
