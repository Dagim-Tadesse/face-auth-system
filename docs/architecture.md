# Architecture

FaceGate is a **modular monolith** built for clarity, testability, and safe biometric storage.

```mermaid
flowchart LR
    B[Browser: Next.js] -->|HTTPS / proxy| A[FastAPI]
    A --> AUTH[auth module]
    A --> ENR[enrollment module]
    A --> VER[verification module]
    A --> ADM[admin module]
    ENR --> ML[ML pipeline adapters]
    VER --> ML
    ML --> M[YuNet / SFace / MiniFASNet ONNX]
    AUTH --> R[(Redis)]
    VER --> R
    AUTH --> P[(PostgreSQL)]
    ENR --> P
    VER --> P
    ADM --> P
```

## Module Boundaries

Every feature module follows a strict three-layer split:
- `router.py` — HTTP request/response handling, status codes, cookies, CSRF dependency
- `service.py` — Business logic, rate limiting, crypto orchestration, audit logging
- `repository.py` — Database queries only (SQLAlchemy async sessions)

## ML Adapter Interfaces

All recognition components sit behind Python `Protocol` interfaces in `apps/api/app/ml/__init__.py`:
- `FaceDetector` → `YuNetDetector` (MIT)
- `FaceEmbedder` → `SFaceEmbedder` (Apache 2.0, 128-D L2-normalized vectors)
- `LivenessDetector` → `MiniFASNetLiveness` (Apache 2.0, 2.7× 80×80 context crop)

Replacing SFace with another embedder requires adding one adapter class and bumping `EMBEDDING_MODEL_VERSION` so old and new templates are never mixed.

## Ordered Verification Flow

1. `POST /v1/face/challenge` creates a one-time random head-turn challenge in Redis (45 s TTL). Unknown emails return the exact same response schema.
2. Browser captures a multi-frame burst and submits frames + `challenge_id` to `POST /v1/face/verify`.
3. Server consumes `challenge_id` atomically (`GETDEL`) to block replay attacks.
4. Server runs checks in strict order:
   - Image decode bounds (MIME type, size, pixel count)
   - Exactly one face per frame + quality gates (blur, brightness, contrast, face size, clipping)
   - Cross-frame identity consistency (prevents swapping a photo mid-challenge)
   - Active head-turn yaw excursion matching the challenge direction
   - Passive anti-spoofing probability across frames
   - 1:1 cosine similarity against **only** the claimed user's decrypted templates
5. Server issues an HTTP-only session cookie + CSRF double-submit token on success, and logs every attempt and security event.
