# Architecture Decision Records (ADRs)

## ADR-001: Modular Monolith over Microservices
- **Decision:** Single FastAPI service with `auth`, `enrollment`, `verification`, `admin`, and `ml` packages.
- **Why:** Keeps deployment to one API container + Postgres + Redis, avoids distributed tracing/auth overhead, and still preserves clean swappable boundaries.

## ADR-002: YuNet + SFace + MiniFASNet over InsightFace `buffalo_l`
- **Decision:** Use OpenCV Zoo YuNet (MIT), SFace (Apache 2.0), and MiniFASNetV2 (Apache 2.0).
- **Why:** `buffalo_l` pretrained weights carry non-commercial research-only restrictions. YuNet/SFace/MiniFASNet are permissively licensed and run fast on CPU (~28 ms p50).

## ADR-003: 1:1 Verification + AES-256-GCM Encrypted Templates
- **Decision:** Users provide an email and verify against only their own encrypted templates (no 1:N pgvector search).
- **Trade-off:** Encrypted vectors cannot be indexed by pgvector. For 1:1 login, decrypting 3 templates per user in memory is instant and avoids exposing plaintext biometric vectors at rest or allowing unauthorized directory search.

## ADR-004: Zero Raw Image Retention
- **Decision:** Process uploaded JPEG/PNG/WebP bytes entirely in memory and discard immediately after quality/liveness/embedding extraction.
- **Why:** Reduces privacy liability and eliminates breach exposure of raw user photographs.

## ADR-005: Same-Origin Proxy Rewrite for Auth Cookies
- **Decision:** Next.js proxies `/api-proxy/*` to the FastAPI backend.
- **Why:** Keeps HTTP-only session cookies and CSRF double-submit cookies strictly same-origin across localhost and Docker without fragile cross-site cookie flags.
