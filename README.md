# FaceGate — Face Verification Platform (v2)

> *An API-first face verification platform with anti-spoofing, encrypted biometric storage, audit logs, and a benchmarked recognition pipeline.*

**Live Demo:** [facegate-six.vercel.app](https://facegate-six.vercel.app) · **API Docs:** [facegate-api-sp82.onrender.com/docs](https://facegate-api-sp82.onrender.com/docs) · **Health:** [facegate-api-sp82.onrender.com/health](https://facegate-api-sp82.onrender.com/health)

Built as a full ground-up rebuild of the original v1 Streamlit/KNN capstone (archived under [`legacy/`](legacy/)), addressing every security, evaluation, and architecture flaw by design.

## Architecture

```mermaid
flowchart LR
    B[Browser: Next.js] -->|HTTPS / proxy| A[FastAPI]
    A --> AUTH[Auth & Sessions]
    A --> FACE[Face Pipeline]
    A --> ADM[Admin & Audit]
    FACE --> M[ONNX: YuNet + SFace + MiniFASNet]
    AUTH --> R[(Redis)]
    AUTH --> P[(PostgreSQL)]
    FACE --> P
    ADM --> P
```

See [docs/architecture.md](docs/architecture.md), [docs/threat-model.md](docs/threat-model.md), and [docs/decisions.md](docs/decisions.md) for details.

## v1 → v2 Benchmark Results

Evaluated on the same local 5-identity dataset (100 images, identical YuNet crops and enrollment/probe splits). No raw images, names, or embeddings are committed to Git.

| Metric | v1 (64×64 raw pixels) | v2 (YuNet + SFace 128-D) |
|---|---:|---:|
| Valid face detections | 94 / 100 (Haar) | **100 / 100 (YuNet)** |
| Equal Error Rate (EER) | 18.17% | **1.50%** |
| FAR @ default threshold `0.363` | — | **0.00%** |
| FRR @ default threshold `0.363` | — | **1.33%** |
| CPU Latency p50 / p95 | — | **28.45 ms / 36.85 ms** |
| Passive + Active Liveness | None | MiniFASNetV2 + head-turn challenge |
| Biometric Storage | Plaintext `.pkl` | AES-256-GCM bound to `user_id` |

> **Honest note:** 5 identities is small (4 web sets, 1 live set). Run `ml/evaluation/benchmark.py` on a larger multi-session dataset (e.g. LFW) and `ml/evaluation/liveness_eval.py` on consented print/replay videos before citing production-scale metrics.

## Key Features

- **Consent-first sign up** with Argon2id fallback password
- **Guided 3-pose enrollment** (front, left, right) directly from the browser webcam
- **1:1 face login** with non-enumerating one-time head-turn challenges
- **Layered anti-spoofing:** MiniFASNetV2 passive classifier + active movement check + cross-frame identity consistency
- **Privacy vault:** raw images are never stored; templates are AES-256-GCM encrypted and deletable in one click
- **Security hardening:** HTTP-only sessions, double-submit CSRF tokens, recent-auth check for enrollment changes, server-side rate limiting, lockouts, structured JSON logging with secret redaction
- **Threshold Lab UI:** interactive FAR/FRR curve explorer comparing v1 vs v2
- **Admin Dashboard:** users, attempts, spoof rejections, lockouts, latency p50/p95, and audit trail

## Quick Start

### 1. Download permissive-license ONNX models

```bash
python ml/models/download_models.py
```

Models downloaded into `ml/models/` (gitignored) and verified against `ml/models/checksums.json`:
- `face_detection_yunet_2023mar.onnx` (MIT)
- `face_recognition_sface_2021dec.onnx` (Apache 2.0)
- `minifasnet_v2.onnx` (Apache 2.0)

### 2. Configure environment

```bash
cp .env.example .env
python -c "import base64, os; print(base64.b64encode(os.urandom(32)).decode())"
```

Paste the generated value into `TEMPLATE_ENCRYPTION_KEY` in `.env`.

### 3. Run with Docker Compose (one command)

```bash
docker compose --env-file .env -f infra/docker-compose.yml up --build
```

- Web App: `http://localhost:3000` (or `http://localhost:$WEB_PORT` if `3000` is occupied)
- FastAPI Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

### 4. Local Development (without Docker)

**API:**
```bash
cd apps/api
pip install -e ".[dev]"
alembic upgrade head
uvicorn app.main:app --reload
```

**Web:**
```bash
cd apps/web
npm install
npm run dev
```

## Testing & Evaluation

```bash
# Backend checks
cd apps/api && ruff check app tests && mypy app && pytest -q

# Frontend checks
cd apps/web && npm run typecheck && npm run build

# Benchmark v2 vs v1 (local dataset)
python ml/evaluation/benchmark.py --data-dir data/raw --out ml/evaluation/reports/local_benchmark.json

# Passive anti-spoofing APCER / BPCER evaluation
python ml/evaluation/liveness_eval.py --data-dir data/spoof_eval
```

## Privacy & Git History Notice

The legacy v1 prototype previously tracked `models/*.pkl` and `data/screenshots/*.png`. Those files have been untracked and ignored. Follow [docs/git-history-cleanup.md](docs/git-history-cleanup.md) to purge them from past Git commits.

## Known Limitations

- Single-camera liveness (MiniFASNetV2 + head turn) deters casual printed photos and screen replays, **not** injected virtual-camera video or real-time deepfakes.
- Not bank-grade security or ISO/IEC 30107-3 certified. Use alongside password/passkey fallback.
