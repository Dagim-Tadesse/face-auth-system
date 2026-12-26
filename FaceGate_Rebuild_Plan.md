# FaceGate: Rebuild Plan

*A rebuild of the FaceAuth capstone into a portfolio-grade face authentication platform. "FaceGate" is a working name; change it freely.*

## 1. Goal

**Today:** a Streamlit demo that classifies raw face pixels with KNN.

**Target:** a self-hosted face authentication service with liveness checks, a real web app, measured accuracy and one-command deployment.

The pitch: *"An API-first face verification platform with anti-spoofing, encrypted biometric storage, audit logs and a benchmarked recognition pipeline."*

What impresses a reviewer is not the number of tools. It is that you can show the system is secure, measured and well built.

## 2. What is wrong with the current version

Fix these by design. They also make a strong "v1 to v2" story in interviews.

| # | Problem | Where | Fix in v2 |
|---|---|---|---|
| 1 | A photo of a registered user will likely pass, since there is no liveness check | `predict.py`, `login.py` | Anti-spoof model plus head-turn challenge |
| 2 | Raw pixels as features are very sensitive to light and pose | `preprocessing.py` | Deep face embeddings |
| 3 | 94.74% comes from only 19 test images, with no unknown people. Webcam frames 0.7 s apart can also land in both train and test | `train.py`, `REPORT.md` | Split by capture session, test impostors |
| 4 | Distance is averaged over any 3 neighbours, even of other people. Displayed "confidence" can be about 37% on a granted login | `predict.py` | Cosine similarity to the claimed user's templates |
| 5 | Registration opens the **server's** camera, so it fails once deployed | `register.py` | Capture in the browser |
| 6 | The typed name goes straight into a folder path (path traversal risk) | `config.py`, `register.py` | Database IDs, strict input validation |
| 7 | Anyone can register or retrain, and the login page lists every user | both pages | Accounts, roles, no public directory |
| 8 | Refreshing the page clears the cooldown | `login.py` | Server-side rate limiting |
| 9 | The KNN model file contains the face vectors, and `models/` is not in `.gitignore` | `train.py` | Encrypted templates in a database |
| 10 | "Access Granted" creates no session and protects nothing | `login.py` | Real sessions and protected pages |

**Do this now:** check whether your GitHub repo contains `models/*.pkl`, face photos or screenshots showing faces. If so, remove them from the history too, not only the latest commit.

## 3. Features

**Core (must have)**
- Sign up with consent, then guided face enrollment (front, left, right, quality meter)
- Face login as **1:1 verification**: the user types an email, then verifies their face. This is safer than searching everyone
- Liveness: passive anti-spoof plus a random head-turn challenge
- Fallback login with password or passkey
- User page: login history, re-enroll, **delete my face data**
- Admin dashboard: users, attempts, failures, spoof rejections, lockouts
- Audit log and rate limiting

**Stand-out (after the core works)**
- "Sign in with FaceGate": a small demo app that uses your service to log in
- Threshold lab: a page showing false accept and false reject curves
- API keys for client applications

**Skip:** microservices, Kubernetes, training your own recognition model, age or emotion detection. They add work and little value here.

## 4. Tech stack

| Layer | Choice | Why |
|---|---|---|
| Frontend | Next.js, TypeScript, Tailwind, shadcn/ui | Polished UI, widely used |
| Backend | FastAPI, Pydantic | Python like your ML code, automatic API docs |
| Database | PostgreSQL, SQLAlchemy, Alembic | Real schema and migrations |
| Vector search | pgvector (only if you add 1:N search) | No separate vector database |
| Face detection | YuNet (MIT) | Small and fast, gives 5 landmarks |
| Face embedding | SFace (Apache 2.0), 128 values | Runs on CPU, permissive licence |
| Anti-spoof | MiniFASNet (Apache 2.0) | Lightweight, targets photos and screens |
| Cache and limits | Redis | Challenges, rate limits, lockouts |
| Quality | pytest, Playwright, Ruff, mypy | Tests and type checks |
| Delivery | Docker Compose, GitHub Actions | One-command run, CI on every push |

InsightFace models such as `buffalo_l` are popular and strong, but its pretrained models are for non-commercial research only. YuNet and SFace avoid that limit.

## 5. Architecture

Build a **modular monolith**: one backend with clear internal boundaries.

```mermaid
flowchart LR
    B[Browser: Next.js] -->|HTTPS| A[FastAPI]
    A --> AUTH[Auth and sessions]
    A --> FACE[Face pipeline]
    A --> ADM[Admin and audit]
    FACE --> M[ONNX models]
    AUTH --> R[(Redis)]
    AUTH --> P[(PostgreSQL)]
    FACE --> P
    ADM --> P
```

### Login flow
1. Browser sends the email. The server returns a one-time challenge (for example "turn left") that expires quickly. The response looks the same for unknown emails.
2. Browser captures a few frames and uploads them with the challenge ID.
3. Server checks, in order: one face, quality, challenge movement, anti-spoof score, similarity.
4. It also checks that the **same face** appears across all frames.
5. On success it issues a secure HTTP-only session cookie. Every attempt is logged.

The browser never decides the result and never sends a ready-made embedding.

### Folder structure
```
facegate/
  apps/
    web/                 # Next.js
    api/
      app/
        main.py
        core/            # config, security, logging
        modules/
          auth/          # router, service, repository, schemas
          enrollment/
          verification/
          admin/
        ml/              # detector, embedder, liveness, quality
        db/              # models, migrations
      tests/
  ml/
    evaluation/          # benchmark scripts and reports
    models/              # download script and checksums
  infra/                 # Dockerfiles, compose
  docs/                  # architecture, threat model, decisions
  .github/workflows/
  README.md
```

Rule: routers handle HTTP, services hold logic, repositories touch the database. Put each ML model behind an interface so you can swap it.

## 6. Data model

| Table | Main fields |
|---|---|
| `users` | id, email, password_hash, role, created_at |
| `face_templates` | id, user_id, encrypted_embedding, model_version, pose, created_at |
| `consents` | user_id, version, granted_at, revoked_at |
| `sessions` | id, user_id, expires_at, revoked_at |
| `auth_attempts` | id, user_id, result, reason, similarity, liveness_score, ip, created_at |
| `audit_events` | id, actor_id, action, target, created_at |

Encrypted embeddings cannot be searched by pgvector. For 1:1 login you decrypt one user's templates in the API, which is simple. If you add 1:N search, document that trade-off.

There is **no training step** any more: enrolling stores embeddings, so new users work immediately.

## 7. API

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/auth/register` | Create account |
| POST | `/v1/auth/login` | Password fallback |
| POST | `/v1/auth/logout` | End session |
| POST | `/v1/enrollment` | Upload enrollment frames |
| DELETE | `/v1/enrollment` | Delete face data |
| POST | `/v1/face/challenge` | Start face login |
| POST | `/v1/face/verify` | Submit frames |
| GET | `/v1/me/attempts` | Own history |
| GET | `/v1/admin/metrics` | Dashboard numbers |

## 8. Security and privacy

- Encrypt templates (AES-GCM) with the key outside the database and Git
- Do not store raw face images after processing
- Hash passwords with Argon2
- Rate limit per account and per IP; use temporary lockouts
- Require recent login before changing face data
- Protect cookie requests against CSRF; limit upload size and type
- HTTPS everywhere outside localhost (browsers require it for the camera)
- Never log images or embeddings
- Enroll only people who gave consent. Do not use celebrity photos in the live app
- Write `docs/threat-model.md`: photo, screen replay, virtual camera, deepfake, database theft, brute force

**State the limit honestly:** this liveness check will not stop every attack, especially injected video or deepfakes. Present it as a learning project, not bank-grade security.

## 9. Evaluation (your biggest advantage)

Most student projects report one accuracy number. Report these instead:

| Metric | Meaning |
|---|---|
| FAR | How often an impostor gets in |
| FRR | How often the real user is rejected |
| EER | The point where FAR and FRR are equal |
| APCER / BPCER | Spoofs accepted / real faces rejected |
| Latency p50 / p95 | Typical and slow response times |

- Start from SFace's published cosine threshold, 0.363, then tune it on your own validation data
- Choose the threshold on one set of people and report results on a different set
- Use a public research benchmark such as LFW for scale, plus a small consented set of your own
- Test lighting, glasses, distance, printed photos and phone screens
- Compare **v1 (pixels + KNN)** with **v2 (embeddings)** on the same data

## 10. Roadmap

Rough estimate for one person working part-time. Adjust to your pace.

| Phase | Time | Build | Done when |
|---|---|---|---|
| 1. ML core | week 1 | Detector, embedder, quality checks, comparison script | v2 beats v1 on the same test set |
| 2. Backend | weeks 2-3 | API, database, accounts, enrollment, verify | Full flow works in API docs |
| 3. Frontend | weeks 4-5 | Landing, enrollment, login, history | A friend can use it unaided |
| 4. Security | week 6 | Liveness, challenges, limits, encryption | Photo and screen tests are recorded |
| 5. Admin | week 7 | Dashboard, audit log | Failures can be traced |
| 6. Ship | week 8 | Docker, CI, deploy, docs, demo video | Fresh clone runs with one command |

If time is short, finish phases 1-4 and ship. A small finished system beats a large broken one.

## 11. UI pages

1. **Landing:** what it does, live demo button, architecture picture
2. **Sign up and consent:** plain explanation of what is stored
3. **Enrollment:** face outline on the camera, live hints, progress steps
4. **Login:** large camera view, one instruction at a time, clear fallback
5. **My account:** history, devices, delete face data
6. **Admin:** charts for attempts, rejections and latency

## 12. README and CV checklist

README: one-line pitch, demo GIF, live link, architecture diagram, results table, quick start, security notes, known limits.

CV entry. Use it only after it is true, and fill in real numbers:

> **FaceGate: Face Authentication Platform** (FastAPI, Next.js, PostgreSQL, ONNX, Docker)
> - Built a face verification service with liveness checks, reaching [X]% FRR at [Y]% FAR on [N] identities
> - Designed encrypted biometric storage, rate limiting and audit logging
> - Replaced a pixel-based KNN prototype with deep embeddings, cutting error from [A]% to [B]%
> - Shipped with Docker Compose and CI running [N] automated tests
