# Threat Model

FaceGate is a portfolio and learning platform. This threat model documents what the system **mitigates**, what it **reduces**, and what remains **out of scope**.

| Threat | Mitigation in FaceGate v2 | Residual Risk |
|---|---|---|
| **Printed photo spoof** | MiniFASNetV2 passive texture/context classifier + active head-turn challenge across frames | High-res bent/cutout prints or poor lighting can reduce accuracy |
| **Phone / screen replay** | MiniFASNetV2 replay class + random one-time head-turn challenge + 45 s TTL | Playing a pre-recorded video matching the prompted turn may bypass |
| **Photo swap mid-challenge** | Cross-frame embedding consistency check (`same_face_consistency_threshold`) | Subtle transition attacks using the same victim's video |
| **Virtual camera / deepfake injection** | Rate limits, audit logs, session re-auth, password fallback | **Not solved.** Injected video feeds and real-time deepfakes can defeat single-camera liveness |
| **Database theft / dump** | Embeddings encrypted with AES-256-GCM; AAD binds ciphertext to `user_id`, `model_version`, and `pose`; raw images are never stored | Compromising both DB and `TEMPLATE_ENCRYPTION_KEY` exposes vectors (invertibility research exists) |
| **Password brute force / credential stuffing** | Argon2id hashing + per-IP & per-email rate limits + temporary Redis lockouts | Distributed botnets spanning many IPs |
| **Account enumeration** | Identical challenge response schema for known/unknown emails; dummy Argon2 check on password login | Minor timing differences under extreme load |
| **CSRF on cookie endpoints** | Double-submit CSRF cookie + `X-CSRF-Token` header verified in constant time + `SameSite=Lax` | XSS in the web origin (mitigate with CSP & React escaping) |
| **Challenge replay** | Atomic Redis `GETDEL` consumes each challenge on first attempt | None for direct replay |
| **Path traversal / unsafe uploads** | UUID database IDs only, strict MIME allowlist, byte & pixel dimension caps, never writes uploads to disk | OpenCV parser bugs (keep `opencv-python-headless` updated) |
| **Unauthorized biometric tampering** | Recent-authentication check (`recent_auth_window_seconds`) required before `POST`/`DELETE /v1/enrollment` | Stolen active session within 10 minutes of login |

## Honest Scope Statement

This system is **not** bank-grade or ISO/IEC 30107-3 certified presentation attack detection. Do not deploy it as the sole authentication factor for high-value accounts.
