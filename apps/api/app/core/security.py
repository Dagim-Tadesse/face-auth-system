"""Cryptographic helpers: Argon2 passwords, AES-256-GCM templates, sessions, CSRF."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from typing import Final

import numpy as np
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_HASHER: Final = PasswordHasher(time_cost=2, memory_cost=65536, parallelism=2)
_NONCE_BYTES: Final = 12
_KEY_BYTES: Final = 32


def normalize_email(email: str) -> str:
    return email.strip().lower()


def hash_password(password: str) -> str:
    return _HASHER.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _HASHER.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHashError, ValueError):
        return False


def password_needs_rehash(password_hash: str) -> bool:
    try:
        return _HASHER.check_needs_rehash(password_hash)
    except (InvalidHashError, ValueError):
        return True


def generate_opaque_token(nbytes: int = 32) -> str:
    return secrets.token_urlsafe(nbytes)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_csrf_token(cookie_token: str | None, header_token: str | None) -> bool:
    if not cookie_token or not header_token:
        return False
    return hmac.compare_digest(cookie_token, header_token)


def build_template_aad(user_id: str, model_version: str, pose: str) -> bytes:
    """Bind ciphertext to user, model version, and pose to prevent row-swapping."""
    return f"facegate:v1:{user_id}:{model_version}:{pose}".encode()


def encrypt_embedding(
    embedding: np.ndarray,
    *,
    key: bytes,
    user_id: str,
    model_version: str,
    pose: str,
) -> bytes:
    """Encrypt a float32 embedding with AES-256-GCM. Returns nonce || ciphertext+tag."""
    if len(key) != _KEY_BYTES:
        raise ValueError(f"AES-256-GCM key must be {_KEY_BYTES} bytes")
    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vec.size == 0 or not np.all(np.isfinite(vec)):
        raise ValueError("Embedding must be non-empty and finite")
    nonce = os.urandom(_NONCE_BYTES)
    aad = build_template_aad(user_id=user_id, model_version=model_version, pose=pose)
    ciphertext = AESGCM(key).encrypt(nonce, vec.tobytes(), aad)
    return nonce + ciphertext


def decrypt_embedding(
    blob: bytes,
    *,
    key: bytes,
    user_id: str,
    model_version: str,
    pose: str,
) -> np.ndarray:
    """Decrypt and authenticate an AES-256-GCM encrypted float32 embedding."""
    if len(key) != _KEY_BYTES:
        raise ValueError(f"AES-256-GCM key must be {_KEY_BYTES} bytes")
    if len(blob) <= _NONCE_BYTES:
        raise ValueError("Encrypted template blob is too short")
    nonce = blob[:_NONCE_BYTES]
    ciphertext = blob[_NONCE_BYTES:]
    aad = build_template_aad(user_id=user_id, model_version=model_version, pose=pose)
    plaintext = AESGCM(key).decrypt(nonce, ciphertext, aad)
    vec = np.frombuffer(plaintext, dtype=np.float32).copy()
    if vec.size == 0 or not np.all(np.isfinite(vec)):
        raise ValueError("Decrypted embedding is invalid")
    return vec
