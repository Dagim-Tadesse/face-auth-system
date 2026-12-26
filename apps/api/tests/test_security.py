"""Unit tests for cryptographic primitives and security helpers."""

from __future__ import annotations

import os

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

from app.core.security import (
    decrypt_embedding,
    encrypt_embedding,
    hash_password,
    hash_token,
    verify_csrf_token,
    verify_password,
)


def test_argon2_password_roundtrip() -> None:
    pw = "SuperStrong!Passphrase99"
    hashed = hash_password(pw)
    assert hashed.startswith("$argon2")
    assert verify_password(hashed, pw) is True
    assert verify_password(hashed, "wrong-password") is False


def test_aes_gcm_embedding_roundtrip_and_tamper_detection() -> None:
    key = os.urandom(32)
    vec = np.linspace(-0.5, 0.5, 128, dtype=np.float32)

    blob = encrypt_embedding(
        vec, key=key, user_id="user-1", model_version="sface_2021dec_v1", pose="front"
    )
    recovered = decrypt_embedding(
        blob, key=key, user_id="user-1", model_version="sface_2021dec_v1", pose="front"
    )
    assert np.allclose(vec, recovered, atol=1e-7)

    # Swapping user_id (AAD) must fail authentication
    with pytest.raises(InvalidTag):
        decrypt_embedding(
            blob, key=key, user_id="user-2", model_version="sface_2021dec_v1", pose="front"
        )

    # Flipping a ciphertext byte must fail authentication
    corrupted = bytearray(blob)
    corrupted[-1] ^= 0xFF
    with pytest.raises(InvalidTag):
        decrypt_embedding(
            bytes(corrupted),
            key=key,
            user_id="user-1",
            model_version="sface_2021dec_v1",
            pose="front",
        )


def test_csrf_and_token_hash() -> None:
    assert verify_csrf_token("abc123", "abc123") is True
    assert verify_csrf_token("abc123", "abc124") is False
    assert verify_csrf_token(None, "abc123") is False
    assert hash_token("secret") != "secret"
    assert len(hash_token("secret")) == 64
