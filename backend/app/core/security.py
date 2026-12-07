"""Password hashing (PBKDF2-SHA256) and HS256 JWT token utilities using Python stdlib."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time


DEFAULT_JWT_SECRET = os.environ.get("JWT_SECRET", "hemolens-dev-secret-key-2026")


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode((text + padding).encode("ascii"))


def hash_password(password: str) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
    return f"pbkdf2_sha256${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-SHA256 hash."""
    try:
        scheme, salt_hex, digest_hex = stored_hash.split("$", 2)
        if scheme != "pbkdf2_sha256":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except ValueError:
        return False

    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
    return hmac.compare_digest(actual, expected)


def create_access_token(
    payload: dict,
    secret: str | None = None,
    expires_minutes: int = 120,
) -> str:
    """Create an HS256-signed JWT access token."""
    signing_key = (secret or DEFAULT_JWT_SECRET).encode("utf-8")
    now = int(time.time())
    claims = dict(payload)
    claims["iat"] = now
    claims["exp"] = now + int(expires_minutes * 60)

    header_b64 = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(signing_key, signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"


def decode_access_token(token: str, secret: str | None = None) -> dict | None:
    """Validate HS256 signature and expiry, returning claims dict or None."""
    if not token or token.count(".") != 2:
        return None
    signing_key = (secret or DEFAULT_JWT_SECRET).encode("utf-8")
    try:
        header_b64, payload_b64, sig_b64 = token.split(".", 2)
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(signing_key, signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(actual_sig, expected_sig):
            return None
        claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (ValueError, KeyError, json.JSONDecodeError):
        return None

    if not isinstance(claims, dict) or claims.get("exp", 0) < time.time():
        return None
    return claims
