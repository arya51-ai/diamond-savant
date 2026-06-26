from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


def utc_now() -> datetime:
    return datetime.now(UTC)


def utc_now_iso() -> str:
    return utc_now().isoformat()


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def american_to_implied(odds: float | int | None) -> float | None:
    if odds is None:
        return None
    try:
        value = float(odds)
    except (TypeError, ValueError):
        return None
    if value == 0:
        return None
    if value > 0:
        return 100.0 / (value + 100.0)
    return abs(value) / (abs(value) + 100.0)


def parse_american_odds(raw: Any) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip().upper().replace("−", "-")
    if not text or text in {"N/A", "NA", "--"}:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def fractional_kelly(probability: float | None, american_odds: float | int | None, fraction: float = 0.25) -> float | None:
    if probability is None:
        return None
    implied = american_to_implied(american_odds)
    if implied is None:
        return None
    try:
        p = float(probability)
        odds = float(american_odds)
    except (TypeError, ValueError):
        return None
    if odds > 0:
        b = odds / 100.0
    else:
        b = 100.0 / abs(odds)
    if b <= 0:
        return None
    edge = (p * (b + 1.0)) - 1.0
    kelly = edge / b
    return round(max(0.0, kelly * fraction), 4)


def normalize_username(username: str) -> str:
    return " ".join(str(username or "").strip().split()).lower()


def hash_password(password: str, salt: str | None = None) -> str:
    active_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        str(password).encode("utf-8"),
        active_salt.encode("utf-8"),
        200_000,
    )
    return f"{active_salt}${base64.urlsafe_b64encode(digest).decode('ascii')}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, digest = stored_hash.split("$", 1)
    except ValueError:
        return False
    candidate = hash_password(password, salt)
    return hmac.compare_digest(candidate, stored_hash)


def _b64url_encode(payload: bytes) -> str:
    return base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")


def _b64url_decode(payload: str) -> bytes:
    padding = "=" * (-len(payload) % 4)
    return base64.urlsafe_b64decode(payload + padding)


def create_jwt(payload: dict[str, Any], secret: str, expires_in_hours: int = 12) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    body = dict(payload)
    body["exp"] = int((utc_now() + timedelta(hours=expires_in_hours)).timestamp())
    body["iat"] = int(utc_now().timestamp())
    header_segment = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    body_segment = _b64url_encode(json.dumps(body, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_segment}.{body_segment}".encode("utf-8")
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_segment}.{body_segment}.{_b64url_encode(signature)}"


def decode_jwt(token: str, secret: str) -> dict[str, Any]:
    parts = str(token or "").split(".")
    if len(parts) != 3:
        raise ValueError("Malformed token")
    header_segment, body_segment, signature_segment = parts
    signing_input = f"{header_segment}.{body_segment}".encode("utf-8")
    expected = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    actual = _b64url_decode(signature_segment)
    if not hmac.compare_digest(expected, actual):
        raise ValueError("Invalid signature")
    payload = json.loads(_b64url_decode(body_segment).decode("utf-8"))
    exp = int(payload.get("exp") or 0)
    if exp and utc_now().timestamp() > exp:
        raise ValueError("Token expired")
    return payload


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}
