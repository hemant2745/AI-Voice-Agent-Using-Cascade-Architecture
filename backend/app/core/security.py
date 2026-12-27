from __future__ import annotations

import logging
import re

import bcrypt
from cryptography.fernet import Fernet, InvalidToken

logger = logging.getLogger("cv_platform_backend.security")

_SENSITIVE_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{10,}\b"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{10,}\b"),
    re.compile(r"\bgsk_[0-9A-Za-z\-_]{10,}\b"),
    re.compile(
        r"(?i)\b(?:api[-_]?key|password|secret|token|credential)\s*[:=]\s*['\"]?[^\s'\";,]+['\"]?"
    ),
)


def redact_sensitive_text(value: str | None) -> str:
    """Mask common credential patterns before writing logs or error details."""
    if not value:
        return ""
    masked = value
    for pattern in _SENSITIVE_PATTERNS:
        masked = pattern.sub("[REDACTED]", masked)
    return masked


def mask_credential(secret: str | None) -> str:
    """Return a non-reversible masked hint safe for API responses."""
    cleaned = (secret or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 6:
        return "••••••••"
    return f"{cleaned[:4]}••••••••{cleaned[-2:]}"


def hash_password(plain_password: str) -> str:
    """Hash a user password with bcrypt for persistent `users.password_hash` storage."""
    if not plain_password or len(plain_password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    hashed = bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt())
    return hashed.decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a password against its stored bcrypt hash."""
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


class CredentialConfigurationError(RuntimeError):
    """Raised when provider credential encryption key is missing or invalid."""


class CredentialEncryptor:
    """Encrypts and decrypts provider credentials using an env-supplied Fernet key."""

    def __init__(self, master_key: str) -> None:
        cleaned = (master_key or "").strip()
        if not cleaned or cleaned.startswith("REPLACE_WITH_"):
            self._fernet: Fernet | None = None
        else:
            try:
                self._fernet = Fernet(cleaned.encode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                raise CredentialConfigurationError(
                    "Invalid CREDENTIAL_ENCRYPTION_KEY format. Expected 32 url-safe base64 Fernet key."
                ) from exc

    @property
    def is_configured(self) -> bool:
        return self._fernet is not None

    def encrypt(self, plaintext_secret: str) -> str:
        """Encrypt plaintext secret into an opaque token string."""
        cleaned = (plaintext_secret or "").strip()
        if not cleaned:
            return ""
        if self._fernet is None:
            raise CredentialConfigurationError(
                "CREDENTIAL_ENCRYPTION_KEY must be configured in backend/.env before storing secrets."
            )
        return self._fernet.encrypt(cleaned.encode("utf-8")).decode("utf-8")

    def decrypt(self, encrypted_token: str) -> str:
        """Decrypt token for internal runtime use only; never expose via APIs."""
        if not encrypted_token:
            return ""
        if self._fernet is None:
            raise CredentialConfigurationError("CREDENTIAL_ENCRYPTION_KEY is not configured.")
        try:
            return self._fernet.decrypt(encrypted_token.encode("utf-8")).decode("utf-8")
        except InvalidToken as exc:
            raise CredentialConfigurationError(
                "Stored credential could not be decrypted with the current key."
            ) from exc
