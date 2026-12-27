"""Stage 5 Step 4.3: Isolated staging Vobiz ProviderProfile setup & single GET /numbers probe.

Strictly enforces:
- CV_BACKEND_ENV_FILE=.env.staging (never falls back to development/production DB)
- Verified PostgreSQL database identity == `cv_voice_platform_staging`
- TELEPHONY_ENABLED=false throughout
- Non-echoing `getpass` local credential entry (never prints or logs secrets)
- Single read-only `GET /api/v1/Account/{auth_id}/numbers` with `max_retries=0`
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from sqlalchemy import select, text, update

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(REPO_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_DIR))

from app.core.config import BackendSettings, get_settings  # noqa: E402
from app.core.database import DatabaseManager  # noqa: E402
from app.core.security import (  # noqa: E402
    CredentialEncryptor,
    mask_credential,
    redact_sensitive_text,
)
from app.models.entities import ProviderProfile  # noqa: E402
from app.services.compliance_gate import (  # noqa: E402
    ALLOWED_AGENT_CLASSIFICATIONS,
    ALLOWED_NUMBER_CATEGORIES,
)
from telephony.base import TelephonyAuthError, TelephonyError, sanitize_telephony_text  # noqa: E402
from telephony.vobiz_client import VobizClientConfig, VobizRestClient  # noqa: E402

EXPECTED_STAGING_DB = "cv_voice_platform_staging"


@dataclass(frozen=True)
class Step43ProbeReport:
    confirmed_database: str
    telephony_enabled: bool
    profile_action: str
    profile_id: str
    provider_type: str
    provider_name: str
    number_category: str
    agent_calling_classification: str
    credentials_encrypted_in_db: bool
    credential_hint: str
    endpoint_tested: str
    http_status_code: int | None
    auth_succeeded: bool
    request_succeeded: bool
    numbers_count: int | None
    sanitized_error: str | None


def validate_staging_compliance_inputs(
    *,
    number_category: str,
    calling_classification: str,
) -> tuple[str, str]:
    cat = (number_category or "").strip()
    cls_type = (calling_classification or "").strip()
    if cat not in ALLOWED_NUMBER_CATEGORIES:
        allowed = ", ".join(sorted(ALLOWED_NUMBER_CATEGORIES))
        raise ValueError(f"Invalid --number-category '{cat}'. Allowed: {allowed}.")
    if cls_type not in ALLOWED_AGENT_CLASSIFICATIONS:
        allowed = ", ".join(sorted(ALLOWED_AGENT_CLASSIFICATIONS))
        raise ValueError(f"Invalid --calling-classification '{cls_type}'. Allowed: {allowed}.")
    if cat == "1601_service" and cls_type == "promotional":
        raise ValueError("Promotional classification cannot be paired with 1601_service.")
    return cat, cls_type


def load_strict_staging_settings() -> BackendSettings:
    os.environ["CV_BACKEND_ENV_FILE"] = ".env.staging"
    get_settings.cache_clear()
    settings = get_settings()
    if settings.app_env != "staging":
        raise RuntimeError(f"Expected app_env='staging', got '{settings.app_env}'.")
    if settings.telephony_enabled:
        raise RuntimeError("Refusing to run Step 4.3 while TELEPHONY_ENABLED=true.")
    parsed_db = urlparse(settings.database_url)
    db_path = (parsed_db.path or "").lstrip("/")
    if db_path != EXPECTED_STAGING_DB:
        raise RuntimeError(
            f"Refusing to connect to non-staging database URL target '{db_path}'."
        )
    return settings


async def _default_verify_db_identity(conn: Any, expected_db: str) -> str:
    db_name = str((await conn.execute(text("SELECT current_database()"))).scalar() or "").strip()
    if db_name != expected_db:
        raise RuntimeError(
            f"Database identity check failed: expected '{expected_db}', got '{db_name}'."
        )
    return db_name


async def run_staging_vobiz_connectivity_probe(
    *,
    settings: BackendSettings,
    auth_id: str,
    auth_token: str,
    from_number: str,
    number_category: str,
    calling_classification: str,
    expected_db: str = EXPECTED_STAGING_DB,
    verify_db_identity: Callable[[Any, str], Any] = _default_verify_db_identity,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> Step43ProbeReport:
    if settings.telephony_enabled:
        raise RuntimeError("TELEPHONY_ENABLED must remain false throughout Step 4.3.")

    clean_auth_id = (auth_id or "").strip()
    clean_token = (auth_token or "").strip()
    clean_from = (from_number or "").strip()
    if not clean_auth_id or not clean_token or not clean_from:
        raise ValueError("auth_id, auth_token, and from_number are all required.")

    cat, cls_type = validate_staging_compliance_inputs(
        number_category=number_category,
        calling_classification=calling_classification,
    )

    encryptor = CredentialEncryptor(settings.credential_encryption_key)
    if not encryptor.is_configured:
        raise RuntimeError("CREDENTIAL_ENCRYPTION_KEY is not configured in staging settings.")

    db_mgr = DatabaseManager(settings.database_url)
    try:
        # 1. Pre-flight database identity verification
        async with db_mgr.engine.connect() as conn:
            confirmed_db = await verify_db_identity(conn, expected_db)

        # 2. Create or safely reuse/update sandbox Vobiz ProviderProfile (encrypted secret only)
        encrypted_secret = encryptor.encrypt(clean_token)
        hint = mask_credential(clean_token)
        profile_cfg = {
            "auth_id": clean_auth_id,
            "from_number": clean_from,
            "number_category": cat,
            "agent_calling_classification": cls_type,
            "api_base_url": settings.vobiz_api_base_url,
            "sandbox": True,
        }

        async with db_mgr.session_factory() as session:
            existing = await session.scalar(
                select(ProviderProfile)
                .where(
                    ProviderProfile.provider_type == "telephony",
                    ProviderProfile.provider_name == "vobiz",
                )
                .order_by(ProviderProfile.is_default.desc(), ProviderProfile.created_at.asc())
                .limit(1)
            )
            await session.execute(
                update(ProviderProfile)
                .where(ProviderProfile.provider_type == "telephony")
                .values(is_default=False)
            )
            if existing is not None:
                existing.name = existing.name or "Vobiz Sandbox"
                existing.model_name = "vobiz-pstn"
                existing.configuration = profile_cfg
                existing.encrypted_credentials = encrypted_secret
                existing.credential_hint = hint
                existing.is_active = True
                existing.is_default = True
                profile = existing
                profile_action = "reused_and_updated"
            else:
                profile = ProviderProfile(
                    name="Vobiz Sandbox",
                    provider_type="telephony",
                    provider_name="vobiz",
                    model_name="vobiz-pstn",
                    configuration=profile_cfg,
                    encrypted_credentials=encrypted_secret,
                    credential_hint=hint,
                    is_active=True,
                    is_default=True,
                )
                session.add(profile)
                profile_action = "created"
            await session.commit()
            await session.refresh(profile)
            profile_id = profile.id

        # 3. Re-verify DB identity, load encrypted credentials via existing path, and decrypt
        async with db_mgr.engine.connect() as conn:
            confirmed_db = await verify_db_identity(conn, expected_db)

        async with db_mgr.session_factory() as session:
            loaded = await session.get(ProviderProfile, profile_id)
            if loaded is None:
                raise RuntimeError("Saved Vobiz sandbox ProviderProfile could not be reloaded.")
            raw_stored_cipher = str(loaded.encrypted_credentials or "")
            creds_encrypted_in_db = bool(raw_stored_cipher) and (clean_token not in raw_stored_cipher)
            if not creds_encrypted_in_db:
                raise RuntimeError("Stored credentials failed encryption verification.")
            resolved_token = encryptor.decrypt(raw_stored_cipher).strip()
            resolved_cfg = dict(loaded.configuration or {})
            resolved_auth_id = str(resolved_cfg.get("auth_id") or "").strip()
            resolved_api_base = str(resolved_cfg.get("api_base_url") or settings.vobiz_api_base_url).strip()

        if settings.telephony_enabled:
            raise RuntimeError("TELEPHONY_ENABLED became true unexpectedly; aborting.")

        # 4. Single read-only GET /Account/{auth_id}/numbers probe (zero automatic retries, block non-GET)
        captured_status: int | None = None

        async def _guard_request(request: httpx.Request) -> None:
            if request.method.upper() != "GET" or not request.url.path.rstrip("/").endswith("/numbers"):
                raise RuntimeError(
                    f"Prohibited Vobiz API request blocked by Step 4.3 guard: {request.method} {request.url.path}"
                )

        async def _capture_response(response: httpx.Response) -> None:
            nonlocal captured_status
            captured_status = response.status_code

        secrets_to_scrub = (clean_token, resolved_token, clean_auth_id, resolved_auth_id, clean_from)
        http_client = httpx.AsyncClient(
            transport=http_transport,
            timeout=httpx.Timeout(10.0, connect=5.0),
            event_hooks={"request": [_guard_request], "response": [_capture_response]},
        )
        vobiz_client = VobizRestClient(
            VobizClientConfig(
                auth_id=resolved_auth_id,
                auth_token=resolved_token,
                api_base_url=resolved_api_base,
                max_retries=0,
            ),
            http_client=http_client,
        )

        auth_succeeded = False
        request_succeeded = False
        numbers_count: int | None = None
        sanitized_error: str | None = None

        try:
            numbers = await vobiz_client.list_numbers()
            auth_succeeded = True
            request_succeeded = True
            numbers_count = len(numbers)
        except TelephonyAuthError as exc:
            auth_succeeded = False
            request_succeeded = False
            sanitized_error = redact_sensitive_text(
                sanitize_telephony_text(str(exc), secrets=secrets_to_scrub)
            )
        except TelephonyError as exc:
            # Non-auth HTTP error (e.g., 404/429/5xx) vs transport error
            auth_succeeded = captured_status is not None and captured_status not in (401, 403)
            request_succeeded = False
            sanitized_error = redact_sensitive_text(
                sanitize_telephony_text(str(exc), secrets=secrets_to_scrub)
            )
        except Exception as exc:  # noqa: BLE001
            auth_succeeded = False
            request_succeeded = False
            sanitized_error = redact_sensitive_text(
                sanitize_telephony_text(f"{type(exc).__name__}: {exc}", secrets=secrets_to_scrub)
            )
        finally:
            await http_client.aclose()

        return Step43ProbeReport(
            confirmed_database=confirmed_db,
            telephony_enabled=bool(settings.telephony_enabled),
            profile_action=profile_action,
            profile_id=str(profile_id),
            provider_type="telephony",
            provider_name="vobiz",
            number_category=cat,
            agent_calling_classification=cls_type,
            credentials_encrypted_in_db=creds_encrypted_in_db,
            credential_hint=hint,
            endpoint_tested=f"GET {resolved_api_base.rstrip('/')}/Account/<REDACTED>/numbers",
            http_status_code=captured_status,
            auth_succeeded=auth_succeeded,
            request_succeeded=request_succeeded,
            numbers_count=numbers_count,
            sanitized_error=sanitized_error,
        )
    finally:
        await db_mgr.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 5 Step 4.3: Configure staging Vobiz profile securely and run single GET /numbers probe."
    )
    parser.add_argument(
        "--number-category",
        required=True,
        choices=sorted(ALLOWED_NUMBER_CATEGORIES),
        help="Approved Indian telecom number category for the sandbox from_number.",
    )
    parser.add_argument(
        "--calling-classification",
        required=True,
        choices=sorted(ALLOWED_AGENT_CLASSIFICATIONS),
        help="Approved agent calling classification.",
    )
    args = parser.parse_args()

    settings = load_strict_staging_settings()
    print(f"Target environment: app_env={settings.app_env}, TELEPHONY_ENABLED={settings.telephony_enabled}")
    print("Enter Vobiz sandbox credentials locally (input is hidden / non-echoing):")
    auth_id = getpass.getpass("  Vobiz Auth ID (hidden): ").strip()
    auth_token = getpass.getpass("  Vobiz Auth Token (hidden): ").strip()
    from_number = getpass.getpass("  Sandbox From Number (hidden): ").strip()

    report = asyncio.run(
        run_staging_vobiz_connectivity_probe(
            settings=settings,
            auth_id=auth_id,
            auth_token=auth_token,
            from_number=from_number,
            number_category=args.number_category,
            calling_classification=args.calling_classification,
        )
    )
    print("\n=== Stage 5 Step 4.3 Sanitized Connectivity Result ===")
    print(json.dumps(report.__dict__, indent=2))
    return 0 if report.request_succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
