"""Independent Sarvam AI connectivity verification test."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest
from sarvamai import SarvamAI
from sarvamai.core.api_error import ApiError
from sarvamai.errors import ForbiddenError, TooManyRequestsError, UnauthorizedError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ConfigurationError, load_settings


def verify_sarvam_connection() -> tuple[bool, str]:
    """Verify Sarvam AI SDK authentication using a minimal text API request."""
    try:
        settings = load_settings(require_api_keys=False)
    except ConfigurationError as exc:
        return False, f"Configuration error: {exc}"

    if not settings.sarvam_api_key:
        return (
            False,
            "Missing SARVAM_API_KEY in .env. Set SARVAM_API_KEY before running this connectivity check.",
        )

    try:
        client = SarvamAI(api_subscription_key=settings.sarvam_api_key)
        response = client.text.identify_language(
            input="Hello, welcome to College Vidya."
        )
        return (
            True,
            f"Sarvam AI connectivity verified (detected language_code={response.language_code}).",
        )
    except (UnauthorizedError, ForbiddenError) as exc:
        return False, f"Sarvam authentication failed (status={exc.status_code}): verify SARVAM_API_KEY."
    except TooManyRequestsError as exc:
        return False, f"Sarvam rate limit/quota exceeded (status={exc.status_code})."
    except ApiError as exc:
        return False, f"Sarvam API error (status={exc.status_code}): {exc.body}"
    except (httpx.HTTPError, OSError) as exc:
        return False, f"Network error while contacting Sarvam AI: {type(exc).__name__}: {exc}"


def test_sarvam_connection() -> None:
    """Pytest wrapper for Sarvam AI connectivity verification."""
    settings = load_settings(require_api_keys=False)
    if not settings.sarvam_api_key:
        pytest.skip("SARVAM_API_KEY is not configured in .env")

    success, message = verify_sarvam_connection()
    assert success, message


if __name__ == "__main__":
    ok, status_message = verify_sarvam_connection()
    print(status_message)
    raise SystemExit(0 if ok else 1)
