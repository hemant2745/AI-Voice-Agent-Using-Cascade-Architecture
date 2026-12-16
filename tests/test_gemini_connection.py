"""Independent Google Gemini connectivity verification test (Interactions API)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import httpx
import httpx2
import pytest
from google import genai
from google.genai import _interactions as interactions_errors
from google.genai import errors as genai_errors
from google.genai import types as genai_types

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ConfigurationError, load_settings
from services.gemini_llm import _extract_error_message, _extract_response_text


def verify_gemini_connection() -> tuple[bool, str]:
    """Verify Google GenAI SDK Interactions API connectivity using a minimal prompt."""
    try:
        settings = load_settings(require_api_keys=False, require_gemini=False)
    except ConfigurationError as exc:
        return False, f"Configuration error: {exc}"

    if not settings.gemini_api_key:
        return (
            False,
            "Missing GEMINI_API_KEY in .env. Set GEMINI_API_KEY before running this connectivity check.",
        )

    if not settings.gemini_model:
        return (
            False,
            "Missing GEMINI_MODEL in .env. Set GEMINI_MODEL (e.g., gemini-4-hydrogen).",
        )

    started_at = time.perf_counter()
    try:
        client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=genai_types.HttpOptions(
                retry_options=genai_types.HttpRetryOptions(attempts=1)
            ),
        )
        interaction = client.interactions.create(
            model=settings.gemini_model,
            store=False,
            timeout=settings.gemini_timeout_seconds,
            input="Reply with one short greeting sentence from College Vidya.",
        )
        duration_s = time.perf_counter() - started_at
        reply_text = _extract_response_text(interaction)
        return (
            True,
            f"Gemini connectivity verified (model={settings.gemini_model}, duration={duration_s:.2f}s). Response: {reply_text}",
        )
    except (
        interactions_errors.AuthenticationError,
        interactions_errors.PermissionDeniedError,
    ) as exc:
        return False, f"Gemini authentication failed (status={exc.status_code}): verify GEMINI_API_KEY."
    except interactions_errors.NotFoundError as exc:
        return False, f"Gemini model '{settings.gemini_model}' not found (status={exc.status_code}): {_extract_error_message(exc)}"
    except interactions_errors.RateLimitError as exc:
        return False, f"Gemini quota or rate limit exceeded (status={exc.status_code}): {_extract_error_message(exc)}"
    except interactions_errors.APITimeoutError:
        duration_s = time.perf_counter() - started_at
        return False, f"Gemini request timed out after {duration_s:.2f}s for model '{settings.gemini_model}'."
    except interactions_errors.APIError as exc:
        status_code = getattr(exc, "status_code", None)
        return False, f"Gemini API error (status={status_code}): {_extract_error_message(exc)}"
    except genai_errors.APIError as exc:
        status_code = getattr(exc, "code", None)
        return False, f"Gemini API error (code={status_code}): {exc.message}"
    except (httpx.HTTPError, httpx2.HTTPError, OSError) as exc:
        return False, f"Network error while contacting Gemini: {type(exc).__name__}: {exc}"


def test_gemini_connection() -> None:
    """Pytest wrapper for Google Gemini Interactions API connectivity verification."""
    settings = load_settings(require_api_keys=False, require_gemini=False)
    if not settings.gemini_api_key:
        pytest.skip("GEMINI_API_KEY is not configured in .env")

    success, message = verify_gemini_connection()
    assert success, message


if __name__ == "__main__":
    ok, status_message = verify_gemini_connection()
    print(status_message)
    raise SystemExit(0 if ok else 1)
