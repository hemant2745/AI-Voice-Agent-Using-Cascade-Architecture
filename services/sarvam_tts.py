"""Sarvam AI Text-to-Speech (Bulbul v4 Flash) async service."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import logging
import re
import time
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np
from sarvamai import AsyncSarvamAI
from sarvamai.core.api_error import ApiError
from sarvamai.errors import (
    BadRequestError,
    ForbiddenError,
    GatewayTimeoutError,
    RequestTimeoutError,
    TooManyRequestsError,
    UnauthorizedError,
)

from config.settings import Settings

logger = logging.getLogger("college_vidya_agent.sarvam_tts")

MAX_TTS_CHARS_PER_REQUEST = 2400


class SarvamTTSError(RuntimeError):
    """Base error for Sarvam Text-to-Speech operations."""


class SarvamTTSAuthenticationError(SarvamTTSError):
    """Raised when Sarvam API key is missing or rejected."""


class SarvamTTSConfigurationError(SarvamTTSError):
    """Raised when Sarvam rejects TTS parameters (speaker, codec, language, etc.)."""


class SarvamTTSRateLimitError(SarvamTTSError):
    """Raised when Sarvam TTS rate limit or quota is exceeded."""


class SarvamTTSTimeoutError(SarvamTTSError):
    """Raised when a Sarvam TTS request times out."""


class SarvamTTSNetworkError(SarvamTTSError):
    """Raised on network/transport errors while contacting Sarvam TTS."""


class SarvamTTSAudioError(SarvamTTSError):
    """Raised when Sarvam returns empty, malformed, or undecodable audio."""


@dataclass(frozen=True)
class TTSResult:
    """Decoded playback-ready TTS audio buffer and metadata."""

    samples: np.ndarray
    sample_rate: int
    channels: int
    language_code: str
    duration_seconds: float
    request_id: str | None = None


def detect_text_language(text: str) -> str:
    """Select Sarvam TTS BCP-47 language code from response script.

    Uses `hi-IN` when Devanagari characters are present (Hindi or mixed
    Devanagari+English) and `en-IN` for Latin-script English text. Preserves
    the original text without translation or transliteration.
    """
    has_devanagari = any("\u0900" <= ch <= "\u097f" for ch in text)
    return "hi-IN" if has_devanagari else "en-IN"


_WEEKDAY_ABBREV_MAP: dict[str, str] = {
    "mon": "Monday",
    "tue": "Tuesday",
    "tues": "Tuesday",
    "wed": "Wednesday",
    "thu": "Thursday",
    "thur": "Thursday",
    "thurs": "Thursday",
    "fri": "Friday",
    "sat": "Saturday",
    "sun": "Sunday",
}

_WEEKDAY_TOKEN_PATTERN = r"(?:mon|tues?|wed|thurs?|thur|fri|sat|sun)\.?"
_WEEKDAY_RANGE_RE = re.compile(
    rf"\b({_WEEKDAY_TOKEN_PATTERN})\s*(?P<sep>-|–|—|\bto\b|से)\s*({_WEEKDAY_TOKEN_PATTERN})\b",
    flags=re.IGNORECASE,
)
# Expand TitleCase/UPPERCASE weekday abbreviations anywhere (e.g., Mon, MON, Sat, SAT),
# and lowercase unambiguous abbreviations (mon, tue, tues, thu, thur, thurs, fri) without
# touching normal lowercase English words like "sat", "sun", or "wed".
_WEEKDAY_CASE_SENSITIVE_RE = re.compile(
    r"\b(Mon|MON|Tue|TUE|Tues|TUES|Wed|WED|Thu|THU|Thur|THUR|Thurs|THURS|Fri|FRI|Sat|SAT|Sun|SUN)(?=\s|$|[.,;:!?।\-–—/])"
)
_WEEKDAY_UNAMBIGUOUS_LOWER_RE = re.compile(
    r"\b(mon|tue|tues|thu|thur|thurs|fri)(?=\s|$|[.,;:!?।\-–—/])"
)


def expand_weekday_abbreviations_for_tts(text: str) -> str:
    """Expand abbreviated weekday names (`Mon-Sat`, `MON`, `Sat`) for natural TTS pronunciation."""
    if not text:
        return text

    def _expand_token(raw: str) -> str:
        key = raw.rstrip(".").lower()
        return _WEEKDAY_ABBREV_MAP.get(key, raw)

    def _expand_range(match: re.Match[str]) -> str:
        sep = match.group("sep")
        connector = "से" if sep == "से" else "to"
        return f"{_expand_token(match.group(1))} {connector} {_expand_token(match.group(3))}"

    normalized = _WEEKDAY_RANGE_RE.sub(_expand_range, text)
    normalized = _WEEKDAY_CASE_SENSITIVE_RE.sub(
        lambda m: _expand_token(m.group(1)),
        normalized,
    )
    normalized = _WEEKDAY_UNAMBIGUOUS_LOWER_RE.sub(
        lambda m: _expand_token(m.group(1)),
        normalized,
    )
    return normalized


def select_tts_language(text: str, language_mode: str = "auto") -> str:
    """Resolve the TTS language code from `language_mode` and `text`."""
    cleaned_mode = language_mode.strip()
    if cleaned_mode and cleaned_mode.lower() != "auto":
        return cleaned_mode
    return detect_text_language(text)


def split_tts_text(text: str, max_chars: int = MAX_TTS_CHARS_PER_REQUEST) -> list[str]:
    """Split long text into chunks within Sarvam's character limit."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    remaining = cleaned
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        split_at = max(
            window.rfind(". "),
            window.rfind("। "),
            window.rfind("! "),
            window.rfind("? "),
            window.rfind("\n"),
            window.rfind(" "),
        )
        if split_at <= 0:
            split_at = max_chars
        else:
            split_at += 1
        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].strip()

    if remaining:
        chunks.append(remaining)
    return chunks


def _decode_single_wav(wav_bytes: bytes) -> tuple[np.ndarray, int, int]:
    """Decode an in-memory WAV byte buffer into an int16 NumPy array."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            frame_count = wf.getnframes()
            raw_pcm = wf.readframes(frame_count)
    except (wave.Error, EOFError) as exc:
        raise SarvamTTSAudioError(f"Invalid WAV audio payload from Sarvam TTS: {exc}") from exc

    if channels <= 0 or sample_rate <= 0 or frame_count <= 0 or not raw_pcm:
        raise SarvamTTSAudioError("Sarvam TTS returned an empty WAV audio buffer.")
    if sampwidth != 2:
        raise SarvamTTSAudioError(
            f"Unsupported WAV sample width ({sampwidth * 8}-bit); expected 16-bit PCM."
        )

    samples = np.frombuffer(raw_pcm, dtype="<i2").copy()
    if channels > 1:
        samples = samples.reshape(-1, channels)
    return samples, sample_rate, channels


def decode_tts_audio(
    audios: Sequence[str],
    *,
    codec: str = "wav",
    default_sample_rate: int = 22050,
) -> tuple[np.ndarray, int, int, float]:
    """Decode Base64 audio strings returned by Sarvam TTS into playback-ready PCM."""
    if not audios:
        raise SarvamTTSAudioError("Sarvam TTS returned no audio clips.")

    decoded_segments: list[np.ndarray] = []
    resolved_rate: int | None = None
    resolved_channels: int | None = None
    normalized_codec = codec.strip().lower()

    for encoded in audios:
        if not isinstance(encoded, str) or not encoded.strip():
            raise SarvamTTSAudioError("Sarvam TTS returned an empty audio string.")
        try:
            raw_bytes = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise SarvamTTSAudioError("Sarvam TTS returned invalid Base64 audio data.") from exc

        if not raw_bytes:
            raise SarvamTTSAudioError("Decoded Sarvam TTS audio buffer is empty.")

        if normalized_codec == "wav":
            seg, rate, ch = _decode_single_wav(raw_bytes)
        elif normalized_codec == "linear16":
            if len(raw_bytes) % 2 != 0:
                raise SarvamTTSAudioError("Invalid linear16 audio buffer length.")
            seg = np.frombuffer(raw_bytes, dtype="<i2").copy()
            rate = default_sample_rate
            ch = 1
        else:
            raise SarvamTTSConfigurationError(
                f"Unsupported TTS playback codec '{codec}'."
            )

        if resolved_rate is None:
            resolved_rate = rate
            resolved_channels = ch
        elif rate != resolved_rate or ch != resolved_channels:
            raise SarvamTTSAudioError("Inconsistent audio stream parameters across TTS segments.")

        decoded_segments.append(seg)

    assert resolved_rate is not None and resolved_channels is not None
    combined = (
        decoded_segments[0]
        if len(decoded_segments) == 1
        else np.concatenate(decoded_segments, axis=0)
    )
    duration_s = len(combined) / float(resolved_rate)
    return combined, resolved_rate, resolved_channels, duration_s


def _classify_tts_exception(exc: Exception) -> SarvamTTSError:
    """Classify Sarvam SDK / transport errors without exposing API keys or headers."""
    if isinstance(exc, SarvamTTSError):
        return exc

    if isinstance(exc, (UnauthorizedError, ForbiddenError)):
        return SarvamTTSAuthenticationError(
            f"Sarvam TTS authentication failed (HTTP {exc.status_code}). Verify SARVAM_API_KEY in .env."
        )

    if isinstance(exc, TooManyRequestsError):
        return SarvamTTSRateLimitError(
            f"Sarvam TTS rate limit or quota exceeded (HTTP {exc.status_code})."
        )

    if isinstance(exc, BadRequestError):
        body = exc.body if exc.body is not None else "Invalid TTS request parameters."
        return SarvamTTSConfigurationError(
            f"Sarvam TTS rejected request parameters (HTTP {exc.status_code}): {body}"
        )

    if isinstance(exc, (RequestTimeoutError, GatewayTimeoutError, asyncio.TimeoutError, TimeoutError, httpx.TimeoutException)):
        return SarvamTTSTimeoutError("Sarvam TTS request timed out.")

    if isinstance(exc, ApiError):
        status = getattr(exc, "status_code", None)
        body = getattr(exc, "body", None) or "No details provided."
        if status in (401, 403):
            return SarvamTTSAuthenticationError(
                f"Sarvam TTS authentication failed (HTTP {status}). Verify SARVAM_API_KEY in .env."
            )
        if status == 429:
            return SarvamTTSRateLimitError(
                f"Sarvam TTS rate limit or quota exceeded (HTTP {status})."
            )
        if status == 400:
            return SarvamTTSConfigurationError(
                f"Sarvam TTS configuration error (HTTP {status}): {body}"
            )
        return SarvamTTSError(f"Sarvam TTS API error (HTTP {status}): {body}")

    if isinstance(exc, (httpx.HTTPError, OSError)):
        return SarvamTTSNetworkError(
            f"Network error contacting Sarvam TTS: {type(exc).__name__}: {exc}"
        )

    return SarvamTTSError(f"Unexpected Sarvam TTS error ({type(exc).__name__}): {exc}")


class SarvamTTS:
    """Async Sarvam AI Bulbul v4 Flash Text-to-Speech client."""

    def __init__(
        self,
        settings: Settings,
        *,
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if not settings.sarvam_api_key:
            raise SarvamTTSAuthenticationError(
                "Missing SARVAM_API_KEY in .env. Set SARVAM_API_KEY before using TTS."
            )

        self._settings = settings
        self._client_factory = client_factory or (
            lambda api_key: AsyncSarvamAI(
                api_subscription_key=api_key,
                timeout=float(settings.sarvam_tts_timeout_seconds),
            )
        )
        self._client: Any = self._client_factory(settings.sarvam_api_key)

    async def synthesize(
        self,
        text: str,
        *,
        turn_id: int | None = None,
        language_code: str | None = None,
    ) -> TTSResult | None:
        """Synthesize speech audio from `text` using Bulbul v4 Flash.

        Returns None without calling Sarvam when `text` is empty/whitespace.
        """
        cleaned = expand_weekday_abbreviations_for_tts(text.strip())
        if not cleaned:
            logger.debug("Skipping empty text before Sarvam TTS call.")
            return None

        resolved_lang = language_code or select_tts_language(
            cleaned, self._settings.sarvam_tts_language_mode
        )
        turn_label = f"TURN {turn_id:03d}" if turn_id is not None else "TURN ---"
        text_chunks = split_tts_text(cleaned)
        request_timeout = float(self._settings.sarvam_tts_timeout_seconds)

        logger.info(
            "[%s] Sending TTS request (model=%s, speaker=%s, lang=%s, codec=%s, chunks=%d).",
            turn_label,
            self._settings.sarvam_tts_model,
            self._settings.sarvam_tts_speaker,
            resolved_lang,
            self._settings.sarvam_tts_output_codec,
            len(text_chunks),
        )
        started_at = time.perf_counter()

        all_encoded_audios: list[str] = []
        last_request_id: str | None = None

        try:
            for chunk_text in text_chunks:
                response = await asyncio.wait_for(
                    self._client.text_to_speech.convert(
                        text=chunk_text,
                        language_code=resolved_lang,
                        speaker=self._settings.sarvam_tts_speaker,
                        model=self._settings.sarvam_tts_model,
                        output_audio_codec=self._settings.sarvam_tts_output_codec,
                        pace=self._settings.sarvam_tts_pace,
                        pitch=self._settings.sarvam_tts_pitch,
                        loudness=self._settings.sarvam_tts_loudness,
                        temperature=self._settings.sarvam_tts_temperature,
                    ),
                    timeout=request_timeout + 2.0,
                )
                audios = getattr(response, "audios", None)
                if not audios:
                    raise SarvamTTSAudioError("Sarvam TTS response contained no audio.")
                all_encoded_audios.extend(audios)
                last_request_id = getattr(response, "request_id", None)

            samples, sample_rate, channels, audio_duration_s = decode_tts_audio(
                all_encoded_audios,
                codec=self._settings.sarvam_tts_output_codec,
            )
        except Exception as exc:
            duration_s = time.perf_counter() - started_at
            classified = _classify_tts_exception(exc)
            logger.error(
                "[%s] Sarvam TTS failed after %.2fs: %s",
                turn_label,
                duration_s,
                classified,
            )
            raise classified from exc

        duration_s = time.perf_counter() - started_at
        logger.info(
            "[%s] Sarvam TTS succeeded in %.2fs (audio_duration=%.2fs, sample_rate=%d Hz, request_id=%s).",
            turn_label,
            duration_s,
            audio_duration_s,
            sample_rate,
            last_request_id,
        )
        return TTSResult(
            samples=samples,
            sample_rate=sample_rate,
            channels=channels,
            language_code=resolved_lang,
            duration_seconds=audio_duration_s,
            request_id=last_request_id,
        )

    async def close(self) -> None:
        """Close any underlying async HTTP client resources."""
        client_wrapper = getattr(self._client, "_client_wrapper", None)
        httpx_client = getattr(client_wrapper, "httpx_client", None)
        aclose = getattr(httpx_client, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring error closing SarvamTTS HTTP client: %s", exc)
