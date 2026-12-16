"""Independent Sarvam AI Bulbul v4 Flash TTS connectivity verification test."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ConfigurationError, load_settings
from services.sarvam_tts import SarvamTTS, SarvamTTSError


def verify_sarvam_tts_connection(*, play_audio: bool = False) -> tuple[bool, str]:
    """Verify Sarvam Bulbul v4 Flash TTS with English and Hindi prompts."""
    try:
        settings = load_settings(require_api_keys=False, require_gemini=False)
    except ConfigurationError as exc:
        return False, f"Configuration error: {exc}"

    if not settings.sarvam_api_key:
        return (
            False,
            "Missing SARVAM_API_KEY in .env. Set SARVAM_API_KEY before running this TTS check.",
        )

    async def _run() -> tuple[bool, str]:
        tts = SarvamTTS(settings)
        try:
            en_res = await tts.synthesize(
                "Hello! Welcome to College Vidya.", turn_id=1
            )
            hi_res = await tts.synthesize(
                "नमस्ते! मैं सारा बोल रही हूँ।", turn_id=2
            )
            if en_res is None or hi_res is None:
                return False, "Sarvam TTS returned None for non-empty input."

            if play_audio:
                from audio.speaker import SpeakerPlayer

                speaker = SpeakerPlayer()
                await speaker.play(
                    en_res.samples, en_res.sample_rate, en_res.channels, turn_id=1
                )
                await speaker.play(
                    hi_res.samples, hi_res.sample_rate, hi_res.channels, turn_id=2
                )

            return (
                True,
                f"Sarvam TTS verified (model={settings.sarvam_tts_model}, "
                f"speaker={settings.sarvam_tts_speaker}, "
                f"en_dur={en_res.duration_seconds:.2f}s @ {en_res.sample_rate}Hz, "
                f"hi_dur={hi_res.duration_seconds:.2f}s @ {hi_res.sample_rate}Hz).",
            )
        except SarvamTTSError as exc:
            return False, str(exc)
        finally:
            await tts.close()

    return asyncio.run(_run())


def test_sarvam_tts_connection() -> None:
    """Pytest wrapper for live Sarvam TTS connectivity verification."""
    settings = load_settings(require_api_keys=False, require_gemini=False)
    if not settings.sarvam_api_key:
        pytest.skip("SARVAM_API_KEY is not configured in .env")

    success, message = verify_sarvam_tts_connection(play_audio=False)
    assert success, message


if __name__ == "__main__":
    play = "--play" in sys.argv
    ok, status_message = verify_sarvam_tts_connection(play_audio=play)
    print(status_message)
    raise SystemExit(0 if ok else 1)
