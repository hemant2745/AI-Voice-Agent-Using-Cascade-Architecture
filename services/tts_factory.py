"""Factory for constructing the configured TTS provider."""

from __future__ import annotations

from config.settings import ConfigurationError, Settings
from services.gnani_timbre_tts import GnaniTimbreTTS
from services.provider_errors import TTSProvider
from services.sarvam_tts import SarvamTTS

SUPPORTED_TTS_PROVIDERS = frozenset({"sarvam", "gnani"})


def build_tts_provider(
    settings: Settings,
    *,
    honor_main_overrides: bool = True,
) -> TTSProvider:
    """Instantiate the configured TTS provider (`sarvam` or `gnani`)."""
    from runtime._compat import resolve_main_attr

    provider_id = (getattr(settings, "tts_provider_id", "sarvam") or "sarvam").strip().lower()
    if provider_id == "sarvam":
        tts_cls = (
            resolve_main_attr("SarvamTTS", SarvamTTS)
            if honor_main_overrides
            else SarvamTTS
        )
        return tts_cls(settings)
    if provider_id == "gnani":
        gnani_cls = (
            resolve_main_attr("GnaniTimbreTTS", GnaniTimbreTTS)
            if honor_main_overrides
            else GnaniTimbreTTS
        )
        return gnani_cls(settings)
    allowed = ", ".join(sorted(SUPPORTED_TTS_PROVIDERS))
    raise ConfigurationError(
        f"Unsupported TTS_PROVIDER '{provider_id}'. Supported values: {allowed}."
    )
