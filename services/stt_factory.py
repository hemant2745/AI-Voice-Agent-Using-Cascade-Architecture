"""Factory for constructing the configured real-time STT provider."""

from __future__ import annotations

from config.settings import ConfigurationError, Settings
from services.gnani_prisma_stt import GnaniPrismaSTT
from services.provider_errors import STTProvider
from services.sarvam_stt import SarvamSTT

SUPPORTED_STT_PROVIDERS = frozenset({"sarvam", "gnani"})


def build_stt_provider(
    settings: Settings,
    *,
    honor_main_overrides: bool = True,
) -> STTProvider:
    """Instantiate the configured STT provider (`sarvam` or `gnani`)."""
    from runtime._compat import resolve_main_attr

    provider_id = (getattr(settings, "stt_provider_id", "sarvam") or "sarvam").strip().lower()
    if provider_id == "sarvam":
        stt_cls = (
            resolve_main_attr("SarvamSTT", SarvamSTT)
            if honor_main_overrides
            else SarvamSTT
        )
        return stt_cls(settings)
    if provider_id == "gnani":
        gnani_cls = (
            resolve_main_attr("GnaniPrismaSTT", GnaniPrismaSTT)
            if honor_main_overrides
            else GnaniPrismaSTT
        )
        return gnani_cls(settings)
    allowed = ", ".join(sorted(SUPPORTED_STT_PROVIDERS))
    raise ConfigurationError(
        f"Unsupported STT_PROVIDER '{provider_id}'. Supported values: {allowed}."
    )
