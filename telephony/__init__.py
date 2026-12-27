"""Provider-agnostic telephony contracts and Vobiz transport/REST adapters."""

from telephony.base import (
    CallInitiationResult,
    TelephonyAuthError,
    TelephonyCallDirection,
    TelephonyCallRecord,
    TelephonyCallStatus,
    TelephonyConfigurationError,
    TelephonyError,
    TelephonyEvent,
    TelephonyPermanentError,
    TelephonyProvider,
    TelephonyRateLimitError,
    TelephonyRetryableError,
    TelephonyTimeoutError,
)
from telephony.vobiz_client import (
    VobizClientConfig,
    VobizRestClient,
    build_vobiz_stream_xml,
    verify_vobiz_webhook_request,
)

_LAZY_TRANSPORT_EXPORTS = frozenset(
    {
        "VobizAudioInputSource",
        "VobizAudioOutputSink",
        "VobizCallSessionBridge",
    }
)


def __getattr__(name: str):
    if name in _LAZY_TRANSPORT_EXPORTS:
        from telephony import vobiz_transport

        return getattr(vobiz_transport, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "CallInitiationResult",
    "TelephonyAuthError",
    "TelephonyCallDirection",
    "TelephonyCallRecord",
    "TelephonyCallStatus",
    "TelephonyConfigurationError",
    "TelephonyError",
    "TelephonyEvent",
    "TelephonyPermanentError",
    "TelephonyProvider",
    "TelephonyRateLimitError",
    "TelephonyRetryableError",
    "TelephonyTimeoutError",
    "VobizAudioInputSource",
    "VobizAudioOutputSink",
    "VobizCallSessionBridge",
    "VobizClientConfig",
    "VobizRestClient",
    "build_vobiz_stream_xml",
    "verify_vobiz_webhook_request",
]
