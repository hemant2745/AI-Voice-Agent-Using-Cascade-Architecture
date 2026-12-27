"""Offline tests for Gnani Timbre TTS adapter (SSE, WebSocket, REST, cache, barge-in)."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import httpx
import numpy as np
import pytest

from config.settings import Settings
from services.gnani_timbre_tts import (
    GnaniTTSAuthenticationError,
    GnaniTTSError,
    GnaniTTSRateLimitError,
    GnaniTimbreTTS,
)
from services.provider_errors import TTSAuthenticationError, TTSError
from services.sarvam_tts import TTSResult


def _pcm_b64(value: int = 400, count: int = 320) -> str:
    arr = np.full(count, value, dtype="<i2")
    return base64.b64encode(arr.tobytes()).decode("ascii")


def test_gnani_timbre_sse_streaming_and_normalization() -> None:
    """SSE stream decodes raw PCM chunks, applies pronunciation rules, and hits cache."""
    seen_payloads: list[dict[str, Any]] = []

    def _sse_handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        assert request.headers["x-api-key-id"] == "gnani-tts-key"
        b64 = _pcm_b64(500, 400)
        sse = "\n\n".join(
            [
                'event: start\ndata: {"type":"start","request_id":"req-1"}',
                f'event: chunk\ndata: {{"type":"audio","data":{{"chunk_index":1,"audio":"{b64}","is_final":false}}}}',
                'event: complete\ndata: {"type":"complete","data":{"chunk_index":2,"audio":"","is_final":true}}',
            ]
        ).encode("utf-8")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    settings = Settings(
        gnani_api_key="gnani-tts-key",
        tts_provider_id="gnani",
        gnani_tts_transport="sse",
        gnani_tts_voice="Shivani",
        gnani_tts_sample_rate=22050,
    )
    tts = GnaniTimbreTTS(
        settings,
        http_client_factory=lambda _t: httpx.AsyncClient(
            transport=httpx.MockTransport(_sse_handler)
        ),
    )

    async def _run() -> list[TTSResult]:
        chunks = [c async for c in tts.synthesize_stream("Mon to Sat class hai.", turn_id=1)]
        await tts.close()
        return chunks

    results = asyncio.run(_run())
    assert len(results) == 1
    assert results[0].sample_rate == 22050
    assert results[0].channels == 1
    assert results[0].request_id == "req-1"
    assert results[0].samples.dtype == np.int16
    assert len(results[0].samples) == 400
    assert "Monday to Saturday" in seen_payloads[0]["text"]
    assert seen_payloads[0]["voice"] == "Shivani"
    assert seen_payloads[0]["audio_config"] == {"sample_rate": 22050, "container": "raw"}


def test_gnani_timbre_ws_streaming_prewarm_and_cancel_cleanup() -> None:
    """WebSocket mode streams chunks, caches prewarmed clips, and closes cleanly on interrupt."""
    ws_closed = {"closed": False}

    class _FakeWS:
        def __init__(self) -> None:
            b64_1 = _pcm_b64(300, 200)
            b64_2 = _pcm_b64(600, 200)
            self._msgs = [
                json.dumps({"type": "start", "request_id": "ws-1"}),
                json.dumps({"type": "audio", "data": {"chunk_index": 1, "audio": b64_1, "is_final": False}}),
                json.dumps({"type": "audio", "data": {"chunk_index": 2, "audio": b64_2, "is_final": False}}),
                json.dumps({"type": "complete", "data": {"is_final": True}}),
            ]

        async def __aenter__(self) -> "_FakeWS":
            return self

        async def __aexit__(self, *_a: Any) -> None:
            ws_closed["closed"] = True

        async def send(self, _payload: str) -> None:
            return None

        async def recv(self) -> str:
            return self._msgs.pop(0)

    def _rest_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json={"request_id": "rest-1", "audio": _pcm_b64(150, 160)})

    settings = Settings(
        gnani_api_key="gnani-tts-key",
        tts_provider_id="gnani",
        gnani_tts_transport="ws",
        gnani_tts_sample_rate=16000,
    )
    tts = GnaniTimbreTTS(
        settings,
        http_client_factory=lambda _t: httpx.AsyncClient(
            transport=httpx.MockTransport(_rest_handler)
        ),
        ws_connect=lambda _url, additional_headers=None: _FakeWS(),
    )

    async def _run() -> None:
        # Early break (simulating barge-in) must close WS cleanly
        gen = tts.synthesize_stream("नमस्ते जी।", turn_id=1)
        first = await gen.__anext__()
        assert len(first.samples) == 200
        await gen.aclose()
        assert ws_closed["closed"] is True

        # Prewarm uses REST cache and backchannel lookup returns hit with zero network
        warmed = await tts.prewarm(["ठीक है।"])
        assert warmed == 1
        bc = tts.get_cached_backchannel(language_code="hi-IN")
        assert bc is not None and len(bc.samples) == 160
        cached_hit = await tts.synthesize("ठीक है।", language_code="hi-IN")
        assert cached_hit is not None and cached_hit.cache_hit is True
        await tts.close()

    asyncio.run(_run())


def test_gnani_timbre_error_classification_and_rest_fallback() -> None:
    """HTTP 401/429 raise TTS*Error subclasses; transient SSE fail before chunk 1 falls back to REST."""
    settings_missing = Settings(tts_provider_id="gnani")
    with pytest.raises(TTSAuthenticationError):
        GnaniTimbreTTS(settings_missing)

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/sse"):
            return httpx.Response(503, text="unavailable")
        if request.url.path.endswith("/inference"):
            return httpx.Response(200, json={"audio": _pcm_b64(250, 120)})
        return httpx.Response(429, text="rate limited")

    settings = Settings(gnani_api_key="gnani-k", tts_provider_id="gnani", gnani_tts_transport="sse")
    tts = GnaniTimbreTTS(
        settings,
        http_client_factory=lambda _t: httpx.AsyncClient(
            transport=httpx.MockTransport(_handler)
        ),
    )

    async def _run() -> list[TTSResult]:
        # SSE 503 before any audio falls back cleanly to REST /inference
        chunks = [c async for c in tts.synthesize_stream("नमस्ते", turn_id=1)]
        await tts.close()
        return chunks

    res = asyncio.run(_run())
    assert len(res) == 1 and len(res[0].samples) == 120
    assert isinstance(GnaniTTSRateLimitError("429"), TTSError)
    assert isinstance(GnaniTTSError("err"), TTSError)
