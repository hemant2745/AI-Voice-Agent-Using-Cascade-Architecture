"""Two-way real-time voice call loop, VAD/barge-in gating, TTS streaming, and display."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import sys
import threading
import time
import uuid
import weakref
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from audio.audio_utils import calculate_pcm_rms, format_volume_meter
from audio.microphone import MicrophoneError, MicrophoneInput, get_windows_mic_mute_state
from audio.speaker import SpeakerPlaybackError, SpeakerPlayer
from audio.vad import BargeInDetector, VoiceActivityDetector
from audio_processing import (
    NoiseCancellationError,
    RealtimeNoiseCanceller,
    build_noise_canceller_from_settings,
)
from config.settings import ConfigurationError, Settings
from conversation.barge_in import (
    BargeInTranscriptDecision,
    SentenceAwareBargeInController,
    count_meaningful_words,
    is_probable_agent_echo,
)
from conversation.filters import (
    is_meaningless_filler,
    is_punctuation_only,
    is_valid_short_response,
    sanitize_partial_transcript,
)
from conversation.sentence_splitter import IncrementalSentenceSplitter
from conversation.state import ConversationState, ConversationStateManager
from engine import (
    ConversationEngine,
    GenericRoleAdapter,
    LoadedPrompt,
    PostAdmissionContextAdapter,
    PreCounsellingAdapter,
    TurnRoleAdapter,
    format_opening_greeting,
    load_agent_prompt,
)
from engine.conversation_engine import compose_system_instruction
from llm import (
    FallbackLLMRouter,
    GeminiProvider,
    LLMConfigurationError,
    LLMError,
    LLMRequest,
    LLMServiceError,
    LLMTimeoutError,
    build_fallback_llm_provider,
    build_primary_llm_provider,
)
from runtime._compat import resolve_main_attr
from runtime.agent_loading import (
    _build_general_mode_runtime_context,
    _build_post_admission_adapter,
)
from runtime.summary_runner import _finalize_and_export_post_call_summary
from runtime.transports import (
    AudioInputSource,
    AudioOutputSink,
    CallEventSink,
    CallSessionContext,
    LocalDesktopAudioInput,
    LocalDesktopAudioOutput,
    LocalDesktopCallEventSink,
)
from security import (
    OutputGateAction,
    OutputGateResult,
    OutputSecurityGate,
    SecurityPolicy,
    SecurityState,
)
from services.gemini_llm import (
    GeminiAuthenticationError,
    GeminiConfigurationError,
    GeminiLLM,
    GeminiLLMError,
    GeminiServiceError,
    GeminiTimeoutError,
)
from services.provider_errors import (
    STTAuthenticationError,
    STTConfigurationError,
    STTConnectionError,
    STTRateLimitError,
    TTSAuthenticationError,
    TTSError,
)
from services.sarvam_stt import (
    SarvamAuthenticationError,
    SarvamConfigurationError,
    SarvamConnectionError,
    SarvamRateLimitError,
    SarvamSTT,
    TranscriptEvent,
)
from services.sarvam_tts import (
    SarvamTTS,
    SarvamTTSAuthenticationError,
    SarvamTTSError,
    TTSResult,
    prepare_tts_text_and_language,
)
from services.stt_factory import build_stt_provider
from services.tts_factory import build_tts_provider
from storage import (
    CallMode,
    SessionOutcome,
    Speaker,
    SQLiteCallStorage,
    sanitize_text_for_storage,
    sanitize_transcript_for_log,
)
from storage.models import sanitize_error_message, utc_now_iso
from workflows.models import StudentContext
from workflows.post_admission import PostAdmissionWorkflow

MAX_CONSECUTIVE_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 1.0
HEALTHY_SESSION_RESET_SECONDS = 10.0
SILENCE_RMS_THRESHOLD = 15.0
SUSTAINED_SILENCE_CHUNKS = 30  # ~3.0 seconds at 100 ms chunks
GEMINI_503_FALLBACK_TEXT = (
    "I am having a brief connection issue right now. Could you please say that again?"
)
GEMINI_TIMEOUT_FALLBACK_TEXT = "One moment, could you please repeat that?"
GEMINI_TIMEOUT_FALLBACK_TEXT_HI = "एक मिनट, क्या आप कृपया फिर से बोल सकते हैं?"


def _is_llm_503_error(exc: BaseException) -> bool:
    """Return True when `exc` represents an HTTP 503 service-unavailable error."""
    return getattr(exc, "status_code", None) == 503 or "503" in str(exc)


def _is_llm_timeout_error(exc: BaseException) -> bool:
    """Return True when `exc` represents a first-token or request timeout."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, LLMTimeoutError, GeminiTimeoutError)):
        return True
    category_val = getattr(getattr(exc, "category", None), "value", None)
    if category_val == "timeout":
        return True
    return "timed out" in str(exc).lower() or "timeout" in type(exc).__name__.lower()


def _select_llm_fallback_text(
    exc: BaseException,
    *,
    active_language: str | None = None,
) -> str:
    """Select concise spoken fallback text when primary/fallback LLM returns 503 or times out."""
    if _is_llm_503_error(exc):
        return GEMINI_503_FALLBACK_TEXT
    if (active_language or "").lower().startswith("hi"):
        return GEMINI_TIMEOUT_FALLBACK_TEXT_HI
    return GEMINI_TIMEOUT_FALLBACK_TEXT


def _snapshot_llm_history(gemini: Any) -> tuple[Any, list[Any] | None]:
    """Capture a lightweight rollback snapshot of router or raw client history."""
    snap_fn = getattr(gemini, "snapshot_history", None)
    if callable(snap_fn):
        return ("router", snap_fn())
    raw_hist = getattr(gemini, "_history", None)
    if isinstance(raw_hist, list):
        return ("raw", list(raw_hist))
    return ("none", None)


def _restore_llm_history(gemini: Any, snapshot: tuple[Any, list[Any] | None]) -> None:
    """Restore router or raw client history after pre-audio LLM cancellation."""
    kind, data = snapshot
    if kind == "router" and data is not None:
        restore_fn = getattr(gemini, "restore_history", None)
        if callable(restore_fn):
            restore_fn(data)
    elif kind == "raw" and data is not None:
        raw_hist = getattr(gemini, "_history", None)
        if isinstance(raw_hist, list):
            raw_hist[:] = list(data)
# Isolated background relation callouts ("bhai", "didi", etc.) captured during agent playback
# without interrupting or matching any caller/course exempt phrase are discarded as noise.
_PLAYBACK_AMBIENT_CALLOUT_WORDS = frozenset(
    {
        "bhai",
        "bhaiya",
        "bhaiyya",
        "didi",
        "behen",
        "behan",
        "mummy",
        "papa",
        "uncle",
        "aunty",
        "auntie",
        "भाई",
        "भैया",
        "दीदी",
        "बहन",
        "मम्मी",
        "पापा",
        "अंकल",
        "आंटी",
    }
)

@dataclass
class TurnLatencyMetrics:
    """Monotonic perf_counter() timestamps and derived durations for one turn.

    Timestamps (seconds, `time.perf_counter()`):
    - `t_vad_speech_start`: Sarvam VAD speech_start (cleared if pre-playback stale).
    - `t_vad_speech_end`: Sarvam VAD speech_end.
    - `t_local_vad_speech_end`: Local VAD silence timeout instant.
    - `t_stt_final`: Arrival of Sarvam `transcript.final`.
    - `t_worker_dequeue`: LLM/TTS worker dequeued finalized turn.
    - `t_llm_request` / `t_llm_lock_acquired` / `t_llm_http_headers` / `t_llm_first_sse` / `t_llm_first_token` / `t_first_sentence` / `t_llm_done`: LLM lifecycle (without double-counting sub-stages).
    - `t_tts_request` / `t_tts_done`: Sentence 0 TTS dispatch and first audio chunk availability.
    - `t_play_start`: First TTS chunk yielded into speaker playback.
    - `t_audible_start`: SpeakerPlayer stream output start after hardware initialization.
    - `t_play_done`: SpeakerPlayer stream finish timestamp.
    - `t_playback_cleared`: Playback + post-playback echo-guard cleared timestamp.
    """

    turn_id: int
    used_forced_reply: bool = False
    streaming_used: bool = False
    t_vad_speech_start: float | None = None
    t_vad_speech_end: float | None = None
    t_local_vad_speech_end: float | None = None
    t_stt_final: float | None = None
    t_worker_dequeue: float | None = None
    t_llm_request: float | None = None
    t_llm_lock_acquired: float | None = None
    t_llm_http_headers: float | None = None
    t_llm_first_sse: float | None = None
    t_llm_first_token: float | None = None
    t_first_sentence: float | None = None
    t_llm_done: float | None = None
    llm_dns_ms: float | None = None
    llm_tcp_connect_ms: float | None = None
    llm_tls_handshake_ms: float | None = None
    llm_request_send_ms: float | None = None
    llm_server_ttfb_ms: float | None = None
    llm_connection_reused: bool | None = None
    t_tts_request: float | None = None
    t_tts_done: float | None = None
    tts_synthesis_ms: float | None = None
    playback_duration_ms: float | None = None
    t_play_start: float | None = None
    t_audible_start: float | None = None
    t_play_done: float | None = None
    t_playback_cleared: float | None = None
    inter_sentence_gap_ms: float | None = None
    queued_sentences: int = 0
    tts_failures: int = 0
    interrupted: bool = False
    llm_provider: str | None = None
    llm_model: str | None = None
    used_fallback: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    llm_thought_tokens: int | None = None
    llm_cached_tokens: int | None = None
    tts_chars: int = 0
    tts_billed_chars: int = 0

    @staticmethod
    def _delta_ms(start: float | None, end: float | None) -> float | None:
        if start is None or end is None:
            return None
        return round((end - start) * 1000.0, 2)

    @staticmethod
    def _non_negative_delta_ms(start: float | None, end: float | None) -> float | None:
        """Return elapsed ms only when both timestamps exist and are in order."""
        if start is None or end is None or end < start:
            return None
        return round((end - start) * 1000.0, 2)

    @property
    def vad_speech_start_timestamp(self) -> float | None:
        return self.t_vad_speech_start

    @property
    def vad_speech_end_timestamp(self) -> float | None:
        return self.t_vad_speech_end

    @property
    def stt_final_timestamp(self) -> float | None:
        return self.t_stt_final

    @property
    def speech_to_final_ms(self) -> float | None:
        return self._non_negative_delta_ms(self.t_vad_speech_start, self.t_stt_final)

    @property
    def sarvam_vad_end_to_final_ms(self) -> float | None:
        return self._non_negative_delta_ms(self.t_vad_speech_end, self.t_stt_final)

    @property
    def local_vad_end_to_final_ms(self) -> float | None:
        return self._non_negative_delta_ms(
            self.t_local_vad_speech_end, self.t_stt_final
        )

    @property
    def queue_wait_ms(self) -> float | None:
        return self._delta_ms(self.t_stt_final, self.t_worker_dequeue)

    @property
    def stt_to_llm_ms(self) -> float | None:
        return self._delta_ms(self.t_stt_final, self.t_llm_request)

    @property
    def t_llm_first_sentence(self) -> float | None:
        """Alias for `t_first_sentence` timestamp (first complete sentence available)."""
        return self.t_first_sentence

    @property
    def llm_lock_wait_ms(self) -> float | None:
        """Elapsed ms waiting to acquire the LLM client request lock."""
        return self._non_negative_delta_ms(self.t_llm_request, self.t_llm_lock_acquired)

    @property
    def llm_http_headers_ms(self) -> float | None:
        """Elapsed ms from LLM dispatch/lock to HTTP response headers arriving."""
        origin = (
            self.t_llm_lock_acquired
            if self.t_llm_lock_acquired is not None
            else self.t_llm_request
        )
        return self._non_negative_delta_ms(origin, self.t_llm_http_headers)

    @property
    def llm_first_sse_ms(self) -> float | None:
        """Elapsed ms after HTTP headers until first raw SSE event arrives."""
        origin = (
            self.t_llm_http_headers
            if self.t_llm_http_headers is not None
            else (
                self.t_llm_lock_acquired
                if self.t_llm_lock_acquired is not None
                else self.t_llm_request
            )
        )
        return self._non_negative_delta_ms(origin, self.t_llm_first_sse)

    @property
    def llm_ttft_ms(self) -> float | None:
        return self._delta_ms(self.t_llm_request, self.t_llm_first_token)

    @property
    def first_sentence_ms(self) -> float | None:
        return self._delta_ms(self.t_llm_request, self.t_first_sentence)

    @property
    def llm_sentence_split_ms(self) -> float | None:
        """Elapsed ms assembling Sentence 0 after the first LLM text token arrives."""
        return self._non_negative_delta_ms(self.t_llm_first_token, self.t_first_sentence)

    @property
    def llm_duration_ms(self) -> float | None:
        return self._delta_ms(self.t_llm_request, self.t_llm_done)

    @property
    def first_tts_request_ms(self) -> float | None:
        return self._delta_ms(self.t_stt_final, self.t_tts_request)

    @property
    def first_tts_ready_ms(self) -> float | None:
        return self._delta_ms(self.t_stt_final, self.t_tts_done)

    @property
    def first_audio_ready_ms(self) -> float | None:
        """Elapsed ms from STT finalization until first TTS audio chunk is available."""
        return self._delta_ms(self.t_stt_final, self.t_tts_done)

    @property
    def tts_duration_ms(self) -> float | None:
        """Sentence 0 TTS time-to-first-chunk (t_tts_request -> t_tts_done)."""
        return self._delta_ms(self.t_tts_request, self.t_tts_done)

    @property
    def first_audio_ms(self) -> float | None:
        return self._delta_ms(self.t_stt_final, self.t_play_start)

    @property
    def first_audible_audio_ms(self) -> float | None:
        """Elapsed ms from STT finalization until SpeakerPlayer outputs the first block."""
        effective_start = (
            self.t_audible_start if self.t_audible_start is not None else self.t_play_start
        )
        return self._non_negative_delta_ms(self.t_stt_final, effective_start)

    @property
    def pre_audio_wait_ms(self) -> float | None:
        """Total wait ms (LLM + splitting + first TTS chunk + output init) before audio plays."""
        effective_start = (
            self.t_audible_start if self.t_audible_start is not None else self.t_play_start
        )
        wait_origin = (
            self.t_stt_final
            if self.t_stt_final is not None
            else (self.t_llm_request if self.t_llm_request is not None else self.t_tts_request)
        )
        return self._non_negative_delta_ms(wait_origin, effective_start)

    @property
    def actual_playback_ms(self) -> float | None:
        """Pure speaker audio playback duration excluding pre-audio waiting."""
        return self.playback_duration_ms

    @property
    def total_turn_ms(self) -> float | None:
        return self._delta_ms(self.t_stt_final, self.t_playback_cleared)

    def to_log_dict(self) -> dict[str, float | int | bool | None]:
        return {
            "event": "turn_latency",
            "turn_id": self.turn_id,
            "forced_reply": self.used_forced_reply,
            "streaming_used": self.streaming_used,
            "vad_speech_start_timestamp": self.vad_speech_start_timestamp,
            "vad_speech_end_timestamp": self.vad_speech_end_timestamp,
            "stt_final_timestamp": self.stt_final_timestamp,
            "speech_to_final_ms": self.speech_to_final_ms,
            "sarvam_vad_end_to_final_ms": self.sarvam_vad_end_to_final_ms,
            "local_vad_end_to_final_ms": self.local_vad_end_to_final_ms,
            "queue_wait_ms": self.queue_wait_ms,
            "stt_to_llm_ms": self.stt_to_llm_ms,
            "llm_lock_wait_ms": self.llm_lock_wait_ms,
            "llm_dns_ms": self.llm_dns_ms,
            "llm_tcp_connect_ms": self.llm_tcp_connect_ms,
            "llm_tls_handshake_ms": self.llm_tls_handshake_ms,
            "llm_request_send_ms": self.llm_request_send_ms,
            "llm_server_ttfb_ms": self.llm_server_ttfb_ms,
            "llm_connection_reused": self.llm_connection_reused,
            "llm_http_headers_ms": self.llm_http_headers_ms,
            "llm_first_sse_ms": self.llm_first_sse_ms,
            "llm_ttft_ms": self.llm_ttft_ms,
            "llm_sentence_split_ms": self.llm_sentence_split_ms,
            "first_sentence_ms": self.first_sentence_ms,
            "llm_duration_ms": self.llm_duration_ms,
            "first_tts_request_ms": self.first_tts_request_ms,
            "first_tts_ready_ms": self.first_tts_ready_ms,
            "first_audio_ready_ms": self.first_audio_ready_ms,
            "tts_synthesis_ms": self.tts_synthesis_ms,
            "pre_audio_wait_ms": self.pre_audio_wait_ms,
            "actual_playback_ms": self.actual_playback_ms,
            "playback_duration_ms": self.playback_duration_ms,
            "tts_duration_ms": self.tts_duration_ms,
            "first_audio_ms": self.first_audio_ms,
            "first_audible_audio_ms": self.first_audible_audio_ms,
            "inter_sentence_gap_ms": self.inter_sentence_gap_ms,
            "total_turn_ms": self.total_turn_ms,
            "queued_sentences": self.queued_sentences,
            "tts_failures": self.tts_failures,
            "interrupted": self.interrupted,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "used_fallback": self.used_fallback,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "llm_thought_tokens": self.llm_thought_tokens,
            "llm_cached_tokens": self.llm_cached_tokens,
            "tts_chars": self.tts_chars,
            "tts_billed_chars": self.tts_billed_chars,
        }


def _record_tts_chars(
    char_count: int,
    *,
    cache_hit: bool,
    latency_metrics: TurnLatencyMetrics | None = None,
    tts_totals: dict[str, int] | None = None,
) -> None:
    """Accumulate synthesized and billed TTS character counts per turn and per call."""
    if char_count <= 0:
        return
    billed = 0 if cache_hit else char_count
    if latency_metrics is not None:
        latency_metrics.tts_chars += char_count
        latency_metrics.tts_billed_chars += billed
    if tts_totals is not None:
        tts_totals["tts_chars"] = tts_totals.get("tts_chars", 0) + char_count
        tts_totals["tts_billed_chars"] = tts_totals.get("tts_billed_chars", 0) + billed


def _populate_llm_turn_metrics(
    turn_metrics: TurnLatencyMetrics,
    *,
    gemini: Any,
    used_forced_reply: bool,
) -> None:
    """Populate model, fallback flag, and token counts on `turn_metrics` after a turn."""
    if used_forced_reply:
        turn_metrics.llm_provider = "deterministic"
        turn_metrics.llm_model = "deterministic"
        turn_metrics.used_fallback = False
        turn_metrics.input_tokens = 0
        turn_metrics.output_tokens = 0
        turn_metrics.total_tokens = 0
        return

    tele = getattr(gemini, "last_turn_telemetry", None)
    if isinstance(tele, dict):
        turn_metrics.llm_provider = tele.get("provider")
        turn_metrics.llm_model = tele.get("model")
        turn_metrics.used_fallback = bool(tele.get("used_fallback", False))
        usage = tele.get("usage")
        timing = tele.get("timing")
    else:
        primary = getattr(gemini, "primary_provider", None)
        turn_metrics.llm_provider = getattr(primary, "provider_name", None) or (
            "gemini" if hasattr(gemini, "model") else None
        )
        turn_metrics.llm_model = getattr(primary, "model_name", None) or getattr(
            gemini, "model", None
        )
        turn_metrics.used_fallback = False
        usage = getattr(gemini, "last_usage", None)
        timing = getattr(gemini, "last_timing", None)

    if isinstance(timing, dict):
        t_lock = timing.get("t_llm_lock_acquired")
        t_hdrs = timing.get("t_llm_http_headers")
        t_sse = timing.get("t_llm_first_sse")
        if isinstance(t_lock, (int, float)):
            turn_metrics.t_llm_lock_acquired = float(t_lock)
        if isinstance(t_hdrs, (int, float)):
            turn_metrics.t_llm_http_headers = float(t_hdrs)
        if isinstance(t_sse, (int, float)):
            turn_metrics.t_llm_first_sse = float(t_sse)
        for field_name in (
            "llm_dns_ms",
            "llm_tcp_connect_ms",
            "llm_tls_handshake_ms",
            "llm_request_send_ms",
            "llm_server_ttfb_ms",
        ):
            val = timing.get(field_name)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                setattr(turn_metrics, field_name, round(float(val), 2))
        reused = timing.get("llm_connection_reused")
        if isinstance(reused, bool):
            turn_metrics.llm_connection_reused = reused

    if isinstance(usage, dict):
        in_tok = usage.get("input_tokens")
        out_tok = usage.get("output_tokens")
        tot_tok = usage.get("total_tokens")
        thought_tok = usage.get("thought_tokens")
        cached_tok = usage.get("cached_tokens")
        if isinstance(in_tok, int):
            turn_metrics.input_tokens = in_tok
        if isinstance(out_tok, int):
            turn_metrics.output_tokens = out_tok
        if isinstance(tot_tok, int):
            turn_metrics.total_tokens = tot_tok
        elif isinstance(in_tok, int) and isinstance(out_tok, int):
            turn_metrics.total_tokens = in_tok + out_tok
        if isinstance(thought_tok, int):
            turn_metrics.llm_thought_tokens = thought_tok
        if isinstance(cached_tok, int):
            turn_metrics.llm_cached_tokens = cached_tok


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Return linear-interpolated percentile (0-100) from a non-empty sorted list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_values) - 1)
    if f == c:
        return sorted_values[f]
    return sorted_values[f] + (k - f) * (sorted_values[c] - sorted_values[f])


def _print_latency_summary(latency_history: Sequence[TurnLatencyMetrics]) -> None:
    """Print a p50/p95/p99 latency summary table for the rolling turn window."""
    if not latency_history:
        return

    metric_specs = (
        ("speech_to_final_ms", "STT completion"),
        ("stt_to_llm_ms", "STT -> LLM"),
        ("llm_lock_wait_ms", "LLM lock wait"),
        ("llm_tcp_connect_ms", "LLM TCP connect"),
        ("llm_tls_handshake_ms", "LLM TLS handshake"),
        ("llm_request_send_ms", "LLM request send"),
        ("llm_server_ttfb_ms", "LLM server TTFB"),
        ("llm_http_headers_ms", "LLM HTTP headers"),
        ("llm_first_sse_ms", "LLM first SSE"),
        ("llm_ttft_ms", "LLM TTFT"),
        ("llm_sentence_split_ms", "LLM sentence split"),
        ("first_sentence_ms", "LLM 1st sentence"),
        ("llm_duration_ms", "LLM wall"),
        ("first_tts_ready_ms", "TTS 1st ready"),
        ("tts_synthesis_ms", "TTS synthesis"),
        ("pre_audio_wait_ms", "Pre-audio wait"),
        ("actual_playback_ms", "Speaker playback"),
        ("tts_duration_ms", "TTS 1st chunk TTFB"),
        ("first_audio_ms", "First audio (STT->Yield)"),
        ("first_audible_audio_ms", "First audible audio"),
        ("inter_sentence_gap_ms", "Inter-sentence gap"),
        ("total_turn_ms", "Total turn"),
    )
    print(f"\n--- Turn Latency Summary (last {len(latency_history)} turns) ---")
    print(f"{'Stage':<26} {'n':>4} {'p50 (ms)':>10} {'p95 (ms)':>10} {'p99 (ms)':>10}")
    print("-" * 64)
    for attr, label in metric_specs:
        values = sorted(
            val for m in latency_history if (val := getattr(m, attr)) is not None
        )
        if not values:
            print(f"{label:<26} {0:>4} {'-':>10} {'-':>10} {'-':>10}")
            continue
        p50 = _percentile(values, 50.0)
        p95 = _percentile(values, 95.0)
        p99 = _percentile(values, 99.0)
        print(f"{label:<26} {len(values):>4} {p50:>10.2f} {p95:>10.2f} {p99:>10.2f}")
    print("-" * 64)


def _sanitize_transcript_for_storage(
    text: str, *, secrets: tuple[str, ...] = ()
) -> str:
    """Redact credentials, OTPs, passwords, or card numbers before DB persistence."""
    return sanitize_text_for_storage(text, secrets=secrets, max_length=2000)


async def _safe_storage_add_message(
    storage: SQLiteCallStorage | None,
    *,
    session_id: str | None,
    turn_number: int,
    speaker: Speaker,
    message_text: str,
    workflow_stage: str | None,
    response_source: str,
    interrupted: bool = False,
    privacy_blocked: bool = False,
    logger: logging.Logger,
    event_sink: CallEventSink | None = None,
) -> None:
    """Persist a single transcript message without ever crashing the voice loop."""
    if not session_id or not message_text:
        return
    if event_sink is not None:
        try:
            await event_sink.on_transcript_turn(
                session_id=session_id,
                turn_number=turn_number,
                speaker=speaker.value if isinstance(speaker, Speaker) else str(speaker),
                message_text=message_text,
                workflow_stage=workflow_stage,
                response_source=response_source,
                interrupted=interrupted,
                privacy_blocked=privacy_blocked,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("CallEventSink on_transcript_turn failed (turn=%s): %s", turn_number, exc)
        return
    if storage is None:
        return
    try:
        res = await storage.add_message(
            session_id=session_id,
            turn_number=turn_number,
            speaker=speaker,
            message_text=message_text,
            workflow_stage=workflow_stage,
            response_source=response_source,
            interrupted=interrupted,
            privacy_blocked=privacy_blocked,
        )
        if not res.ok:
            logger.warning("SQLite add_message failed (turn=%s): %s", turn_number, res.error)
    except Exception as exc:  # noqa: BLE001
        logger.warning("SQLite add_message raised unexpectedly: %s", exc)


class _SpeechActivityTracker:
    """Thread-safe monotonic speech activity tracker scoped by generation ID."""

    def __init__(
        self,
        state_manager: ConversationStateManager | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._state_manager = state_manager
        self._clock = clock
        self._lock = threading.Lock()
        self._last_activity_mono = clock()
        self._generation_id = state_manager.generation_id if state_manager is not None else 0

    def now(self) -> float:
        """Return current monotonic timestamp."""
        return self._clock()

    def mark_activity(self, *, generation_id: int | None = None) -> None:
        """Record speech/playback activity unless `generation_id` is stale."""
        with self._lock:
            current_gen = (
                self._state_manager.generation_id
                if self._state_manager is not None
                else self._generation_id
            )
            if generation_id is not None and generation_id != current_gen:
                return
            if current_gen > self._generation_id:
                self._generation_id = current_gen
            self._last_activity_mono = self._clock()

    def last_activity(self) -> float:
        """Return the most recent non-stale activity timestamp."""
        with self._lock:
            return self._last_activity_mono


@dataclass
class _UtteranceDiagnostics:
    """Privacy-safe per-utterance STT timing and partial-vs-final counters."""

    utterance_id: int | None
    sarvam_vad_speech_start_ts: float | None = None
    sarvam_vad_speech_end_ts: float | None = None
    first_partial_ts: float | None = None
    partial_count: int = 0
    final_count: int = 0
    partial_char_count: int = 0
    partial_language: str | None = None


class _TerminalPipelineDisplay:
    """Thread/async-safe terminal renderer for audio level, STT, LLM, and TTS."""

    MAX_TRACKED_UTTERANCES = 256

    def __init__(
        self,
        agent_name: str,
        logger: logging.Logger,
        *,
        on_final_transcript: Callable[[int, str], None] | None = None,
        on_final_transcript_meta: Callable[[int, str | None, float | None], None] | None = None,
        on_final_transcript_timing: Callable[[int, dict[str, float | None]], None] | None = None,
        on_speech_activity: Callable[[], None] | None = None,
        is_playback_active: Callable[[], bool] | None = None,
        call_id: str | None = None,
        barge_in_controller: SentenceAwareBargeInController | None = None,
        secrets_to_redact: tuple[str, ...] = (),
        sensitive_values: tuple[str, ...] = (),
        short_reply_end_window_seconds: float = 1.5,
        exempt_echo_phrases: tuple[str, ...] = (),
        show_terminal_output: bool = True,
    ) -> None:
        self._agent_name = agent_name
        self._logger = logger
        self._show_terminal_output = bool(show_terminal_output)
        self._on_final_transcript = on_final_transcript
        self._on_final_transcript_meta = on_final_transcript_meta
        self._on_final_transcript_timing = on_final_transcript_timing
        self._on_speech_activity = on_speech_activity
        self._is_playback_active = is_playback_active
        self._call_id = call_id
        self._barge_in_controller = barge_in_controller
        self._secrets_to_redact = tuple(
            s for s in secrets_to_redact if isinstance(s, str) and s.strip()
        )
        self._sensitive_values = tuple(
            v for v in sensitive_values if isinstance(v, str) and len(v.strip()) > 2
        )
        self._short_reply_end_window_seconds = max(0.0, float(short_reply_end_window_seconds))
        self._exempt_echo_phrases = tuple(
            dict.fromkeys(
                v.strip()
                for v in (*self._sensitive_values, *exempt_echo_phrases)
                if isinstance(v, str) and v.strip()
            )
        )
        self._deferred_playback_finals: deque[
            tuple[
                str,
                int | None,
                str | None,
                float | None,
                dict[str, float | None],
                float,
                int,
                str,
                bool,
            ]
        ] = deque(maxlen=8)
        self._active_agent_sentences: deque[str] = deque(maxlen=6)
        self._acoustic_candidate_opened_ts: float | None = None
        self._on_acoustic_candidate_closed: Callable[[], None] | None = None
        self._playback_ended_at: float | None = None
        self._utterance_onset_ts: dict[int, float] = {}
        self._utterance_playback_end_ts: dict[int, float] = {}
        self._utterance_has_post_playback_partial: set[int] = set()
        self._last_partial: str = ""
        self._last_final_key: tuple[int | None, str] | None = None
        self._last_forwarded_final_tokens: tuple[str, ...] = ()
        self._last_forwarded_final_ts: float = 0.0
        self._seen_utterance_ids: deque[int] = deque(maxlen=self.MAX_TRACKED_UTTERANCES)
        self._seen_utterance_set: set[int] = set()
        # Bounded per-utterance lifecycle map ("started", "ended_pending_final", "stale")
        # paired with a monotonic watermark; assumes utterance_idx increases monotonically
        # within a single Sarvam WebSocket session.
        self._utterance_states: dict[int, str] = {}
        self._utterance_diagnostics: dict[int, _UtteranceDiagnostics] = {}
        self._local_vad_speech_start_ts: float | None = None
        self._local_vad_speech_end_ts: float | None = None
        self._utterance_finalized: bool = False
        self._stale_watermark_idx: int | None = None
        self._turn_counter: int = 0
        self._is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        self._meter_visible = False
        self._last_meter_draw = 0.0
        self._sent_first_chunk = False
        self._audio_detected_shown = False
        self._silent_streak = 0
        self._silence_warned = False

    def _safe_log_text(self, text: str) -> str:
        """Mask PII, known identifiers, and secrets before writing transcript text to logs."""
        return sanitize_transcript_for_log(
            text,
            secrets=self._secrets_to_redact,
            sensitive_values=self._sensitive_values,
        )

    def _clear_meter_line(self) -> None:
        if self._show_terminal_output and self._is_tty and self._meter_visible:
            print("\r" + (" " * 64) + "\r", end="", flush=True)
            self._meter_visible = False

    def print_line(self, message: str) -> None:
        """Clear any active meter line and print a clean terminal line when enabled."""
        if not self._show_terminal_output:
            return
        self._clear_meter_line()
        print(message, flush=True)

    def on_audio_chunk_sent(self, pcm_bytes: bytes, chunks_sent: int) -> None:
        """Update terminal volume bar and audio/silence diagnostics on chunk send."""
        rms, peak = calculate_pcm_rms(pcm_bytes)
        is_silent = rms < SILENCE_RMS_THRESHOLD

        if not self._sent_first_chunk:
            self._sent_first_chunk = True
            self.print_line("[STT] Sending audio...")

        if not is_silent:
            self._silent_streak = 0
            self._silence_warned = False
            if not self._audio_detected_shown:
                self._audio_detected_shown = True
                self.print_line(
                    f"[Microphone] Audio detected (rms={rms:.0f}, peak={peak})"
                )
        else:
            self._silent_streak += 1
            if self._silent_streak >= SUSTAINED_SILENCE_CHUNKS and not self._silence_warned:
                self._silence_warned = True
                self._audio_detected_shown = False
                if peak <= 2:
                    self.print_line(
                        "[WARN] Microphone is capturing flatline silence (peak<=2). "
                        "Check if your microphone is muted or try --list-devices."
                    )
                    self._logger.warning(
                        "Sustained flatline silence detected (chunks=%d, rms=%.2f, peak=%d).",
                        chunks_sent,
                        rms,
                        peak,
                    )

        now = time.monotonic()
        if self._show_terminal_output and self._is_tty and (now - self._last_meter_draw) >= 0.2:
            meter = format_volume_meter(rms)
            print(f"\r{meter} (rms={rms:6.1f})", end="", flush=True)
            self._meter_visible = True
            self._last_meter_draw = now

    def _record_seen_utterance(self, utterance_idx: int) -> None:
        """Record a finalized/discarded utterance ID in the bounded deduplication window."""
        if utterance_idx in self._seen_utterance_set:
            return
        if (
            self._seen_utterance_ids.maxlen is not None
            and len(self._seen_utterance_ids) == self._seen_utterance_ids.maxlen
        ):
            oldest = self._seen_utterance_ids.popleft()
            self._seen_utterance_set.discard(oldest)
        self._seen_utterance_ids.append(utterance_idx)
        self._seen_utterance_set.add(utterance_idx)

    def _advance_stale_watermark(self, utterance_idx: int) -> None:
        """Advance the monotonic stale-utterance watermark (session-scoped)."""
        if self._stale_watermark_idx is None or utterance_idx > self._stale_watermark_idx:
            self._stale_watermark_idx = utterance_idx

    def _track_utterance_start(self, utterance_idx: int | None) -> None:
        """Register an active utterance unless already seen, stale, or below watermark."""
        if utterance_idx is None:
            return
        if utterance_idx in self._seen_utterance_set:
            return
        if self._stale_watermark_idx is not None and utterance_idx <= self._stale_watermark_idx:
            return
        if utterance_idx in self._utterance_states:
            return
        if len(self._utterance_states) >= self.MAX_TRACKED_UTTERANCES:
            oldest_id = next(iter(self._utterance_states))
            self._utterance_states.pop(oldest_id)
            self._advance_stale_watermark(oldest_id)
        self._utterance_states[utterance_idx] = "started"

    def bind_acoustic_close_callback(self, callback: Callable[[], None] | None) -> None:
        """Register callback invoked when display closes an acoustic candidate."""
        self._on_acoustic_candidate_closed = callback

    def set_active_agent_speech(self, text: str) -> None:
        """Record text currently being spoken by the agent for playback echo filtering."""
        cleaned = text.strip()
        if cleaned:
            self._active_agent_sentences.append(cleaned)

    def clear_active_agent_speech(self) -> None:
        """Clear tracked spoken agent text at turn reset."""
        self._active_agent_sentences.clear()

    def record_acoustic_candidate_opened(self, ts_perf: float | None = None) -> None:
        """Record when acoustic playback-window STT forwarding began."""
        self._acoustic_candidate_opened_ts = (
            ts_perf if ts_perf is not None else time.perf_counter()
        )

    def clear_acoustic_candidate_timing(self) -> None:
        """Clear tracked acoustic candidate opening timestamp."""
        self._acoustic_candidate_opened_ts = None

    def _close_acoustic_candidate(self, *, reason: str, utterance_idx: int | None = None) -> None:
        """Close open playback acoustic forwarding cleanly and notify detector."""
        self._acoustic_candidate_opened_ts = None
        if (
            self._barge_in_controller is not None
            and self._barge_in_controller.is_acoustic_candidate_active
        ):
            self._barge_in_controller.clear_acoustic_candidate()
            if self._on_acoustic_candidate_closed is not None:
                self._on_acoustic_candidate_closed()
            self._logger.info(
                "Closed acoustic barge-in candidate (%s, utterance=%s).",
                reason,
                utterance_idx,
            )

    def _record_utterance_onset(self, utterance_idx: int | None, ts_perf: float) -> None:
        if utterance_idx is None:
            return
        if utterance_idx not in self._utterance_onset_ts:
            if len(self._utterance_onset_ts) >= self.MAX_TRACKED_UTTERANCES:
                oldest = next(iter(self._utterance_onset_ts))
                self._utterance_onset_ts.pop(oldest, None)
                self._utterance_playback_end_ts.pop(oldest, None)
                self._utterance_has_post_playback_partial.discard(oldest)
            self._utterance_onset_ts[utterance_idx] = ts_perf

    def _promote_stale_open_to_post_playback(
        self,
        utterance_idx: int,
        *,
        first_partial_ts: float | None = None,
    ) -> None:
        """Promote a stale_open utterance to post_playback_active and clear pre-playback onsets."""
        self._utterance_states[utterance_idx] = "post_playback_active"
        if first_partial_ts is not None:
            self._utterance_has_post_playback_partial.add(utterance_idx)
        diag = self._utterance_diagnostics.get(utterance_idx)
        if diag is not None:
            diag.sarvam_vad_speech_start_ts = None
            diag.first_partial_ts = first_partial_ts

    def _track_utterance_end(self, utterance_idx: int | None) -> None:
        """Mark an active utterance as ended, or promote post-playback speech on an open utterance."""
        if utterance_idx is None:
            return
        cur = self._utterance_states.get(utterance_idx)
        if cur == "started":
            self._utterance_states[utterance_idx] = "ended_pending_final"
        elif cur == "stale_open" and not (
            self._is_playback_active is not None and self._is_playback_active()
        ):
            self._promote_stale_open_to_post_playback(
                utterance_idx,
                first_partial_ts=None,
            )

    @property
    def utterance_finalized(self) -> bool:
        """True once Sarvam emitted vad_speech_end or final for the latest utterance."""
        return self._utterance_finalized

    def on_local_vad_speech_start(self) -> None:
        """Record local VAD speech onset independently from Sarvam VAD."""
        self._local_vad_speech_start_ts = time.perf_counter()
        self._local_vad_speech_end_ts = None
        self._utterance_finalized = False

    def on_local_vad_speech_end(self) -> None:
        """Record local VAD speech end independently from Sarvam VAD."""
        self._local_vad_speech_end_ts = time.perf_counter()

    def _get_or_create_diagnostics(
        self, utterance_idx: int | None
    ) -> _UtteranceDiagnostics | None:
        if utterance_idx is None:
            return None
        diag = self._utterance_diagnostics.get(utterance_idx)
        if diag is None:
            if len(self._utterance_diagnostics) >= self.MAX_TRACKED_UTTERANCES:
                oldest_uid = next(iter(self._utterance_diagnostics))
                self._utterance_diagnostics.pop(oldest_uid, None)
            diag = _UtteranceDiagnostics(utterance_id=utterance_idx)
            self._utterance_diagnostics[utterance_idx] = diag
        return diag

    def _emit_utterance_diagnostics(
        self,
        *,
        diag: _UtteranceDiagnostics | None,
        utterance_id: int | None,
        turn_id: int | None,
        final_ts: float | None,
        final_char_count: int,
        final_language: str | None,
        final_language_confidence: float | None,
        final_arrived: bool,
        outcome: str,
    ) -> None:
        """Log privacy-safe STT utterance diagnostics without any raw text or PII."""
        first_partial_ts = diag.first_partial_ts if diag is not None else None
        partial_to_final_ms = (
            round((final_ts - first_partial_ts) * 1000.0, 2)
            if first_partial_ts is not None
            and final_ts is not None
            and final_ts >= first_partial_ts
            else None
        )
        payload = {
            "event": "stt_utterance_diagnostics",
            "call_id": self._call_id,
            "turn_id": turn_id,
            "utterance_id": utterance_id,
            "event_timestamp": utc_now_iso(),
            "partial_count": diag.partial_count if diag is not None else 0,
            "final_count": diag.final_count if diag is not None else (1 if final_arrived else 0),
            "partial_to_final_ms": partial_to_final_ms,
            "partial_char_count": diag.partial_char_count if diag is not None else 0,
            "final_char_count": final_char_count,
            "partial_language": diag.partial_language if diag is not None else None,
            "final_language": final_language,
            "final_language_confidence": final_language_confidence,
            "final_arrived": final_arrived,
            "outcome": outcome,
        }
        self._logger.info("%s", json.dumps(payload))

    @staticmethod
    def _normalize_final_tokens(text: str) -> tuple[str, ...]:
        return tuple(re.findall(r"[^\s.,!?।\"'`~-]+", text.strip().lower()))

    def _record_forwarded_final(self, text: str, now_ts: float) -> None:
        tokens = self._normalize_final_tokens(text)
        if tokens:
            self._last_forwarded_final_tokens = tokens
            self._last_forwarded_final_ts = now_ts

    def _is_playback_duplicate_turn(self, text: str, now_ts: float) -> bool:
        """Return True if a non-interrupting playback final echoes/repeats the previous user turn."""
        prev = self._last_forwarded_final_tokens
        if not prev or (now_ts - self._last_forwarded_final_ts) > 12.0:
            return False
        curr = self._normalize_final_tokens(text)
        if not curr:
            return False
        if curr == prev:
            return True
        prev_set = set(prev)
        curr_set = set(curr)
        min_len = min(len(prev_set), len(curr_set))
        if min_len >= 3:
            overlap = len(prev_set & curr_set) / float(min_len)
            if overlap >= 0.70:
                return True
        return False

    def flush_deferred_finals(
        self,
        *,
        playback_end_ts: float | None = None,
        was_interrupted: bool = False,
    ) -> None:
        """Forward preserved non-echo finals captured near end of playback or interrupting playback."""
        effective_end_ts = (
            playback_end_ts if playback_end_ts is not None else time.perf_counter()
        )
        while self._deferred_playback_finals:
            (
                text,
                utterance_idx,
                language,
                confidence,
                timing,
                onset_ts,
                word_count,
                decision_reason,
                should_interrupt,
            ) = self._deferred_playback_finals.popleft()
            lead_ms = round(max(0.0, effective_end_ts - onset_ts) * 1000.0, 1)
            if not was_interrupted and not should_interrupt:
                echo_res = is_probable_agent_echo(
                    text,
                    self._active_agent_sentences,
                    exempt_phrases=self._exempt_echo_phrases,
                )
                if echo_res.is_echo:
                    self._logger.info(
                        "Discarded deferred playback echo at flush (utterance=%s, words=%d, reason=%s, overlap=%.2f): %r",
                        utterance_idx,
                        word_count,
                        echo_res.reason,
                        echo_res.overlap_ratio,
                        self._safe_log_text(text),
                    )
                    continue
                if (effective_end_ts - onset_ts) > self._short_reply_end_window_seconds:
                    self._logger.info(
                        "Discarded short playback transcript outside end-of-sentence window (utterance=%s, words=%d, lead_ms=%.1f, window_ms=%.1f, reason=%s): %r",
                        utterance_idx,
                        word_count,
                        lead_ms,
                        self._short_reply_end_window_seconds * 1000.0,
                        decision_reason,
                        self._safe_log_text(text),
                    )
                    continue

            self._record_forwarded_final(text, time.perf_counter())
            self._turn_counter += 1
            turn_id = self._turn_counter
            lang_prefix = f"[{language}] " if language else ""
            self.print_line(f"\n[TURN {turn_id:03d}] Final transcript: {lang_prefix}{text}")
            self._audio_detected_shown = False
            self._logger.info(
                "[TURN %03d] Final transcript (source=deferred_playback, utterance=%s, words=%d, lead_ms=%.1f, reason=%s, %s): %s",
                turn_id,
                utterance_idx,
                word_count,
                lead_ms,
                decision_reason,
                language or "unknown",
                self._safe_log_text(text),
            )
            if self._on_final_transcript_timing is not None:
                self._on_final_transcript_timing(turn_id, timing)
            if self._on_final_transcript_meta is not None:
                self._on_final_transcript_meta(turn_id, language, confidence)
            if self._on_final_transcript is not None:
                self._on_final_transcript(turn_id, text)

    def mark_open_utterances_stale(
        self,
        *,
        playback_end_ts: float | None = None,
    ) -> None:
        """Mark pre-playback utterances stale on normal playback completion.

        Utterances whose speech already ended (`ended_pending_final`) are permanently
        marked `stale`. Utterances still open (`started`) are marked `stale_open` and
        advance the watermark, but can be promoted to `post_playback_active` if
        post-playback speech (`partial`/`vad_speech_end`) arrives after playback ends.
        """
        effective_end_ts = (
            playback_end_ts if playback_end_ts is not None else time.perf_counter()
        )
        self._playback_ended_at = effective_end_ts
        self._local_vad_speech_start_ts = None
        self._local_vad_speech_end_ts = None
        for uid, state in list(self._utterance_states.items()):
            if state == "ended_pending_final":
                self._utterance_states[uid] = "stale"
                self._advance_stale_watermark(uid)
            elif state == "started":
                self._utterance_states[uid] = "stale_open"
                self._utterance_playback_end_ts[uid] = effective_end_ts
                diag = self._utterance_diagnostics.get(uid)
                if uid not in self._utterance_onset_ts:
                    onset_guess = (
                        (diag.sarvam_vad_speech_start_ts if diag is not None else None)
                        or (diag.first_partial_ts if diag is not None else None)
                        or self._acoustic_candidate_opened_ts
                        or effective_end_ts
                    )
                    self._record_utterance_onset(uid, onset_guess)
                self._advance_stale_watermark(uid)

    def handle_event(self, event: TranscriptEvent) -> None:
        """Render incoming Sarvam STT events and forward unique finals."""
        if event.kind == "partial":
            now_perf = time.perf_counter()
            self._track_utterance_start(event.utterance_idx)
            if event.utterance_idx is not None and event.utterance_idx not in self._utterance_onset_ts:
                self._record_utterance_onset(
                    event.utterance_idx,
                    self._acoustic_candidate_opened_ts or now_perf,
                )
            text = sanitize_partial_transcript(event.text)
            diag = self._get_or_create_diagnostics(event.utterance_idx)
            if diag is not None:
                diag.partial_count += 1
                if diag.first_partial_ts is None:
                    diag.first_partial_ts = now_perf
                if text:
                    diag.partial_char_count = len(text)
                if event.language:
                    diag.partial_language = event.language
            if (
                text
                and event.utterance_idx is not None
                and self._utterance_states.get(event.utterance_idx) == "stale_open"
                and not (self._is_playback_active is not None and self._is_playback_active())
            ):
                self._promote_stale_open_to_post_playback(
                    event.utterance_idx,
                    first_partial_ts=now_perf,
                )
            if (
                text
                and self._barge_in_controller is not None
                and self._is_playback_active is not None
                and self._is_playback_active()
            ):
                self._barge_in_controller.on_transcript_event(
                    kind="partial",
                    text=text,
                    utterance_idx=event.utterance_idx,
                    playback_active=True,
                )
            if text and self._on_speech_activity is not None:
                self._on_speech_activity()
            if not text or text == self._last_partial:
                return
            self._last_partial = text
            lang_prefix = f"[{event.language}] " if event.language else ""
            self.print_line(f"[PARTIAL] {lang_prefix}{text}")
            return

        if event.kind == "final":
            now_perf = time.perf_counter()
            self._utterance_finalized = True
            self._last_partial = ""
            text = event.text.strip()
            if not text:
                self._local_vad_speech_end_ts = None
                self._close_acoustic_candidate(
                    reason="empty_final",
                    utterance_idx=event.utterance_idx,
                )
                return

            diag = (
                self._utterance_diagnostics.get(event.utterance_idx)
                if event.utterance_idx is not None
                else None
            )
            if diag is not None:
                diag.final_count += 1

            final_key = (event.utterance_idx, text)
            if final_key == self._last_final_key or (
                event.utterance_idx is not None
                and event.utterance_idx in self._seen_utterance_set
            ):
                self._local_vad_speech_end_ts = None
                self._logger.debug(
                    "Skipping duplicate final transcript event (utterance=%s).",
                    event.utterance_idx,
                )
                self._emit_utterance_diagnostics(
                    diag=diag,
                    utterance_id=event.utterance_idx,
                    turn_id=None,
                    final_ts=now_perf,
                    final_char_count=len(text),
                    final_language=event.language,
                    final_language_confidence=event.language_confidence,
                    final_arrived=True,
                    outcome="duplicate",
                )
                return

            tracked_state_for_final: str | None = None
            if event.utterance_idx is not None:
                tracked_state = self._utterance_states.pop(event.utterance_idx, None)
                tracked_state_for_final = tracked_state
                if tracked_state == "post_playback_active":
                    is_stale = False
                else:
                    is_stale = tracked_state in ("stale", "stale_open") or (
                        self._stale_watermark_idx is not None
                        and event.utterance_idx <= self._stale_watermark_idx
                    )
                if is_stale:
                    self._local_vad_speech_end_ts = None
                    self._record_seen_utterance(event.utterance_idx)
                    self._last_final_key = final_key
                    self._utterance_diagnostics.pop(event.utterance_idx, None)
                    self._utterance_onset_ts.pop(event.utterance_idx, None)
                    self._utterance_playback_end_ts.pop(event.utterance_idx, None)
                    self._utterance_has_post_playback_partial.discard(event.utterance_idx)
                    self._emit_utterance_diagnostics(
                        diag=diag,
                        utterance_id=event.utterance_idx,
                        turn_id=None,
                        final_ts=now_perf,
                        final_char_count=len(text),
                        final_language=event.language,
                        final_language_confidence=event.language_confidence,
                        final_arrived=True,
                        outcome="stale",
                    )
                    self._logger.info(
                        "Discarded stale pre-playback final transcript (utterance=%s, state=%s, watermark=%s): %r",
                        event.utterance_idx,
                        tracked_state,
                        self._stale_watermark_idx,
                        self._safe_log_text(text),
                    )
                    return
                if (
                    tracked_state is not None
                    and self._barge_in_controller is None
                    and self._is_playback_active is not None
                    and self._is_playback_active()
                ):
                    self._local_vad_speech_end_ts = None
                    self._record_seen_utterance(event.utterance_idx)
                    self._last_final_key = final_key
                    self._utterance_diagnostics.pop(event.utterance_idx, None)
                    self._utterance_onset_ts.pop(event.utterance_idx, None)
                    self._utterance_playback_end_ts.pop(event.utterance_idx, None)
                    self._utterance_has_post_playback_partial.discard(event.utterance_idx)
                    self._emit_utterance_diagnostics(
                        diag=diag,
                        utterance_id=event.utterance_idx,
                        turn_id=None,
                        final_ts=now_perf,
                        final_char_count=len(text),
                        final_language=event.language,
                        final_language_confidence=event.language_confidence,
                        final_arrived=True,
                        outcome="rejected_playback",
                    )
                    self._logger.info(
                        "Discarded pre-playback final transcript received during active playback (utterance=%s).",
                        event.utterance_idx,
                    )
                    return
                self._record_seen_utterance(event.utterance_idx)

            self._last_final_key = final_key

            if (
                self._barge_in_controller is not None
                and self._is_playback_active is not None
                and self._is_playback_active()
            ):
                if is_punctuation_only(text) or is_meaningless_filler(text):
                    self._local_vad_speech_end_ts = None
                    self._close_acoustic_candidate(
                        reason="rejected_filler",
                        utterance_idx=event.utterance_idx,
                    )
                    if event.utterance_idx is not None:
                        self._utterance_diagnostics.pop(event.utterance_idx, None)
                        self._utterance_onset_ts.pop(event.utterance_idx, None)
                        self._utterance_playback_end_ts.pop(event.utterance_idx, None)
                        self._utterance_has_post_playback_partial.discard(event.utterance_idx)
                    self._emit_utterance_diagnostics(
                        diag=diag,
                        utterance_id=event.utterance_idx,
                        turn_id=None,
                        final_ts=now_perf,
                        final_char_count=len(text),
                        final_language=event.language,
                        final_language_confidence=event.language_confidence,
                        final_arrived=True,
                        outcome="rejected_filler",
                    )
                    self._logger.info(
                        "Rejected meaningless filler during playback (utterance=%s): %r",
                        event.utterance_idx,
                        self._safe_log_text(text),
                    )
                    return

                decision = self._barge_in_controller.on_transcript_event(
                    kind="final",
                    text=text,
                    utterance_idx=event.utterance_idx,
                    playback_active=True,
                )
                onset_ts = (
                    (diag.sarvam_vad_speech_start_ts if diag is not None else None)
                    or (diag.first_partial_ts if diag is not None else None)
                    or (
                        self._utterance_onset_ts.get(event.utterance_idx)
                        if event.utterance_idx is not None
                        else None
                    )
                    or self._acoustic_candidate_opened_ts
                    or now_perf
                )
                if onset_ts > now_perf:
                    onset_ts = now_perf
                if event.utterance_idx is not None:
                    self._record_seen_utterance(event.utterance_idx)
                    self._utterance_diagnostics.pop(event.utterance_idx, None)
                    self._utterance_onset_ts.pop(event.utterance_idx, None)
                    self._utterance_playback_end_ts.pop(event.utterance_idx, None)
                    self._utterance_has_post_playback_partial.discard(event.utterance_idx)
                self._last_final_key = final_key

                if not decision.should_interrupt:
                    self._close_acoustic_candidate(
                        reason="non_interrupt_final",
                        utterance_idx=event.utterance_idx,
                    )

                if not decision.should_interrupt:
                    ambient_token = text.strip(" .,!?।\"'`~-").lower()
                    if (
                        decision.meaningful_word_count == 1
                        and ambient_token in _PLAYBACK_AMBIENT_CALLOUT_WORDS
                        and not any(
                            ambient_token in ex.lower()
                            for ex in self._exempt_echo_phrases
                            if ex
                        )
                    ):
                        self._local_vad_speech_end_ts = None
                        self._emit_utterance_diagnostics(
                            diag=diag,
                            utterance_id=event.utterance_idx,
                            turn_id=None,
                            final_ts=now_perf,
                            final_char_count=len(text),
                            final_language=event.language,
                            final_language_confidence=event.language_confidence,
                            final_arrived=True,
                            outcome="rejected_playback_noise",
                        )
                        self._logger.info(
                            "Ignored single-word ambient callout during playback (utterance=%s): %r",
                            event.utterance_idx,
                            self._safe_log_text(text),
                        )
                        return

                    echo_res = is_probable_agent_echo(
                        text,
                        self._active_agent_sentences,
                        exempt_phrases=self._exempt_echo_phrases,
                    )
                    if echo_res.is_echo:
                        self._local_vad_speech_end_ts = None
                        self._emit_utterance_diagnostics(
                            diag=diag,
                            utterance_id=event.utterance_idx,
                            turn_id=None,
                            final_ts=now_perf,
                            final_char_count=len(text),
                            final_language=event.language,
                            final_language_confidence=event.language_confidence,
                            final_arrived=True,
                            outcome="rejected_playback_echo",
                        )
                        self._logger.info(
                            "Ignored probable agent-echo transcript during playback (utterance=%s, words=%d, reason=%s, overlap=%.2f): %r",
                            event.utterance_idx,
                            decision.meaningful_word_count,
                            echo_res.reason,
                            echo_res.overlap_ratio,
                            self._safe_log_text(text),
                        )
                        return

                if not decision.should_interrupt and self._is_playback_duplicate_turn(
                    text, now_perf
                ):
                    self._local_vad_speech_end_ts = None
                    self._emit_utterance_diagnostics(
                        diag=diag,
                        utterance_id=event.utterance_idx,
                        turn_id=None,
                        final_ts=now_perf,
                        final_char_count=len(text),
                        final_language=event.language,
                        final_language_confidence=event.language_confidence,
                        final_arrived=True,
                        outcome="rejected_playback_duplicate",
                    )
                    self._logger.info(
                        "Ignored duplicate/restated transcript during playback (utterance=%s): %r",
                        event.utterance_idx,
                        self._safe_log_text(text),
                    )
                    return

                if decision.should_interrupt:
                    # Drop older non-interrupting fragments queued earlier during playback.
                    self._deferred_playback_finals.clear()

                local_vad_end_ts = self._local_vad_speech_end_ts
                self._local_vad_speech_end_ts = None
                if local_vad_end_ts is not None and local_vad_end_ts > now_perf:
                    local_vad_end_ts = None
                timing_payload = {
                    "vad_speech_start_timestamp": (
                        diag.sarvam_vad_speech_start_ts if diag is not None else None
                    ),
                    "vad_speech_end_timestamp": (
                        diag.sarvam_vad_speech_end_ts if diag is not None else None
                    ),
                    "local_vad_speech_end_timestamp": local_vad_end_ts,
                    "stt_final_timestamp": now_perf,
                }
                self._emit_utterance_diagnostics(
                    diag=diag,
                    utterance_id=event.utterance_idx,
                    turn_id=None,
                    final_ts=now_perf,
                    final_char_count=len(text),
                    final_language=event.language,
                    final_language_confidence=event.language_confidence,
                    final_arrived=True,
                    outcome="accepted",
                )
                self._logger.info(
                    "Queued deferred playback transcript (utterance=%s, words=%d, reason=%s, interrupt=%s): %r",
                    event.utterance_idx,
                    decision.meaningful_word_count,
                    decision.reason,
                    decision.should_interrupt,
                    self._safe_log_text(text),
                )
                self._deferred_playback_finals.append(
                    (
                        text,
                        event.utterance_idx,
                        event.language,
                        event.language_confidence,
                        timing_payload,
                        onset_ts,
                        decision.meaningful_word_count,
                        decision.reason,
                        decision.should_interrupt,
                    )
                )
                return

            recorded_onset = (
                self._utterance_onset_ts.pop(event.utterance_idx, None)
                if event.utterance_idx is not None
                else None
            )
            recorded_pb_end = (
                self._utterance_playback_end_ts.pop(event.utterance_idx, None)
                if event.utterance_idx is not None
                else None
            )
            has_post_pb_partial = (
                event.utterance_idx in self._utterance_has_post_playback_partial
                if event.utterance_idx is not None
                else False
            )
            if event.utterance_idx is not None:
                self._utterance_has_post_playback_partial.discard(event.utterance_idx)

            post_words = count_meaningful_words(text)
            if (
                tracked_state_for_final == "post_playback_active"
                and recorded_onset is not None
                and recorded_pb_end is not None
                and not has_post_pb_partial
                and post_words < 7
                and (recorded_pb_end - recorded_onset) > self._short_reply_end_window_seconds
            ):
                self._local_vad_speech_end_ts = None
                if event.utterance_idx is not None:
                    self._utterance_diagnostics.pop(event.utterance_idx, None)
                self._emit_utterance_diagnostics(
                    diag=diag,
                    utterance_id=event.utterance_idx,
                    turn_id=None,
                    final_ts=now_perf,
                    final_char_count=len(text),
                    final_language=event.language,
                    final_language_confidence=event.language_confidence,
                    final_arrived=True,
                    outcome="rejected_playback_noise",
                )
                self._logger.info(
                    "Discarded delayed mid-playback short transcript outside end window (utterance=%s, words=%d, lead_ms=%.1f): %r",
                    event.utterance_idx,
                    post_words,
                    (recorded_pb_end - recorded_onset) * 1000.0,
                    self._safe_log_text(text),
                )
                return

            if (
                self._playback_ended_at is not None
                and (now_perf - self._playback_ended_at) <= max(self._short_reply_end_window_seconds, 1.5)
                and post_words < 7
            ):
                echo_res = is_probable_agent_echo(
                    text,
                    self._active_agent_sentences,
                    exempt_phrases=self._exempt_echo_phrases,
                )
                if echo_res.is_echo:
                    self._local_vad_speech_end_ts = None
                    if event.utterance_idx is not None:
                        self._utterance_diagnostics.pop(event.utterance_idx, None)
                    self._emit_utterance_diagnostics(
                        diag=diag,
                        utterance_id=event.utterance_idx,
                        turn_id=None,
                        final_ts=now_perf,
                        final_char_count=len(text),
                        final_language=event.language,
                        final_language_confidence=event.language_confidence,
                        final_arrived=True,
                        outcome="rejected_post_playback_echo",
                    )
                    self._logger.info(
                        "Ignored probable post-playback echo transcript (utterance=%s, words=%d, reason=%s, overlap=%.2f): %r",
                        event.utterance_idx,
                        post_words,
                        echo_res.reason,
                        echo_res.overlap_ratio,
                        self._safe_log_text(text),
                    )
                    return

            if is_punctuation_only(text) or is_meaningless_filler(text):
                self._local_vad_speech_end_ts = None
                if event.utterance_idx is not None:
                    self._utterance_diagnostics.pop(event.utterance_idx, None)
                self._emit_utterance_diagnostics(
                    diag=diag,
                    utterance_id=event.utterance_idx,
                    turn_id=None,
                    final_ts=now_perf,
                    final_char_count=len(text),
                    final_language=event.language,
                    final_language_confidence=event.language_confidence,
                    final_arrived=True,
                    outcome="rejected_filler",
                )
                self._logger.info(
                    "Filtered meaningless filler/punctuation final transcript (utterance=%s): %r",
                    event.utterance_idx,
                    self._safe_log_text(text),
                )
                return

            if event.utterance_idx is not None:
                self._utterance_diagnostics.pop(event.utterance_idx, None)

            local_vad_end_ts = self._local_vad_speech_end_ts
            self._local_vad_speech_end_ts = None
            if local_vad_end_ts is not None and local_vad_end_ts > now_perf:
                local_vad_end_ts = None

            self._turn_counter += 1
            turn_id = self._turn_counter
            self._emit_utterance_diagnostics(
                diag=diag,
                utterance_id=event.utterance_idx,
                turn_id=turn_id,
                final_ts=now_perf,
                final_char_count=len(text),
                final_language=event.language,
                final_language_confidence=event.language_confidence,
                final_arrived=True,
                outcome="accepted",
            )
            lang_prefix = f"[{event.language}] " if event.language else ""
            self.print_line(f"\n[TURN {turn_id:03d}] Final transcript: {lang_prefix}{text}")
            self._audio_detected_shown = False
            self._logger.info(
                "[TURN %03d] Final transcript (%s): %s",
                turn_id,
                event.language or "unknown",
                self._safe_log_text(text),
            )

            if self._on_final_transcript_timing is not None:
                self._on_final_transcript_timing(
                    turn_id,
                    {
                        "vad_speech_start_timestamp": (
                            diag.sarvam_vad_speech_start_ts if diag is not None else None
                        ),
                        "vad_speech_end_timestamp": (
                            diag.sarvam_vad_speech_end_ts if diag is not None else None
                        ),
                        "local_vad_speech_end_timestamp": local_vad_end_ts,
                        "stt_final_timestamp": now_perf,
                    },
                )
            if self._on_final_transcript_meta is not None:
                self._on_final_transcript_meta(
                    turn_id, event.language, event.language_confidence
                )
            if self._on_final_transcript is not None:
                self._record_forwarded_final(text, now_perf)
                self._on_final_transcript(turn_id, text)
            else:
                self.print_line(f"{self._agent_name} is listening...")
            return

        if event.kind == "vad_speech_start":
            now_perf = time.perf_counter()
            self._utterance_finalized = False
            self._track_utterance_start(event.utterance_idx)
            if event.utterance_idx is not None:
                self._record_utterance_onset(event.utterance_idx, now_perf)
            is_post_playback = (
                event.utterance_idx is not None
                and self._utterance_states.get(event.utterance_idx) == "post_playback_active"
            )
            if (
                event.utterance_idx is not None
                and event.utterance_idx not in self._seen_utterance_set
                and (
                    is_post_playback
                    or self._stale_watermark_idx is None
                    or event.utterance_idx > self._stale_watermark_idx
                )
            ):
                diag = self._get_or_create_diagnostics(event.utterance_idx)
                if diag is not None and diag.sarvam_vad_speech_start_ts is None:
                    diag.sarvam_vad_speech_start_ts = now_perf
            if self._on_speech_activity is not None:
                self._on_speech_activity()
            self._logger.info("Sarvam VAD speech_start (utterance=%s)", event.utterance_idx)
            return

        if event.kind == "vad_speech_end":
            now_perf = time.perf_counter()
            self._utterance_finalized = True
            self._track_utterance_end(event.utterance_idx)
            if self._barge_in_controller is not None:
                self._barge_in_controller.on_vad_speech_end(event.utterance_idx)
                if self._barge_in_controller.is_acoustic_candidate_active:
                    self._close_acoustic_candidate(
                        reason="vad_speech_end",
                        utterance_idx=event.utterance_idx,
                    )
            is_post_playback = (
                event.utterance_idx is not None
                and self._utterance_states.get(event.utterance_idx) == "post_playback_active"
            )
            if (
                event.utterance_idx is not None
                and event.utterance_idx not in self._seen_utterance_set
                and (
                    is_post_playback
                    or self._stale_watermark_idx is None
                    or event.utterance_idx > self._stale_watermark_idx
                )
            ):
                diag = self._get_or_create_diagnostics(event.utterance_idx)
                if diag is not None:
                    diag.sarvam_vad_speech_end_ts = now_perf
            self._logger.info("Sarvam VAD speech_end (utterance=%s)", event.utterance_idx)
            return

        if event.kind == "session_begin":
            self._logger.info("Sarvam session started (request_id=%s)", event.request_id)
            return

        if event.kind == "session_end":
            self._logger.info(
                "Sarvam session ended (utterances=%s, audio_s=%s)",
                event.total_utterances,
                event.audio_duration_s,
            )
            return

        if event.kind == "error" and not event.is_fatal:
            self.print_line(f"[WARN] Sarvam notice ({event.code}): {event.message}")
            self._logger.warning("Sarvam non-fatal error (%s): %s", event.code, event.message)

    def reset_for_reconnect(self) -> None:
        """Reset transient session indicators before a reconnect attempt."""
        self._clear_meter_line()
        for uid, diag in list(self._utterance_diagnostics.items()):
            if diag.partial_count > 0 and diag.final_count == 0:
                self._emit_utterance_diagnostics(
                    diag=diag,
                    utterance_id=uid,
                    turn_id=None,
                    final_ts=None,
                    final_char_count=0,
                    final_language=None,
                    final_language_confidence=None,
                    final_arrived=False,
                    outcome="no_final",
                )
        self._utterance_diagnostics.clear()
        self._deferred_playback_finals.clear()
        self._utterance_onset_ts.clear()
        self._utterance_playback_end_ts.clear()
        self._utterance_has_post_playback_partial.clear()
        self._acoustic_candidate_opened_ts = None
        self._playback_ended_at = None
        self._active_agent_sentences.clear()
        if self._barge_in_controller is not None:
            self._barge_in_controller.clear_playback_state()
        self._local_vad_speech_start_ts = None
        self._local_vad_speech_end_ts = None
        self._last_partial = ""
        self._last_final_key = None
        self._seen_utterance_ids.clear()
        self._seen_utterance_set.clear()
        self._utterance_states.clear()
        self._stale_watermark_idx = None
        self._sent_first_chunk = False
        self._audio_detected_shown = False
        self._silent_streak = 0
        self._silence_warned = False


def _push_bounded(queue: asyncio.Queue[bytes | None], item: bytes | None) -> int:
    """Push onto a bounded queue, dropping oldest on overflow; returns dropped count."""
    dropped = 0
    if queue.full():
        try:
            queue.get_nowait()
            dropped = 1
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        dropped += 1
    return dropped


def _safe_transition(
    state_manager: ConversationStateManager | None,
    target: ConversationState,
    *,
    turn_id: int | None = None,
    reason: str = "",
) -> None:
    """Transition state cleanly when allowed without crashing on benign races."""
    if state_manager is None:
        return
    if state_manager.state == target or state_manager.can_transition(target):
        state_manager.transition(target, turn_id=turn_id, reason=reason)


async def _gate_microphone_audio(
    raw_audio_queue: asyncio.Queue[bytes | None],
    stt_audio_queue: asyncio.Queue[bytes | None],
    playback_active: asyncio.Event,
    stop_event: asyncio.Event,
    logger: logging.Logger,
    *,
    vad: VoiceActivityDetector | None = None,
    barge_in: BargeInDetector | None = None,
    speaker: SpeakerPlayer | None = None,
    state_manager: ConversationStateManager | None = None,
    display: _TerminalPipelineDisplay | None = None,
    on_speech_activity: Callable[[], None] | None = None,
    barge_in_controller: SentenceAwareBargeInController | None = None,
    post_speech_tail_chunks: int = 0,
    on_vad_speech_start: Callable[[], Any] | None = None,
    on_vad_speech_end: Callable[[], Any] | None = None,
    candidate_silence_timeout_ms: int = 600,
    chunk_duration_ms: int = 100,
    noise_canceller: RealtimeNoiseCanceller | None = None,
) -> None:
    """Apply real-time noise cancellation, local VAD, half-duplex echo suppression, and barge-in."""
    suppressed_chunks = 0
    was_suppressing = False
    interrupted_turn_key: tuple[int, int | None] | None = None
    trailing_silence_remaining = 0
    candidate_silence_ms = 0
    if (
        display is not None
        and barge_in is not None
        and hasattr(display, "bind_acoustic_close_callback")
    ):
        display.bind_acoustic_close_callback(barge_in.reset)

    try:
        while not stop_event.is_set():
            try:
                chunk = await asyncio.wait_for(raw_audio_queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue

            if chunk is None:
                if noise_canceller is not None and noise_canceller.enabled:
                    flushed = noise_canceller.flush()
                    if flushed:
                        _push_bounded(stt_audio_queue, flushed)
                _push_bounded(stt_audio_queue, None)
                break

            if noise_canceller is not None and noise_canceller.enabled:
                chunk = noise_canceller.process_pcm_chunk(chunk)
                if not chunk:
                    continue

            if playback_active.is_set():
                trailing_silence_remaining = 0
                if not was_suppressing and vad is not None:
                    vad.reset()

                if (
                    barge_in_controller is not None
                    and barge_in_controller.is_acoustic_candidate_active
                ):
                    if (
                        barge_in is not None
                        and barge_in.enabled
                        and candidate_silence_timeout_ms > 0
                    ):
                        pb_rms = speaker.current_playback_rms if speaker is not None else 0.0
                        is_cand_speech, cand_rms, cand_floor = barge_in.is_chunk_speech_candidate(
                            chunk, playback_rms=pb_rms
                        )
                        if is_cand_speech:
                            candidate_silence_ms = 0
                        else:
                            candidate_silence_ms += max(10, int(chunk_duration_ms))
                            if candidate_silence_ms >= candidate_silence_timeout_ms:
                                barge_in_controller.clear_acoustic_candidate()
                                if display is not None and hasattr(
                                    display, "clear_acoustic_candidate_timing"
                                ):
                                    display.clear_acoustic_candidate_timing()
                                barge_in.reset()
                                candidate_silence_ms = 0
                                logger.info(
                                    "Closed acoustic barge-in candidate after silence timeout (%d ms; mic_rms=%.1f, playback_rms=%.1f, threshold=%.1f).",
                                    candidate_silence_timeout_ms,
                                    cand_rms,
                                    pb_rms,
                                    cand_floor,
                                )
                                suppressed_chunks += 1
                                was_suppressing = True
                                continue
                    _push_bounded(stt_audio_queue, chunk)
                    continue

                candidate_silence_ms = 0
                turn_key = (
                    (state_manager.generation_id, state_manager.active_turn_id)
                    if state_manager is not None
                    else (0, None)
                )
                already_interrupted = interrupted_turn_key == turn_key
                if (
                    not already_interrupted
                    and barge_in is not None
                    and barge_in.enabled
                    and speaker is not None
                    and speaker.is_playing
                ):
                    playback_state = (
                        state_manager.state.value
                        if state_manager is not None
                        else "SPEAKING"
                    )
                    triggered, preserved = barge_in.process_chunk_during_playback(
                        chunk,
                        playback_rms=speaker.current_playback_rms,
                        playback_state=playback_state,
                        playback_active=True,
                    )
                    if triggered:
                        if barge_in_controller is not None:
                            candidate_silence_ms = 0
                            barge_in_controller.mark_acoustic_candidate()
                            if display is not None and hasattr(
                                display, "record_acoustic_candidate_opened"
                            ):
                                display.record_acoustic_candidate_opened()
                            logger.info(
                                "Acoustic speech candidate detected during playback; forwarding to STT for sentence-aware evaluation (preserved_chunks=%d).",
                                len(preserved),
                            )
                            for p_chunk in preserved:
                                _push_bounded(stt_audio_queue, p_chunk)
                            continue
                        interrupted_turn_key = turn_key
                        if state_manager is not None:
                            new_gen = state_manager.interrupt(reason="user barge-in detected")
                            logger.info(
                                "Barge-in interrupted turn=%s (new gen=%d); stopping speaker playback.",
                                f"{state_manager.active_turn_id:03d}"
                                if state_manager.active_turn_id is not None
                                else "---",
                                new_gen,
                            )
                        speaker.stop()
                        playback_active.clear()
                        suppressed_chunks = 0
                        was_suppressing = False
                        if vad is not None:
                            vad.seed_speech()
                        if display is not None:
                            trig_rms, trig_peak = calculate_pcm_rms(chunk)
                            display.print_line(
                                f"\n[BARGE-IN] User interrupted {display._agent_name} "
                                f"(mic_rms={trig_rms:.0f}, peak={trig_peak}); listening..."
                            )
                        _safe_transition(
                            state_manager,
                            ConversationState.USER_SPEAKING,
                            reason="barge-in speech onset",
                        )
                        for p_chunk in preserved:
                            _push_bounded(stt_audio_queue, p_chunk)
                        continue

                suppressed_chunks += 1
                was_suppressing = True
                continue

            interrupted_turn_key = None
            if (
                barge_in is not None
                and vad is not None
                and vad.enabled
                and vad.in_speech
            ):
                barge_in.seed_preroll(chunk)
            if was_suppressing:
                logger.info(
                    "Playback monitor: playback_active=False, decision=none, "
                    "reason=echo guard ended and resumed STT (suppressed_chunks=%d).",
                    suppressed_chunks,
                )
                suppressed_chunks = 0
                was_suppressing = False
                if vad is not None:
                    if hasattr(vad, "on_playback_ended"):
                        vad.on_playback_ended()
                    else:
                        vad.reset()
                if barge_in is not None:
                    barge_in.reset()

            if vad is None:
                _push_bounded(stt_audio_queue, chunk)
                continue

            decision = vad.process_chunk(chunk)
            if (
                barge_in is not None
                and not vad.in_speech
                and not decision.speech_ended
            ):
                barge_in.update_background_noise(decision.rms)
            if decision.speech_started:
                trailing_silence_remaining = 0
                if display is not None:
                    display.on_local_vad_speech_start()
                if on_vad_speech_start is not None:
                    cb_res = on_vad_speech_start()
                    if inspect.isawaitable(cb_res):
                        await cb_res
                if (
                    state_manager is None
                    or state_manager.state
                    in (ConversationState.LISTENING, ConversationState.INTERRUPTED)
                ):
                    _safe_transition(
                        state_manager,
                        ConversationState.USER_SPEAKING,
                        reason="VAD speech start",
                    )
            if on_speech_activity is not None and (
                decision.speech_started or vad.in_speech
            ):
                on_speech_activity()
            for out_chunk in decision.chunks_to_forward:
                _push_bounded(stt_audio_queue, out_chunk)
            if decision.speech_ended:
                if display is not None:
                    display.on_local_vad_speech_end()
                if on_vad_speech_end is not None:
                    cb_res = on_vad_speech_end()
                    if inspect.isawaitable(cb_res):
                        await cb_res
                if post_speech_tail_chunks > 0 and not bool(
                    getattr(display, "utterance_finalized", False)
                ):
                    trailing_silence_remaining = post_speech_tail_chunks
                    if not decision.chunks_to_forward:
                        _push_bounded(stt_audio_queue, chunk)
                if (
                    state_manager is not None
                    and state_manager.state == ConversationState.USER_SPEAKING
                ):
                    _safe_transition(
                        state_manager,
                        ConversationState.LISTENING,
                        reason="VAD silence timeout",
                    )
            elif (
                not vad.in_speech
                and trailing_silence_remaining > 0
            ):
                if bool(getattr(display, "utterance_finalized", False)):
                    trailing_silence_remaining = 0
                else:
                    _push_bounded(stt_audio_queue, chunk)
                    trailing_silence_remaining -= 1
    except asyncio.CancelledError:
        logger.debug("Microphone VAD/echo gate cancelled.")
        raise


_TTS_LANG_PARAM_CACHE: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()


def _tts_accepts_language_code(tts: Any) -> bool:
    """Return True if `tts.synthesize` accepts `language_code` (cached per instance)."""
    try:
        cached = _TTS_LANG_PARAM_CACHE.get(tts)
        if cached is not None:
            return cached
    except TypeError:
        cached = None

    try:
        synth_fn = getattr(tts, "synthesize", None) or getattr(
            tts, "synthesize_stream", None
        )
        if not callable(synth_fn):
            return False
        synth_params = inspect.signature(synth_fn).parameters
        accepts = "language_code" in synth_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in synth_params.values()
        )
    except (TypeError, ValueError):
        accepts = False

    try:
        _TTS_LANG_PARAM_CACHE[tts] = accepts
    except TypeError:
        pass
    return accepts


def _prepare_tts_call_args(
    tts: Any,
    text: str,
    *,
    language_code: str | None,
    turn_hindi_seen: bool,
) -> tuple[str, str, bool]:
    """Normalize text and resolve TTS language before invoking `tts.synthesize`."""
    lang_mode = getattr(
        getattr(tts, "_settings", None), "sarvam_tts_language_mode", "auto"
    )
    hint_lang = "hi-IN" if turn_hindi_seen else language_code
    prepared_text, resolved_lang = prepare_tts_text_and_language(
        text,
        language_mode=lang_mode,
        language_code=hint_lang,
    )
    pass_lang = bool(
        hint_lang is not None
        or prepared_text != text.strip()
        or resolved_lang != "en-IN"
    )
    return prepared_text, resolved_lang, pass_lang


def _split_tts_sentences(text: str) -> list[str]:
    """Split TTS text using the canonical runtime IncrementalSentenceSplitter config."""
    splitter = IncrementalSentenceSplitter(
        max_chars=165,
        soft_split_min_chars=75,
        first_chunk_soft_split_min_chars=24,
    )
    sentences = [chunk.strip() for chunk in splitter.push(text) if chunk.strip()]
    tail = (splitter.flush() or "").strip()
    if tail:
        sentences.append(tail)
    if not sentences and text.strip():
        sentences = [text.strip()]
    return sentences


def _build_startup_prewarm_phrases(
    *,
    opening_greeting: str | None = None,
    split_opening: bool = False,
    runtime_metadata: Mapping[str, Any] | None = None,
    include_backchannel_phrases: bool = True,
) -> list[str]:
    """Build deduplicated startup prewarm phrases using runtime-identical chunk splitting."""
    phrases: list[str] = []

    def _add_phrase(raw_text: Any, *, split: bool) -> None:
        if not isinstance(raw_text, str) or not raw_text.strip():
            return
        if split:
            phrases.extend(_split_tts_sentences(raw_text))
        else:
            phrases.append(raw_text.strip())

    _add_phrase(opening_greeting, split=split_opening)
    if isinstance(runtime_metadata, Mapping):
        # Deterministic fast replies are spoken through _speak_tts_text with barge_in_controller
        # enabled, which always splits via IncrementalSentenceSplitter.
        _add_phrase(runtime_metadata.get("stage_1b_fast_reply"), split=True)
        _add_phrase(runtime_metadata.get("stage_2_fast_reply"), split=True)
        _add_phrase(runtime_metadata.get("stage_3_fast_reply"), split=True)
    if include_backchannel_phrases:
        phrases.extend(("ठीक है।", "Okay."))
    phrases.append("कोई बात नहीं। असुविधा के लिए क्षमा कीजिए। धन्यवाद।")
    return list(dict.fromkeys(phrases))


def _record_speaker_play_result(
    latency_metrics: TurnLatencyMetrics | None,
    play_res: Any,
    *,
    t_fallback_start: float | None,
    t_fallback_done: float,
) -> None:
    """Record SpeakerPlayer start/end timestamps without counting LLM or TTS waits."""
    if latency_metrics is None:
        return
    started_at_perf = getattr(play_res, "started_at_perf", None)
    completed_at_perf = getattr(play_res, "completed_at_perf", None)
    wall_ms = getattr(play_res, "playback_wall_ms", None)

    effective_done = (
        float(completed_at_perf)
        if isinstance(completed_at_perf, (int, float))
        else t_fallback_done
    )
    if latency_metrics.t_audible_start is None:
        if isinstance(started_at_perf, (int, float)):
            latency_metrics.t_audible_start = float(started_at_perf)
        elif latency_metrics.t_play_start is not None:
            latency_metrics.t_audible_start = latency_metrics.t_play_start
        elif t_fallback_start is not None:
            latency_metrics.t_audible_start = t_fallback_start

    if isinstance(wall_ms, (int, float)):
        segment_ms = max(0.0, float(wall_ms))
    elif isinstance(started_at_perf, (int, float)):
        segment_ms = max(0.0, (effective_done - float(started_at_perf)) * 1000.0)
    elif t_fallback_start is not None:
        segment_ms = max(0.0, (effective_done - t_fallback_start) * 1000.0)
    else:
        segment_ms = 0.0

    latency_metrics.t_play_done = effective_done
    latency_metrics.playback_duration_ms = round(
        (latency_metrics.playback_duration_ms or 0.0) + segment_ms,
        2,
    )


async def _cancel_prefetch_task(task: asyncio.Task[Any] | None) -> None:
    """Cancel and await an unconsumed TTS prefetch task without leaking exceptions."""
    if task is None:
        return
    if not task.done():
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def _speak_tts_text(
    reply: str,
    *,
    turn_id: int | None,
    gen_id: int,
    tts: SarvamTTS | None,
    speaker: SpeakerPlayer | None,
    display: _TerminalPipelineDisplay,
    playback_active: asyncio.Event,
    post_playback_delay_s: float,
    agent_name: str,
    active_state: ConversationStateManager,
    logger: logging.Logger,
    language_code: str | None = None,
    latency_metrics: TurnLatencyMetrics | None = None,
    barge_in_controller: SentenceAwareBargeInController | None = None,
    split_sentences: bool | None = None,
    tts_totals: dict[str, int] | None = None,
) -> tuple[bool, bool]:
    """Synthesize and play one reply under active echo guard and generation locks.

    When `barge_in_controller` is provided, multi-sentence replies are played
    sentence-by-sentence with single-sentence-ahead TTS prefetch overlapped
    during speaker playback, stopping cleanly at the current sentence boundary
    if an interruption becomes pending.

    Returns `(completed_without_error, was_interrupted)`.
    """
    turn_label = f"TURN {turn_id:03d}" if turn_id is not None else "OPENING"
    if tts is None or speaker is None:
        _safe_transition(
            active_state,
            ConversationState.LISTENING,
            reason="TTS disabled",
        )
        display.print_line("")
        display.print_line(f"{agent_name} is listening...")
        if latency_metrics is not None:
            latency_metrics.t_playback_cleared = time.perf_counter()
        return True, False

    if active_state.state in (ConversationState.LISTENING, ConversationState.USER_SPEAKING):
        _safe_transition(
            active_state,
            ConversationState.PROCESSING,
            turn_id=turn_id,
            reason="preparing speech output",
        )

    _safe_transition(
        active_state,
        ConversationState.GENERATING_SPEECH,
        turn_id=turn_id,
        reason="synthesizing TTS",
    )
    display.print_line(f"[{turn_label}] TTS generating audio...")

    should_split = (
        split_sentences if split_sentences is not None else (barge_in_controller is not None)
    )
    if should_split:
        sentences = _split_tts_sentences(reply)
    else:
        sentences = [reply]

    accepts_lang = _tts_accepts_language_code(tts)
    turn_hindi_seen = language_code == "hi-IN"
    inner_speaker = getattr(speaker, "unwrapped", speaker)
    use_ws_stream = (
        callable(getattr(tts, "synthesize_stream", None))
        and callable(getattr(inner_speaker, "play_stream", None))
    )

    if use_ws_stream:
        playback_started = False
        was_interrupted = False
        t_first_yield: float | None = None
        t_play_call_done: float | None = None
        if isinstance(display, _TerminalPipelineDisplay):
            display.clear_active_agent_speech()

        async def _iter_text_ws_chunks() -> AsyncIterator[TTSResult]:
            nonlocal turn_hindi_seen, playback_started, was_interrupted, t_first_yield
            for sent_idx, sentence_text in enumerate(sentences):
                if not active_state.is_generation_current(gen_id):
                    was_interrupted = True
                    return
                if (
                    sent_idx > 0
                    and barge_in_controller is not None
                    and barge_in_controller.is_interruption_pending
                ):
                    active_state.interrupt(
                        reason=f"sentence-boundary barge-in ({barge_in_controller.pending_reason or 'speech'})"
                    )
                    was_interrupted = True
                    display.print_line(
                        f"[{turn_label}] Playback paused at sentence boundary for student.\n"
                    )
                    return

                prepared_text, resolved_lang, pass_lang = _prepare_tts_call_args(
                    tts,
                    sentence_text,
                    language_code=language_code,
                    turn_hindi_seen=turn_hindi_seen,
                )
                if not prepared_text:
                    continue
                if resolved_lang == "hi-IN":
                    turn_hindi_seen = True

                t_synth_start = time.perf_counter()
                if latency_metrics is not None and latency_metrics.t_tts_request is None:
                    latency_metrics.t_tts_request = t_synth_start
                chunk_iter = (
                    tts.synthesize_stream(
                        prepared_text,
                        turn_id=turn_id,
                        language_code=resolved_lang,
                    )
                    if (pass_lang and accepts_lang)
                    else tts.synthesize_stream(prepared_text, turn_id=turn_id)
                )
                sent_emitted = False
                sent_cache_hit = False
                async for sub_chunk in chunk_iter:
                    if not active_state.is_generation_current(gen_id) or (
                        sent_idx > 0
                        and barge_in_controller is not None
                        and barge_in_controller.is_interruption_pending
                    ):
                        was_interrupted = True
                        return
                    if not sent_emitted:
                        sent_emitted = True
                        sent_cache_hit = bool(getattr(sub_chunk, "cache_hit", False))
                        if isinstance(display, _TerminalPipelineDisplay):
                            display.set_active_agent_speech(prepared_text)
                    if latency_metrics is not None and latency_metrics.t_tts_done is None:
                        latency_metrics.t_tts_done = time.perf_counter()
                    if not playback_started:
                        playback_started = True
                        display.print_line(f"[{turn_label}] TTS audio generated successfully.")
                        _safe_transition(
                            active_state,
                            ConversationState.SPEAKING,
                            turn_id=turn_id,
                            reason="playing TTS response",
                        )
                        playback_active.set()
                        display.print_line(f"[{turn_label}] Playing {agent_name}'s voice...")
                        t_first_yield = time.perf_counter()
                        if latency_metrics is not None:
                            latency_metrics.t_play_start = t_first_yield
                    yield sub_chunk
                if sent_emitted:
                    _record_tts_chars(
                        len(prepared_text),
                        cache_hit=sent_cache_hit,
                        latency_metrics=latency_metrics,
                        tts_totals=tts_totals,
                    )
                t_synth_done = time.perf_counter()
                if latency_metrics is not None:
                    latency_metrics.tts_synthesis_ms = round(
                        (latency_metrics.tts_synthesis_ms or 0.0)
                        + (t_synth_done - t_synth_start) * 1000.0,
                        2,
                    )

        try:
            play_res = await speaker.play_stream(
                _iter_text_ws_chunks(),
                turn_id=turn_id,
                should_continue=lambda gid=gen_id: (
                    active_state.is_generation_current(gid)
                    and not (
                        barge_in_controller is not None
                        and barge_in_controller.is_interruption_pending
                    )
                ),
            )
            t_play_call_done = time.perf_counter()
            if playback_started:
                _record_speaker_play_result(
                    latency_metrics,
                    play_res,
                    t_fallback_start=t_first_yield,
                    t_fallback_done=t_play_call_done,
                )
            if bool(getattr(play_res, "interrupted", False)) or (
                not active_state.is_generation_current(gen_id)
            ):
                if (
                    barge_in_controller is not None
                    and barge_in_controller.is_interruption_pending
                    and active_state.is_generation_current(gen_id)
                ):
                    active_state.interrupt(
                        reason=f"immediate barge-in ({barge_in_controller.pending_reason or 'speech'})"
                    )
                was_interrupted = True
                if playback_started:
                    display.print_line(f"[{turn_label}] Playback interrupted.\n")
            if not playback_started:
                _safe_transition(
                    active_state,
                    ConversationState.LISTENING,
                    reason="empty TTS audio",
                )
                display.print_line(f"{agent_name} is listening...")
                return True, False
            if not was_interrupted:
                display.print_line(f"[{turn_label}] Playback completed.\n")
                if post_playback_delay_s > 0:
                    await asyncio.sleep(post_playback_delay_s)
                if isinstance(display, _TerminalPipelineDisplay):
                    display.mark_open_utterances_stale(playback_end_ts=t_play_call_done)
                else:
                    mark_stale = getattr(display, "mark_open_utterances_stale", None)
                    if callable(mark_stale):
                        mark_stale()
                _safe_transition(
                    active_state,
                    ConversationState.LISTENING,
                    reason="playback completed",
                )
                display.print_line(f"{agent_name} is listening...")
            return True, was_interrupted
        except TTSError as exc:
            display.print_line(f"[{turn_label}] TTS failed: {exc}\n")
            _safe_transition(
                active_state,
                ConversationState.ERROR,
                turn_id=turn_id,
                reason="TTS error",
            )
            _safe_transition(
                active_state,
                ConversationState.LISTENING,
                reason="recovering after TTS error",
            )
            display.print_line(f"{agent_name} is listening...")
            logger.error("[%s] TTS error handled without stopping STT/Gemini: %s", turn_label, exc)
            return False, False
        except SpeakerPlaybackError as exc:
            display.print_line(f"[{turn_label}] Speaker playback error: {exc}\n")
            _safe_transition(
                active_state,
                ConversationState.ERROR,
                turn_id=turn_id,
                reason="speaker playback error",
            )
            _safe_transition(
                active_state,
                ConversationState.LISTENING,
                reason="recovering after speaker error",
            )
            display.print_line(f"{agent_name} is listening...")
            logger.error("[%s] Speaker playback error handled cleanly: %s", turn_label, exc)
            return False, False
        finally:
            playback_active.clear()
            if barge_in_controller is not None:
                barge_in_controller.clear_playback_state()
            if isinstance(display, _TerminalPipelineDisplay):
                display.flush_deferred_finals(
                    playback_end_ts=t_play_call_done,
                    was_interrupted=was_interrupted,
                )
            else:
                flush_fn = getattr(display, "flush_deferred_finals", None)
                if callable(flush_fn):
                    flush_fn()
            if latency_metrics is not None:
                latency_metrics.t_playback_cleared = time.perf_counter()

    async def _synthesize_sentence(sentence_text: str) -> tuple[Any | None, float, float]:
        nonlocal turn_hindi_seen
        t_start = time.perf_counter()
        prepared_text, resolved_lang, pass_lang = _prepare_tts_call_args(
            tts,
            sentence_text,
            language_code=language_code,
            turn_hindi_seen=turn_hindi_seen,
        )
        if not prepared_text:
            return None, t_start, time.perf_counter()
        if resolved_lang == "hi-IN":
            turn_hindi_seen = True
        if pass_lang and accepts_lang:
            result = await tts.synthesize(
                prepared_text, turn_id=turn_id, language_code=resolved_lang
            )
        else:
            result = await tts.synthesize(prepared_text, turn_id=turn_id)
        t_done = time.perf_counter()
        return result, t_start, t_done

    was_interrupted = False
    playback_started = False
    prev_play_done: float | None = None
    pending_prefetch: asyncio.Task[tuple[Any | None, float, float]] | None = None
    if isinstance(display, _TerminalPipelineDisplay):
        display.clear_active_agent_speech()
    try:
        for sent_idx, sentence_text in enumerate(sentences):
            if not active_state.is_generation_current(gen_id):
                await _cancel_prefetch_task(pending_prefetch)
                pending_prefetch = None
                logger.info(
                    "[%s] Discarded stale TTS sentence before synthesis (gen=%d < current=%d).",
                    turn_label,
                    gen_id,
                    active_state.generation_id,
                )
                was_interrupted = True
                return False, True

            if (
                sent_idx > 0
                and barge_in_controller is not None
                and barge_in_controller.is_interruption_pending
            ):
                await _cancel_prefetch_task(pending_prefetch)
                pending_prefetch = None
                active_state.interrupt(
                    reason=f"sentence-boundary barge-in ({barge_in_controller.pending_reason or 'speech'})"
                )
                was_interrupted = True
                display.print_line(
                    f"[{turn_label}] Playback paused at sentence boundary for student.\n"
                )
                break

            try:
                if pending_prefetch is not None:
                    prefetch_task = pending_prefetch
                    pending_prefetch = None
                    tts_result, t_synth_start, t_synth_done = await prefetch_task
                else:
                    if latency_metrics is not None and latency_metrics.t_tts_request is None:
                        latency_metrics.t_tts_request = time.perf_counter()
                    tts_result, t_synth_start, t_synth_done = await _synthesize_sentence(
                        sentence_text
                    )
                if latency_metrics is not None:
                    if latency_metrics.t_tts_request is None:
                        latency_metrics.t_tts_request = t_synth_start
                    if latency_metrics.t_tts_done is None:
                        latency_metrics.t_tts_done = t_synth_done
                    latency_metrics.tts_synthesis_ms = round(
                        (latency_metrics.tts_synthesis_ms or 0.0)
                        + (t_synth_done - t_synth_start) * 1000.0,
                        2,
                    )
            except TTSError as exc:
                display.print_line(f"[{turn_label}] TTS failed: {exc}\n")
                _safe_transition(
                    active_state,
                    ConversationState.ERROR,
                    turn_id=turn_id,
                    reason="TTS error",
                )
                _safe_transition(
                    active_state,
                    ConversationState.LISTENING,
                    reason="recovering after TTS error",
                )
                display.print_line(f"{agent_name} is listening...")
                logger.error(
                    "[%s] TTS error handled without stopping STT/Gemini: %s",
                    turn_label,
                    exc,
                )
                return False, False

            if not active_state.is_generation_current(gen_id):
                logger.info(
                    "[%s] Discarded stale TTS audio before playback (gen=%d < current=%d).",
                    turn_label,
                    gen_id,
                    active_state.generation_id,
                )
                was_interrupted = True
                return False, True

            if tts_result is None:
                continue
            _record_tts_chars(
                int(getattr(tts_result, "chars_synthesized", 0) or len(sentence_text.strip())),
                cache_hit=bool(getattr(tts_result, "cache_hit", False)),
                latency_metrics=latency_metrics,
                tts_totals=tts_totals,
            )

            if not playback_started:
                display.print_line(f"[{turn_label}] TTS audio generated successfully.")
                _safe_transition(
                    active_state,
                    ConversationState.SPEAKING,
                    turn_id=turn_id,
                    reason="playing TTS response",
                )
                playback_active.set()
                display.print_line(f"[{turn_label}] Playing {agent_name}'s voice...")
                if latency_metrics is not None:
                    latency_metrics.t_play_start = time.perf_counter()
                playback_started = True
            elif prev_play_done is not None and latency_metrics is not None:
                gap_ms = round((time.perf_counter() - prev_play_done) * 1000.0, 2)
                if (
                    latency_metrics.inter_sentence_gap_ms is None
                    or gap_ms > latency_metrics.inter_sentence_gap_ms
                ):
                    latency_metrics.inter_sentence_gap_ms = gap_ms

            if (
                sent_idx + 1 < len(sentences)
                and active_state.is_generation_current(gen_id)
                and not (
                    barge_in_controller is not None
                    and barge_in_controller.is_interruption_pending
                )
            ):
                pending_prefetch = asyncio.create_task(
                    _synthesize_sentence(sentences[sent_idx + 1]),
                    name=f"tts-prefetch-{turn_id}-{sent_idx + 1}",
                )

            t_play_call_start = time.perf_counter()
            if isinstance(display, _TerminalPipelineDisplay):
                display.set_active_agent_speech(sentence_text)
            play_res = await speaker.play(
                tts_result.samples,
                tts_result.sample_rate,
                tts_result.channels,
                turn_id=turn_id,
                should_continue=lambda gid=gen_id: (
                    active_state.is_generation_current(gid)
                    and not (
                        barge_in_controller is not None
                        and barge_in_controller.is_interruption_pending
                    )
                ),
            )
            t_play_call_done = time.perf_counter()
            prev_play_done = t_play_call_done
            _record_speaker_play_result(
                latency_metrics,
                play_res,
                t_fallback_start=t_play_call_start,
                t_fallback_done=t_play_call_done,
            )
            if bool(getattr(play_res, "interrupted", False)) or (
                not active_state.is_generation_current(gen_id)
            ):
                await _cancel_prefetch_task(pending_prefetch)
                pending_prefetch = None
                if (
                    barge_in_controller is not None
                    and barge_in_controller.is_interruption_pending
                    and active_state.is_generation_current(gen_id)
                ):
                    active_state.interrupt(
                        reason=f"immediate barge-in ({barge_in_controller.pending_reason or 'speech'})"
                    )
                was_interrupted = True
                display.print_line(f"[{turn_label}] Playback interrupted.\n")
                break

            if (
                barge_in_controller is not None
                and barge_in_controller.is_interruption_pending
            ):
                await _cancel_prefetch_task(pending_prefetch)
                pending_prefetch = None
                active_state.interrupt(
                    reason=f"sentence-boundary barge-in ({barge_in_controller.pending_reason or 'speech'})"
                )
                was_interrupted = True
                display.print_line(
                    f"[{turn_label}] Playback paused at sentence boundary for student.\n"
                )
                break

        if not playback_started:
            _safe_transition(
                active_state,
                ConversationState.LISTENING,
                reason="empty TTS audio",
            )
            display.print_line(f"{agent_name} is listening...")
            return True, False

        if not was_interrupted:
            display.print_line(f"[{turn_label}] Playback completed.\n")
            if post_playback_delay_s > 0:
                await asyncio.sleep(post_playback_delay_s)
            if isinstance(display, _TerminalPipelineDisplay):
                display.mark_open_utterances_stale(playback_end_ts=prev_play_done)
            else:
                mark_stale = getattr(display, "mark_open_utterances_stale", None)
                if callable(mark_stale):
                    mark_stale()
    except SpeakerPlaybackError as exc:
        display.print_line(f"[{turn_label}] Playback failed: {exc}\n")
        logger.error(
            "[%s] Speaker playback error handled without stopping STT: %s",
            turn_label,
            exc,
        )
        if active_state.state == ConversationState.SPEAKING:
            _safe_transition(
                active_state,
                ConversationState.LISTENING,
                reason="recovering after playback error",
            )
            display.print_line(f"{agent_name} is listening...")
        return False, False
    finally:
        await _cancel_prefetch_task(pending_prefetch)
        playback_active.clear()
        if barge_in_controller is not None:
            barge_in_controller.clear_playback_state()
        if isinstance(display, _TerminalPipelineDisplay):
            display.flush_deferred_finals(
                playback_end_ts=prev_play_done,
                was_interrupted=was_interrupted,
            )
        else:
            flush_fn = getattr(display, "flush_deferred_finals", None)
            if callable(flush_fn):
                flush_fn()
        if latency_metrics is not None:
            latency_metrics.t_playback_cleared = time.perf_counter()

    if not was_interrupted and active_state.state == ConversationState.SPEAKING:
        _safe_transition(
            active_state,
            ConversationState.LISTENING,
            reason="playback completed",
        )
        display.print_line(f"{agent_name} is listening...")
    return True, was_interrupted


def _drain_queue_nowait(queue: asyncio.Queue[Any]) -> None:
    """Empty all pending items from an asyncio.Queue without blocking."""
    while True:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            break


async def _speak_tts_stream(
    active_engine: ConversationEngine,
    prepared: Any,
    *,
    turn_id: int,
    gen_id: int,
    tts: SarvamTTS | None,
    speaker: SpeakerPlayer | None,
    display: _TerminalPipelineDisplay,
    playback_active: asyncio.Event,
    post_playback_delay_s: float,
    agent_name: str,
    active_state: ConversationStateManager,
    logger: logging.Logger,
    latency_metrics: TurnLatencyMetrics,
    language_code: str | None = None,
    barge_in_controller: SentenceAwareBargeInController | None = None,
    tts_totals: dict[str, int] | None = None,
    backchannel_enabled: bool = True,
    backchannel_delay_seconds: float = 1.35,
    on_reply_audio_start: Callable[[], None] | None = None,
) -> tuple[Any | None, bool, bool]:
    """Run 3-worker streaming pipeline (LLM+Splitter -> TTS -> Speaker).

    Returns `(generated_turn, completed_without_error, was_interrupted)`.
    Holds `playback_active` and `ConversationState.SPEAKING` continuously across
    all sentences of the turn and drains turn-local queues on cancellation.
    """
    turn_label = f"TURN {turn_id:03d}"
    inner_speaker = getattr(speaker, "unwrapped", speaker)
    use_ws_stream = (
        callable(getattr(tts, "synthesize_stream", None))
        and callable(getattr(inner_speaker, "play_stream", None))
    )
    sentence_queue: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue(maxsize=8)
    # Cap audio_queue at 1 in REST-prefetch mode; allow small burst buffer (6) in WS PCM chunk mode.
    audio_queue: asyncio.Queue[tuple[int, int, Any] | None] = asyncio.Queue(
        maxsize=6 if use_ws_stream else 1
    )

    splitter = IncrementalSentenceSplitter(
        max_chars=165,
        soft_split_min_chars=75,
        first_chunk_soft_split_min_chars=24,
    )
    raw_chunks: list[str] = []
    generated_turn: Any | None = None
    first_sentence_queued = False
    tts_failed = False
    playback_error = False
    was_interrupted = False
    llm_error: BaseException | None = None
    security_blocked_fallback: str | None = None
    real_audio_ready = asyncio.Event()
    bc_started = asyncio.Event()
    bc_finished = asyncio.Event()
    has_backchannel_task = (
        bool(backchannel_enabled)
        and callable(getattr(tts, "get_cached_backchannel", None))
        and speaker is not None
    )
    if not has_backchannel_task:
        bc_finished.set()

    def _signal_real_audio_ready() -> None:
        if not real_audio_ready.is_set():
            real_audio_ready.set()
        if (
            task_bc is not None
            and not task_bc.done()
            and not bc_started.is_set()
        ):
            task_bc.cancel()

    def _still_valid() -> bool:
        return (
            active_state.is_generation_current(gen_id)
            and not active_engine.wrong_person_detected()
            and security_blocked_fallback is None
        )

    async def _task_a_llm_and_split() -> None:
        nonlocal first_sentence_queued, generated_turn, llm_error, security_blocked_fallback, was_interrupted
        seq_idx = 0
        new_buf_fn = getattr(active_engine, "new_stream_gate_buffer", None)
        stream_gate_buf = new_buf_fn() if callable(new_buf_fn) else None

        async def _finalize_blocked_after_stream_close(blocked_text: str) -> None:
            nonlocal security_blocked_fallback, generated_turn, was_interrupted
            security_blocked_fallback = blocked_text
            _drain_queue_nowait(sentence_queue)
            _drain_queue_nowait(audio_queue)
            if speaker is not None:
                speaker.stop()
            playback_active.clear()
            full_blocked_raw = "".join(raw_chunks)
            if full_blocked_raw.strip() and active_state.is_generation_current(gen_id):
                generated_turn = await active_engine.finalize_streamed_turn(
                    prepared,
                    full_blocked_raw,
                    turn_id=turn_id,
                    generation_id=gen_id,
                )
            if first_sentence_queued and active_state.is_generation_current(gen_id):
                was_interrupted = True
                active_state.interrupt(
                    reason="mid-stream output security gate block"
                )

        try:
            latency_metrics.t_llm_request = time.perf_counter()
            async for delta in active_engine.stream_llm_deltas(
                prepared, turn_id=turn_id, generation_id=gen_id
            ):
                if not _still_valid():
                    was_interrupted = True
                    return
                if latency_metrics.t_llm_first_token is None:
                    latency_metrics.t_llm_first_token = time.perf_counter()
                raw_chunks.append(delta)
                cumulative_res = (
                    stream_gate_buf.check_raw_delta(delta)
                    if stream_gate_buf is not None
                    else active_engine.evaluate_stream_sentence("".join(raw_chunks))
                )
                if cumulative_res is not None and cumulative_res.blocked:
                    security_blocked_fallback = cumulative_res.text
                    break
                for sentence in splitter.push(delta):
                    if not _still_valid():
                        was_interrupted = True
                        return
                    if stream_gate_buf is not None:
                        gate_res = stream_gate_buf.push_sentence(sentence)
                        if gate_res is None:
                            continue
                    else:
                        gate_res = active_engine.evaluate_stream_sentence(sentence)
                    if gate_res.blocked:
                        security_blocked_fallback = gate_res.text
                        break
                    if not gate_res.text.strip():
                        continue
                    await sentence_queue.put((gen_id, seq_idx, gate_res.text))
                    if seq_idx == 0:
                        first_sentence_queued = True
                        latency_metrics.t_first_sentence = time.perf_counter()
                    seq_idx += 1
                    latency_metrics.queued_sentences = seq_idx
                if security_blocked_fallback is not None:
                    break

            if security_blocked_fallback is not None:
                await _finalize_blocked_after_stream_close(security_blocked_fallback)
                return

            if not _still_valid():
                was_interrupted = True
                return

            latency_metrics.t_llm_done = time.perf_counter()
            tail = splitter.flush()
            if stream_gate_buf is not None:
                tail_res = stream_gate_buf.push_sentence(tail) if tail else None
                if tail_res is not None and tail_res.blocked:
                    await _finalize_blocked_after_stream_close(tail_res.text)
                    return
                if tail_res is not None and tail_res.text.strip() and _still_valid():
                    await sentence_queue.put((gen_id, seq_idx, tail_res.text))
                    if seq_idx == 0:
                        first_sentence_queued = True
                        latency_metrics.t_first_sentence = time.perf_counter()
                    seq_idx += 1
                    latency_metrics.queued_sentences = seq_idx
                flush_res = stream_gate_buf.flush()
                if flush_res is not None and flush_res.blocked:
                    await _finalize_blocked_after_stream_close(flush_res.text)
                    return
                if flush_res is not None and flush_res.text.strip() and _still_valid():
                    await sentence_queue.put((gen_id, seq_idx, flush_res.text))
                    if seq_idx == 0:
                        first_sentence_queued = True
                        latency_metrics.t_first_sentence = time.perf_counter()
                    seq_idx += 1
                    latency_metrics.queued_sentences = seq_idx
            elif tail:
                cumulative_res = active_engine.evaluate_stream_sentence("".join(raw_chunks))
                if cumulative_res.blocked:
                    await _finalize_blocked_after_stream_close(cumulative_res.text)
                    return
                gate_res = active_engine.evaluate_stream_sentence(tail)
                if gate_res.blocked:
                    await _finalize_blocked_after_stream_close(gate_res.text)
                    return
                if gate_res.text.strip() and _still_valid():
                    await sentence_queue.put((gen_id, seq_idx, gate_res.text))
                    if seq_idx == 0:
                        first_sentence_queued = True
                        latency_metrics.t_first_sentence = time.perf_counter()
                    seq_idx += 1
                    latency_metrics.queued_sentences = seq_idx

            full_raw = "".join(raw_chunks)
            if full_raw.strip() and _still_valid() and security_blocked_fallback is None:
                generated_turn = await active_engine.finalize_streamed_turn(
                    prepared,
                    full_raw,
                    turn_id=turn_id,
                    generation_id=gen_id,
                )
                if generated_turn is not None and generated_turn.final_reply:
                    display.print_line(
                        f"[{turn_label}] Gemini response: {generated_turn.final_reply}"
                    )
        except asyncio.CancelledError:
            was_interrupted = True
            raise
        except BaseException as exc:  # noqa: BLE001
            llm_error = exc
        finally:
            try:
                sentence_queue.put_nowait(None)
            except asyncio.QueueFull:
                _drain_queue_nowait(sentence_queue)
                sentence_queue.put_nowait(None)

    async def _task_b_tts() -> None:
        nonlocal tts_failed, was_interrupted
        try:
            if tts is None or speaker is None:
                while True:
                    item = await sentence_queue.get()
                    if item is None:
                        break
                return

            accepts_lang = _tts_accepts_language_code(tts)
            turn_hindi_seen = language_code == "hi-IN"
            while True:
                item = await sentence_queue.get()
                if item is None:
                    break
                item_gen_id, seq, sentence = item
                if item_gen_id != gen_id or not _still_valid():
                    was_interrupted = True
                    break

                if seq > 0 and barge_in_controller is not None and (
                    not _still_valid() or barge_in_controller.is_interruption_pending
                ):
                    was_interrupted = True
                    break

                if seq == 0:
                    _safe_transition(
                        active_state,
                        ConversationState.GENERATING_SPEECH,
                        turn_id=turn_id,
                        reason="synthesizing streamed TTS",
                    )
                    display.print_line(f"[{turn_label}] TTS generating audio...")
                    latency_metrics.t_tts_request = time.perf_counter()

                prepared_sentence, resolved_lang, pass_lang = _prepare_tts_call_args(
                    tts,
                    sentence,
                    language_code=language_code,
                    turn_hindi_seen=turn_hindi_seen,
                )
                if not prepared_sentence:
                    continue
                if resolved_lang == "hi-IN":
                    turn_hindi_seen = True
                streamed_sentence_map[seq] = prepared_sentence

                try:
                    t_synth_start = time.perf_counter()
                    if use_ws_stream:
                        chunk_iter = (
                            tts.synthesize_stream(
                                prepared_sentence,
                                turn_id=turn_id,
                                language_code=resolved_lang,
                            )
                            if (pass_lang and accepts_lang)
                            else tts.synthesize_stream(prepared_sentence, turn_id=turn_id)
                        )
                        emitted_chunk = False
                        sent_cache_hit = False
                        try:
                            async for sub_chunk in chunk_iter:
                                if not _still_valid() or (
                                    seq > 0
                                    and barge_in_controller is not None
                                    and barge_in_controller.is_interruption_pending
                                ):
                                    was_interrupted = True
                                    break
                                if sub_chunk is None:
                                    continue
                                if not emitted_chunk:
                                    emitted_chunk = True
                                    sent_cache_hit = bool(getattr(sub_chunk, "cache_hit", False))
                                    _record_tts_chars(
                                        len(prepared_sentence),
                                        cache_hit=sent_cache_hit,
                                        latency_metrics=latency_metrics,
                                        tts_totals=tts_totals,
                                    )
                                    if seq == 0:
                                        latency_metrics.t_tts_done = time.perf_counter()
                                        _signal_real_audio_ready()
                                        display.print_line(f"[{turn_label}] TTS audio generated successfully.")
                                while True:
                                    if not _still_valid() or (
                                        barge_in_controller is not None
                                        and barge_in_controller.is_interruption_pending
                                    ):
                                        was_interrupted = True
                                        break
                                    try:
                                        await asyncio.wait_for(
                                            audio_queue.put((gen_id, seq, sub_chunk)),
                                            timeout=0.05,
                                        )
                                        break
                                    except asyncio.TimeoutError:
                                        continue
                                if was_interrupted:
                                    break
                        finally:
                            aclose_chunk_iter = getattr(chunk_iter, "aclose", None)
                            if callable(aclose_chunk_iter):
                                try:
                                    await aclose_chunk_iter()
                                except Exception:  # noqa: BLE001
                                    pass
                        t_synth_done = time.perf_counter()
                        latency_metrics.tts_synthesis_ms = round(
                            (latency_metrics.tts_synthesis_ms or 0.0)
                            + (t_synth_done - t_synth_start) * 1000.0,
                            2,
                        )
                        if was_interrupted:
                            break
                        continue

                    if pass_lang and accepts_lang:
                        tts_result = await tts.synthesize(
                            prepared_sentence,
                            turn_id=turn_id,
                            language_code=resolved_lang,
                        )
                    else:
                        tts_result = await tts.synthesize(prepared_sentence, turn_id=turn_id)
                    t_synth_done = time.perf_counter()
                    latency_metrics.tts_synthesis_ms = round(
                        (latency_metrics.tts_synthesis_ms or 0.0)
                        + (t_synth_done - t_synth_start) * 1000.0,
                        2,
                    )
                except TTSError as exc:
                    latency_metrics.tts_failures += 1
                    tts_failed = True
                    display.print_line(f"[{turn_label}] TTS failed: {exc}\n")
                    logger.error(
                        "[%s] Streamed TTS failed on sentence %d: %s",
                        turn_label,
                        seq,
                        exc,
                    )
                    break

                if not _still_valid():
                    was_interrupted = True
                    break
                if tts_result is None:
                    continue
                _record_tts_chars(
                    len(prepared_sentence),
                    cache_hit=bool(getattr(tts_result, "cache_hit", False)),
                    latency_metrics=latency_metrics,
                    tts_totals=tts_totals,
                )
                if seq == 0:
                    latency_metrics.t_tts_done = time.perf_counter()
                    _signal_real_audio_ready()
                    display.print_line(f"[{turn_label}] TTS audio generated successfully.")
                while True:
                    if not _still_valid() or (
                        barge_in_controller is not None
                        and barge_in_controller.is_interruption_pending
                    ):
                        was_interrupted = True
                        break
                    try:
                        await asyncio.wait_for(
                            audio_queue.put((gen_id, seq, tts_result)),
                            timeout=0.05,
                        )
                        break
                    except asyncio.TimeoutError:
                        continue
                if was_interrupted:
                    break
        except asyncio.CancelledError:
            was_interrupted = True
            raise
        finally:
            if was_interrupted or playback_error:
                try:
                    audio_queue.put_nowait(None)
                except asyncio.QueueFull:
                    _drain_queue_nowait(audio_queue)
                    audio_queue.put_nowait(None)
            else:
                while True:
                    try:
                        audio_queue.put_nowait(None)
                        break
                    except asyncio.QueueFull:
                        if playback_error or was_interrupted or not _still_valid():
                            _drain_queue_nowait(audio_queue)
                            audio_queue.put_nowait(None)
                            break
                        await asyncio.sleep(0.01)

    streamed_sentence_map: dict[int, str] = {}

    async def _task_c_playback() -> None:
        nonlocal playback_error, was_interrupted
        playback_started = False
        prev_play_done: float | None = None
        t_play_done_ts: float | None = None
        if isinstance(display, _TerminalPipelineDisplay):
            display.clear_active_agent_speech()
        try:
            if tts is None or speaker is None:
                _safe_transition(
                    active_state,
                    ConversationState.LISTENING,
                    reason="TTS disabled",
                )
                display.print_line("")
                display.print_line(f"{agent_name} is listening...")
                return

            if use_ws_stream:
                prev_seq: int | None = None
                t_first_yield: float | None = None

                async def _iter_streamed_chunks() -> Any:
                    nonlocal playback_started, prev_seq, was_interrupted, t_first_yield
                    while True:
                        item = await audio_queue.get()
                        if item is None:
                            break
                        item_gen_id, seq, tts_result = item
                        if item_gen_id != gen_id or not _still_valid():
                            was_interrupted = True
                            break
                        if (
                            playback_started
                            and prev_seq is not None
                            and seq > prev_seq
                            and barge_in_controller is not None
                            and barge_in_controller.is_interruption_pending
                        ):
                            active_state.interrupt(
                                reason=f"sentence-boundary barge-in ({barge_in_controller.pending_reason or 'speech'})"
                            )
                            was_interrupted = True
                            display.print_line(
                                f"[{turn_label}] Playback paused at sentence boundary for student.\n"
                            )
                            break
                        if prev_seq != seq and isinstance(display, _TerminalPipelineDisplay):
                            sent_txt = streamed_sentence_map.get(seq)
                            if sent_txt:
                                display.set_active_agent_speech(sent_txt)
                        prev_seq = seq
                        if not playback_started:
                            _signal_real_audio_ready()
                            if bc_started.is_set() and not bc_finished.is_set():
                                try:
                                    await asyncio.wait_for(bc_finished.wait(), timeout=0.5)
                                except asyncio.TimeoutError:
                                    pass
                            playback_started = True
                            if callable(on_reply_audio_start):
                                on_reply_audio_start()
                            _safe_transition(
                                active_state,
                                ConversationState.SPEAKING,
                                turn_id=turn_id,
                                reason="playing streamed TTS response",
                            )
                            playback_active.set()
                            display.print_line(f"[{turn_label}] Playing {agent_name}'s voice...")
                            t_first_yield = time.perf_counter()
                            latency_metrics.t_play_start = t_first_yield
                        else:
                            playback_active.set()
                        yield tts_result

                try:
                    play_res = await speaker.play_stream(
                        _iter_streamed_chunks(),
                        turn_id=turn_id,
                        should_continue=lambda gid=gen_id: (
                            active_state.is_generation_current(gid)
                            and not active_engine.wrong_person_detected()
                            and not (
                                barge_in_controller is not None
                                and barge_in_controller.is_interruption_pending
                            )
                        ),
                    )
                    t_play_call_done = time.perf_counter()
                    t_play_done_ts = t_play_call_done
                except SpeakerPlaybackError as exc:
                    playback_error = True
                    logger.error(
                        "[%s] Speaker playback error during WS stream: %s",
                        turn_label,
                        exc,
                    )
                    play_res = None

                if play_res is not None:
                    if playback_started:
                        _record_speaker_play_result(
                            latency_metrics,
                            play_res,
                            t_fallback_start=t_first_yield,
                            t_fallback_done=t_play_call_done,
                        )
                    else:
                        latency_metrics.t_play_done = time.perf_counter()
                    if bool(getattr(play_res, "interrupted", False)) or not _still_valid():
                        if (
                            barge_in_controller is not None
                            and barge_in_controller.is_interruption_pending
                            and active_state.is_generation_current(gen_id)
                        ):
                            active_state.interrupt(
                                reason=f"immediate barge-in ({barge_in_controller.pending_reason or 'speech'})"
                            )
                        was_interrupted = True
                        display.print_line(f"[{turn_label}] Playback interrupted.\n")
            else:
                while True:
                    item = await audio_queue.get()
                    if item is None:
                        break
                    item_gen_id, _seq, tts_result = item
                    if item_gen_id != gen_id or not _still_valid():
                        was_interrupted = True
                        break

                    if (
                        playback_started
                        and barge_in_controller is not None
                        and barge_in_controller.is_interruption_pending
                    ):
                        active_state.interrupt(
                            reason=f"sentence-boundary barge-in ({barge_in_controller.pending_reason or 'speech'})"
                        )
                        was_interrupted = True
                        display.print_line(
                            f"[{turn_label}] Playback paused at sentence boundary for student.\n"
                        )
                        break

                    if not playback_started:
                        _signal_real_audio_ready()
                        if bc_started.is_set() and not bc_finished.is_set():
                            try:
                                await asyncio.wait_for(bc_finished.wait(), timeout=0.5)
                            except asyncio.TimeoutError:
                                pass
                        playback_started = True
                        if callable(on_reply_audio_start):
                            on_reply_audio_start()
                        _safe_transition(
                            active_state,
                            ConversationState.SPEAKING,
                            turn_id=turn_id,
                            reason="playing streamed TTS response",
                        )
                        playback_active.set()
                        display.print_line(f"[{turn_label}] Playing {agent_name}'s voice...")
                        latency_metrics.t_play_start = time.perf_counter()
                    elif prev_play_done is not None:
                        gap_ms = round((time.perf_counter() - prev_play_done) * 1000.0, 2)
                        if (
                            latency_metrics.inter_sentence_gap_ms is None
                            or gap_ms > latency_metrics.inter_sentence_gap_ms
                        ):
                            latency_metrics.inter_sentence_gap_ms = gap_ms

                    try:
                        t_play_call_start = time.perf_counter()
                        if isinstance(display, _TerminalPipelineDisplay):
                            sent_txt = streamed_sentence_map.get(_seq)
                            if sent_txt:
                                display.set_active_agent_speech(sent_txt)
                        play_res = await speaker.play(
                            tts_result.samples,
                            tts_result.sample_rate,
                            tts_result.channels,
                            turn_id=turn_id,
                            should_continue=lambda gid=gen_id: (
                                active_state.is_generation_current(gid)
                                and not active_engine.wrong_person_detected()
                                and security_blocked_fallback is None
                                and not (
                                    barge_in_controller is not None
                                    and barge_in_controller.is_interruption_pending
                                )
                            ),
                        )
                        t_play_call_done = time.perf_counter()
                        _record_speaker_play_result(
                            latency_metrics,
                            play_res,
                            t_fallback_start=t_play_call_start,
                            t_fallback_done=t_play_call_done,
                        )
                    except SpeakerPlaybackError as exc:
                        playback_error = True
                        logger.error(
                            "[%s] Speaker playback error during stream: %s",
                            turn_label,
                            exc,
                        )
                        break

                    prev_play_done = time.perf_counter()
                    t_play_done_ts = prev_play_done
                    latency_metrics.t_play_done = prev_play_done
                    if bool(getattr(play_res, "interrupted", False)) or not _still_valid():
                        if (
                            barge_in_controller is not None
                            and barge_in_controller.is_interruption_pending
                            and active_state.is_generation_current(gen_id)
                        ):
                            active_state.interrupt(
                                reason=f"immediate barge-in ({barge_in_controller.pending_reason or 'speech'})"
                            )
                        was_interrupted = True
                        display.print_line(f"[{turn_label}] Playback interrupted.\n")
                        break

                    if (
                        barge_in_controller is not None
                        and barge_in_controller.is_interruption_pending
                    ):
                        active_state.interrupt(
                            reason=f"sentence-boundary barge-in ({barge_in_controller.pending_reason or 'speech'})"
                        )
                        was_interrupted = True
                        display.print_line(
                            f"[{turn_label}] Playback paused at sentence boundary for student.\n"
                        )
                        break

            if playback_started and not was_interrupted and not playback_error and not tts_failed:
                display.print_line(f"[{turn_label}] Playback completed.\n")
                if post_playback_delay_s > 0:
                    await asyncio.sleep(post_playback_delay_s)
                if isinstance(display, _TerminalPipelineDisplay):
                    display.mark_open_utterances_stale(playback_end_ts=t_play_done_ts)
                else:
                    mark_stale = getattr(display, "mark_open_utterances_stale", None)
                    if callable(mark_stale):
                        mark_stale()
        except asyncio.CancelledError:
            was_interrupted = True
            raise
        finally:
            playback_active.clear()
            if barge_in_controller is not None:
                barge_in_controller.clear_playback_state()
            if isinstance(display, _TerminalPipelineDisplay):
                display.flush_deferred_finals(
                    playback_end_ts=t_play_done_ts,
                    was_interrupted=was_interrupted,
                )
            else:
                flush_fn = getattr(display, "flush_deferred_finals", None)
                if callable(flush_fn):
                    flush_fn()
            latency_metrics.t_playback_cleared = time.perf_counter()
            if (
                not was_interrupted
                and active_state.state == ConversationState.SPEAKING
            ):
                _safe_transition(
                    active_state,
                    ConversationState.LISTENING,
                    reason=(
                        "recovering after playback error"
                        if playback_error
                        else "streaming playback completed"
                    ),
                )
                display.print_line(f"{agent_name} is listening...")
            elif (
                (tts_failed or playback_error)
                and not was_interrupted
                and active_state.state
                in (ConversationState.PROCESSING, ConversationState.GENERATING_SPEECH)
            ):
                _safe_transition(
                    active_state,
                    ConversationState.ERROR,
                    turn_id=turn_id,
                    reason="streamed TTS/playback error",
                )
                _safe_transition(
                    active_state,
                    ConversationState.LISTENING,
                    reason="recovering after streamed TTS/playback error",
                )
                display.print_line(f"{agent_name} is listening...")

    async def _task_backchannel() -> None:
        get_bc = getattr(tts, "get_cached_backchannel", None)
        if not callable(get_bc) or speaker is None:
            bc_finished.set()
            return
        bc_active = False
        try:
            await asyncio.sleep(max(0.0, float(backchannel_delay_seconds)))
            if (
                first_sentence_queued
                or not sentence_queue.empty()
                or real_audio_ready.is_set()
                or not _still_valid()
                or playback_active.is_set()
                or (
                    barge_in_controller is not None
                    and barge_in_controller.is_interruption_pending
                )
            ):
                return
            bc_audio = get_bc(language_code=language_code)
            if bc_audio is None or real_audio_ready.is_set():
                return
            bc_started.set()
            playback_active.set()
            bc_active = True
            await speaker.play(
                bc_audio.samples,
                bc_audio.sample_rate,
                bc_audio.channels,
                turn_id=turn_id,
                should_continue=lambda gid=gen_id: (
                    active_state.is_generation_current(gid)
                    and not active_engine.wrong_person_detected()
                    and not real_audio_ready.is_set()
                    and not (
                        barge_in_controller is not None
                        and barge_in_controller.is_interruption_pending
                    )
                ),
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            pass
        finally:
            if (
                bc_active
                and active_state.state != ConversationState.SPEAKING
                and not real_audio_ready.is_set()
            ):
                playback_active.clear()
            bc_finished.set()

    task_bc: asyncio.Task[None] | None = None
    task_a = asyncio.create_task(_task_a_llm_and_split(), name=f"stream-llm-{turn_id}")
    task_b = asyncio.create_task(_task_b_tts(), name=f"stream-tts-{turn_id}")
    task_c = asyncio.create_task(_task_c_playback(), name=f"stream-play-{turn_id}")
    task_bc = (
        asyncio.create_task(_task_backchannel(), name=f"stream-bc-{turn_id}")
        if has_backchannel_task
        else None
    )

    try:
        await asyncio.gather(task_a, task_b, task_c)
    except asyncio.CancelledError:
        was_interrupted = True
        for t in (task_a, task_b, task_c, task_bc):
            if t is not None and not t.done():
                t.cancel()
        await asyncio.gather(
            *[t for t in (task_a, task_b, task_c, task_bc) if t is not None],
            return_exceptions=True,
        )
        raise
    finally:
        for t in (task_a, task_b, task_c, task_bc):
            if t is not None and not t.done():
                t.cancel()
        await asyncio.gather(
            *[t for t in (task_a, task_b, task_c, task_bc) if t is not None],
            return_exceptions=True,
        )
        _drain_queue_nowait(sentence_queue)
        _drain_queue_nowait(audio_queue)

    if llm_error is not None:
        if not first_sentence_queued and not was_interrupted:
            raise llm_error
        logger.error(
            "[%s] LLM stream failed after partial output: %s",
            turn_label,
            llm_error,
        )
        return generated_turn, False, True

    if security_blocked_fallback is not None and not first_sentence_queued:
        display.print_line(f"[{turn_label}] Privacy fallback: {security_blocked_fallback}")
        ok_fb, int_fb = await _speak_tts_text(
            security_blocked_fallback,
            turn_id=turn_id,
            gen_id=gen_id,
            tts=tts,
            speaker=speaker,
            display=display,
            playback_active=playback_active,
            post_playback_delay_s=post_playback_delay_s,
            agent_name=agent_name,
            active_state=active_state,
            logger=logger,
            language_code=language_code,
            latency_metrics=latency_metrics,
            barge_in_controller=barge_in_controller,
            tts_totals=tts_totals,
        )
        return generated_turn, ok_fb, int_fb

    completed_ok = not tts_failed and not playback_error and not was_interrupted
    return generated_turn, completed_ok, was_interrupted


async def _generate_stateless_opening(gemini: Any, request: LLMRequest) -> Any:
    """Generate a proactive opening via direct provider or router without mutating history."""
    direct_generate = getattr(gemini, "generate", None)
    if callable(direct_generate):
        return await direct_generate(request)

    primary = getattr(gemini, "primary_provider", None)
    if primary is None or not callable(getattr(primary, "generate", None)):
        return None

    try:
        return await primary.generate(request)
    except asyncio.CancelledError:
        raise
    except LLMError as exc:
        fallback_enabled = bool(getattr(gemini, "fallback_enabled", False))
        fallback = getattr(gemini, "fallback_provider", None)
        if (
            not exc.fallback_eligible
            or not fallback_enabled
            or fallback is None
            or not callable(getattr(fallback, "generate", None))
        ):
            raise
        return await fallback.generate(request)


async def _llm_tts_worker(
    transcript_queue: asyncio.Queue[tuple[int, int, str] | None],
    gemini: GeminiLLM,
    tts: SarvamTTS | None,
    speaker: SpeakerPlayer | None,
    display: _TerminalPipelineDisplay,
    playback_active: asyncio.Event,
    post_playback_delay_s: float,
    agent_name: str,
    logger: logging.Logger,
    stop_event: asyncio.Event,
    state_manager: ConversationStateManager | None = None,
    workflow: PostAdmissionWorkflow | None = None,
    stream_ready_event: asyncio.Event | None = None,
    storage: SQLiteCallStorage | None = None,
    session_id: str | None = None,
    secrets_to_redact: tuple[str, ...] = (),
    pending_storage_tasks: set[asyncio.Task[None]] | None = None,
    turn_language_meta: dict[int, tuple[str | None, float | None]] | None = None,
    silence_timeout_seconds: float = 12.0,
    security_gate: OutputSecurityGate | None = None,
    security_state: SecurityState | None = None,
    engine: ConversationEngine | None = None,
    runtime_metadata: Mapping[str, Any] | None = None,
    activity_tracker: _SpeechActivityTracker | None = None,
    turn_stt_timestamps: dict[int, float] | None = None,
    turn_stt_timing_meta: dict[int, dict[str, float | None]] | None = None,
    latency_history: deque[TurnLatencyMetrics] | None = None,
    barge_in_controller: SentenceAwareBargeInController | None = None,
    opening_greeting: str | None = None,
    fallback_opening_greeting: str | None = None,
    proactive_opening: bool | None = None,
    backchannel_enabled: bool = False,
    backchannel_delay_seconds: float = 1.35,
    call_metrics: list[TurnLatencyMetrics] | None = None,
    call_tts_totals: dict[str, int] | None = None,
    call_extra_usage: dict[str, int] | None = None,
    coalesce_waiting_transcripts: bool | None = None,
    pending_turn_control: dict[str, Any] | None = None,
    event_sink: CallEventSink | None = None,
) -> None:
    """Process finalized turns in order with generation-ID staleness protection."""
    active_state = state_manager or ConversationStateManager()
    tracker = activity_tracker or _SpeechActivityTracker(active_state)
    active_latency_history: deque[TurnLatencyMetrics] = (
        latency_history if latency_history is not None else deque(maxlen=20)
    )
    tts_totals_acc = call_tts_totals if call_tts_totals is not None else {}
    effective_coalesce = (
        bool(coalesce_waiting_transcripts)
        if coalesce_waiting_transcripts is not None
        else (turn_stt_timestamps is not None)
    )
    if active_state.state == ConversationState.IDLE:
        active_state.transition(ConversationState.LISTENING, reason="worker ready")
    identity_redacted = False
    active_engine = engine or ConversationEngine(
        gemini,
        security_policy=(
            SecurityPolicy(
                require_identity_verification=False,
                secrets_to_redact=secrets_to_redact,
            )
            if security_gate is None
            else None
        ),
        security_state=security_state,
        output_gate=security_gate,
        secrets_to_redact=secrets_to_redact,
        role_adapter=workflow,
        is_generation_current=active_state.is_generation_current,
        static_503_fallback_text=GEMINI_503_FALLBACK_TEXT,
        static_timeout_fallback_text=GEMINI_TIMEOUT_FALLBACK_TEXT,
    )

    static_general_runtime_context = (
        _build_general_mode_runtime_context(runtime_metadata)
        if active_engine.role_adapter is None
        else None
    )

    def _schedule_storage(coro: Any) -> None:
        if (storage is None and event_sink is None) or not session_id:
            coro.close()
            return
        task = asyncio.create_task(coro)
        if pending_storage_tasks is not None:
            pending_storage_tasks.add(task)
            task.add_done_callback(pending_storage_tasks.discard)

    def _emit_turn_latency(metrics_obj: TurnLatencyMetrics) -> None:
        if call_metrics is not None:
            call_metrics.append(metrics_obj)
        payload = metrics_obj.to_log_dict()
        logger.info("%s", json.dumps(payload))
        if event_sink is not None and session_id:
            _schedule_storage(
                event_sink.on_latency_turn(
                    session_id=session_id,
                    metrics=payload,
                )
            )

    try:
        adapter_opening_played = False
        if active_engine.role_adapter is not None and not stop_event.is_set():
            if stream_ready_event is not None:
                while not stream_ready_event.is_set() and not stop_event.is_set():
                    try:
                        await asyncio.wait_for(stream_ready_event.wait(), timeout=0.2)
                    except asyncio.TimeoutError:
                        continue
            if not stop_event.is_set():
                opening_text = active_engine.get_opening_greeting()
                if opening_text:
                    adapter_opening_played = True
                    active_engine.seed_opening_greeting(opening_text)
                    display.print_line(f"\n[OPENING] {agent_name}: {opening_text}")
                    opening_ok, opening_interrupted = await _speak_tts_text(
                        opening_text,
                        turn_id=None,
                        gen_id=active_state.generation_id,
                        tts=tts,
                        speaker=speaker,
                        display=display,
                        playback_active=playback_active,
                        post_playback_delay_s=post_playback_delay_s,
                        agent_name=agent_name,
                        active_state=active_state,
                        logger=logger,
                        language_code=active_engine.active_language(),
                        tts_totals=tts_totals_acc,
                    )
                    active_engine.confirm_opening_played(
                        interrupted=(not opening_ok) or opening_interrupted
                    )
                    _schedule_storage(
                        _safe_storage_add_message(
                            storage,
                            session_id=session_id,
                            turn_number=0,
                            speaker=Speaker.SARA,
                            message_text=opening_text,
                            workflow_stage=active_engine.stage_label(),
                            response_source="opening",
                            interrupted=(not opening_ok) or opening_interrupted,
                            privacy_blocked=False,
                            logger=logger,
                            event_sink=event_sink,
                        )
                    )
                    if opening_ok and not opening_interrupted:
                        tracker.mark_activity()
        meta_proactive = (
            runtime_metadata.get("proactive_opening")
            if isinstance(runtime_metadata, Mapping)
            else None
        )
        effective_proactive_opening = (
            meta_proactive if isinstance(meta_proactive, bool) else bool(proactive_opening)
        )
        effective_opening_template = opening_greeting or (
            runtime_metadata.get("opening_greeting")
            if isinstance(runtime_metadata, Mapping)
            else None
        )
        effective_fallback_greeting = fallback_opening_greeting or (
            runtime_metadata.get("fallback_opening_greeting")
            if isinstance(runtime_metadata, Mapping)
            else None
        )
        static_opening_text = (
            format_opening_greeting(
                effective_opening_template,
                runtime_metadata,
                fallback_greeting=(
                    effective_fallback_greeting
                    if isinstance(effective_fallback_greeting, str)
                    else None
                ),
                agent_name=agent_name,
            )
            if isinstance(effective_opening_template, str) and effective_opening_template.strip()
            else None
        )
        if (
            not adapter_opening_played
            and (effective_proactive_opening or static_opening_text is not None)
            and not stop_event.is_set()
        ):
            if stream_ready_event is not None:
                while not stream_ready_event.is_set() and not stop_event.is_set():
                    try:
                        await asyncio.wait_for(stream_ready_event.wait(), timeout=0.2)
                    except asyncio.TimeoutError:
                        continue
            opening_seeded = False
            opening_gen_id = active_state.generation_id
            can_generate_opening = callable(getattr(gemini, "generate", None)) or callable(
                getattr(getattr(gemini, "primary_provider", None), "generate", None)
            )
            if (
                not stop_event.is_set()
                and active_state.is_generation_current(opening_gen_id)
                and (static_opening_text is not None or can_generate_opening)
            ):
                opening_text: str | None = None
                if static_opening_text is not None:
                    gate_res = active_engine.evaluate_output(static_opening_text)
                    if (
                        not gate_res.blocked
                        and gate_res.action != OutputGateAction.BLOCKED
                        and gate_res.text.strip()
                    ):
                        opening_text = gate_res.text.strip()
                else:
                    base_prompt = (
                        active_engine.loaded_prompt.text
                        if active_engine.loaded_prompt is not None
                        else getattr(gemini, "_system_prompt", None)
                    )
                    opening_instruction = compose_system_instruction(
                        base_prompt if isinstance(base_prompt, str) else None,
                        _build_general_mode_runtime_context(runtime_metadata),
                    )
                    try:
                        opening_resp = await _generate_stateless_opening(
                            gemini,
                            LLMRequest(
                                user_text=(
                                    "[Outbound call connected. Deliver only your Stage 1 "
                                    "opening greeting now.]"
                                ),
                                system_instruction=opening_instruction,
                                history=(),
                            ),
                        )
                        if call_extra_usage is not None and opening_resp is not None:
                            op_meta = getattr(opening_resp, "metadata", None)
                            op_usage = op_meta.get("usage") if isinstance(op_meta, dict) else None
                            if isinstance(op_usage, dict):
                                for tk in ("input_tokens", "output_tokens", "total_tokens"):
                                    tv = op_usage.get(tk)
                                    if isinstance(tv, int):
                                        call_extra_usage[tk] = call_extra_usage.get(tk, 0) + tv
                        raw_opening = getattr(opening_resp, "text", None)
                        if isinstance(raw_opening, str) and raw_opening.strip():
                            gate_res = active_engine.evaluate_output(raw_opening.strip())
                            if (
                                gate_res.blocked
                                or gate_res.action == OutputGateAction.BLOCKED
                            ):
                                logger.warning(
                                    "[OPENING] Proactive opening rejected by output security gate (reason=%s).",
                                    gate_res.reason,
                                )
                            elif gate_res.text.strip():
                                opening_text = gate_res.text.strip()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.error(
                            "[OPENING] Proactive opening generation failed; continuing to listen: %s",
                            exc,
                        )

                if (
                    opening_text
                    and not stop_event.is_set()
                    and active_state.is_generation_current(opening_gen_id)
                ):
                    display.print_line(f"\n[OPENING] {agent_name}: {opening_text}")
                    opening_ok, opening_interrupted = await _speak_tts_text(
                        opening_text,
                        turn_id=None,
                        gen_id=opening_gen_id,
                        tts=tts,
                        speaker=speaker,
                        display=display,
                        playback_active=playback_active,
                        post_playback_delay_s=post_playback_delay_s,
                        agent_name=agent_name,
                        active_state=active_state,
                        logger=logger,
                        language_code=active_engine.active_language(),
                        split_sentences=True,
                        tts_totals=tts_totals_acc,
                    )
                    if opening_ok and not opening_seeded:
                        active_engine.seed_opening_greeting(opening_text)
                        opening_seeded = True
                        _schedule_storage(
                            _safe_storage_add_message(
                                storage,
                                session_id=session_id,
                                turn_number=0,
                                speaker=Speaker.SARA,
                                message_text=opening_text,
                                workflow_stage="call_opening",
                                response_source="opening",
                                interrupted=opening_interrupted,
                                privacy_blocked=False,
                                logger=logger,
                                event_sink=event_sink,
                            )
                        )
                    if opening_ok and not opening_interrupted:
                        tracker.mark_activity(generation_id=opening_gen_id)
            if (
                not stop_event.is_set()
                and active_state.state != ConversationState.LISTENING
            ):
                _safe_transition(
                    active_state,
                    ConversationState.LISTENING,
                    reason="ready for caller speech after proactive opening",
                )

        silence_prompts_sent = 0
        last_agent_turn_playback_ts: float | None = None
        carried_items: deque[tuple[int, int, str] | None] = deque()
        pending_eof = False

        def _is_valid_real_transcript(text: str, g_id: int) -> bool:
            c = text.strip()
            return (
                bool(c)
                and active_state.is_generation_current(g_id)
                and not is_punctuation_only(c)
                and not is_meaningless_filler(c)
            )

        while not stop_event.is_set():
            if carried_items:
                item = carried_items.popleft()
            elif pending_eof:
                break
            elif not transcript_queue.empty():
                item = transcript_queue.get_nowait()
            else:
                try:
                    item = await asyncio.wait_for(transcript_queue.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    if (
                        active_engine.role_adapter is not None
                        and not active_engine.is_call_closed()
                        and active_engine.stage_label() != "call_closure"
                        and silence_timeout_seconds > 0
                        and not playback_active.is_set()
                        and active_state.state == ConversationState.LISTENING
                        and transcript_queue.empty()
                        and (tracker.now() - tracker.last_activity()) >= silence_timeout_seconds
                    ):
                        active_lang = active_engine.active_language()
                        is_en = active_lang == "en-IN"
                        if silence_prompts_sent == 0:
                            silence_prompts_sent = 1
                            prompt_text = (
                                "Are you still there? Please feel free to respond whenever you're ready."
                                if is_en
                                else "क्या आप अभी कॉल पर हैं? कृपया जब आप तैयार हों तो बताएं।"
                            )
                            display.print_line(f"\n[SILENCE CHECK] {agent_name}: {prompt_text}")
                            await _speak_tts_text(
                                prompt_text,
                                turn_id=None,
                                gen_id=active_state.generation_id,
                                tts=tts,
                                speaker=speaker,
                                display=display,
                                playback_active=playback_active,
                                post_playback_delay_s=post_playback_delay_s,
                                agent_name=agent_name,
                                active_state=active_state,
                                logger=logger,
                                language_code=active_lang,
                                tts_totals=tts_totals_acc,
                            )
                            tracker.mark_activity()
                        else:
                            silence_prompts_sent += 1
                            silence_fn = getattr(
                                active_engine.role_adapter,
                                "get_silence_closing_message",
                                None,
                            )
                            if callable(silence_fn):
                                closing_text = silence_fn(is_en=is_en)
                            elif workflow is not None or isinstance(
                                active_engine.role_adapter, PostAdmissionContextAdapter
                            ):
                                closing_text = (
                                    "It seems I cannot hear you right now. Thank you for your time with College Vidya, have a great day!"
                                    if is_en
                                    else "लगता है आपकी आवाज़ नहीं आ रही है। कॉलेज विद्या से बात करने के लिए धन्यवाद, आपका दिन शुभ हो!"
                                )
                            else:
                                closing_text = (
                                    "It seems I cannot hear you right now. Thank you for your time, have a great day!"
                                    if is_en
                                    else "लगता है आपकी आवाज़ नहीं आ रही है। आपके समय के लिए धन्यवाद, आपका दिन शुभ हो!"
                                )
                            display.print_line(f"\n[SILENCE CLOSURE] {agent_name}: {closing_text}")
                            await _speak_tts_text(
                                closing_text,
                                turn_id=None,
                                gen_id=active_state.generation_id,
                                tts=tts,
                                speaker=speaker,
                                display=display,
                                playback_active=playback_active,
                                post_playback_delay_s=post_playback_delay_s,
                                agent_name=agent_name,
                                active_state=active_state,
                                logger=logger,
                                language_code=active_lang,
                                tts_totals=tts_totals_acc,
                            )
                            stop_event.set()
                            break
                    continue

            if item is None:
                break

            batch: list[tuple[int, int, str]] = [item]
            if effective_coalesce:
                while carried_items:
                    nxt = carried_items.popleft()
                    if nxt is None:
                        pending_eof = True
                        break
                    batch.append(nxt)
                while not transcript_queue.empty():
                    try:
                        nxt = transcript_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if nxt is None:
                        pending_eof = True
                        break
                    batch.append(nxt)

            t_worker_dequeue = time.perf_counter()
            valid_batch: list[tuple[int, int, str]] = []
            for b_turn_id, b_gen_id, b_text in batch:
                b_cleaned = b_text.strip()
                if not b_cleaned:
                    if turn_stt_timestamps is not None:
                        turn_stt_timestamps.pop(b_turn_id, None)
                    if turn_stt_timing_meta is not None:
                        turn_stt_timing_meta.pop(b_turn_id, None)
                    if turn_language_meta is not None:
                        turn_language_meta.pop(b_turn_id, None)
                    continue
                if not active_state.is_generation_current(b_gen_id):
                    logger.info(
                        "[TURN %03d] Skipping stale turn before Gemini (gen=%d < current=%d).",
                        b_turn_id,
                        b_gen_id,
                        active_state.generation_id,
                    )
                    if turn_stt_timestamps is not None:
                        turn_stt_timestamps.pop(b_turn_id, None)
                    if turn_stt_timing_meta is not None:
                        turn_stt_timing_meta.pop(b_turn_id, None)
                    if turn_language_meta is not None:
                        turn_language_meta.pop(b_turn_id, None)
                    continue
                valid_batch.append((b_turn_id, b_gen_id, b_cleaned))

            if not valid_batch:
                if pending_eof:
                    break
                continue

            # Merge waiting transcripts in FIFO order and consume their metadata cleanly.
            turn_id, gen_id, _ = valid_batch[-1]
            cleaned = " ".join(part for _, _, part in valid_batch)
            if len(valid_batch) > 1:
                logger.info(
                    "Merged %d queued student transcripts in order (turns=%s -> turn=%03d): %s",
                    len(valid_batch),
                    [t_id for t_id, _, _ in valid_batch],
                    turn_id,
                    sanitize_transcript_for_log(
                        cleaned,
                        secrets=secrets_to_redact,
                    ),
                )

            t_stt_final: float | None = None
            stt_timing: dict[str, float | None] | None = None
            det_lang: str | None = None
            det_conf: float | None = None
            for b_turn_id, _, _ in valid_batch:
                ts_val = (
                    turn_stt_timestamps.pop(b_turn_id, None)
                    if turn_stt_timestamps is not None
                    else None
                )
                timing_val = (
                    turn_stt_timing_meta.pop(b_turn_id, None)
                    if turn_stt_timing_meta is not None
                    else None
                )
                lang_val = (
                    turn_language_meta.pop(b_turn_id, (None, None))
                    if turn_language_meta is not None
                    else (None, None)
                )
                if ts_val is not None:
                    t_stt_final = ts_val
                if timing_val is not None:
                    stt_timing = timing_val
                if lang_val != (None, None):
                    det_lang, det_conf = lang_val
            if t_stt_final is None:
                t_stt_final = (
                    stt_timing.get("stt_final_timestamp")
                    if stt_timing is not None
                    else None
                )
            if t_stt_final is None:
                t_stt_final = time.perf_counter()

            silence_prompts_sent = 0
            tracker.mark_activity(generation_id=gen_id)

            if active_engine.is_call_closed():
                logger.info(
                    "[TURN %03d] Discarding queued trailing turn after call closure.",
                    turn_id,
                )
                stop_event.set()
                break

            pre_turn_state_snap = (
                active_engine.snapshot_turn_state()
                if callable(getattr(active_engine, "snapshot_turn_state", None))
                else None
            )
            pre_turn_history_snap = _snapshot_llm_history(gemini)
            pre_identity_redacted = identity_redacted

            general_runtime_context = static_general_runtime_context
            prepared = active_engine.prepare_turn(
                cleaned,
                detected_language=det_lang,
                language_confidence=det_conf,
                runtime_context=general_runtime_context,
            )
            if prepared.call_closed:
                logger.info(
                    "[TURN %03d] Workflow closed; skipping Gemini and TTS.",
                    turn_id,
                )
                stop_event.set()
                break

            def _persist_student_turn() -> None:
                nonlocal identity_redacted
                _schedule_storage(
                    _safe_storage_add_message(
                        storage,
                        session_id=session_id,
                        turn_number=turn_id,
                        speaker=Speaker.STUDENT,
                        message_text=_sanitize_transcript_for_storage(
                            cleaned, secrets=secrets_to_redact
                        ),
                        workflow_stage=prepared.stage_label,
                        response_source="stt_final",
                        logger=logger,
                        event_sink=event_sink,
                    )
                )
                if (
                    storage is not None
                    and session_id is not None
                    and active_engine.wrong_person_detected()
                    and not identity_redacted
                ):
                    identity_redacted = True

                    async def _redact_identity() -> None:
                        try:
                            red_res = await storage.redact_session_identity(session_id)
                            if not red_res.ok:
                                logger.warning(
                                    "SQLite redact_session_identity failed: %s", red_res.error
                                )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("SQLite redact_session_identity raised: %s", exc)

                    _schedule_storage(_redact_identity())

            used_forced_reply = prepared.forced_reply is not None
            streaming_eligible = (
                not used_forced_reply
                and callable(getattr(active_engine, "is_streaming_eligible", None))
                and active_engine.is_streaming_eligible(prepared)
            )
            turn_metrics = TurnLatencyMetrics(
                turn_id=turn_id,
                used_forced_reply=used_forced_reply,
                streaming_used=streaming_eligible,
                t_vad_speech_start=(
                    stt_timing.get("vad_speech_start_timestamp")
                    if stt_timing is not None
                    else None
                ),
                t_vad_speech_end=(
                    stt_timing.get("vad_speech_end_timestamp")
                    if stt_timing is not None
                    else None
                ),
                t_local_vad_speech_end=(
                    stt_timing.get("local_vad_speech_end_timestamp")
                    if stt_timing is not None
                    else None
                ),
                t_stt_final=t_stt_final,
                t_worker_dequeue=t_worker_dequeue,
            )
            _safe_transition(
                active_state,
                ConversationState.PROCESSING,
                turn_id=turn_id,
                reason="deterministic workflow reply" if used_forced_reply else "sending to Gemini",
            )
            if used_forced_reply:
                logger.info(
                    "[TURN %03d] Using Python-enforced deterministic reply (stage=%s).",
                    turn_id,
                    prepared.stage_label,
                )
            else:
                display.print_line(f"[TURN {turn_id:03d}] Gemini processing...")

            reply_audio_started = asyncio.Event()
            supersede_requested = asyncio.Event()

            def _rollback_superseded_turn() -> None:
                nonlocal identity_redacted
                active_engine.discard_pending_history()
                if pre_turn_state_snap is not None and callable(
                    getattr(active_engine, "restore_turn_state", None)
                ):
                    active_engine.restore_turn_state(pre_turn_state_snap)
                _restore_llm_history(gemini, pre_turn_history_snap)
                identity_redacted = pre_identity_redacted
                if active_state.state != ConversationState.LISTENING:
                    _safe_transition(
                        active_state,
                        ConversationState.LISTENING,
                        reason="superseded pre-audio LLM turn by newer speech",
                    )

            async def _run_cancellable_pre_audio_coro(coro: Any) -> Any:
                nonlocal pending_eof
                pending_task = asyncio.create_task(coro)
                watch_task: asyncio.Task[None] | None = None
                if pending_turn_control is not None:
                    pending_turn_control["task"] = pending_task
                    pending_turn_control["audio_started"] = reply_audio_started
                    pending_turn_control["supersede"] = supersede_requested
                elif effective_coalesce:
                    async def _watch_queue_for_supersede() -> None:
                        nonlocal pending_eof
                        while not reply_audio_started.is_set() and not pending_task.done():
                            q_item = await transcript_queue.get()
                            if q_item is None:
                                pending_eof = True
                                return
                            q_tid, q_gen, q_txt = q_item
                            if not _is_valid_real_transcript(q_txt, q_gen):
                                continue
                            carried_items.append((q_tid, q_gen, q_txt.strip()))
                            if not reply_audio_started.is_set() and not pending_task.done():
                                supersede_requested.set()
                                pending_task.cancel()
                            return

                    watch_task = asyncio.create_task(_watch_queue_for_supersede())
                try:
                    return await pending_task
                finally:
                    if pending_turn_control is not None:
                        if pending_turn_control.get("task") is pending_task:
                            pending_turn_control["task"] = None
                            pending_turn_control["audio_started"] = None
                            pending_turn_control["supersede"] = None
                    if watch_task is not None and not watch_task.done():
                        watch_task.cancel()
                        try:
                            await watch_task
                        except asyncio.CancelledError:
                            pass

            if streaming_eligible:
                try:
                    generated, speak_ok, was_interrupted = await _run_cancellable_pre_audio_coro(
                        _speak_tts_stream(
                            active_engine,
                            prepared,
                            turn_id=turn_id,
                            gen_id=gen_id,
                            tts=tts,
                            speaker=speaker,
                            display=display,
                            playback_active=playback_active,
                            post_playback_delay_s=post_playback_delay_s,
                            agent_name=agent_name,
                            active_state=active_state,
                            logger=logger,
                            latency_metrics=turn_metrics,
                            language_code=prepared.active_language,
                            barge_in_controller=barge_in_controller,
                            tts_totals=tts_totals_acc,
                            backchannel_enabled=backchannel_enabled,
                            backchannel_delay_seconds=backchannel_delay_seconds,
                            on_reply_audio_start=reply_audio_started.set,
                        )
                    )
                    if supersede_requested.is_set() and not reply_audio_started.is_set() and not stop_event.is_set():
                        _rollback_superseded_turn()
                        carried_items.appendleft((turn_id, gen_id, cleaned))
                        logger.info(
                            "[TURN %03d] Cancelled pending streamed LLM request before reply audio started; merging with newer transcript.",
                            turn_id,
                        )
                        continue
                except asyncio.CancelledError:
                    if supersede_requested.is_set() and not stop_event.is_set():
                        _rollback_superseded_turn()
                        carried_items.appendleft((turn_id, gen_id, cleaned))
                        logger.info(
                            "[TURN %03d] Cancelled pending streamed LLM request before reply audio started; merging with newer transcript.",
                            turn_id,
                        )
                        continue
                    raise
                except (LLMError, GeminiLLMError, TimeoutError, asyncio.TimeoutError) as exc:
                    if (
                        (_is_llm_503_error(exc) or _is_llm_timeout_error(exc))
                        and active_state.is_generation_current(gen_id)
                    ):
                        _persist_student_turn()
                        turn_metrics.streaming_used = False
                        raw_fb_text = _select_llm_fallback_text(
                            exc, active_language=prepared.active_language
                        )
                        fb_gate = active_engine.evaluate_output(raw_fb_text)
                        fb_reply = fb_gate.text
                        display.print_line(
                            f"[TURN {turn_id:03d}] Fallback response: {raw_fb_text}"
                        )
                        logger.warning(
                            "[TURN %03d] Speaking friendly fallback after streamed Gemini failure (%s).",
                            turn_id,
                            "503" if _is_llm_503_error(exc) else "timeout",
                        )
                        speak_ok, was_interrupted = await _speak_tts_text(
                            fb_reply,
                            turn_id=turn_id,
                            gen_id=gen_id,
                            tts=tts,
                            speaker=speaker,
                            display=display,
                            playback_active=playback_active,
                            post_playback_delay_s=post_playback_delay_s,
                            agent_name=agent_name,
                            active_state=active_state,
                            logger=logger,
                            language_code=prepared.active_language,
                            latency_metrics=turn_metrics,
                            tts_totals=tts_totals_acc,
                        )
                        turn_metrics.interrupted = (not speak_ok) or was_interrupted
                        fb_label = (
                            "static_503_fallback"
                            if _is_llm_503_error(exc)
                            else "static_timeout_fallback"
                        )
                        turn_metrics.llm_provider = fb_label
                        turn_metrics.llm_model = fb_label
                        active_engine.finalize_turn(
                            interrupted=(not speak_ok) or was_interrupted,
                            used_static_503_fallback=True,
                        )
                        active_latency_history.append(turn_metrics)
                        _emit_turn_latency(turn_metrics)
                        if fb_reply:
                            _schedule_storage(
                                _safe_storage_add_message(
                                    storage,
                                    session_id=session_id,
                                    turn_number=turn_id,
                                    speaker=Speaker.SARA,
                                    message_text=_sanitize_transcript_for_storage(
                                        fb_reply, secrets=secrets_to_redact
                                    ),
                                    workflow_stage=active_engine.stage_label(),
                                    response_source="fallback",
                                    interrupted=(not speak_ok) or was_interrupted,
                                    privacy_blocked=fb_gate.blocked,
                                    logger=logger,
                                    event_sink=event_sink,
                                )
                            )
                        continue

                    _persist_student_turn()
                    display.print_line(f"[TURN {turn_id:03d}] Gemini failed: {exc}\n")
                    logger.error(
                        "[TURN %03d] Gemini stream error handled without stopping STT: %s",
                        turn_id,
                        exc,
                    )
                    _safe_transition(
                        active_state,
                        ConversationState.ERROR,
                        turn_id=turn_id,
                        reason="Gemini error",
                    )
                    _safe_transition(
                        active_state,
                        ConversationState.LISTENING,
                        reason="recovering after Gemini error",
                    )
                    display.print_line(f"{agent_name} is listening...")
                    continue

                _persist_student_turn()
                turn_metrics.interrupted = (not speak_ok) or was_interrupted
                _populate_llm_turn_metrics(
                    turn_metrics,
                    gemini=gemini,
                    used_forced_reply=used_forced_reply,
                )
                active_engine.finalize_turn(
                    interrupted=(not speak_ok) or was_interrupted,
                    used_static_503_fallback=False,
                )
                active_latency_history.append(turn_metrics)
                _emit_turn_latency(turn_metrics)
                if speak_ok and not was_interrupted:
                    tracker.mark_activity(generation_id=gen_id)
                if turn_metrics.t_play_start is not None:
                    last_agent_turn_playback_ts = turn_metrics.t_play_start
                elif speak_ok:
                    last_agent_turn_playback_ts = time.perf_counter()

                if generated is not None and generated.final_reply:
                    _schedule_storage(
                        _safe_storage_add_message(
                            storage,
                            session_id=session_id,
                            turn_number=turn_id,
                            speaker=Speaker.SARA,
                            message_text=_sanitize_transcript_for_storage(
                                generated.final_reply, secrets=secrets_to_redact
                            ),
                            workflow_stage=active_engine.stage_label(),
                            response_source=generated.response_source,
                            interrupted=(not speak_ok) or was_interrupted,
                            privacy_blocked=generated.privacy_blocked,
                            logger=logger,
                            event_sink=event_sink,
                        )
                    )

                if active_engine.is_call_closed():
                    logger.info(
                        "Call closure playback complete; initiating graceful shutdown."
                    )
                    stop_event.set()
                    break
                continue

            try:
                turn_metrics.t_llm_request = time.perf_counter()
                if used_forced_reply:
                    generated = await active_engine.generate_and_evaluate(
                        prepared,
                        turn_id=turn_id,
                        generation_id=gen_id,
                        defer_history_commit=True,
                    )
                else:
                    generated = await _run_cancellable_pre_audio_coro(
                        active_engine.generate_and_evaluate(
                            prepared,
                            turn_id=turn_id,
                            generation_id=gen_id,
                            defer_history_commit=True,
                        )
                    )
                    if supersede_requested.is_set() and not reply_audio_started.is_set() and not stop_event.is_set():
                        _rollback_superseded_turn()
                        carried_items.appendleft((turn_id, gen_id, cleaned))
                        logger.info(
                            "[TURN %03d] Cancelled pending LLM request before reply audio started; merging with newer transcript.",
                            turn_id,
                        )
                        continue
                turn_metrics.t_llm_done = (
                    turn_metrics.t_llm_request
                    if used_forced_reply
                    else time.perf_counter()
                )
            except asyncio.CancelledError:
                if supersede_requested.is_set() and not stop_event.is_set():
                    _rollback_superseded_turn()
                    carried_items.appendleft((turn_id, gen_id, cleaned))
                    logger.info(
                        "[TURN %03d] Cancelled pending LLM request before reply audio started; merging with newer transcript.",
                        turn_id,
                    )
                    continue
                raise
            except (LLMError, GeminiLLMError, TimeoutError, asyncio.TimeoutError) as exc:
                _persist_student_turn()
                if (
                    (_is_llm_503_error(exc) or _is_llm_timeout_error(exc))
                    and active_state.is_generation_current(gen_id)
                ):
                    raw_fb_text = _select_llm_fallback_text(
                        exc, active_language=prepared.active_language
                    )
                    fb_gate = active_engine.evaluate_output(raw_fb_text)
                    fb_reply = fb_gate.text
                    display.print_line(f"[TURN {turn_id:03d}] Fallback response: {raw_fb_text}")
                    logger.warning(
                        "[TURN %03d] Speaking friendly fallback after Gemini failure (%s).",
                        turn_id,
                        "503" if _is_llm_503_error(exc) else "timeout",
                    )
                    speak_ok, was_interrupted = await _speak_tts_text(
                        fb_reply,
                        turn_id=turn_id,
                        gen_id=gen_id,
                        tts=tts,
                        speaker=speaker,
                        display=display,
                        playback_active=playback_active,
                        post_playback_delay_s=post_playback_delay_s,
                        agent_name=agent_name,
                        active_state=active_state,
                        logger=logger,
                        language_code=prepared.active_language,
                        latency_metrics=turn_metrics,
                        tts_totals=tts_totals_acc,
                    )
                    turn_interrupted = (not speak_ok) or was_interrupted
                    _populate_llm_turn_metrics(
                        turn_metrics,
                        gemini=gemini,
                        used_forced_reply=True,
                    )
                    fb_label = (
                        "static_503_fallback"
                        if _is_llm_503_error(exc)
                        else "static_timeout_fallback"
                    )
                    turn_metrics.llm_provider = fb_label
                    turn_metrics.llm_model = fb_label
                    active_engine.finalize_turn(
                        interrupted=turn_interrupted,
                        used_static_503_fallback=True,
                    )
                    active_latency_history.append(turn_metrics)
                    _emit_turn_latency(turn_metrics)
                    if fb_reply:
                        _schedule_storage(
                            _safe_storage_add_message(
                                storage,
                                session_id=session_id,
                                turn_number=turn_id,
                                speaker=Speaker.SARA,
                                message_text=_sanitize_transcript_for_storage(
                                    fb_reply, secrets=secrets_to_redact
                                ),
                                workflow_stage=active_engine.stage_label(),
                                response_source="fallback",
                                interrupted=turn_interrupted,
                                privacy_blocked=fb_gate.blocked,
                                logger=logger,
                                event_sink=event_sink,
                            )
                        )
                    continue
                display.print_line(f"[TURN {turn_id:03d}] Gemini failed: {exc}\n")
                logger.error(
                    "[TURN %03d] Gemini error handled without stopping STT: %s",
                    turn_id,
                    exc,
                )
                _safe_transition(
                    active_state,
                    ConversationState.ERROR,
                    turn_id=turn_id,
                    reason="Gemini error",
                )
                _safe_transition(
                    active_state,
                    ConversationState.LISTENING,
                    reason="recovering after Gemini error",
                )
                display.print_line(f"{agent_name} is listening...")
                continue

            _persist_student_turn()
            if generated is None:
                logger.info(
                    "[TURN %03d] Discarded stale Gemini response (gen=%d < current=%d).",
                    turn_id,
                    gen_id,
                    active_state.generation_id,
                )
                continue

            if generated.used_static_503_fallback:
                display.print_line(
                    f"[TURN {turn_id:03d}] Fallback response: {generated.raw_reply}"
                )
                logger.warning(
                    "[TURN %03d] Speaking friendly fallback after Gemini failure.",
                    turn_id,
                )

            final_reply = generated.final_reply
            if not final_reply or not active_state.is_generation_current(gen_id):
                active_engine.discard_pending_history()
                _safe_transition(
                    active_state,
                    ConversationState.LISTENING,
                    reason="empty or stale assistant response",
                )
                display.print_line(f"{agent_name} is listening...")
                continue

            if generated.used_forced_reply:
                display.print_line(f"[TURN {turn_id:03d}] Deterministic response: {final_reply}")
            elif not generated.used_static_503_fallback:
                display.print_line(f"[TURN {turn_id:03d}] Gemini response: {final_reply}")

            reply_audio_started.set()
            speak_ok, was_interrupted = await _speak_tts_text(
                final_reply,
                turn_id=turn_id,
                gen_id=gen_id,
                tts=tts,
                speaker=speaker,
                display=display,
                playback_active=playback_active,
                post_playback_delay_s=post_playback_delay_s,
                agent_name=agent_name,
                active_state=active_state,
                logger=logger,
                language_code=prepared.active_language,
                latency_metrics=turn_metrics,
                barge_in_controller=barge_in_controller,
                tts_totals=tts_totals_acc,
            )
            turn_interrupted = (not speak_ok) or was_interrupted
            _populate_llm_turn_metrics(
                turn_metrics,
                gemini=gemini,
                used_forced_reply=(
                    used_forced_reply or bool(generated.used_static_503_fallback)
                ),
            )
            await active_engine.commit_deferred_history(
                interrupted=turn_interrupted,
                generation_id=gen_id,
                used_static_503_fallback=generated.used_static_503_fallback,
            )
            active_engine.finalize_turn(
                interrupted=turn_interrupted,
                used_static_503_fallback=generated.used_static_503_fallback,
            )
            active_latency_history.append(turn_metrics)
            _emit_turn_latency(turn_metrics)
            if speak_ok and not was_interrupted:
                tracker.mark_activity(generation_id=gen_id)
            if turn_metrics.t_play_start is not None:
                last_agent_turn_playback_ts = turn_metrics.t_play_start
            elif speak_ok:
                last_agent_turn_playback_ts = time.perf_counter()

            _schedule_storage(
                _safe_storage_add_message(
                    storage,
                    session_id=session_id,
                    turn_number=turn_id,
                    speaker=Speaker.SARA,
                    message_text=_sanitize_transcript_for_storage(
                        final_reply, secrets=secrets_to_redact
                    ),
                    workflow_stage=active_engine.stage_label(),
                    response_source=generated.response_source,
                    interrupted=(not speak_ok) or was_interrupted,
                    privacy_blocked=generated.privacy_blocked,
                    logger=logger,
                    event_sink=event_sink,
                )
            )

            if not generated.used_static_503_fallback and active_engine.is_call_closed():
                logger.info(
                    "Call closure playback complete; initiating graceful shutdown."
                )
                stop_event.set()
                break
    except asyncio.CancelledError:
        active_engine.discard_pending_history()
        playback_active.clear()
        if speaker is not None:
            speaker.stop()
        logger.info("Gemini/TTS worker task cancelled.")
        raise
    finally:
        if turn_language_meta is not None:
            turn_language_meta.clear()
        if turn_stt_timestamps is not None:
            turn_stt_timestamps.clear()
        if turn_stt_timing_meta is not None:
            turn_stt_timing_meta.clear()


async def _monitor_microphone(
    mic: AudioInputSource, stop_event: asyncio.Event
) -> None:
    """Monitor audio input source health and fail fast if the stream disconnects."""
    try:
        while not stop_event.is_set():
            if mic.stream_error:
                raise MicrophoneError(mic.stream_error)
            if getattr(mic, "remote_hangup", False):
                stop_event.set()
                return
            if not mic.is_active:
                raise MicrophoneError(
                    f"Microphone '{mic.device_name}' became inactive or disconnected."
                )
            await asyncio.sleep(0.5)
    except asyncio.CancelledError:
        raise


def _new_stt_usage_accumulator(settings: Settings) -> dict[str, Any]:
    stt_id = (getattr(settings, "stt_provider_id", "sarvam") or "sarvam").strip().lower()
    model = (
        getattr(settings, "gnani_stt_model", "prisma-v3.0")
        if stt_id == "gnani"
        else getattr(settings, "sarvam_stt_model", "saaras:v4")
    )
    return {
        "provider_name": stt_id,
        "model_name": str(model),
        "sample_rate": int(getattr(settings, "audio_sample_rate", 16000)),
        "channels": int(getattr(settings, "audio_channels", 1)),
        "requests_total": 0,
        "requests_succeeded": 0,
        "requests_failed": 0,
        "chunks_sent": 0,
        "bytes_sent": 0,
        "events_received": 0,
        "final_transcripts": 0,
        "provider_audio_duration_seconds": None,
        "provider_total_utterances": None,
        "provider_request_ids": [],
    }


def _merge_stt_usage(acc: dict[str, Any], metrics: Mapping[str, Any]) -> None:
    if metrics.get("provider_name"):
        acc["provider_name"] = str(metrics["provider_name"])
    if metrics.get("model_name"):
        acc["model_name"] = str(metrics["model_name"])
    if isinstance(metrics.get("sample_rate"), int) and metrics["sample_rate"] > 0:
        acc["sample_rate"] = metrics["sample_rate"]
    if isinstance(metrics.get("channels"), int) and metrics["channels"] > 0:
        acc["channels"] = metrics["channels"]
    for int_key in (
        "requests_total",
        "requests_succeeded",
        "requests_failed",
        "chunks_sent",
        "bytes_sent",
        "events_received",
        "final_transcripts",
    ):
        acc[int_key] = int(acc.get(int_key, 0)) + int(metrics.get(int_key) or 0)
    dur = metrics.get("provider_audio_duration_seconds")
    if isinstance(dur, (int, float)):
        prev = acc.get("provider_audio_duration_seconds")
        acc["provider_audio_duration_seconds"] = round(float(prev or 0.0) + float(dur), 6)
    utts = metrics.get("provider_total_utterances")
    if isinstance(utts, int):
        prev_u = acc.get("provider_total_utterances")
        acc["provider_total_utterances"] = int(prev_u or 0) + utts
    req_ids = metrics.get("provider_request_ids")
    if isinstance(req_ids, (list, tuple)):
        seen = set(acc.get("provider_request_ids", []))
        for rid in req_ids:
            if isinstance(rid, str) and rid and rid not in seen:
                acc["provider_request_ids"].append(rid)
                seen.add(rid)


def _finalize_stt_usage_report(
    acc: Mapping[str, Any],
    *,
    session_id: str,
    call_id: str | None,
    campaign_id: str | None,
    provider_profile_id: str | None,
    timestamp: str,
) -> dict[str, Any]:
    bytes_sent = int(acc.get("bytes_sent") or 0)
    sample_rate = int(acc.get("sample_rate") or 16000)
    channels = int(acc.get("channels") or 1)
    submitted_audio_s: float | None = None
    if bytes_sent > 0 and sample_rate > 0 and channels > 0:
        submitted_audio_s = round(bytes_sent / float(sample_rate * channels * 2), 6)

    provider_audio_s = acc.get("provider_audio_duration_seconds")
    if isinstance(provider_audio_s, (int, float)):
        effective_audio_s: float | None = round(float(provider_audio_s), 6)
        duration_source = "provider_reported"
    elif submitted_audio_s is not None:
        effective_audio_s = submitted_audio_s
        duration_source = "submitted_pcm"
    else:
        effective_audio_s = None
        duration_source = "unavailable"

    return {
        "session_id": session_id,
        "call_id": call_id,
        "campaign_id": campaign_id,
        "provider_profile_id": provider_profile_id,
        "provider_name": str(acc.get("provider_name") or "sarvam"),
        "model_name": str(acc.get("model_name") or ""),
        "audio_duration_seconds": effective_audio_s,
        "audio_duration_available": effective_audio_s is not None,
        "audio_duration_source": duration_source,
        "submitted_audio_seconds": submitted_audio_s,
        "provider_reported_audio_seconds": (
            round(float(provider_audio_s), 6)
            if isinstance(provider_audio_s, (int, float))
            else None
        ),
        "provider_reported_utterances": acc.get("provider_total_utterances"),
        "provider_request_ids": list(acc.get("provider_request_ids") or []),
        "audio_bytes_sent": bytes_sent,
        "chunks_sent": int(acc.get("chunks_sent") or 0),
        "transcription_requests": int(acc.get("requests_total") or 0),
        "successful_requests": int(acc.get("requests_succeeded") or 0),
        "failed_requests": int(acc.get("requests_failed") or 0),
        "events_received": int(acc.get("events_received") or 0),
        "final_transcripts": int(acc.get("final_transcripts") or 0),
        "cost_status": "unknown",
        "estimated_cost_inr": None,
        "timestamp": timestamp,
    }


async def _run_streaming_session(
    settings: Settings,
    mic: AudioInputSource,
    logger: logging.Logger,
    stop_event: asyncio.Event,
    display: _TerminalPipelineDisplay | None = None,
    playback_active: asyncio.Event | None = None,
    speaker: AudioOutputSink | None = None,
    state_manager: ConversationStateManager | None = None,
    stream_ready_event: asyncio.Event | None = None,
    on_speech_activity: Callable[[], None] | None = None,
    barge_in_controller: SentenceAwareBargeInController | None = None,
    stt_client: Any | None = None,
    show_terminal_output: bool = True,
    stt_usage_acc: dict[str, Any] | None = None,
    resolve_from_main: bool = True,
) -> None:
    """Maintain continuous audio-source-to-STT streaming until stop_event is set."""
    loop = asyncio.get_running_loop()
    active_display = display or _TerminalPipelineDisplay(settings.agent_name, logger)
    active_playback_event = playback_active or asyncio.Event()
    vad = VoiceActivityDetector(
        enabled=settings.vad_enabled,
        rms_threshold=settings.vad_rms_threshold,
        chunk_duration_ms=settings.audio_chunk_duration_ms,
        min_speech_duration_ms=settings.vad_min_speech_duration_ms,
        silence_duration_ms=settings.vad_silence_duration_ms,
        preroll_chunks=settings.vad_preroll_chunks,
        start_hysteresis_ratio=getattr(settings, "vad_start_hysteresis_ratio", 1.25),
        borderline_min_consecutive_chunks=getattr(
            settings, "vad_borderline_min_chunks", 3
        ),
        adaptive_noise_multiplier=getattr(
            settings, "vad_adaptive_noise_multiplier", 1.75
        ),
        post_playback_settle_chunks=getattr(
            settings, "vad_post_playback_settle_chunks", 2
        ),
    )
    barge_in = BargeInDetector(
        enabled=settings.barge_in_enabled,
        rms_threshold=settings.barge_in_rms_threshold,
        echo_ratio=settings.barge_in_echo_ratio,
        min_consecutive_chunks=settings.barge_in_min_consecutive_chunks,
        preroll_chunks=max(settings.vad_preroll_chunks, settings.barge_in_min_consecutive_chunks + 2),
    )
    noise_canceller = build_noise_canceller_from_settings(settings)

    consecutive_failures = 0
    is_first_connection = True

    try:
        while not stop_event.is_set():
            if getattr(mic, "remote_hangup", False) and not getattr(mic, "stream_error", None):
                stop_event.set()
                return
            try:
                stt = (
                    stt_client
                    if (stt_client is not None and is_first_connection)
                    else build_stt_provider(settings, honor_main_overrides=resolve_from_main)
                )
            except Exception:
                if stt_usage_acc is not None:
                    stt_usage_acc["requests_total"] = int(stt_usage_acc.get("requests_total", 0)) + 1
                    stt_usage_acc["requests_failed"] = int(stt_usage_acc.get("requests_failed", 0)) + 1
                raise
            has_provider_usage = callable(getattr(stt, "get_usage_metrics", None))
            iter_fallback_usage: dict[str, Any] = {
                "requests_total": 1,
                "requests_succeeded": 0,
                "requests_failed": 0,
                "chunks_sent": 0,
                "bytes_sent": 0,
                "events_received": 0,
                "final_transcripts": 0,
                "provider_audio_duration_seconds": None,
                "provider_total_utterances": None,
                "provider_request_ids": [],
            }
            iter_failed = False
            stt_label = getattr(settings, "stt_provider", "STT")
            tasks: list[asyncio.Task[None]] = []
            session_start = time.monotonic()

            try:
                await stt.connect()
                if show_terminal_output:
                    if is_first_connection:
                        print(f"[3/4] Connecting to {stt_label}.......... SUCCESS", flush=True)
                    else:
                        print(f"[INFO] Reconnected to {stt_label} real-time STT.", flush=True)

                raw_audio_queue = mic.start(loop)
                stt_audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue(
                    maxsize=max(5, settings.audio_queue_size)
                )
                vad.reset()
                barge_in.reset()
                noise_canceller.reset()
                _safe_transition(
                    state_manager,
                    ConversationState.LISTENING,
                    reason="stream connected",
                )

                if is_first_connection:
                    if show_terminal_output:
                        print("[4/4] Starting audio stream......... SUCCESS", flush=True)
                        print()
                        print("-----------------------------------------------")
                        print(f"{settings.agent_name} is listening...")
                        print("-----------------------------------------------")
                        print("Listening... Press Ctrl+C to exit.")
                        print()
                    is_first_connection = False
                if stream_ready_event is not None:
                    stream_ready_event.set()

                is_manual_endpointing = settings.sarvam_stt_endpointing == "manual"
                configured_tail_ms = max(0, int(getattr(settings, "stt_post_speech_tail_ms", 850)))
                post_speech_tail_chunks = (
                    0
                    if is_manual_endpointing or configured_tail_ms == 0
                    else max(1, int(round(configured_tail_ms / max(20, settings.audio_chunk_duration_ms))))
                )
                gate_task = asyncio.create_task(
                    _gate_microphone_audio(
                        raw_audio_queue,
                        stt_audio_queue,
                        active_playback_event,
                        stop_event,
                        logger,
                        vad=vad,
                        barge_in=barge_in,
                        speaker=speaker,
                        state_manager=state_manager,
                        display=active_display,
                        on_speech_activity=on_speech_activity,
                        barge_in_controller=barge_in_controller,
                        post_speech_tail_chunks=post_speech_tail_chunks,
                        on_vad_speech_start=(
                            stt.send_speech_start if is_manual_endpointing else None
                        ),
                        on_vad_speech_end=(
                            stt.send_speech_end if is_manual_endpointing else None
                        ),
                        candidate_silence_timeout_ms=int(
                            getattr(settings, "barge_in_candidate_silence_timeout_ms", 600)
                        ),
                        chunk_duration_ms=int(getattr(settings, "audio_chunk_duration_ms", 100)),
                        noise_canceller=noise_canceller,
                    ),
                    name="mic-vad-bargein-gate",
                )
                def _on_chunk_sent_tracked(pcm_bytes: bytes, chunks_sent: int) -> None:
                    iter_fallback_usage["chunks_sent"] += 1
                    iter_fallback_usage["bytes_sent"] += len(pcm_bytes)
                    active_display.on_audio_chunk_sent(pcm_bytes, chunks_sent)

                def _on_stt_event_tracked(ev: TranscriptEvent) -> None:
                    iter_fallback_usage["events_received"] += 1
                    if ev.kind == "final":
                        iter_fallback_usage["final_transcripts"] += 1
                    elif ev.kind == "session_begin" and ev.request_id:
                        if ev.request_id not in iter_fallback_usage["provider_request_ids"]:
                            iter_fallback_usage["provider_request_ids"].append(ev.request_id)
                    elif ev.kind == "session_end":
                        if ev.request_id and ev.request_id not in iter_fallback_usage["provider_request_ids"]:
                            iter_fallback_usage["provider_request_ids"].append(ev.request_id)
                        if isinstance(ev.audio_duration_s, (int, float)):
                            prev_d = iter_fallback_usage["provider_audio_duration_seconds"]
                            iter_fallback_usage["provider_audio_duration_seconds"] = round(
                                float(prev_d or 0.0) + float(ev.audio_duration_s), 6
                            )
                        if isinstance(ev.total_utterances, int):
                            prev_u = iter_fallback_usage["provider_total_utterances"]
                            iter_fallback_usage["provider_total_utterances"] = (
                                int(prev_u or 0) + ev.total_utterances
                            )
                    active_display.handle_event(ev)

                sender_task = asyncio.create_task(
                    stt.stream_audio(
                        stt_audio_queue,
                        stop_event=stop_event,
                        on_chunk_sent=_on_chunk_sent_tracked,
                    ),
                    name="sarvam-audio-sender",
                )
                receiver_task = asyncio.create_task(
                    stt.receive_transcripts(_on_stt_event_tracked),
                    name="sarvam-event-receiver",
                )
                monitor_task = asyncio.create_task(
                    _monitor_microphone(mic, stop_event),
                    name="microphone-monitor",
                )
                tasks = [gate_task, sender_task, receiver_task, monitor_task]

                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )

                for pending_task in pending:
                    pending_task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

                for finished_task in done:
                    exc = finished_task.exception()
                    if exc is not None:
                        raise exc

                if getattr(mic, "remote_hangup", False) and not getattr(mic, "stream_error", None):
                    stop_event.set()

                if stop_event.is_set():
                    return

                logger.info(
                    "%s stream ended while listening (sent=%d, events=%d); reconnecting.",
                    stt_label,
                    stt.chunks_sent,
                    stt.events_received,
                )
                raise STTConnectionError(f"{stt_label} WebSocket closed by server.")

            except (STTConnectionError, STTRateLimitError) as exc:
                if stop_event.is_set() or (
                    getattr(mic, "remote_hangup", False) and not getattr(mic, "stream_error", None)
                ):
                    stop_event.set()
                    return
                iter_failed = True
                session_elapsed = time.monotonic() - session_start
                if session_elapsed >= HEALTHY_SESSION_RESET_SECONDS or stt.events_received > 1:
                    consecutive_failures = 0

                consecutive_failures += 1
                logger_secrets = (
                    settings.collect_secrets()
                    if hasattr(settings, "collect_secrets")
                    else tuple(
                        s
                        for s in (
                            getattr(settings, "sarvam_api_key", ""),
                            getattr(settings, "stt_api_key", ""),
                            getattr(settings, "gnani_api_key", ""),
                        )
                        if isinstance(s, str) and s.strip()
                    )
                )
                safe_stt_exc = sanitize_error_message(str(exc), secrets=logger_secrets)
                logger.warning(
                    "Recoverable %s streaming interruption (failure %d/%d, elapsed=%.1fs): %s",
                    stt_label,
                    consecutive_failures,
                    MAX_CONSECUTIVE_RETRIES,
                    session_elapsed,
                    safe_stt_exc,
                )

                if stop_event.is_set():
                    return
                if consecutive_failures >= MAX_CONSECUTIVE_RETRIES:
                    raise

                active_display.reset_for_reconnect()
                backoff_base = (
                    resolve_main_attr("INITIAL_BACKOFF_SECONDS", INITIAL_BACKOFF_SECONDS)
                    if resolve_from_main
                    else INITIAL_BACKOFF_SECONDS
                )
                delay = backoff_base * (2 ** (consecutive_failures - 1))
                if show_terminal_output:
                    print(
                        f"[WARN] Connection interrupted ({safe_stt_exc}). Reconnecting in {delay:.0f}s...",
                        flush=True,
                    )
                mic.close()
                await stt.close()
                await asyncio.sleep(delay)
            except Exception:
                iter_failed = True
                raise
            finally:
                active_display._clear_meter_line()  # noqa: SLF001
                for task in tasks:
                    if not task.done():
                        task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                mic.close()
                await stt.close()
                if stt_usage_acc is not None:
                    if has_provider_usage:
                        _merge_stt_usage(stt_usage_acc, stt.get_usage_metrics())
                    else:
                        if iter_failed:
                            iter_fallback_usage["requests_failed"] = 1
                        else:
                            iter_fallback_usage["requests_succeeded"] = 1
                        _merge_stt_usage(stt_usage_acc, iter_fallback_usage)
    finally:
        nc_stats = noise_canceller.stats
        if nc_stats.enabled and nc_stats.chunks_processed > 0:
            logger.info(
                "Noise cancellation stats: backend=%s, strength=%s, chunks=%d, mean=%.3f ms, p50=%.3f ms, p95=%.3f ms, max=%.3f ms, clips=%d, errors=%d, fallback=%d",
                nc_stats.active_backend,
                nc_stats.strength,
                nc_stats.chunks_processed,
                nc_stats.mean_process_ms,
                nc_stats.p50_process_ms,
                nc_stats.p95_process_ms,
                nc_stats.max_process_ms,
                nc_stats.clipping_events,
                nc_stats.errors,
                nc_stats.fallback_passthrough_chunks,
            )
        noise_canceller.close()


class CascadeCallRunner:
    """Reusable session-scoped Cascade voice runner decoupled from desktop hardware."""

    def __init__(
        self,
        context: CallSessionContext,
        *,
        audio_in: AudioInputSource,
        audio_out: AudioOutputSink,
        event_sink: CallEventSink | None = None,
        logger: logging.Logger | None = None,
        llm_router: FallbackLLMRouter | None = None,
        stt_client: Any | None = None,
        tts_client: Any | None = None,
        show_terminal_output: bool = False,
        resolve_from_main: bool = False,
    ) -> None:
        self._context = context
        self._audio_in = audio_in
        self._audio_out = audio_out
        self._event_sink = event_sink
        self._logger = logger or logging.getLogger("college_vidya_agent")
        self._llm_router = llm_router
        self._stt_client = stt_client
        self._tts_client = tts_client
        self._show_terminal_output = show_terminal_output
        self._resolve_from_main = resolve_from_main

    @property
    def context(self) -> CallSessionContext:
        return self._context

    async def run(self) -> int:
        """Run this isolated single-call Cascade session using injected dependencies."""
        return await _execute_call_session(
            self._context,
            audio_in=self._audio_in,
            audio_out=self._audio_out,
            event_sink=self._event_sink,
            logger=self._logger,
            llm_router=self._llm_router,
            stt_client=self._stt_client,
            tts_client=self._tts_client,
            show_terminal_output=self._show_terminal_output,
            resolve_from_main=self._resolve_from_main,
        )


async def run_realtime_stt(
    settings: Settings,
    logger: logging.Logger,
    *,
    device_index: int | None = None,
    workflow: PostAdmissionWorkflow | None = None,
    student: StudentContext | None = None,
    role_adapter: TurnRoleAdapter | None = None,
    storage: SQLiteCallStorage | None = None,
    llm_router: FallbackLLMRouter | None = None,
) -> int:
    """Initialize desktop microphone, LLM, TTS, and run two-way voice loop."""
    provided_roles = [
        name
        for name, val in (
            ("student", student),
            ("workflow", workflow),
            ("role_adapter", role_adapter),
        )
        if val is not None
    ]
    if len(provided_roles) > 1:
        raise ValueError(
            "Conflicting runtime role inputs: pass at most one of "
            "'student', 'workflow', or 'role_adapter' "
            f"(got: {', '.join(provided_roles)})."
        )

    selected_device_index = (
        device_index if device_index is not None else settings.audio_device_index
    )
    mic_cls = resolve_main_attr("MicrophoneInput", MicrophoneInput)
    raw_mic = mic_cls(
        sample_rate=settings.audio_sample_rate,
        channels=settings.audio_channels,
        chunk_duration_ms=settings.audio_chunk_duration_ms,
        device_index=selected_device_index,
        max_queue_size=settings.audio_queue_size,
    )
    state_manager = ConversationStateManager()
    from runtime.cli import _print_header as _default_print_header

    print_header_fn = resolve_main_attr("_print_header", _default_print_header)

    try:
        device = raw_mic.resolve_device()
    except MicrophoneError as exc:
        _safe_transition(state_manager, ConversationState.ERROR, reason="mic init failed")
        print_header_fn(settings, "Unavailable")
        print("[1/4] Loading configuration........ SUCCESS")
        print("[2/4] Initializing microphone...... FAILED")
        print(f"\nError: {exc}")
        logger.error("Microphone initialization failed: %s", exc)
        return 1

    print_header_fn(
        settings,
        f"[{device.index}] {device.name}",
        capture_rate=raw_mic.capture_sample_rate,
        capture_channels=raw_mic.capture_channels,
    )
    print("[1/4] Loading configuration........ SUCCESS")
    print(
        f"[2/4] Initializing microphone...... SUCCESS (Device ID {device.index}: {device.name})"
    )
    if raw_mic.needs_resampling or raw_mic.capture_channels != settings.audio_channels:
        print(
            f"      (Capturing at {raw_mic.capture_sample_rate} Hz, {raw_mic.capture_channels} ch -> "
            f"{settings.audio_sample_rate} Hz, {settings.audio_channels} ch)"
        )

    if device.is_default:
        mute_fn = resolve_main_attr(
            "get_windows_mic_mute_state", get_windows_mic_mute_state
        )
        mute_state = mute_fn()
        if mute_state is not None:
            vol_pct, is_muted = mute_state
            logger.info(
                "Windows default capture mic status: volume=%.1f%%, muted=%s",
                vol_pct,
                is_muted,
            )
            if is_muted:
                print(
                    f"[WARN] Windows default microphone is MUTED (volume={vol_pct:.0f}%). "
                    "Unmute your microphone or test another device with --device <id>.",
                    flush=True,
                )

    secrets_to_redact = (
        settings.collect_secrets()
        if hasattr(settings, "collect_secrets")
        else tuple(
            s
            for s in (
                getattr(settings, "sarvam_api_key", ""),
                getattr(settings, "gemini_api_key", ""),
                getattr(settings, "fallback_llm_api_key", ""),
            )
            if isinstance(s, str) and s.strip()
        )
    )
    speaker_cls = resolve_main_attr("SpeakerPlayer", SpeakerPlayer)
    raw_speaker = speaker_cls()
    storage_cls = resolve_main_attr("SQLiteCallStorage", SQLiteCallStorage)
    active_storage = storage or storage_cls(secrets_to_redact=secrets_to_redact)
    finalize_summary_fn = resolve_main_attr(
        "_finalize_and_export_post_call_summary",
        _finalize_and_export_post_call_summary,
    )

    desktop_audio_in = LocalDesktopAudioInput(raw_mic)
    desktop_audio_out = LocalDesktopAudioOutput(raw_speaker)
    effective_student = workflow.student if workflow is not None else student
    desktop_event_sink = LocalDesktopCallEventSink(
        storage=active_storage,
        settings=settings,
        logger=logger,
        secrets_to_redact=secrets_to_redact,
        active_role_adapter=role_adapter or workflow,
        workflow=workflow,
        student_obj=effective_student,
        summary_finalizer=finalize_summary_fn,
    )
    context = CallSessionContext(
        session_id=str(uuid.uuid4()),
        agent_id=getattr(settings, "agent_id", "general"),
        settings=settings,
        role_adapter=role_adapter,
        student_context=student,
        runtime_metadata=getattr(settings, "agent_runtime_metadata", None),
        workflow=workflow,
        secrets_to_redact=secrets_to_redact,
    )
    runner = CascadeCallRunner(
        context,
        audio_in=desktop_audio_in,
        audio_out=desktop_audio_out,
        event_sink=desktop_event_sink,
        logger=logger,
        llm_router=llm_router,
        show_terminal_output=True,
        resolve_from_main=True,
    )
    return await runner.run()


async def _execute_call_session(
    context: CallSessionContext,
    *,
    audio_in: AudioInputSource,
    audio_out: AudioOutputSink,
    event_sink: CallEventSink | None,
    logger: logging.Logger,
    llm_router: FallbackLLMRouter | None = None,
    stt_client: Any | None = None,
    tts_client: Any | None = None,
    show_terminal_output: bool = False,
    resolve_from_main: bool = False,
) -> int:
    """Execute one isolated call session over abstract `AudioInputSource`/`AudioOutputSink`/`CallEventSink`."""
    settings = context.settings
    workflow = context.workflow
    student = context.student_context
    role_adapter = context.role_adapter
    session_id = context.session_id
    mic = audio_in

    state_manager = ConversationStateManager()
    stop_event = asyncio.Event()
    playback_active = asyncio.Event()
    stream_ready_event = asyncio.Event()

    loaded_prompt: LoadedPrompt | None = None
    if llm_router is not None:
        gemini: Any = llm_router
    else:
        try:
            if context.prompt_text is not None:
                loaded_prompt = LoadedPrompt(
                    text=context.prompt_text,
                    path=Path(getattr(settings, "agent_prompt_path", "<memory>")),
                    char_count=len(context.prompt_text),
                )
            else:
                loaded_prompt = load_agent_prompt(settings.agent_prompt_path)
            primary_provider = build_primary_llm_provider(
                settings,
                system_prompt=loaded_prompt.text,
                honor_main_overrides=resolve_from_main,
            )
            fallback_provider = build_fallback_llm_provider(
                settings,
                system_prompt=loaded_prompt.text,
                honor_main_overrides=resolve_from_main,
            )
            meta_map = (
                settings.agent_runtime_metadata
                if isinstance(settings.agent_runtime_metadata, Mapping)
                else {}
            )
            effective_history_turns = settings.gemini_max_history_turns
            raw_turns_override = meta_map.get("max_history_turns")
            if (
                isinstance(raw_turns_override, int)
                and not isinstance(raw_turns_override, bool)
                and raw_turns_override > 0
            ):
                effective_history_turns = min(effective_history_turns, raw_turns_override)
            gemini = FallbackLLMRouter(
                primary=primary_provider,
                fallback=fallback_provider,
                fallback_enabled=bool(
                    settings.fallback_llm_enabled and fallback_provider is not None
                ),
                system_prompt=loaded_prompt.text,
                max_history_turns=effective_history_turns,
                primary_timeout_seconds=settings.primary_llm_timeout_seconds,
                primary_first_token_timeout_seconds=getattr(
                    settings, "gemini_first_token_timeout_seconds", 6.0
                ),
                primary_retry_limit=0,
                fallback_timeout_seconds=settings.fallback_llm_timeout_seconds,
                fallback_retry_limit=settings.fallback_llm_retry_limit,
                is_generation_current=state_manager.is_generation_current,
                cancel_event=stop_event,
            )
        except (
            ConfigurationError,
            GeminiAuthenticationError,
            GeminiConfigurationError,
            LLMConfigurationError,
        ) as exc:
            _safe_transition(state_manager, ConversationState.ERROR, reason="LLM init failed")
            safe_exc = sanitize_error_message(
                str(exc),
                secrets=settings.collect_secrets()
                if hasattr(settings, "collect_secrets")
                else (),
            )
            if show_terminal_output:
                print(f"\nLLM Configuration Error: {safe_exc}")
            logger.error("LLM initialization failed: %s", safe_exc)
            try:
                audio_out.stop()
            except Exception:  # noqa: BLE001
                pass
            try:
                mic.close()
            except Exception:  # noqa: BLE001
                pass
            return 1

    # Bind the LLM history reset callback to the workflow so it can clear
    # local session history when a wrong-person event is detected.
    if workflow is not None and hasattr(workflow, "bind_history_reset"):
        workflow.bind_history_reset(gemini.reset_conversation_history)

    if tts_client is not None:
        tts = tts_client
    else:
        try:
            tts = build_tts_provider(settings, honor_main_overrides=resolve_from_main)
        except (TTSAuthenticationError, ConfigurationError) as exc:
            _safe_transition(state_manager, ConversationState.ERROR, reason="TTS init failed")
            safe_err = sanitize_error_message(
                str(exc),
                secrets=settings.collect_secrets()
                if hasattr(settings, "collect_secrets")
                else tuple(
                    s
                    for s in (
                        getattr(settings, "sarvam_api_key", ""),
                        getattr(settings, "gemini_api_key", ""),
                        getattr(settings, "fallback_llm_api_key", ""),
                    )
                    if isinstance(s, str) and s.strip()
                ),
            )
            if show_terminal_output:
                print(f"\nTTS Authentication Error: {safe_err}")
            logger.error("TTS initialization failed: %s", safe_err)
            try:
                audio_out.stop()
            except Exception:  # noqa: BLE001
                pass
            try:
                mic.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                await gemini.close()
            except Exception as close_exc:  # noqa: BLE001
                logger.warning("LLM close during TTS init failure raised: %s", close_exc)
            return 1

    speaker = audio_out
    transcript_queue: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue(
        maxsize=20
    )

    state_manager.transition(ConversationState.LISTENING, reason="session initialized")

    turn_language_meta: dict[int, tuple[str | None, float | None]] = {}
    turn_stt_timestamps: dict[int, float] = {}
    turn_stt_timing_meta: dict[int, dict[str, float | None]] = {}
    latency_history: deque[TurnLatencyMetrics] = deque(maxlen=20)
    call_metrics: list[TurnLatencyMetrics] = []
    call_tts_totals: dict[str, int] = {"tts_chars": 0, "tts_billed_chars": 0}
    call_extra_usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    pending_turn_control: dict[str, Any] = {
        "task": None,
        "audio_started": None,
        "supersede": None,
    }

    def _enqueue_final_transcript(turn_id: int, text: str) -> None:
        if stop_event.is_set() or conversation_engine.is_call_closed():
            turn_language_meta.pop(turn_id, None)
            turn_stt_timestamps.pop(turn_id, None)
            turn_stt_timing_meta.pop(turn_id, None)
            logger.info(
                "[TURN %03d] Ignoring final transcript after call closure/shutdown.",
                turn_id,
            )
            return
        # Enqueue every accepted finalized utterance in strict FIFO order;
        # waiting transcripts are merged by the worker, and a new real transcript
        # arriving before reply audio starts supersedes the pending LLM request.
        cleaned_txt = text.strip()
        gen_id = state_manager.generation_id
        if transcript_queue.full():
            try:
                dropped = transcript_queue.get_nowait()
                if dropped is not None:
                    turn_language_meta.pop(dropped[0], None)
                    turn_stt_timestamps.pop(dropped[0], None)
                    turn_stt_timing_meta.pop(dropped[0], None)
                    logger.warning(
                        "[TURN %03d] Dropped queued transcript due to backpressure.",
                        dropped[0],
                    )
            except asyncio.QueueEmpty:
                pass
        turn_stt_timestamps[turn_id] = time.perf_counter()
        transcript_queue.put_nowait((turn_id, gen_id, text))
        active_task = pending_turn_control.get("task")
        audio_started_ev = pending_turn_control.get("audio_started")
        supersede_ev = pending_turn_control.get("supersede")
        is_real_speech = (
            bool(cleaned_txt)
            and not is_punctuation_only(cleaned_txt)
            and not is_meaningless_filler(cleaned_txt)
        )
        if (
            is_real_speech
            and active_task is not None
            and not active_task.done()
            and audio_started_ev is not None
            and not audio_started_ev.is_set()
        ):
            if supersede_ev is not None:
                supersede_ev.set()
            active_task.cancel()
            logger.info(
                "[TURN %03d] New real transcript arrived before reply audio started; cancelling pending LLM request to merge.",
                turn_id,
            )
        logger.debug(
            "[TURN %03d] Enqueued final transcript (gen=%d, queue_size=%d).",
            turn_id,
            gen_id,
            transcript_queue.qsize(),
        )

    settings_secrets = (
        settings.collect_secrets()
        if hasattr(settings, "collect_secrets")
        else tuple(
            s
            for s in (
                getattr(settings, "sarvam_api_key", ""),
                getattr(settings, "gemini_api_key", ""),
                getattr(settings, "fallback_llm_api_key", ""),
            )
            if isinstance(s, str) and s.strip()
        )
    )
    secrets_to_redact = tuple(
        dict.fromkeys(
            s
            for s in (*settings_secrets, *getattr(context, "secrets_to_redact", ()))
            if isinstance(s, str) and s.strip()
        )
    )
    runtime_meta_map = (
        settings.agent_runtime_metadata
        if isinstance(settings.agent_runtime_metadata, Mapping)
        else {}
    )
    opening_template = getattr(settings, "agent_opening_greeting", None) or runtime_meta_map.get(
        "opening_greeting"
    )
    rendered_opening: str | None = None
    if isinstance(opening_template, str) and opening_template.strip():
        require_id = bool(getattr(settings, "agent_require_identity_verification", True))
        if require_id and getattr(settings, "agent_role_adapter", None) != "pre_counselling":
            greeting_values: dict[str, Any] = {
                k: v for k, v in runtime_meta_map.items() if k in ("student_name", "full_name")
            }
        else:
            greeting_values = dict(runtime_meta_map)
        if student is not None:
            greeting_values["student_name"] = student.full_name
            greeting_values["full_name"] = student.full_name
        rendered_opening = format_opening_greeting(
            opening_template,
            greeting_values,
            fallback_greeting=getattr(settings, "agent_fallback_opening_greeting", None),
            agent_name=settings.agent_name,
        )

    if student is not None and rendered_opening:
        updated_meta = dict(runtime_meta_map)
        updated_meta["student_name"] = student.full_name
        updated_meta["opening_greeting"] = rendered_opening
        from dataclasses import replace as _dataclass_replace
        from types import MappingProxyType

        settings = _dataclass_replace(
            settings,
            agent_opening_greeting=rendered_opening,
            agent_runtime_metadata=MappingProxyType(updated_meta),
        )

    configured_role_adapter = getattr(settings, "agent_role_adapter", None)
    use_post_admission_adapter = (
        configured_role_adapter == "post_admission"
        or (configured_role_adapter is None and student is not None)
    )
    active_role_adapter: Any = role_adapter
    if active_role_adapter is None and student is not None and use_post_admission_adapter:
        active_role_adapter = _build_post_admission_adapter(
            student,
            secrets_to_redact=secrets_to_redact,
        )
    elif active_role_adapter is None and workflow is not None:
        active_role_adapter = workflow
    elif active_role_adapter is None and configured_role_adapter == "pre_counselling":
        active_role_adapter = PreCounsellingAdapter(
            base_runtime_context=_build_general_mode_runtime_context(
                settings.agent_runtime_metadata
            ),
            close_on=getattr(settings, "agent_close_on", ("not_interested",)) or ("not_interested",),
            secrets_to_redact=secrets_to_redact,
        )
        active_role_adapter.bind_history_reset(gemini.reset_conversation_history)
    elif active_role_adapter is None and (
        configured_role_adapter == "generic"
        or (
            configured_role_adapter is None
            and (
                getattr(settings, "agent_context_fields", ())
                or getattr(settings, "agent_close_on", ())
                or getattr(settings, "agent_opening_greeting", None)
            )
        )
    ):
        active_role_adapter = GenericRoleAdapter(
            context_data=settings.agent_runtime_metadata,
            context_fields=getattr(settings, "agent_context_fields", ()),
            close_on=getattr(settings, "agent_close_on", ()),
            opening_greeting=rendered_opening or getattr(settings, "agent_opening_greeting", None),
            fallback_opening_greeting=getattr(settings, "agent_fallback_opening_greeting", None),
            agent_name=settings.agent_name,
            mode_label=getattr(settings, "agent_mode_label", None),
            require_identity_verification=bool(
                getattr(settings, "agent_require_identity_verification", True)
            ),
            secrets_to_redact=secrets_to_redact,
            stage_1b_fast_reply=(
                runtime_meta_map.get("stage_1b_fast_reply")
                if isinstance(runtime_meta_map.get("stage_1b_fast_reply"), str)
                else None
            ),
            stage_2_fast_reply=(
                runtime_meta_map.get("stage_2_fast_reply")
                if isinstance(runtime_meta_map.get("stage_2_fast_reply"), str)
                else None
            ),
            stage_3_fast_reply=(
                runtime_meta_map.get("stage_3_fast_reply")
                if isinstance(runtime_meta_map.get("stage_3_fast_reply"), str)
                else None
            ),
        )
        active_role_adapter.bind_history_reset(gemini.reset_conversation_history)

    if event_sink is not None and hasattr(event_sink, "set_runtime_context"):
        event_sink.set_runtime_context(
            active_role_adapter=active_role_adapter,
            student_obj=student,
        )

    conversation_engine = ConversationEngine(
        gemini,
        loaded_prompt=loaded_prompt,
        secrets_to_redact=secrets_to_redact,
        role_adapter=active_role_adapter,
        is_generation_current=state_manager.is_generation_current,
        static_503_fallback_text=GEMINI_503_FALLBACK_TEXT,
        static_timeout_fallback_text=GEMINI_TIMEOUT_FALLBACK_TEXT,
    )
    active_storage = getattr(event_sink, "storage", None)
    call_started_at = utc_now_iso()
    session_started_mono = time.monotonic()
    is_post_admission_call = (
        (student is not None and use_post_admission_adapter) or workflow is not None
    )
    if event_sink is not None:
        await event_sink.on_call_started(
            session_id=session_id,
            agent_id=context.agent_id,
            mode=CallMode.POST_ADMISSION.value if is_post_admission_call else CallMode.GENERAL.value,
        )
    storage_ready = bool(getattr(event_sink, "storage_ready", False))

    pending_storage_tasks: set[asyncio.Task[None]] = set()

    def _record_turn_language_meta(
        turn_id: int, language: str | None, confidence: float | None
    ) -> None:
        turn_language_meta[turn_id] = (language, confidence)

    def _record_turn_stt_timing(
        turn_id: int, timing: dict[str, float | None]
    ) -> None:
        turn_stt_timing_meta[turn_id] = timing

    activity_tracker = _SpeechActivityTracker(state_manager)

    def _on_barge_in_interrupt(decision: BargeInTranscriptDecision) -> None:
        speaker.stop()
        playback_active.clear()
        new_gen = state_manager.interrupt(
            reason=f"immediate barge-in ({decision.reason}, words={decision.meaningful_word_count})"
        )
        logger.info(
            "Immediate barge-in stopped %s playback (new gen=%d, words=%d); listening.",
            settings.agent_name,
            new_gen,
            decision.meaningful_word_count,
        )
        display.print_line(
            f"\n[BARGE-IN] User interrupted {settings.agent_name} "
            f"({decision.meaningful_word_count} words); listening..."
        )

    sensitive_log_values: list[str] = []
    exempt_echo_values: list[str] = []
    if student is not None:
        for val in (
            getattr(student, "full_name", None),
            getattr(student, "full_name_devanagari", None),
            getattr(student, "registered_phone", None),
            getattr(student, "registered_email", None),
        ):
            if isinstance(val, str) and val.strip():
                sensitive_log_values.append(val.strip())
        for val in (
            getattr(student, "full_name", None),
            getattr(student, "full_name_devanagari", None),
            getattr(student, "program_name", None),
            getattr(student, "specialization", None),
        ):
            if isinstance(val, str) and val.strip():
                exempt_echo_values.append(val.strip())
        if getattr(student, "mentor", None) is not None:
            for val in (
                getattr(student.mentor, "name", None),
                getattr(student.mentor, "contact", None),
            ):
                if isinstance(val, str) and val.strip():
                    sensitive_log_values.append(val.strip())
    for key in (
        "student_name",
        "full_name",
        "phone_number",
        "registered_phone",
        "registered_email",
        "assigned_counselor_name",
        "counselor_name",
    ):
        val = runtime_meta_map.get(key)
        if isinstance(val, str) and val.strip():
            sensitive_log_values.append(val.strip())
    for key in ("student_name", "full_name", "course_name", "program_name", "branch", "specialization"):
        val = runtime_meta_map.get(key)
        if isinstance(val, str) and val.strip():
            exempt_echo_values.append(val.strip())
    safe_log_fn = lambda t: sanitize_transcript_for_log(  # noqa: E731
        t,
        secrets=secrets_to_redact,
        sensitive_values=tuple(dict.fromkeys(sensitive_log_values)),
    )
    barge_in_controller = SentenceAwareBargeInController(
        on_interrupt=_on_barge_in_interrupt,
        min_meaningful_words=getattr(settings, "barge_in_min_meaningful_words", 7),
        allow_short_stop_phrases=getattr(
            settings, "barge_in_allow_short_stop_phrases", True
        ),
        allow_short_questions=getattr(
            settings, "barge_in_allow_short_questions", False
        ),
        stop_phrases=getattr(settings, "barge_in_stop_phrases", None),
        safe_text_fn=safe_log_fn,
    )
    display = _TerminalPipelineDisplay(
        settings.agent_name,
        logger,
        on_final_transcript=_enqueue_final_transcript,
        on_final_transcript_meta=_record_turn_language_meta,
        on_final_transcript_timing=_record_turn_stt_timing,
        on_speech_activity=activity_tracker.mark_activity,
        is_playback_active=playback_active.is_set,
        call_id=session_id,
        barge_in_controller=barge_in_controller,
        secrets_to_redact=secrets_to_redact,
        sensitive_values=tuple(dict.fromkeys(sensitive_log_values)),
        short_reply_end_window_seconds=float(
            getattr(settings, "barge_in_short_reply_end_window_seconds", 1.5)
        ),
        exempt_echo_phrases=tuple(dict.fromkeys(exempt_echo_values)),
        show_terminal_output=show_terminal_output,
    )
    worker_fn = (
        resolve_main_attr("_llm_tts_worker", _llm_tts_worker)
        if resolve_from_main
        else _llm_tts_worker
    )
    extra_worker_kwargs: dict[str, Any] = {}
    if settings.agent_runtime_metadata:
        extra_worker_kwargs["runtime_metadata"] = settings.agent_runtime_metadata
    runtime_bc = runtime_meta_map.get("backchannel_enabled") if isinstance(runtime_meta_map, Mapping) else None
    effective_backchannel_enabled = (
        bool(runtime_bc)
        if isinstance(runtime_bc, bool)
        else bool(getattr(settings, "streaming_backchannel_enabled", False))
    )
    try:
        worker_params = inspect.signature(worker_fn).parameters
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in worker_params.values()
        )
        if has_varkw or "call_metrics" in worker_params:
            extra_worker_kwargs["call_metrics"] = call_metrics
        if has_varkw or "call_tts_totals" in worker_params:
            extra_worker_kwargs["call_tts_totals"] = call_tts_totals
        if has_varkw or "call_extra_usage" in worker_params:
            extra_worker_kwargs["call_extra_usage"] = call_extra_usage
        if has_varkw or "backchannel_enabled" in worker_params:
            extra_worker_kwargs["backchannel_enabled"] = effective_backchannel_enabled
        if has_varkw or "backchannel_delay_seconds" in worker_params:
            extra_worker_kwargs["backchannel_delay_seconds"] = float(
                getattr(settings, "streaming_backchannel_delay_seconds", 1.35)
            )
        if has_varkw or "silence_timeout_seconds" in worker_params:
            effective_silence = getattr(settings, "agent_silence_timeout_seconds", None)
            if effective_silence is None:
                effective_silence = getattr(settings, "silence_timeout_seconds", 12.0)
            extra_worker_kwargs["silence_timeout_seconds"] = float(effective_silence)
        if has_varkw or "coalesce_waiting_transcripts" in worker_params:
            extra_worker_kwargs["coalesce_waiting_transcripts"] = True
        if has_varkw or "pending_turn_control" in worker_params:
            extra_worker_kwargs["pending_turn_control"] = pending_turn_control
        if has_varkw or "event_sink" in worker_params:
            extra_worker_kwargs["event_sink"] = event_sink
    except (TypeError, ValueError):
        pass
    worker_task = asyncio.create_task(
        worker_fn(
            transcript_queue,
            gemini,
            tts,
            speaker,
            display,
            playback_active,
            settings.tts_post_playback_delay_seconds,
            settings.agent_name,
            logger,
            stop_event,
            state_manager=state_manager,
            workflow=workflow,
            stream_ready_event=stream_ready_event,
            storage=active_storage if storage_ready else None,
            session_id=session_id,
            secrets_to_redact=secrets_to_redact,
            pending_storage_tasks=pending_storage_tasks,
            turn_language_meta=turn_language_meta,
            engine=conversation_engine,
            activity_tracker=activity_tracker,
            turn_stt_timestamps=turn_stt_timestamps,
            turn_stt_timing_meta=turn_stt_timing_meta,
            latency_history=latency_history,
            barge_in_controller=barge_in_controller,
            opening_greeting=rendered_opening or getattr(settings, "agent_opening_greeting", None),
            fallback_opening_greeting=getattr(settings, "agent_fallback_opening_greeting", None),
            proactive_opening=bool(getattr(settings, "agent_proactive_opening", False)),
            **extra_worker_kwargs,
        ),
        name="gemini-tts-worker",
    )

    prewarm_task: asyncio.Task[Any] | None = None
    prewarm_fn = getattr(tts, "prewarm", None)
    prewarm_ws_fn = getattr(tts, "prewarm_ws", None)
    gemini_prewarm_fn = getattr(gemini, "prewarm", None)

    async def _run_startup_prewarm() -> None:
        tasks: list[Any] = []
        if callable(prewarm_fn):
            raw_prewarm = _build_startup_prewarm_phrases(
                opening_greeting=(
                    rendered_opening or getattr(settings, "agent_opening_greeting", None)
                ),
                split_opening=(active_role_adapter is None),
                runtime_metadata=runtime_meta_map,
                include_backchannel_phrases=effective_backchannel_enabled,
            )
            if raw_prewarm:
                tasks.append(prewarm_fn(raw_prewarm))
        if callable(prewarm_ws_fn):
            tasks.append(prewarm_ws_fn("hi-IN"))
        if callable(gemini_prewarm_fn):
            tasks.append(gemini_prewarm_fn())
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    if callable(prewarm_fn) or callable(prewarm_ws_fn) or callable(gemini_prewarm_fn):
        prewarm_task = asyncio.create_task(_run_startup_prewarm(), name="tts-llm-prewarm")

    stt_usage_acc = _new_stt_usage_accumulator(settings)
    shutdown_reason = "completed"
    session_outcome: SessionOutcome | None = None
    session_error_message: str | None = None
    try:
        stream_fn = (
            resolve_main_attr("_run_streaming_session", _run_streaming_session)
            if resolve_from_main
            else _run_streaming_session
        )
        stream_kwargs: dict[str, Any] = {
            "display": display,
            "playback_active": playback_active,
            "speaker": speaker,
            "state_manager": state_manager,
            "stream_ready_event": stream_ready_event,
            "on_speech_activity": activity_tracker.mark_activity,
            "barge_in_controller": barge_in_controller,
        }
        try:
            stream_params = inspect.signature(stream_fn).parameters
            has_stream_varkw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in stream_params.values()
            )
            if has_stream_varkw or "stt_client" in stream_params:
                stream_kwargs["stt_client"] = stt_client
            if has_stream_varkw or "show_terminal_output" in stream_params:
                stream_kwargs["show_terminal_output"] = show_terminal_output
            if has_stream_varkw or "stt_usage_acc" in stream_params:
                stream_kwargs["stt_usage_acc"] = stt_usage_acc
            if has_stream_varkw or "resolve_from_main" in stream_params:
                stream_kwargs["resolve_from_main"] = resolve_from_main
        except (TypeError, ValueError):
            pass
        await stream_fn(
            settings,
            mic,
            logger,
            stop_event,
            **stream_kwargs,
        )
        return 0
    except (asyncio.CancelledError, KeyboardInterrupt):
        shutdown_reason = "user Ctrl+C interrupt"
        session_outcome = SessionOutcome.INTERRUPTED
        stop_event.set()
        if show_terminal_output:
            print("\n-----------------------------------------------")
            print(f"Stopping {settings.agent_name} gracefully...")
            print("-----------------------------------------------")
        return 0
    except STTAuthenticationError as exc:
        safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
        shutdown_reason = f"authentication failure: {safe_err}"
        session_outcome = SessionOutcome.ERROR
        session_error_message = safe_err
        _safe_transition(state_manager, ConversationState.ERROR, reason="STT auth failed")
        if show_terminal_output:
            print(f"[3/4] Connecting to {getattr(settings, 'stt_provider', 'STT')}.......... FAILED")
            print(f"\nAuthentication Error: {safe_err}")
        logger.error("STT authentication failure: %s", safe_err)
        return 1
    except STTConfigurationError as exc:
        safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
        shutdown_reason = f"configuration error: {safe_err}"
        session_outcome = SessionOutcome.ERROR
        session_error_message = safe_err
        _safe_transition(state_manager, ConversationState.ERROR, reason="STT config error")
        if show_terminal_output:
            print(f"[3/4] Connecting to {getattr(settings, 'stt_provider', 'STT')}.......... FAILED")
            print(f"\nConfiguration Error: {safe_err}")
        logger.error("STT configuration error: %s", safe_err)
        return 1
    except (STTConnectionError, STTRateLimitError) as exc:
        safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
        shutdown_reason = f"connection failure after retries: {safe_err}"
        session_outcome = SessionOutcome.ERROR
        session_error_message = safe_err
        _safe_transition(state_manager, ConversationState.ERROR, reason="STT disconnected")
        if show_terminal_output:
            print(f"\nConnection Error: {safe_err}")
        logger.error("STT connection failed after retries: %s", safe_err)
        return 1
    except MicrophoneError as exc:
        safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
        shutdown_reason = f"microphone error: {safe_err}"
        session_outcome = SessionOutcome.ERROR
        session_error_message = safe_err
        _safe_transition(state_manager, ConversationState.ERROR, reason="microphone failure")
        if show_terminal_output:
            print(f"\nMicrophone Error: {safe_err}")
        logger.error("Microphone error during streaming: %s", safe_err)
        return 1
    except NoiseCancellationError as exc:
        safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
        shutdown_reason = f"noise cancellation error: {safe_err}"
        session_outcome = SessionOutcome.ERROR
        session_error_message = safe_err
        _safe_transition(
            state_manager, ConversationState.ERROR, reason="noise cancellation failure"
        )
        if show_terminal_output:
            print(f"\nNoise Cancellation Error: {safe_err}")
        logger.error("Noise cancellation error during streaming: %s", safe_err)
        return 1
    finally:
        cleanup_errors: list[str] = []
        state_manager.transition(
            ConversationState.SHUTTING_DOWN, reason=shutdown_reason
        )
        stop_event.set()
        speaker.stop()
        playback_active.clear()
        if prewarm_task is not None and not prewarm_task.done():
            prewarm_task.cancel()
        if prewarm_task is not None:
            await asyncio.gather(prewarm_task, return_exceptions=True)
        if not worker_task.done():
            worker_task.cancel()
        worker_results = await asyncio.gather(worker_task, return_exceptions=True)
        for res in worker_results:
            if isinstance(res, Exception) and not isinstance(res, asyncio.CancelledError):
                safe_err = sanitize_error_message(str(res), secrets=secrets_to_redact)
                cleanup_errors.append(f"worker:{safe_err}")
                logger.warning("Worker task terminated with error: %s", safe_err)

        if pending_storage_tasks:
            storage_results = await asyncio.gather(
                *list(pending_storage_tasks), return_exceptions=True
            )
            for res in storage_results:
                if isinstance(res, Exception) and not isinstance(res, asyncio.CancelledError):
                    safe_err = sanitize_error_message(str(res), secrets=secrets_to_redact)
                    cleanup_errors.append(f"pending_storage:{safe_err}")
                    logger.warning("Pending SQLite storage write failed: %s", safe_err)

        duration_s = max(0.0, time.monotonic() - session_started_mono)
        call_ended_at = utc_now_iso()
        summary_student: StudentContext | None = student

        if workflow is not None:
            wf_state = workflow.state
            wf_wrong_person = wf_state.wrong_person_detected
            wf_verified = wf_state.identity_verified and not wf_wrong_person
            wf_student_id = workflow.student.student_id if wf_verified else None
            wf_student_name = workflow.student.full_name if wf_verified else None
            wf_final_stage = workflow.stage.value
            wf_progress = workflow.get_summary()
            wf_closed = wf_state.call_closed
            summary_student = workflow.student
        elif active_role_adapter is not None:
            wf_wrong_person = bool(
                getattr(active_role_adapter, "wrong_person_detected", False)
            )
            sec_state = getattr(active_role_adapter, "security_state", None)
            wf_verified = bool(
                getattr(sec_state, "identity_verified", False)
                and not wf_wrong_person
            )
            adapter_student = getattr(active_role_adapter, "student", None)
            wf_student_id = (
                getattr(adapter_student, "student_id", None)
                if wf_verified and adapter_student is not None
                else None
            )
            wf_student_name = (
                getattr(adapter_student, "full_name", None)
                if wf_verified and adapter_student is not None
                else None
            )
            wf_final_stage = getattr(active_role_adapter, "stage_label", None)
            summary_fn = getattr(active_role_adapter, "get_summary", None)
            wf_progress = summary_fn() if callable(summary_fn) else None
            wf_closed = bool(getattr(active_role_adapter, "is_call_closed", False))
            if summary_student is None and isinstance(adapter_student, StudentContext):
                summary_student = adapter_student
        else:
            wf_verified = False
            wf_wrong_person = False
            wf_student_id = None
            wf_student_name = None
            wf_final_stage = None
            wf_progress = None
            wf_closed = False

        if active_role_adapter is not None:
            requires_identity = bool(
                getattr(
                    getattr(active_role_adapter, "security_policy", None),
                    "require_identity_verification",
                    False,
                )
            )
            if session_outcome is not None:
                final_outcome = session_outcome
                completed_normally = False
            elif wf_closed:
                if wf_wrong_person:
                    final_outcome = SessionOutcome.CLOSED_WRONG_PERSON
                    completed_normally = True
                elif wf_verified or (not requires_identity and workflow is None):
                    final_outcome = SessionOutcome.COMPLETED_VERIFIED
                    completed_normally = True
                else:
                    final_outcome = SessionOutcome.INCOMPLETE
                    completed_normally = False
            else:
                final_outcome = SessionOutcome.INCOMPLETE
                completed_normally = False
        else:
            if session_outcome is not None:
                final_outcome = session_outcome
                completed_normally = False
            else:
                final_outcome = SessionOutcome.INCOMPLETE
                completed_normally = shutdown_reason == "completed"

        summary_verified = wf_verified
        summary_wrong_person = wf_wrong_person
        summary_outcome_val = final_outcome.value

        if show_terminal_output:
            _print_latency_summary(latency_history)
        metrics_for_call = call_metrics if call_metrics else list(latency_history)
        ttft_vals = sorted(
            m.llm_ttft_ms for m in metrics_for_call if m.llm_ttft_ms is not None
        )
        first_audio_vals = sorted(
            m.first_audio_ms for m in metrics_for_call if m.first_audio_ms is not None
        )
        first_audible_vals = sorted(
            m.first_audible_audio_ms
            for m in metrics_for_call
            if m.first_audible_audio_ms is not None
        )
        actual_playback_vals = sorted(
            m.actual_playback_ms
            for m in metrics_for_call
            if m.actual_playback_ms is not None
        )
        total_turn_vals = sorted(
            m.total_turn_ms for m in metrics_for_call if m.total_turn_ms is not None
        )
        models_used = list(
            dict.fromkeys(
                f"{m.llm_provider}:{m.llm_model}"
                for m in metrics_for_call
                if m.llm_model and m.llm_provider not in ("deterministic", "static_503_fallback")
            )
        )
        in_tokens = call_extra_usage.get("input_tokens", 0) + sum(
            m.input_tokens or 0 for m in metrics_for_call
        )
        out_tokens = call_extra_usage.get("output_tokens", 0) + sum(
            m.output_tokens or 0 for m in metrics_for_call
        )
        tot_tokens = call_extra_usage.get("total_tokens", 0) + sum(
            m.total_tokens or 0 for m in metrics_for_call
        )
        if tot_tokens == 0 and (in_tokens > 0 or out_tokens > 0):
            tot_tokens = in_tokens + out_tokens
        tts_chars_total = max(
            call_tts_totals.get("tts_chars", 0),
            sum(m.tts_chars for m in metrics_for_call),
        )
        tts_billed_total = max(
            call_tts_totals.get("tts_billed_chars", 0),
            sum(m.tts_billed_chars for m in metrics_for_call),
        )
        stt_profile_ids = getattr(context, "provider_profile_ids", {})
        stt_usage_report = _finalize_stt_usage_report(
            stt_usage_acc,
            session_id=session_id,
            call_id=getattr(context, "call_id", None) or runtime_meta_map.get("call_id"),
            campaign_id=getattr(context, "campaign_id", None) or runtime_meta_map.get("campaign_id"),
            provider_profile_id=(
                stt_profile_ids.get("stt")
                if isinstance(stt_profile_ids, Mapping)
                else None
            ),
            timestamp=call_ended_at,
        )
        call_telemetry = {
            "event": "call_telemetry",
            "session_id": session_id,
            "agent_id": getattr(settings, "agent_id", "general"),
            "campaign_id": stt_usage_report.get("campaign_id"),
            "call_id": stt_usage_report.get("call_id"),
            "outcome": summary_outcome_val,
            "duration_seconds": round(duration_s, 3),
            "turns": len(metrics_for_call),
            "primary_llm_provider": getattr(settings, "primary_llm_provider", "gemini"),
            "primary_llm_model": getattr(settings, "primary_llm_model", settings.gemini_model),
            "llm_models_used": models_used,
            "fallback_turns": sum(1 for m in metrics_for_call if m.used_fallback),
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "total_tokens": tot_tokens,
            "tts_chars": tts_chars_total,
            "tts_billed_chars": tts_billed_total,
            "stt_usage": stt_usage_report,
            "llm_ttft_p50_ms": round(_percentile(ttft_vals, 50.0), 2) if ttft_vals else None,
            "llm_ttft_p95_ms": round(_percentile(ttft_vals, 95.0), 2) if ttft_vals else None,
            "first_audio_p50_ms": (
                round(_percentile(first_audio_vals, 50.0), 2) if first_audio_vals else None
            ),
            "first_audio_p95_ms": (
                round(_percentile(first_audio_vals, 95.0), 2) if first_audio_vals else None
            ),
            "first_audible_audio_p50_ms": (
                round(_percentile(first_audible_vals, 50.0), 2) if first_audible_vals else None
            ),
            "first_audible_audio_p95_ms": (
                round(_percentile(first_audible_vals, 95.0), 2) if first_audible_vals else None
            ),
            "actual_playback_p50_ms": (
                round(_percentile(actual_playback_vals, 50.0), 2) if actual_playback_vals else None
            ),
            "actual_playback_p95_ms": (
                round(_percentile(actual_playback_vals, 95.0), 2) if actual_playback_vals else None
            ),
            "total_turn_p50_ms": (
                round(_percentile(total_turn_vals, 50.0), 2) if total_turn_vals else None
            ),
            "total_turn_p95_ms": (
                round(_percentile(total_turn_vals, 95.0), 2) if total_turn_vals else None
            ),
        }

        export_path: Path | None = None
        if event_sink is not None:
            if hasattr(event_sink, "update_call_window"):
                event_sink.update_call_window(
                    call_started_at=call_started_at,
                    call_ended_at=call_ended_at,
                )
            try:
                export_path = await event_sink.on_call_completed(
                    session_id=session_id,
                    outcome=summary_outcome_val,
                    duration_seconds=duration_s,
                    completed_normally=completed_normally,
                    student_id=wf_student_id,
                    student_name=wf_student_name,
                    identity_verified=wf_verified,
                    wrong_person_detected=wf_wrong_person,
                    final_stage=wf_final_stage,
                    workflow_progress=wf_progress,
                    error_message=session_error_message,
                    call_telemetry=call_telemetry,
                )
            except Exception as exc:  # noqa: BLE001
                safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
                cleanup_errors.append(f"event_sink_complete:{safe_err}")
                logger.warning("CallEventSink on_call_completed raised: %s", safe_err)

        sqlite_finalized_ok = bool(getattr(event_sink, "sqlite_finalized_ok", False))
        sink_errors = getattr(event_sink, "cleanup_errors", ())
        if sink_errors:
            cleanup_errors.extend(sink_errors)

        for label, close_call in (("tts", tts.close), ("gemini", gemini.close)):
            try:
                await close_call()
            except Exception as exc:  # noqa: BLE001
                safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
                cleanup_errors.append(f"{label}_close:{safe_err}")
                logger.warning("%s close raised: %s", label.upper(), safe_err)

        try:
            mic.close()
        except Exception as exc:  # noqa: BLE001
            safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
            cleanup_errors.append(f"mic_close:{safe_err}")
            logger.warning("Microphone close raised: %s", safe_err)

        logger.info("%s", json.dumps(call_telemetry))
        logger.info(
            "Call ended (session_id=%s, outcome=%s, sqlite_finalized=%s, summary_exported=%s, cleanup_errors=%d, reason=%s).",
            session_id,
            summary_outcome_val,
            sqlite_finalized_ok,
            export_path is not None,
            len(cleanup_errors),
            shutdown_reason,
        )

