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
from config.settings import ConfigurationError, Settings
from conversation.barge_in import (
    BargeInTranscriptDecision,
    SentenceAwareBargeInController,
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
    build_fallback_llm_provider,
)
from runtime._compat import resolve_main_attr
from runtime.agent_loading import (
    _build_general_mode_runtime_context,
    _build_post_admission_adapter,
)
from runtime.summary_runner import _finalize_and_export_post_call_summary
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

@dataclass
class TurnLatencyMetrics:
    """Monotonic perf_counter() timestamps and derived durations for one turn."""

    turn_id: int
    used_forced_reply: bool = False
    streaming_used: bool = False
    t_vad_speech_start: float | None = None
    t_vad_speech_end: float | None = None
    t_local_vad_speech_end: float | None = None
    t_stt_final: float | None = None
    t_worker_dequeue: float | None = None
    t_llm_request: float | None = None
    t_llm_first_token: float | None = None
    t_first_sentence: float | None = None
    t_llm_done: float | None = None
    t_tts_request: float | None = None
    t_tts_done: float | None = None
    tts_synthesis_ms: float | None = None
    playback_duration_ms: float | None = None
    t_play_start: float | None = None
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
    def llm_ttft_ms(self) -> float | None:
        return self._delta_ms(self.t_llm_request, self.t_llm_first_token)

    @property
    def first_sentence_ms(self) -> float | None:
        return self._delta_ms(self.t_llm_request, self.t_first_sentence)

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
    def tts_duration_ms(self) -> float | None:
        return self._delta_ms(self.t_tts_request, self.t_tts_done)

    @property
    def first_audio_ms(self) -> float | None:
        return self._delta_ms(self.t_stt_final, self.t_play_start)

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
            "llm_ttft_ms": self.llm_ttft_ms,
            "first_sentence_ms": self.first_sentence_ms,
            "llm_duration_ms": self.llm_duration_ms,
            "first_tts_request_ms": self.first_tts_request_ms,
            "first_tts_ready_ms": self.first_tts_ready_ms,
            "tts_synthesis_ms": self.tts_synthesis_ms,
            "playback_duration_ms": self.playback_duration_ms,
            "tts_duration_ms": self.tts_duration_ms,
            "first_audio_ms": self.first_audio_ms,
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

    if isinstance(usage, dict):
        in_tok = usage.get("input_tokens")
        out_tok = usage.get("output_tokens")
        tot_tok = usage.get("total_tokens")
        if isinstance(in_tok, int):
            turn_metrics.input_tokens = in_tok
        if isinstance(out_tok, int):
            turn_metrics.output_tokens = out_tok
        if isinstance(tot_tok, int):
            turn_metrics.total_tokens = tot_tok
        elif isinstance(in_tok, int) and isinstance(out_tok, int):
            turn_metrics.total_tokens = in_tok + out_tok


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
        ("llm_ttft_ms", "LLM TTFT"),
        ("first_sentence_ms", "LLM 1st sentence"),
        ("llm_duration_ms", "LLM wall"),
        ("first_tts_ready_ms", "TTS 1st ready"),
        ("tts_synthesis_ms", "TTS synthesis"),
        ("playback_duration_ms", "Speaker playback"),
        ("tts_duration_ms", "TTS wall"),
        ("first_audio_ms", "First audio (STT->Play)"),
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
) -> None:
    """Persist a single transcript message without ever crashing the voice loop."""
    if storage is None or not session_id or not message_text:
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
    ) -> None:
        self._agent_name = agent_name
        self._logger = logger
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
        self._deferred_playback_finals: deque[
            tuple[str, int | None, str | None, float | None, dict[str, float | None]]
        ] = deque(maxlen=8)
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
        if self._is_tty and self._meter_visible:
            print("\r" + (" " * 64) + "\r", end="", flush=True)
            self._meter_visible = False

    def print_line(self, message: str) -> None:
        """Clear any active meter line and print a clean terminal line."""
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
        if self._is_tty and (now - self._last_meter_draw) >= 0.2:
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

    def _promote_stale_open_to_post_playback(
        self,
        utterance_idx: int,
        *,
        first_partial_ts: float | None = None,
    ) -> None:
        """Promote a stale_open utterance to post_playback_active and clear pre-playback onsets."""
        self._utterance_states[utterance_idx] = "post_playback_active"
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

    def flush_deferred_finals(self) -> None:
        """Forward any preserved non-duplicate finals captured while playback finished its sentence."""
        while self._deferred_playback_finals:
            text, utterance_idx, language, confidence, timing = (
                self._deferred_playback_finals.popleft()
            )
            self._record_forwarded_final(text, time.perf_counter())
            self._turn_counter += 1
            turn_id = self._turn_counter
            lang_prefix = f"[{language}] " if language else ""
            self.print_line(f"\n[TURN {turn_id:03d}] Final transcript: {lang_prefix}{text}")
            self._audio_detected_shown = False
            self._logger.info(
                "[TURN %03d] Final transcript (%s): %s",
                turn_id,
                language or "unknown",
                self._safe_log_text(text),
            )
            if self._on_final_transcript_timing is not None:
                self._on_final_transcript_timing(turn_id, timing)
            if self._on_final_transcript_meta is not None:
                self._on_final_transcript_meta(turn_id, language, confidence)
            if self._on_final_transcript is not None:
                self._on_final_transcript(turn_id, text)

    def mark_open_utterances_stale(self) -> None:
        """Mark pre-playback utterances stale on normal playback completion.

        Utterances whose speech already ended (`ended_pending_final`) are permanently
        marked `stale`. Utterances still open (`started`) are marked `stale_open` and
        advance the watermark, but can be promoted to `post_playback_active` if
        post-playback speech (`partial`/`vad_speech_end`) arrives after playback ends.
        """
        self._local_vad_speech_start_ts = None
        self._local_vad_speech_end_ts = None
        for uid, state in list(self._utterance_states.items()):
            if state == "ended_pending_final":
                self._utterance_states[uid] = "stale"
                self._advance_stale_watermark(uid)
            elif state == "started":
                self._utterance_states[uid] = "stale_open"
                self._advance_stale_watermark(uid)

    def handle_event(self, event: TranscriptEvent) -> None:
        """Render incoming Sarvam STT events and forward unique finals."""
        if event.kind == "partial":
            now_perf = time.perf_counter()
            self._track_utterance_start(event.utterance_idx)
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

            if event.utterance_idx is not None:
                tracked_state = self._utterance_states.pop(event.utterance_idx, None)
                if tracked_state == "post_playback_active":
                    is_stale = False
                else:
                    is_stale = tracked_state in ("stale", "stale_open") or (
                        self._stale_watermark_idx is not None
                        and event.utterance_idx <= self._stale_watermark_idx
                    )
                if is_stale:
                    self._record_seen_utterance(event.utterance_idx)
                    self._last_final_key = final_key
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
                        outcome="stale",
                    )
                    self._logger.info(
                        "Discarded stale pre-playback final transcript (utterance=%s, state=%s, watermark=%s).",
                        event.utterance_idx,
                        tracked_state,
                        self._stale_watermark_idx,
                    )
                    return
                if (
                    tracked_state is not None
                    and self._barge_in_controller is None
                    and self._is_playback_active is not None
                    and self._is_playback_active()
                ):
                    self._record_seen_utterance(event.utterance_idx)
                    self._last_final_key = final_key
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
                    return

                decision = self._barge_in_controller.on_transcript_event(
                    kind="final",
                    text=text,
                    utterance_idx=event.utterance_idx,
                    playback_active=True,
                )
                if event.utterance_idx is not None:
                    self._record_seen_utterance(event.utterance_idx)
                    self._utterance_diagnostics.pop(event.utterance_idx, None)
                self._last_final_key = final_key

                if not decision.should_interrupt and (
                    decision.meaningful_word_count <= 1 and not is_valid_short_response(text)
                ):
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
                        "Ignored short ambient/echo transcript during playback (utterance=%s): %r",
                        event.utterance_idx,
                        self._safe_log_text(text),
                    )
                    return

                if not decision.should_interrupt and self._is_playback_duplicate_turn(
                    text, now_perf
                ):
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
                self._deferred_playback_finals.append(
                    (
                        text,
                        event.utterance_idx,
                        event.language,
                        event.language_confidence,
                        timing_payload,
                    )
                )
                return

            if is_punctuation_only(text) or is_meaningless_filler(text):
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
) -> None:
    """Apply local VAD, half-duplex echo suppression, and barge-in detection."""
    suppressed_chunks = 0
    was_suppressing = False
    interrupted_turn_key: tuple[int, int | None] | None = None
    trailing_silence_remaining = 0

    try:
        while not stop_event.is_set():
            try:
                chunk = await asyncio.wait_for(raw_audio_queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue

            if chunk is None:
                _push_bounded(stt_audio_queue, None)
                break

            if playback_active.is_set():
                trailing_silence_remaining = 0
                if not was_suppressing and vad is not None:
                    vad.reset()

                if (
                    barge_in_controller is not None
                    and barge_in_controller.is_acoustic_candidate_active
                ):
                    _push_bounded(stt_audio_queue, chunk)
                    continue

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
                            barge_in_controller.mark_acoustic_candidate()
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
        synth_params = inspect.signature(tts.synthesize).parameters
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
        splitter = IncrementalSentenceSplitter(
            max_chars=165,
            soft_split_min_chars=75,
            first_chunk_soft_split_min_chars=24,
        )
        sentences = [s.strip() for s in splitter.push(reply) if s.strip()]
        tail = (splitter.flush() or "").strip()
        if tail:
            sentences.append(tail)
        if not sentences:
            sentences = [reply]
    else:
        sentences = [reply]

    accepts_lang = _tts_accepts_language_code(tts)
    turn_hindi_seen = language_code == "hi-IN"
    use_ws_stream = (
        callable(getattr(tts, "synthesize_stream", None))
        and callable(getattr(speaker, "play_stream", None))
    )

    if use_ws_stream:
        playback_started = False
        was_interrupted = False

        async def _iter_text_ws_chunks() -> AsyncIterator[TTSResult]:
            nonlocal turn_hindi_seen, playback_started, was_interrupted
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
                        if latency_metrics is not None:
                            latency_metrics.t_play_start = time.perf_counter()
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
            t_play_call_start = time.perf_counter()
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
            if latency_metrics is not None and playback_started:
                latency_metrics.t_play_done = t_play_call_done
                latency_metrics.playback_duration_ms = round(
                    (t_play_call_done - t_play_call_start) * 1000.0,
                    2,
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
        except SarvamTTSError as exc:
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
            except SarvamTTSError as exc:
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
            if latency_metrics is not None:
                latency_metrics.t_play_done = t_play_call_done
                latency_metrics.playback_duration_ms = round(
                    (latency_metrics.playback_duration_ms or 0.0)
                    + (t_play_call_done - t_play_call_start) * 1000.0,
                    2,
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
    backchannel_delay_seconds: float = 1.35,
) -> tuple[Any | None, bool, bool]:
    """Run 3-worker streaming pipeline (LLM+Splitter -> TTS -> Speaker).

    Returns `(generated_turn, completed_without_error, was_interrupted)`.
    Holds `playback_active` and `ConversationState.SPEAKING` continuously across
    all sentences of the turn and drains turn-local queues on cancellation.
    """
    turn_label = f"TURN {turn_id:03d}"
    use_ws_stream = (
        callable(getattr(tts, "synthesize_stream", None))
        and callable(getattr(speaker, "play_stream", None))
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
                except SarvamTTSError as exc:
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

    async def _task_c_playback() -> None:
        nonlocal playback_error, was_interrupted
        playback_started = False
        prev_play_done: float | None = None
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

                async def _iter_streamed_chunks() -> Any:
                    nonlocal playback_started, prev_seq, was_interrupted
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
                        prev_seq = seq
                        if not playback_started:
                            playback_started = True
                            _safe_transition(
                                active_state,
                                ConversationState.SPEAKING,
                                turn_id=turn_id,
                                reason="playing streamed TTS response",
                            )
                            playback_active.set()
                            display.print_line(f"[{turn_label}] Playing {agent_name}'s voice...")
                            latency_metrics.t_play_start = time.perf_counter()
                        else:
                            playback_active.set()
                        yield tts_result

                try:
                    t_play_call_start = time.perf_counter()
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
                    latency_metrics.playback_duration_ms = round(
                        (latency_metrics.playback_duration_ms or 0.0)
                        + (t_play_call_done - t_play_call_start) * 1000.0,
                        2,
                    )
                except SpeakerPlaybackError as exc:
                    playback_error = True
                    logger.error(
                        "[%s] Speaker playback error during WS stream: %s",
                        turn_label,
                        exc,
                    )
                    play_res = None

                if play_res is not None:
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
                        playback_started = True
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
                        latency_metrics.playback_duration_ms = round(
                            (latency_metrics.playback_duration_ms or 0.0)
                            + (t_play_call_done - t_play_call_start) * 1000.0,
                            2,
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
            return
        await asyncio.sleep(max(0.0, float(backchannel_delay_seconds)))
        if (
            first_sentence_queued
            or not sentence_queue.empty()
            or not _still_valid()
            or playback_active.is_set()
            or (barge_in_controller is not None and barge_in_controller.is_interruption_pending)
        ):
            return
        bc_audio = get_bc(language_code=language_code)
        if bc_audio is None:
            return
        bc_active = False
        try:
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
                ),
            )
        except Exception:  # noqa: BLE001
            pass
        finally:
            if bc_active and active_state.state != ConversationState.SPEAKING:
                playback_active.clear()

    task_a = asyncio.create_task(_task_a_llm_and_split(), name=f"stream-llm-{turn_id}")
    task_b = asyncio.create_task(_task_b_tts(), name=f"stream-tts-{turn_id}")
    task_c = asyncio.create_task(_task_c_playback(), name=f"stream-play-{turn_id}")
    task_bc: asyncio.Task[None] | None = (
        asyncio.create_task(_task_backchannel(), name=f"stream-bc-{turn_id}")
        if callable(getattr(tts, "get_cached_backchannel", None)) and speaker is not None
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
    backchannel_delay_seconds: float = 1.35,
    call_metrics: list[TurnLatencyMetrics] | None = None,
    call_tts_totals: dict[str, int] | None = None,
    call_extra_usage: dict[str, int] | None = None,
) -> None:
    """Process finalized turns in order with generation-ID staleness protection."""
    active_state = state_manager or ConversationStateManager()
    tracker = activity_tracker or _SpeechActivityTracker(active_state)
    active_latency_history: deque[TurnLatencyMetrics] = (
        latency_history if latency_history is not None else deque(maxlen=20)
    )
    tts_totals_acc = call_tts_totals if call_tts_totals is not None else {}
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
    )

    static_general_runtime_context = (
        _build_general_mode_runtime_context(runtime_metadata)
        if active_engine.role_adapter is None
        else None
    )

    def _schedule_storage(coro: Any) -> None:
        if storage is None or not session_id:
            coro.close()
            return
        task = asyncio.create_task(coro)
        if pending_storage_tasks is not None:
            pending_storage_tasks.add(task)
            task.add_done_callback(pending_storage_tasks.discard)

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

        while not stop_event.is_set():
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

            turn_id, gen_id, transcript = item
            t_worker_dequeue = time.perf_counter()
            t_stt_final = (
                turn_stt_timestamps.pop(turn_id, None)
                if turn_stt_timestamps is not None
                else None
            )
            stt_timing = (
                turn_stt_timing_meta.pop(turn_id, None)
                if turn_stt_timing_meta is not None
                else None
            )
            if t_stt_final is None:
                t_stt_final = (
                    stt_timing.get("stt_final_timestamp")
                    if stt_timing is not None
                    else None
                )
            if t_stt_final is None:
                t_stt_final = time.perf_counter()
            det_lang, det_conf = (
                turn_language_meta.pop(turn_id, (None, None))
                if turn_language_meta is not None
                else (None, None)
            )
            cleaned = transcript.strip()
            if not cleaned:
                continue
            silence_prompts_sent = 0
            tracker.mark_activity(generation_id=gen_id)

            if not active_state.is_generation_current(gen_id):
                logger.info(
                    "[TURN %03d] Skipping stale turn before Gemini (gen=%d < current=%d).",
                    turn_id,
                    gen_id,
                    active_state.generation_id,
                )
                continue

            if (
                not transcript_queue.empty()
                and last_agent_turn_playback_ts is not None
                and t_stt_final < last_agent_turn_playback_ts
                and (t_worker_dequeue - t_stt_final) > 3.0
            ):
                logger.info(
                    "[TURN %03d] Skipping stale pre-response queued transcript (age=%.1fs) superseded by newer speech.",
                    turn_id,
                    t_worker_dequeue - t_stt_final,
                )
                continue

            if active_engine.is_call_closed():
                logger.info(
                    "[TURN %03d] Discarding queued trailing turn after call closure.",
                    turn_id,
                )
                stop_event.set()
                break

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

            if streaming_eligible:
                try:
                    generated, speak_ok, was_interrupted = await _speak_tts_stream(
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
                        backchannel_delay_seconds=backchannel_delay_seconds,
                    )
                except (LLMError, GeminiLLMError) as exc:
                    if (
                        getattr(exc, "status_code", None) == 503
                        or "503" in str(exc)
                    ) and active_state.is_generation_current(gen_id):
                        turn_metrics.streaming_used = False
                        fb_gate = active_engine.evaluate_output(GEMINI_503_FALLBACK_TEXT)
                        fb_reply = fb_gate.text
                        display.print_line(
                            f"[TURN {turn_id:03d}] Fallback response: {GEMINI_503_FALLBACK_TEXT}"
                        )
                        logger.warning(
                            "[TURN %03d] Speaking friendly fallback after streamed Gemini 503.",
                            turn_id,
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
                        turn_metrics.llm_provider = "static_503_fallback"
                        turn_metrics.llm_model = "static_503_fallback"
                        active_engine.finalize_turn(
                            interrupted=(not speak_ok) or was_interrupted,
                            used_static_503_fallback=True,
                        )
                        active_latency_history.append(turn_metrics)
                        if call_metrics is not None:
                            call_metrics.append(turn_metrics)
                        logger.info("%s", json.dumps(turn_metrics.to_log_dict()))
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
                                )
                            )
                        continue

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
                if call_metrics is not None:
                    call_metrics.append(turn_metrics)
                logger.info("%s", json.dumps(turn_metrics.to_log_dict()))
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
                generated = await active_engine.generate_and_evaluate(
                    prepared,
                    turn_id=turn_id,
                    generation_id=gen_id,
                    defer_history_commit=True,
                )
                turn_metrics.t_llm_done = (
                    turn_metrics.t_llm_request
                    if used_forced_reply
                    else time.perf_counter()
                )
            except (LLMError, GeminiLLMError) as exc:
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
                    "[TURN %03d] Speaking friendly fallback after Gemini 503 retries exhausted.",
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
            if call_metrics is not None:
                call_metrics.append(turn_metrics)
            logger.info("%s", json.dumps(turn_metrics.to_log_dict()))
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
    mic: MicrophoneInput, stop_event: asyncio.Event
) -> None:
    """Monitor microphone health and fail fast if the device disconnects."""
    try:
        while not stop_event.is_set():
            if mic.stream_error:
                raise MicrophoneError(mic.stream_error)
            if not mic.is_active:
                raise MicrophoneError(
                    f"Microphone '{mic.device_name}' became inactive or disconnected."
                )
            await asyncio.sleep(0.5)
    except asyncio.CancelledError:
        raise


async def _run_streaming_session(
    settings: Settings,
    mic: MicrophoneInput,
    logger: logging.Logger,
    stop_event: asyncio.Event,
    display: _TerminalPipelineDisplay | None = None,
    playback_active: asyncio.Event | None = None,
    speaker: SpeakerPlayer | None = None,
    state_manager: ConversationStateManager | None = None,
    stream_ready_event: asyncio.Event | None = None,
    on_speech_activity: Callable[[], None] | None = None,
    barge_in_controller: SentenceAwareBargeInController | None = None,
) -> None:
    """Maintain continuous microphone-to-Sarvam streaming until stop_event is set."""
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
    )
    barge_in = BargeInDetector(
        enabled=settings.barge_in_enabled,
        rms_threshold=settings.barge_in_rms_threshold,
        echo_ratio=settings.barge_in_echo_ratio,
        min_consecutive_chunks=settings.barge_in_min_consecutive_chunks,
        preroll_chunks=max(settings.vad_preroll_chunks, settings.barge_in_min_consecutive_chunks + 2),
    )

    consecutive_failures = 0
    is_first_connection = True

    while not stop_event.is_set():
        stt_cls = resolve_main_attr("SarvamSTT", SarvamSTT)
        stt = stt_cls(settings)
        tasks: list[asyncio.Task[None]] = []
        session_start = time.monotonic()

        try:
            await stt.connect()
            if is_first_connection:
                print("[3/4] Connecting to Sarvam.......... SUCCESS", flush=True)
            else:
                print("[INFO] Reconnected to Sarvam real-time STT.", flush=True)

            raw_audio_queue = mic.start(loop)
            stt_audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue(
                maxsize=max(5, settings.audio_queue_size)
            )
            vad.reset()
            barge_in.reset()
            _safe_transition(
                state_manager,
                ConversationState.LISTENING,
                reason="stream connected",
            )

            if is_first_connection:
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
            post_speech_tail_chunks = (
                0
                if is_manual_endpointing
                else max(8, int(round(1200.0 / max(20, settings.audio_chunk_duration_ms))))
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
                ),
                name="mic-vad-bargein-gate",
            )
            sender_task = asyncio.create_task(
                stt.stream_audio(
                    stt_audio_queue,
                    stop_event=stop_event,
                    on_chunk_sent=active_display.on_audio_chunk_sent,
                ),
                name="sarvam-audio-sender",
            )
            receiver_task = asyncio.create_task(
                stt.receive_transcripts(active_display.handle_event),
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

            if stop_event.is_set():
                return

            logger.info(
                "Sarvam stream ended while listening (sent=%d, events=%d); reconnecting.",
                stt.chunks_sent,
                stt.events_received,
            )
            raise SarvamConnectionError("Sarvam WebSocket closed by server.")

        except (SarvamConnectionError, SarvamRateLimitError) as exc:
            session_elapsed = time.monotonic() - session_start
            if session_elapsed >= HEALTHY_SESSION_RESET_SECONDS or stt.events_received > 1:
                consecutive_failures = 0

            consecutive_failures += 1
            logger.warning(
                "Recoverable Sarvam streaming interruption (failure %d/%d, elapsed=%.1fs): %s",
                consecutive_failures,
                MAX_CONSECUTIVE_RETRIES,
                session_elapsed,
                exc,
            )

            if stop_event.is_set():
                return
            if consecutive_failures >= MAX_CONSECUTIVE_RETRIES:
                raise

            active_display.reset_for_reconnect()
            backoff_base = resolve_main_attr("INITIAL_BACKOFF_SECONDS", INITIAL_BACKOFF_SECONDS)
            delay = backoff_base * (2 ** (consecutive_failures - 1))
            print(
                f"[WARN] Connection interrupted ({exc}). Reconnecting in {delay:.0f}s...",
                flush=True,
            )
            mic.close()
            await stt.close()
            await asyncio.sleep(delay)
        finally:
            active_display._clear_meter_line()  # noqa: SLF001
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            mic.close()
            await stt.close()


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
    """Initialize microphone, Gemini LLM, Sarvam TTS, and run two-way voice loop."""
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
    mic = mic_cls(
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
        device = mic.resolve_device()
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
        capture_rate=mic.capture_sample_rate,
        capture_channels=mic.capture_channels,
    )
    print("[1/4] Loading configuration........ SUCCESS")
    print(
        f"[2/4] Initializing microphone...... SUCCESS (Device ID {device.index}: {device.name})"
    )
    if mic.needs_resampling or mic.capture_channels != settings.audio_channels:
        print(
            f"      (Capturing at {mic.capture_sample_rate} Hz, {mic.capture_channels} ch -> "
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

    stop_event = asyncio.Event()
    playback_active = asyncio.Event()
    stream_ready_event = asyncio.Event()

    loaded_prompt: LoadedPrompt | None = None
    if llm_router is not None:
        gemini: Any = llm_router
    else:
        try:
            loaded_prompt = load_agent_prompt(settings.agent_prompt_path)
            gemini_cls = resolve_main_attr("GeminiLLM", GeminiLLM)
            gemini_client = gemini_cls(settings)
            primary_provider = GeminiProvider(
                gemini_client,
                provider_name=settings.primary_llm_provider,
                model_name=settings.primary_llm_model,
            )
            fallback_provider = build_fallback_llm_provider(
                settings,
                system_prompt=loaded_prompt.text,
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
            print(f"\nLLM Configuration Error: {exc}")
            logger.error("LLM initialization failed: %s", exc)
            return 1

    # Bind the LLM history reset callback to the workflow so it can clear
    # local session history when a wrong-person event is detected.
    if workflow is not None and hasattr(workflow, "bind_history_reset"):
        workflow.bind_history_reset(gemini.reset_conversation_history)

    try:
        tts_cls = resolve_main_attr("SarvamTTS", SarvamTTS)
        tts = tts_cls(settings)
    except SarvamTTSAuthenticationError as exc:
        _safe_transition(state_manager, ConversationState.ERROR, reason="TTS init failed")
        safe_err = sanitize_error_message(
            str(exc),
            secrets=tuple(
                s
                for s in (
                    getattr(settings, "sarvam_api_key", ""),
                    getattr(settings, "gemini_api_key", ""),
                    getattr(settings, "fallback_llm_api_key", ""),
                )
                if isinstance(s, str) and s.strip()
            ),
        )
        print(f"\nSarvam TTS Authentication Error: {safe_err}")
        logger.error("Sarvam TTS initialization failed: %s", safe_err)
        try:
            await gemini.close()
        except Exception as close_exc:  # noqa: BLE001
            logger.warning("Gemini close during TTS init failure raised: %s", close_exc)
        return 1

    speaker_cls = resolve_main_attr("SpeakerPlayer", SpeakerPlayer)
    speaker = speaker_cls()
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
        # Enqueue every accepted finalized utterance in strict FIFO order without
        # discarding earlier queued or generating turns; only active playback
        # barge-in interrupts an ongoing turn.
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
        logger.debug(
            "[TURN %03d] Enqueued final transcript (gen=%d, queue_size=%d).",
            turn_id,
            gen_id,
            transcript_queue.qsize(),
        )

    secrets_to_redact = tuple(
        s
        for s in (
            getattr(settings, "sarvam_api_key", ""),
            getattr(settings, "gemini_api_key", ""),
            getattr(settings, "fallback_llm_api_key", ""),
        )
        if isinstance(s, str) and s.strip()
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
        greeting_values: dict[str, Any] = dict(runtime_meta_map)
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
        )
        active_role_adapter.bind_history_reset(gemini.reset_conversation_history)

    conversation_engine = ConversationEngine(
        gemini,
        loaded_prompt=loaded_prompt,
        secrets_to_redact=secrets_to_redact,
        role_adapter=active_role_adapter,
        is_generation_current=state_manager.is_generation_current,
        static_503_fallback_text=GEMINI_503_FALLBACK_TEXT,
    )
    storage_cls = resolve_main_attr("SQLiteCallStorage", SQLiteCallStorage)
    active_storage = storage or storage_cls(secrets_to_redact=secrets_to_redact)
    session_id = str(uuid.uuid4())
    call_started_at = utc_now_iso()
    session_started_mono = time.monotonic()
    storage_ready = False
    is_post_admission_call = (
        (student is not None and use_post_admission_adapter) or workflow is not None
    )
    try:
        init_res = await active_storage.initialize()
        if init_res.ok:
            start_res = await active_storage.start_session(
                session_id=session_id,
                mode=(
                    CallMode.POST_ADMISSION
                    if is_post_admission_call
                    else CallMode.GENERAL
                ),
                identity_verified=False,
                wrong_person_detected=False,
            )
            storage_ready = start_res.ok
            if not start_res.ok:
                logger.warning("SQLite start_session failed: %s", start_res.error)
        else:
            logger.warning("SQLite initialize failed: %s", init_res.error)
    except Exception as exc:  # noqa: BLE001
        logger.warning("SQLite setup error (continuing without persistence): %s", exc)
        storage_ready = False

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

    barge_in_controller = SentenceAwareBargeInController(
        on_interrupt=_on_barge_in_interrupt,
        min_meaningful_words=getattr(settings, "barge_in_min_meaningful_words", 7),
        allow_short_stop_phrases=getattr(
            settings, "barge_in_allow_short_stop_phrases", True
        ),
        allow_short_questions=getattr(
            settings, "barge_in_allow_short_questions", True
        ),
        stop_phrases=getattr(settings, "barge_in_stop_phrases", None),
    )
    sensitive_log_values: list[str] = []
    if student is not None:
        for val in (
            getattr(student, "full_name", None),
            getattr(student, "full_name_devanagari", None),
            getattr(student, "registered_phone", None),
            getattr(student, "registered_email", None),
        ):
            if isinstance(val, str) and val.strip():
                sensitive_log_values.append(val.strip())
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
    )
    worker_fn = resolve_main_attr("_llm_tts_worker", _llm_tts_worker)
    extra_worker_kwargs: dict[str, Any] = {}
    if settings.agent_runtime_metadata:
        extra_worker_kwargs["runtime_metadata"] = settings.agent_runtime_metadata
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
        if has_varkw or "backchannel_delay_seconds" in worker_params:
            extra_worker_kwargs["backchannel_delay_seconds"] = float(
                getattr(settings, "streaming_backchannel_delay_seconds", 1.35)
            )
        if has_varkw or "silence_timeout_seconds" in worker_params:
            effective_silence = getattr(settings, "agent_silence_timeout_seconds", None)
            if effective_silence is None:
                effective_silence = getattr(settings, "silence_timeout_seconds", 12.0)
            extra_worker_kwargs["silence_timeout_seconds"] = float(effective_silence)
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
            raw_prewarm: list[str] = [
                p
                for p in (
                    rendered_opening or getattr(settings, "agent_opening_greeting", None),
                    runtime_meta_map.get("stage_1b_fast_reply"),
                    "ठीक है।",
                    "Okay.",
                    "कोई बात नहीं। असुविधा के लिए क्षमा कीजिए। धन्यवाद।",
                )
                if isinstance(p, str) and p.strip()
            ]
            s2_raw = runtime_meta_map.get("stage_2_fast_reply")
            if isinstance(s2_raw, str) and s2_raw.strip():
                s2_splitter = IncrementalSentenceSplitter(
                    max_chars=165,
                    soft_split_min_chars=75,
                    first_chunk_soft_split_min_chars=24,
                )
                s2_chunks = [c.strip() for c in s2_splitter.push(s2_raw) if c.strip()]
                s2_tail = (s2_splitter.flush() or "").strip()
                if s2_tail:
                    s2_chunks.append(s2_tail)
                raw_prewarm.extend(s2_chunks)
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

    shutdown_reason = "completed"
    session_outcome: SessionOutcome | None = None
    session_error_message: str | None = None
    try:
        stream_fn = resolve_main_attr("_run_streaming_session", _run_streaming_session)
        await stream_fn(
            settings,
            mic,
            logger,
            stop_event,
            display=display,
            playback_active=playback_active,
            speaker=speaker,
            state_manager=state_manager,
            stream_ready_event=stream_ready_event,
            on_speech_activity=activity_tracker.mark_activity,
            barge_in_controller=barge_in_controller,
        )
        return 0
    except (asyncio.CancelledError, KeyboardInterrupt):
        shutdown_reason = "user Ctrl+C interrupt"
        session_outcome = SessionOutcome.INTERRUPTED
        stop_event.set()
        print("\n-----------------------------------------------")
        print(f"Stopping {settings.agent_name} gracefully...")
        print("-----------------------------------------------")
        return 0
    except SarvamAuthenticationError as exc:
        safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
        shutdown_reason = f"authentication failure: {safe_err}"
        session_outcome = SessionOutcome.ERROR
        session_error_message = safe_err
        _safe_transition(state_manager, ConversationState.ERROR, reason="Sarvam auth failed")
        print("[3/4] Connecting to Sarvam.......... FAILED")
        print(f"\nAuthentication Error: {safe_err}")
        logger.error("Sarvam authentication failure: %s", safe_err)
        return 1
    except SarvamConfigurationError as exc:
        safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
        shutdown_reason = f"configuration error: {safe_err}"
        session_outcome = SessionOutcome.ERROR
        session_error_message = safe_err
        _safe_transition(state_manager, ConversationState.ERROR, reason="Sarvam config error")
        print("[3/4] Connecting to Sarvam.......... FAILED")
        print(f"\nConfiguration Error: {safe_err}")
        logger.error("Sarvam configuration error: %s", safe_err)
        return 1
    except (SarvamConnectionError, SarvamRateLimitError) as exc:
        safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
        shutdown_reason = f"connection failure after retries: {safe_err}"
        session_outcome = SessionOutcome.ERROR
        session_error_message = safe_err
        _safe_transition(state_manager, ConversationState.ERROR, reason="Sarvam disconnected")
        print(f"\nConnection Error: {safe_err}")
        logger.error("Sarvam connection failed after retries: %s", safe_err)
        return 1
    except MicrophoneError as exc:
        safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
        shutdown_reason = f"microphone error: {safe_err}"
        session_outcome = SessionOutcome.ERROR
        session_error_message = safe_err
        _safe_transition(state_manager, ConversationState.ERROR, reason="microphone failure")
        print(f"\nMicrophone Error: {safe_err}")
        logger.error("Microphone error during streaming: %s", safe_err)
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

        sqlite_finalized_ok = False
        if storage_ready:
            try:
                fin_res = await active_storage.finalize_session(
                    session_id=session_id,
                    duration_seconds=duration_s,
                    student_id=wf_student_id,
                    student_name=wf_student_name,
                    identity_verified=wf_verified,
                    wrong_person_detected=wf_wrong_person,
                    final_stage=wf_final_stage,
                    session_outcome=final_outcome,
                    completed_normally=completed_normally,
                    workflow_progress=wf_progress,
                    error_message=session_error_message,
                )
                if fin_res.ok:
                    sqlite_finalized_ok = True
                    logger.info(
                        "SQLite persistence finalized (session_id=%s, outcome=%s).",
                        session_id,
                        summary_outcome_val,
                    )
                else:
                    safe_err = sanitize_error_message(
                        str(fin_res.error), secrets=secrets_to_redact
                    )
                    cleanup_errors.append(f"sqlite_finalize:{safe_err}")
                    logger.warning("SQLite finalize_session failed: %s", safe_err)
            except Exception as exc:  # noqa: BLE001
                safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
                cleanup_errors.append(f"sqlite_finalize:{safe_err}")
                logger.warning("SQLite finalize_session raised: %s", safe_err)

        exported_session_ids: set[str] = set()
        finalize_summary_fn = resolve_main_attr(
            "_finalize_and_export_post_call_summary",
            _finalize_and_export_post_call_summary,
        )
        export_path = await finalize_summary_fn(
            session_id=session_id,
            settings=settings,
            call_started_at=call_started_at,
            call_ended_at=call_ended_at,
            call_status=summary_outcome_val,
            duration_seconds=duration_s,
            storage=active_storage,
            storage_ready=storage_ready,
            identity_verified=summary_verified,
            wrong_person_detected=summary_wrong_person,
            student_obj=summary_student,
            secrets_to_redact=secrets_to_redact,
            logger=logger,
            active_role_adapter=active_role_adapter,
            workflow=workflow,
            exported_session_ids=exported_session_ids,
            final_stage=wf_final_stage,
            workflow_progress=wf_progress,
        )

        try:
            await active_storage.close()
        except Exception as exc:  # noqa: BLE001
            safe_err = sanitize_error_message(str(exc), secrets=secrets_to_redact)
            cleanup_errors.append(f"sqlite_close:{safe_err}")
            logger.warning("SQLite close raised: %s", safe_err)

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

        _print_latency_summary(latency_history)
        metrics_for_call = call_metrics if call_metrics else list(latency_history)
        ttft_vals = sorted(
            m.llm_ttft_ms for m in metrics_for_call if m.llm_ttft_ms is not None
        )
        first_audio_vals = sorted(
            m.first_audio_ms for m in metrics_for_call if m.first_audio_ms is not None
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
        call_telemetry = {
            "event": "call_telemetry",
            "session_id": session_id,
            "agent_id": getattr(settings, "agent_id", "general"),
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
            "llm_ttft_p50_ms": round(_percentile(ttft_vals, 50.0), 2) if ttft_vals else None,
            "llm_ttft_p95_ms": round(_percentile(ttft_vals, 95.0), 2) if ttft_vals else None,
            "first_audio_p50_ms": (
                round(_percentile(first_audio_vals, 50.0), 2) if first_audio_vals else None
            ),
            "first_audio_p95_ms": (
                round(_percentile(first_audio_vals, 95.0), 2) if first_audio_vals else None
            ),
            "total_turn_p50_ms": (
                round(_percentile(total_turn_vals, 50.0), 2) if total_turn_vals else None
            ),
            "total_turn_p95_ms": (
                round(_percentile(total_turn_vals, 95.0), 2) if total_turn_vals else None
            ),
        }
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

