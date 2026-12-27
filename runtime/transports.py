"""Protocol abstractions, session context, and local desktop adapters for Cascade calls.

This module isolates audio capture, audio playback, and call event/storage
reporting behind explicit Python protocols so `CascadeCallRunner` can run
headlessly in later phases while `main.py` CLI and desktop hardware remain
100% functional via thin compatibility adapters.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from audio.microphone import MicrophoneInput
from audio.speaker import PlaybackResult, SpeakerPlaybackError, SpeakerPlayer
from config.settings import Settings
from engine import LoadedAgentProfile, TurnRoleAdapter
from storage import CallMode, SessionOutcome, Speaker, SQLiteCallStorage
from storage.models import sanitize_error_message
from workflows.models import StudentContext
from workflows.post_admission import PostAdmissionWorkflow


@runtime_checkable
class AudioInputSource(Protocol):
    """Protocol for session-scoped PCM16 mono audio input streams."""

    def start(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
        """Begin capturing/receiving audio frames into an asyncio queue."""
        ...

    def stop(self) -> None:
        """Stop producing audio frames and enqueue end-of-stream sentinel."""
        ...

    def close(self) -> None:
        """Release underlying audio input resources safely."""
        ...

    @property
    def is_active(self) -> bool:
        """Return True while the audio input stream is healthy and active."""
        ...

    @property
    def stream_error(self) -> str | None:
        """Return a fatal stream error message if capture failed, else None."""
        ...

    @property
    def device_name(self) -> str:
        """Human-readable label identifying the audio source."""
        ...


@runtime_checkable
class AudioOutputSink(Protocol):
    """Protocol for interruptible session-scoped audio output playback."""

    async def play_audio(
        self,
        samples: Any,
        sample_rate: int,
        channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        """Play one complete buffered PCM audio clip."""
        ...

    async def play(
        self,
        samples: Any,
        sample_rate: int,
        channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        """Alias matching `SpeakerPlayer.play()` for sequential PCM playback."""
        ...

    async def play_stream(
        self,
        chunks: AsyncIterator[Any],
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        """Play streaming synthesized PCM chunks continuously until done or interrupted."""
        ...

    def stop(self) -> None:
        """Immediately halt active playback (e.g., on caller barge-in)."""
        ...

    @property
    def is_playing(self) -> bool:
        """True while output audio is actively rendering/playing."""
        ...

    @property
    def current_playback_rms(self) -> float:
        """Current RMS amplitude of actively rendered output audio (echo reference)."""
        ...


@runtime_checkable
class CallEventSink(Protocol):
    """Protocol for session lifecycle, transcript, latency, and completion persistence."""

    async def on_call_started(
        self,
        *,
        session_id: str,
        agent_id: str,
        mode: str,
    ) -> None:
        """Notify sink that a call session has started."""
        ...

    async def on_transcript_turn(
        self,
        *,
        session_id: str,
        turn_number: int,
        speaker: str,
        message_text: str,
        workflow_stage: str | None,
        response_source: str,
        interrupted: bool = False,
        privacy_blocked: bool = False,
    ) -> None:
        """Persist or emit a single validated conversation turn."""
        ...

    async def on_latency_turn(
        self,
        *,
        session_id: str,
        metrics: dict[str, Any],
    ) -> None:
        """Emit per-turn latency, token, and TTS character metrics."""
        ...

    async def on_call_completed(
        self,
        *,
        session_id: str,
        outcome: str,
        duration_seconds: float,
        completed_normally: bool,
        student_id: str | None = None,
        student_name: str | None = None,
        identity_verified: bool = False,
        wrong_person_detected: bool = False,
        final_stage: str | None = None,
        workflow_progress: dict[str, Any] | None = None,
        error_message: str | None = None,
        call_telemetry: dict[str, Any] | None = None,
    ) -> Path | None:
        """Finalize session persistence, run summary generation if needed, and clean up."""
        ...


def _freeze_metadata(meta: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not meta:
        return MappingProxyType({})
    return MappingProxyType(dict(meta))


@dataclass(frozen=True)
class CallSessionContext:
    """Isolated per-call runtime configuration and state bindings."""

    session_id: str
    agent_id: str
    settings: Settings
    prompt_text: str | None = None
    loaded_profile: LoadedAgentProfile | None = None
    role_adapter: TurnRoleAdapter | None = None
    student_context: StudentContext | None = None
    runtime_metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    workflow: PostAdmissionWorkflow | None = None
    secrets_to_redact: tuple[str, ...] = field(default=(), repr=False)
    campaign_id: str | None = None
    call_id: str | None = None
    provider_profile_ids: Mapping[str, str | None] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "runtime_metadata", _freeze_metadata(self.runtime_metadata))
        object.__setattr__(
            self, "provider_profile_ids", _freeze_metadata(self.provider_profile_ids)
        )


class LocalDesktopAudioInput:
    """Desktop compatibility adapter wrapping `MicrophoneInput` as `AudioInputSource`."""

    def __init__(self, microphone: MicrophoneInput) -> None:
        self._mic = microphone

    @property
    def unwrapped(self) -> MicrophoneInput:
        """Return underlying `MicrophoneInput` for legacy CLI diagnostics."""
        return self._mic

    def start(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[bytes | None]:
        return self._mic.start(loop)

    def stop(self) -> None:
        self._mic.close()

    def close(self) -> None:
        self._mic.close()

    @property
    def is_active(self) -> bool:
        return bool(self._mic.is_active)

    @property
    def stream_error(self) -> str | None:
        return self._mic.stream_error

    @property
    def device_name(self) -> str:
        return str(getattr(self._mic, "device_name", "Desktop Microphone"))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._mic, name)


class LocalDesktopAudioOutput:
    """Desktop compatibility adapter wrapping `SpeakerPlayer` as `AudioOutputSink`."""

    def __init__(self, speaker: SpeakerPlayer) -> None:
        self._speaker = speaker

    @property
    def unwrapped(self) -> SpeakerPlayer:
        """Return underlying `SpeakerPlayer`."""
        return self._speaker

    async def play_audio(
        self,
        samples: Any,
        sample_rate: int,
        channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        return await self._speaker.play(
            samples,
            sample_rate,
            channels,
            turn_id=turn_id,
            should_continue=should_continue,
        )

    async def play(
        self,
        samples: Any,
        sample_rate: int,
        channels: int = 1,
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        return await self.play_audio(
            samples,
            sample_rate,
            channels,
            turn_id=turn_id,
            should_continue=should_continue,
        )

    async def play_stream(
        self,
        chunks: AsyncIterator[Any],
        *,
        turn_id: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> PlaybackResult:
        native_stream_fn = getattr(self._speaker, "play_stream", None)
        if callable(native_stream_fn):
            return await native_stream_fn(
                chunks,
                turn_id=turn_id,
                should_continue=should_continue,
            )

        # Fallback for mock desktop speakers implementing only `play()`.
        total_duration = 0.0
        interrupted = False
        underflows = 0
        started_at: float | None = None
        completed_at: float | None = None
        async for chunk in chunks:
            if should_continue is not None and not should_continue():
                interrupted = True
                break
            samples = getattr(chunk, "samples", None)
            if samples is None or len(samples) == 0:
                continue
            rate = int(getattr(chunk, "sample_rate", 22050))
            ch = int(getattr(chunk, "channels", 1))
            if rate <= 0 or ch <= 0:
                raise SpeakerPlaybackError("sample_rate and channels must be > 0.")
            res = await self.play_audio(
                samples,
                rate,
                ch,
                turn_id=turn_id,
                should_continue=should_continue,
            )
            total_duration += res.duration_seconds
            underflows += res.underflow_count
            if started_at is None:
                started_at = res.started_at_perf
            completed_at = res.completed_at_perf
            if res.interrupted:
                interrupted = True
                break

        wall_ms = (
            round(max(0.0, (completed_at - started_at) * 1000.0), 2)
            if started_at is not None and completed_at is not None
            else 0.0
        )
        return PlaybackResult(
            duration_seconds=total_duration,
            interrupted=interrupted,
            underflow_count=underflows,
            started_at_perf=started_at,
            completed_at_perf=completed_at,
            playback_wall_ms=wall_ms,
        )

    def stop(self) -> None:
        self._speaker.stop()

    @property
    def is_playing(self) -> bool:
        return bool(self._speaker.is_playing)

    @property
    def current_playback_rms(self) -> float:
        return float(self._speaker.current_playback_rms)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._speaker, name)


class LocalDesktopCallEventSink:
    """Desktop compatibility adapter preserving `SQLiteCallStorage` and summary export."""

    def __init__(
        self,
        *,
        storage: SQLiteCallStorage | None,
        settings: Settings,
        logger: logging.Logger,
        secrets_to_redact: tuple[str, ...] = (),
        active_role_adapter: TurnRoleAdapter | None = None,
        workflow: PostAdmissionWorkflow | None = None,
        student_obj: StudentContext | None = None,
        summary_finalizer: Callable[..., Any] | None = None,
        call_started_at: str | None = None,
        call_ended_at: str | None = None,
    ) -> None:
        self._storage = storage
        self._settings = settings
        self._logger = logger
        self._secrets_to_redact = secrets_to_redact
        self._active_role_adapter = active_role_adapter
        self._workflow = workflow
        self._student_obj = student_obj
        self._summary_finalizer = summary_finalizer
        self._call_started_at = call_started_at or ""
        self._call_ended_at = call_ended_at
        self.storage_ready = False
        self.cleanup_errors: list[str] = []
        self.sqlite_finalized_ok = False
        self.export_path: Path | None = None

    @property
    def storage(self) -> SQLiteCallStorage | None:
        return self._storage

    def update_call_window(self, *, call_started_at: str, call_ended_at: str) -> None:
        self._call_started_at = call_started_at
        self._call_ended_at = call_ended_at

    def set_runtime_context(
        self,
        *,
        active_role_adapter: Any = None,
        student_obj: StudentContext | None = None,
    ) -> None:
        if active_role_adapter is not None:
            self._active_role_adapter = active_role_adapter
        if student_obj is not None:
            self._student_obj = student_obj

    async def on_call_started(
        self,
        *,
        session_id: str,
        agent_id: str,
        mode: str,
    ) -> None:
        del agent_id
        if self._storage is None:
            self.storage_ready = False
            return
        resolved_mode = (
            CallMode.POST_ADMISSION
            if mode == CallMode.POST_ADMISSION.value
            else CallMode.GENERAL
        )
        try:
            init_res = await self._storage.initialize()
            if init_res.ok:
                start_res = await self._storage.start_session(
                    session_id=session_id,
                    mode=resolved_mode,
                    identity_verified=False,
                    wrong_person_detected=False,
                )
                self.storage_ready = start_res.ok
                if not start_res.ok:
                    self._logger.warning("SQLite start_session failed: %s", start_res.error)
            else:
                self._logger.warning("SQLite initialize failed: %s", init_res.error)
        except Exception as exc:  # noqa: BLE001
            self._logger.warning("SQLite setup error (continuing without persistence): %s", exc)
            self.storage_ready = False

    async def on_transcript_turn(
        self,
        *,
        session_id: str,
        turn_number: int,
        speaker: str,
        message_text: str,
        workflow_stage: str | None,
        response_source: str,
        interrupted: bool = False,
        privacy_blocked: bool = False,
    ) -> None:
        if not self.storage_ready or self._storage is None or not session_id or not message_text:
            return
        mapped_speaker = (
            Speaker.STUDENT
            if str(speaker).strip().lower() == Speaker.STUDENT.value
            else Speaker.SARA
        )
        try:
            res = await self._storage.add_message(
                session_id=session_id,
                turn_number=turn_number,
                speaker=mapped_speaker,
                message_text=message_text,
                workflow_stage=workflow_stage,
                response_source=response_source,
                interrupted=interrupted,
                privacy_blocked=privacy_blocked,
            )
            if not res.ok:
                self._logger.warning("SQLite add_message failed (turn=%s): %s", turn_number, res.error)
        except Exception as exc:  # noqa: BLE001
            self._logger.warning("SQLite add_message raised unexpectedly: %s", exc)

    async def on_latency_turn(
        self,
        *,
        session_id: str,
        metrics: dict[str, Any],
    ) -> None:
        del session_id, metrics
        # Turn latency JSON logging stays owned by `_llm_tts_worker` to preserve log structure.
        return None

    async def on_call_completed(
        self,
        *,
        session_id: str,
        outcome: str,
        duration_seconds: float,
        completed_normally: bool,
        student_id: str | None = None,
        student_name: str | None = None,
        identity_verified: bool = False,
        wrong_person_detected: bool = False,
        final_stage: str | None = None,
        workflow_progress: dict[str, Any] | None = None,
        error_message: str | None = None,
        call_telemetry: dict[str, Any] | None = None,
    ) -> Path | None:
        try:
            resolved_outcome = SessionOutcome(outcome)
        except ValueError:
            resolved_outcome = SessionOutcome.INCOMPLETE

        if self.storage_ready and self._storage is not None:
            try:
                fin_res = await self._storage.finalize_session(
                    session_id=session_id,
                    duration_seconds=duration_seconds,
                    student_id=student_id,
                    student_name=student_name,
                    identity_verified=identity_verified,
                    wrong_person_detected=wrong_person_detected,
                    final_stage=final_stage,
                    session_outcome=resolved_outcome,
                    completed_normally=completed_normally,
                    workflow_progress=workflow_progress,
                    error_message=error_message,
                )
                if fin_res.ok:
                    self.sqlite_finalized_ok = True
                    self._logger.info(
                        "SQLite persistence finalized (session_id=%s, outcome=%s).",
                        session_id,
                        resolved_outcome.value,
                    )
                else:
                    safe_err = sanitize_error_message(
                        str(fin_res.error), secrets=self._secrets_to_redact
                    )
                    self.cleanup_errors.append(f"sqlite_finalize:{safe_err}")
                    self._logger.warning("SQLite finalize_session failed: %s", safe_err)
            except Exception as exc:  # noqa: BLE001
                safe_err = sanitize_error_message(str(exc), secrets=self._secrets_to_redact)
                self.cleanup_errors.append(f"sqlite_finalize:{safe_err}")
                self._logger.warning("SQLite finalize_session raised: %s", safe_err)

            stt_usage = (
                call_telemetry.get("stt_usage")
                if isinstance(call_telemetry, dict)
                else None
            )
            record_stt_fn = getattr(self._storage, "record_stt_usage", None)
            if isinstance(stt_usage, dict) and callable(record_stt_fn):
                try:
                    usage_res = await record_stt_fn(
                        session_id=session_id,
                        stt_usage=stt_usage,
                    )
                    if not usage_res.ok:
                        safe_u_err = sanitize_error_message(
                            str(usage_res.error), secrets=self._secrets_to_redact
                        )
                        self.cleanup_errors.append(f"sqlite_usage:{safe_u_err}")
                        self._logger.warning("SQLite record_stt_usage failed: %s", safe_u_err)
                except Exception as exc:  # noqa: BLE001
                    safe_u_err = sanitize_error_message(
                        str(exc), secrets=self._secrets_to_redact
                    )
                    self.cleanup_errors.append(f"sqlite_usage:{safe_u_err}")
                    self._logger.warning("SQLite record_stt_usage raised: %s", safe_u_err)

        exported_session_ids: set[str] = set()
        if callable(self._summary_finalizer) and self._storage is not None:
            self.export_path = await self._summary_finalizer(
                session_id=session_id,
                settings=self._settings,
                call_started_at=self._call_started_at,
                call_ended_at=self._call_ended_at or "",
                call_status=resolved_outcome.value,
                duration_seconds=duration_seconds,
                storage=self._storage,
                storage_ready=self.storage_ready,
                identity_verified=identity_verified,
                wrong_person_detected=wrong_person_detected,
                student_obj=self._student_obj,
                secrets_to_redact=self._secrets_to_redact,
                logger=self._logger,
                active_role_adapter=self._active_role_adapter,
                workflow=self._workflow,
                exported_session_ids=exported_session_ids,
                final_stage=final_stage,
                workflow_progress=workflow_progress,
            )

        if self._storage is not None:
            try:
                await self._storage.close()
            except Exception as exc:  # noqa: BLE001
                safe_err = sanitize_error_message(str(exc), secrets=self._secrets_to_redact)
                self.cleanup_errors.append(f"sqlite_close:{safe_err}")
                self._logger.warning("SQLite close raised: %s", safe_err)

        return self.export_path
