"""Local Voice Activity Detection (VAD) and energy-gated barge-in detection."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

from audio.audio_utils import calculate_pcm_rms

logger = logging.getLogger("college_vidya_agent.vad")


@dataclass(frozen=True)
class VADDecision:
    """Result of evaluating one 16-bit PCM audio chunk through local VAD."""

    chunks_to_forward: tuple[bytes, ...]
    speech_started: bool = False
    speech_ended: bool = False
    noise_rejected: bool = False
    in_speech: bool = False
    rms: float = 0.0
    peak: int = 0


class VoiceActivityDetector:
    """Energy-based local VAD with preroll preservation, start hysteresis, and silence timeout."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        rms_threshold: float = 100.0,
        chunk_duration_ms: int = 100,
        min_speech_duration_ms: int = 200,
        silence_duration_ms: int = 800,
        preroll_chunks: int = 3,
        start_hysteresis_ratio: float = 1.25,
        borderline_min_consecutive_chunks: int = 3,
        adaptive_noise_multiplier: float = 1.75,
        post_playback_settle_chunks: int = 2,
    ) -> None:
        if chunk_duration_ms <= 0:
            raise ValueError("chunk_duration_ms must be > 0.")
        if rms_threshold < 0:
            raise ValueError("rms_threshold must be >= 0.")
        if start_hysteresis_ratio < 1.0:
            raise ValueError("start_hysteresis_ratio must be >= 1.0.")
        if borderline_min_consecutive_chunks < 1:
            raise ValueError("borderline_min_consecutive_chunks must be >= 1.")
        if adaptive_noise_multiplier < 0.0:
            raise ValueError("adaptive_noise_multiplier must be >= 0.0.")
        if post_playback_settle_chunks < 0:
            raise ValueError("post_playback_settle_chunks must be >= 0.")

        self.enabled = enabled
        self.rms_threshold = rms_threshold
        self.continue_threshold = min(rms_threshold, max(20.0, rms_threshold * 0.55))
        self.chunk_duration_ms = chunk_duration_ms
        self.min_speech_duration_ms = min_speech_duration_ms
        self.silence_duration_ms = silence_duration_ms
        self.preroll_chunks = preroll_chunks
        self.start_hysteresis_ratio = float(start_hysteresis_ratio)
        self.borderline_min_consecutive_chunks = int(borderline_min_consecutive_chunks)
        self.adaptive_noise_multiplier = float(adaptive_noise_multiplier)
        self.post_playback_settle_chunks = int(post_playback_settle_chunks)

        self._preroll: deque[bytes] = deque(maxlen=max(0, preroll_chunks))
        self._pending: list[bytes] = []
        self._pending_has_clear_frame: bool = False
        self._in_speech: bool = False
        self._speech_ms: int = 0
        self._silence_ms: int = 0
        self._noise_floor_rms: float = 0.0
        self._post_playback_settle_remaining: int = 0

    @property
    def in_speech(self) -> bool:
        """True while user speech (or trailing silence window) is active."""
        return self._in_speech

    @property
    def noise_floor_rms(self) -> float:
        """Current EMA ambient noise estimate in PCM RMS units."""
        return self._noise_floor_rms

    def _effective_start_thresholds(self) -> tuple[float, float]:
        """Return `(start_floor, clear_threshold)` using noise-aware upper hysteresis."""
        clear_threshold = self.rms_threshold * self.start_hysteresis_ratio
        if self.adaptive_noise_multiplier <= 0.0 or self._noise_floor_rms <= 0.0:
            return self.rms_threshold, clear_threshold
        adaptive_cap = self.rms_threshold * min(self.start_hysteresis_ratio, 1.12)
        adaptive_floor = self._noise_floor_rms * self.adaptive_noise_multiplier
        start_floor = min(adaptive_cap, max(self.rms_threshold, adaptive_floor))
        return start_floor, clear_threshold

    def _update_noise_floor(self, rms: float) -> None:
        """Update idle background noise EMA from quiet non-speech frames."""
        if rms < 0.0 or rms >= self.rms_threshold:
            return
        if self._noise_floor_rms <= 0.0:
            self._noise_floor_rms = rms
        else:
            self._noise_floor_rms = 0.9 * self._noise_floor_rms + 0.1 * rms

    def on_playback_ended(self) -> None:
        """Reset transient VAD state and arm brief post-playback borderline settle window."""
        self.reset()
        self._post_playback_settle_remaining = self.post_playback_settle_chunks

    def reset(self) -> None:
        """Reset all buffered VAD state cleanly."""
        self._preroll.clear()
        self._pending.clear()
        self._pending_has_clear_frame = False
        self._in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._post_playback_settle_remaining = 0

    def seed_speech(self) -> None:
        """Enter active speech state immediately (e.g., right after barge-in)."""
        self._in_speech = True
        self._speech_ms = self.min_speech_duration_ms
        self._silence_ms = 0
        self._pending.clear()
        self._pending_has_clear_frame = False
        self._preroll.clear()
        self._post_playback_settle_remaining = 0

    def process_chunk(self, pcm_bytes: bytes) -> VADDecision:
        """Evaluate a PCM chunk and return frames to forward plus boundary flags."""
        rms, peak = calculate_pcm_rms(pcm_bytes)

        if not self.enabled:
            return VADDecision(
                chunks_to_forward=(pcm_bytes,),
                in_speech=True,
                rms=rms,
                peak=peak,
            )

        if not self._in_speech:
            start_floor, clear_threshold = self._effective_start_thresholds()
            if self._post_playback_settle_remaining > 0:
                self._post_playback_settle_remaining -= 1
                if rms < clear_threshold:
                    if self.preroll_chunks > 0:
                        self._preroll.append(pcm_bytes)
                    return VADDecision(
                        chunks_to_forward=(),
                        noise_rejected=(rms >= self.rms_threshold),
                        in_speech=False,
                        rms=rms,
                        peak=peak,
                    )
                self._post_playback_settle_remaining = 0

            is_voice = rms >= start_floor
            is_clear = rms >= clear_threshold
            if is_voice:
                self._pending.append(pcm_bytes)
                if is_clear:
                    self._pending_has_clear_frame = True
                self._speech_ms += self.chunk_duration_ms
                required_chunks = (
                    1
                    if self._pending_has_clear_frame
                    else self.borderline_min_consecutive_chunks
                )
                if (
                    self._speech_ms >= self.min_speech_duration_ms
                    and len(self._pending) >= required_chunks
                ):
                    self._in_speech = True
                    self._silence_ms = 0
                    # Flush preroll + confirmed candidate chunks so first words are preserved.
                    forward = tuple(self._preroll) + tuple(self._pending)
                    self._preroll.clear()
                    self._pending.clear()
                    self._pending_has_clear_frame = False
                    logger.info(
                        "VAD speech start detected (rms=%.1f, peak=%d, start_floor=%.1f, buffered_chunks=%d).",
                        rms,
                        peak,
                        start_floor,
                        len(forward),
                    )
                    return VADDecision(
                        chunks_to_forward=forward,
                        speech_started=True,
                        in_speech=True,
                        rms=rms,
                        peak=peak,
                    )
                return VADDecision(
                    chunks_to_forward=(),
                    in_speech=False,
                    rms=rms,
                    peak=peak,
                )

            # Silence or sub-floor ambient energy while not in active speech.
            self._update_noise_floor(rms)
            noise_rejected = rms >= self.rms_threshold
            if self._pending:
                noise_rejected = True
                logger.debug(
                    "Ignored short background noise burst (%d ms < %d ms).",
                    self._speech_ms,
                    self.min_speech_duration_ms,
                )
                for chunk in self._pending:
                    if self.preroll_chunks > 0:
                        self._preroll.append(chunk)
                self._pending.clear()
                self._pending_has_clear_frame = False
                self._speech_ms = 0

            if self.preroll_chunks > 0:
                self._preroll.append(pcm_bytes)

            return VADDecision(
                chunks_to_forward=(),
                noise_rejected=noise_rejected,
                in_speech=False,
                rms=rms,
                peak=peak,
            )

        # Currently inside active speech (includes silence tail until timeout expires).
        # Use a lower continuation floor so quiet word endings are not clipped.
        if rms >= self.continue_threshold:
            self._silence_ms = 0
            self._speech_ms += self.chunk_duration_ms
            return VADDecision(
                chunks_to_forward=(pcm_bytes,),
                in_speech=True,
                rms=rms,
                peak=peak,
            )

        self._silence_ms += self.chunk_duration_ms
        if self._silence_ms >= self.silence_duration_ms:
            total_speech = self._speech_ms
            self._in_speech = False
            self._speech_ms = 0
            self._silence_ms = 0
            if self.preroll_chunks > 0:
                self._preroll.append(pcm_bytes)
            logger.info(
                "VAD speech end detected (speech_ms=%d, silence_ms=%d).",
                total_speech,
                self.silence_duration_ms,
            )
            return VADDecision(
                chunks_to_forward=(pcm_bytes,),
                speech_ended=True,
                in_speech=False,
                rms=rms,
                peak=peak,
            )

        return VADDecision(
            chunks_to_forward=(pcm_bytes,),
            in_speech=True,
            rms=rms,
            peak=peak,
        )


class BargeInDetector:
    """Energy-gated barge-in detector with playback-attenuation scaling and peak assist."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        rms_threshold: float = 800.0,
        echo_ratio: float = 1.5,
        min_consecutive_chunks: int = 3,
        preroll_chunks: int = 5,
        max_echo_floor: float | None = None,
        playback_attenuation: float = 0.08,
        peak_threshold: float = 1300.0,
        peak_assisted_min_rms: float = 450.0,
        peak_assisted_min_consecutive: int = 4,
    ) -> None:
        self.enabled = enabled
        self.rms_threshold = rms_threshold
        self.echo_ratio = echo_ratio
        self.min_consecutive_chunks = max(1, min_consecutive_chunks)
        self.playback_attenuation = max(0.0, playback_attenuation)
        self.max_echo_floor = (
            max_echo_floor
            if max_echo_floor is not None
            else max(rms_threshold * 1.5, 1200.0)
        )
        self.peak_threshold = peak_threshold
        self.peak_assisted_min_rms = peak_assisted_min_rms
        self.peak_assisted_min_consecutive = max(
            2, peak_assisted_min_consecutive, self.min_consecutive_chunks
        )
        self._preroll: deque[bytes] = deque(maxlen=max(0, preroll_chunks))
        self._consecutive_hits: int = 0
        self._consecutive_rms_hits: int = 0
        self._background_noise_rms: float = 0.0
        self._eval_count: int = 0

    @property
    def background_noise_rms(self) -> float:
        """Current EMA background noise estimate in PCM RMS units."""
        return self._background_noise_rms

    def update_background_noise(self, mic_rms: float) -> None:
        """Update background noise EMA from quiet non-speech, non-playback frames."""
        if mic_rms < 0:
            return
        if self._background_noise_rms <= 0.0:
            self._background_noise_rms = mic_rms
        else:
            self._background_noise_rms = 0.9 * self._background_noise_rms + 0.1 * mic_rms

    def seed_preroll(self, pcm_bytes: bytes) -> None:
        """Seed pre-playback active speech audio into the barge-in preroll buffer."""
        if self._preroll.maxlen != 0 and pcm_bytes:
            self._preroll.append(pcm_bytes)

    def reset(self) -> None:
        """Reset transient barge-in detection state while keeping noise estimate."""
        self._preroll.clear()
        self._consecutive_hits = 0
        self._consecutive_rms_hits = 0
        self._eval_count = 0

    def _rejection_reason(
        self,
        *,
        had_candidate: bool,
        playback_rms: float,
    ) -> str:
        """Return a concise explanation for why an interruption was rejected."""
        if had_candidate:
            return "transient spike did not sustain consecutive frames"
        scaled_playback = playback_rms * self.playback_attenuation
        echo_floor = min(scaled_playback * self.echo_ratio, self.max_echo_floor)
        noise_floor = self._background_noise_rms * 2.5
        if echo_floor >= max(self.rms_threshold, noise_floor):
            return "mic_rms below speaker_echo_floor"
        if noise_floor >= self.rms_threshold:
            return "mic_rms below adaptive_noise_floor"
        return "mic_rms below base_barge_in_threshold"

    def _evaluate_chunk_energy(
        self,
        pcm_bytes: bytes,
        *,
        playback_rms: float,
    ) -> tuple[bool, bool, bool, float, int, float, float, float]:
        """Evaluate whether `pcm_bytes` exceeds active echo and noise floors."""
        mic_rms, peak = calculate_pcm_rms(pcm_bytes)
        scaled_playback = playback_rms * self.playback_attenuation
        echo_floor = min(scaled_playback * self.echo_ratio, self.max_echo_floor)
        noise_floor = self._background_noise_rms * 2.5
        dynamic_floor = max(
            self.rms_threshold,
            echo_floor,
            noise_floor,
        )
        rms_qualifies = mic_rms >= dynamic_floor
        min_assisted_rms = max(
            self.peak_assisted_min_rms,
            self._background_noise_rms * 1.2,
            echo_floor * 0.55,
        )
        peak_floor = max(self.peak_threshold, echo_floor * 1.1, noise_floor * 1.25)
        peak_qualifies = (
            (mic_rms >= min_assisted_rms)
            and (peak >= peak_floor)
            and (peak >= mic_rms * 1.8)
        )
        is_user_speech = rms_qualifies or peak_qualifies
        return (
            is_user_speech,
            rms_qualifies,
            peak_qualifies,
            mic_rms,
            peak,
            dynamic_floor,
            peak_floor,
            min_assisted_rms,
        )

    def is_chunk_speech_candidate(
        self,
        pcm_bytes: bytes,
        *,
        playback_rms: float,
    ) -> tuple[bool, float, float]:
        """Non-mutating check of whether a mic chunk qualifies above active floor."""
        if not self.enabled:
            mic_rms, _ = calculate_pcm_rms(pcm_bytes)
            return True, mic_rms, self.rms_threshold
        is_user_speech, _, _, mic_rms, _, dynamic_floor, _, _ = (
            self._evaluate_chunk_energy(pcm_bytes, playback_rms=playback_rms)
        )
        return is_user_speech, mic_rms, dynamic_floor

    def process_chunk_during_playback(
        self,
        pcm_bytes: bytes,
        *,
        playback_rms: float,
        playback_state: str = "SPEAKING",
        playback_active: bool = True,
    ) -> tuple[bool, tuple[bytes, ...]]:
        """Evaluate a mic chunk captured while Sara is speaking.

        Returns `(triggered, preserved_chunks)`. When `triggered` is True,
        `preserved_chunks` contains the preroll chunks including the onset of
        the user's interrupting speech so the first words are not lost.
        """
        if not self.enabled or not playback_active:
            return False, ()

        if self._preroll.maxlen != 0:
            self._preroll.append(pcm_bytes)

        self._eval_count += 1
        (
            is_user_speech,
            rms_qualifies,
            _peak_qualifies,
            mic_rms,
            peak,
            dynamic_floor,
            peak_floor,
            min_assisted_rms,
        ) = self._evaluate_chunk_energy(pcm_bytes, playback_rms=playback_rms)
        classification = "user_speech" if is_user_speech else "noise"

        if is_user_speech:
            self._consecutive_hits += 1
            if rms_qualifies:
                self._consecutive_rms_hits += 1
            else:
                self._consecutive_rms_hits = 0

            used_rms_path = self._consecutive_rms_hits >= self.min_consecutive_chunks
            required_hits = (
                self.min_consecutive_chunks
                if used_rms_path
                else self.peak_assisted_min_consecutive
            )
            trigger_path = "rms" if used_rms_path else "peak_assisted"
            if self._consecutive_hits >= required_hits:
                hits = self._consecutive_hits
                preserved = tuple(self._preroll)
                self.reset()
                logger.info(
                    "Barge-in triggered: playback_active=%s, state=%s, path=%s, mic_rms=%.1f, peak=%d, "
                    "noise_est=%.1f, playback_rms=%.1f, threshold=%.1f, peak_floor=%.1f, min_assisted_rms=%.1f, "
                    "consecutive=%d/%d, class=%s, decision=trigger, reason=sustained speech exceeded active threshold, "
                    "preserved_chunks=%d",
                    playback_active,
                    playback_state,
                    trigger_path,
                    mic_rms,
                    peak,
                    self._background_noise_rms,
                    playback_rms,
                    dynamic_floor,
                    peak_floor,
                    min_assisted_rms,
                    hits,
                    required_hits,
                    classification,
                    len(preserved),
                )
                return True, preserved

            logger.debug(
                "Playback monitor: playback_active=%s, state=%s, mic_rms=%.1f, peak=%d, "
                "noise_est=%.1f, playback_rms=%.1f, threshold=%.1f, consecutive=%d/%d, "
                "class=%s, decision=reject, reason=awaiting consecutive confirmation",
                playback_active,
                playback_state,
                mic_rms,
                peak,
                self._background_noise_rms,
                playback_rms,
                dynamic_floor,
                self._consecutive_hits,
                required_hits,
                classification,
            )
            return False, ()

        had_candidate = self._consecutive_hits > 0
        self._consecutive_hits = 0
        self._consecutive_rms_hits = 0
        reason = self._rejection_reason(
            had_candidate=had_candidate, playback_rms=playback_rms
        )
        if had_candidate or self._eval_count == 1 or self._eval_count % 10 == 0:
            logger.debug(
                "Playback monitor: playback_active=%s, state=%s, mic_rms=%.1f, peak=%d, "
                "noise_est=%.1f, playback_rms=%.1f, threshold=%.1f, consecutive=%d/%d, "
                "class=%s, decision=reject, reason=%s",
                playback_active,
                playback_state,
                mic_rms,
                peak,
                self._background_noise_rms,
                playback_rms,
                dynamic_floor,
                self._consecutive_hits,
                self.min_consecutive_chunks,
                classification,
                reason,
            )
        else:
            logger.debug(
                "Playback monitor: playback_active=%s, state=%s, mic_rms=%.1f, peak=%d, "
                "noise_est=%.1f, playback_rms=%.1f, threshold=%.1f, consecutive=0/%d, "
                "class=%s, decision=reject, reason=%s",
                playback_active,
                playback_state,
                mic_rms,
                peak,
                self._background_noise_rms,
                playback_rms,
                dynamic_floor,
                self.min_consecutive_chunks,
                classification,
                reason,
            )

        return False, ()
