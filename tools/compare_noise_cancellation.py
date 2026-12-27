"""A/B microphone listening utility comparing original vs noise-cancelled 16 kHz WAVs."""

from __future__ import annotations

import argparse
import asyncio
import sys
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from audio.audio_utils import calculate_pcm_rms, resample_pcm_int16, to_int16_pcm
from audio.microphone import MicrophoneInput
from audio.speaker import SpeakerPlayer
from audio_processing import (
    NoiseCancellationConfig,
    NoiseCancellationStats,
    RealtimeNoiseCanceller,
)
from config.settings import load_settings


def _write_wav_16k_mono(path: Path, pcm_bytes: bytes, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def _read_wav_as_16k_mono_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        raw_frames = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        samples = np.frombuffer(raw_frames, dtype="<i2")
    elif sampwidth == 4:
        samples = np.frombuffer(raw_frames, dtype="<i4")
    else:
        raise ValueError(
            f"Unsupported WAV sample width ({sampwidth * 8}-bit) in '{path}'. Expected 16-bit or 32-bit PCM."
        )

    if channels > 1:
        samples = samples.reshape(-1, channels)

    pcm_16k = to_int16_pcm(
        samples,
        orig_sample_rate=framerate,
        target_sample_rate=16000,
    )
    if framerate != 16000:
        arr = np.frombuffer(pcm_16k, dtype="<i2")
        pcm_16k = np.ascontiguousarray(arr, dtype="<i2").tobytes()
    return pcm_16k


def process_pcm_for_ab_comparison(
    raw_pcm_bytes: bytes,
    *,
    strength: str = "balanced",
    backend: str = "webrtc",
    chunk_ms: int = 100,
    sample_rate: int = 16000,
) -> tuple[bytes, bytes, NoiseCancellationStats]:
    """Run identical PCM bytes through `RealtimeNoiseCanceller`, preserving exact sample count."""
    canceller = RealtimeNoiseCanceller(
        NoiseCancellationConfig(
            enabled=True,
            backend=backend,
            strength=strength,
            sample_rate=sample_rate,
            channels=1,
            fail_open=False,
        )
    )
    try:
        chunk_bytes = (sample_rate * chunk_ms // 1000) * 2
        denoised_parts: list[bytes] = []
        for offset in range(0, len(raw_pcm_bytes), chunk_bytes):
            chunk = raw_pcm_bytes[offset : offset + chunk_bytes]
            out = canceller.process_pcm_chunk(chunk)
            if out:
                denoised_parts.append(out)
        tail = canceller.flush()
        if tail:
            denoised_parts.append(tail)
        denoised_pcm = b"".join(denoised_parts)
        stats = canceller.stats
    finally:
        canceller.close()
    return raw_pcm_bytes, denoised_pcm, stats


async def _record_live_pcm(
    *,
    duration_seconds: float,
    device_index: int | None,
    chunk_duration_ms: int = 100,
    queue_size: int = 100,
) -> tuple[bytes, str]:
    loop = asyncio.get_running_loop()
    mic = MicrophoneInput(
        sample_rate=16000,
        channels=1,
        chunk_duration_ms=chunk_duration_ms,
        device_index=device_index,
        max_queue_size=queue_size,
    )
    dev = mic.resolve_device()
    chunks: list[bytes] = []
    target_bytes = int(round(duration_seconds * 16000)) * 2
    collected_bytes = 0
    q = mic.start(loop)
    try:
        while collected_bytes < target_bytes:
            chunk = await asyncio.wait_for(q.get(), timeout=2.0)
            if chunk is None:
                break
            chunks.append(chunk)
            collected_bytes += len(chunk)
    finally:
        mic.close()
    combined = b"".join(chunks)[:target_bytes]
    # Keep 2-byte sample alignment.
    aligned_len = (len(combined) // 2) * 2
    return combined[:aligned_len], dev.name


def compare_wav_files_ab(
    raw_pcm: bytes,
    *,
    out_dir: Path,
    strength: str = "balanced",
    backend: str = "webrtc",
) -> tuple[Path, Path, NoiseCancellationStats]:
    """Write synchronized A (original) and B (denoised) 16 kHz mono WAVs to `out_dir`."""
    orig_pcm, denoised_pcm, stats = process_pcm_for_ab_comparison(
        raw_pcm,
        strength=strength,
        backend=backend,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_path = out_dir / "A_original_mic.wav"
    denoised_path = out_dir / "B_noise_cancelled.wav"
    _write_wav_16k_mono(orig_path, orig_pcm)
    _write_wav_16k_mono(denoised_path, denoised_pcm)
    return orig_path, denoised_path, stats


async def _play_ab_pair(orig_pcm: bytes, denoised_pcm: bytes) -> None:
    speaker = SpeakerPlayer()
    orig_arr = np.frombuffer(orig_pcm, dtype="<i2")
    den_arr = np.frombuffer(denoised_pcm, dtype="<i2")
    print("\nPlaying [A] Original microphone recording...")
    await speaker.play(orig_arr, 16000, 1, turn_id=1)
    await asyncio.sleep(0.5)
    print("Playing [B] Noise-cancelled recording...")
    await speaker.play(den_arr, 16000, 1, turn_id=2)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Record or load a 16 kHz microphone clip and generate synchronized "
            "Original (A) vs Noise-Cancelled (B) WAV files for human listening validation."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional existing WAV file to process instead of recording live microphone audio.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Live recording duration in seconds (default: 10.0 s).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Optional PortAudio microphone device index.",
    )
    parser.add_argument(
        "--strength",
        type=str,
        default=None,
        help="Noise cancellation strength preset (minimal, gentle, balanced, aggressive).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("call_outputs/nc_ab_comparison"),
        help="Directory where A_original_mic.wav and B_noise_cancelled.wav will be saved.",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Play Recording A and Recording B back-to-back after generating them.",
    )
    args = parser.parse_args(argv)

    settings = load_settings(require_api_keys=False, require_gemini=False)
    strength = args.strength or settings.audio_noise_cancellation_strength
    backend = settings.audio_noise_cancellation_backend

    if args.input is not None:
        raw_pcm = _read_wav_as_16k_mono_pcm(args.input)
        source_desc = str(args.input)
    else:
        device_idx = args.device if args.device is not None else settings.audio_device_index
        print(
            f"Recording {args.duration:.1f}s live microphone clip "
            "(speak Hindi/Hinglish normally and quietly, with background fan/typing noise)..."
        )
        raw_pcm, dev_name = asyncio.run(
            _record_live_pcm(
                duration_seconds=max(1.0, float(args.duration)),
                device_index=device_idx,
            )
        )
        source_desc = f"Live Mic ({dev_name})"

    if not raw_pcm:
        print("Error: Captured audio buffer is empty.", file=sys.stderr)
        return 1

    orig_path, denoised_path, stats = compare_wav_files_ab(
        raw_pcm,
        out_dir=args.out_dir,
        strength=strength,
        backend=backend,
    )
    denoised_pcm = _read_wav_as_16k_mono_pcm(denoised_path)

    orig_rms, orig_peak = calculate_pcm_rms(raw_pcm)
    den_rms, den_peak = calculate_pcm_rms(denoised_pcm)
    print("\n====================================================")
    print("  NOISE CANCELLATION A/B LISTENING COMPARISON")
    print("====================================================")
    print(f"Source            : {source_desc}")
    print(f"Backend / Strength: {stats.active_backend} / {stats.strength}")
    print(f"Duration          : {len(raw_pcm) / (16000 * 2):.2f} s ({len(raw_pcm) // 2} samples)")
    print(f"Sync Check        : exact_match={len(raw_pcm) == len(denoised_pcm)}")
    print(f"Original (A)      : {orig_path} (rms={orig_rms:.1f}, peak={orig_peak})")
    print(f"Denoised (B)      : {denoised_path} (rms={den_rms:.1f}, peak={den_peak})")
    print(
        f"Latency           : mean={stats.mean_process_ms:.3f} ms, "
        f"p50={stats.p50_process_ms:.3f} ms, p95={stats.p95_process_ms:.3f} ms, "
        f"max={stats.max_process_ms:.3f} ms (per 100 ms chunk)"
    )
    print(f"Clipping Events   : {stats.clipping_events}")

    if args.play:
        asyncio.run(_play_ab_pair(raw_pcm, denoised_pcm))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
