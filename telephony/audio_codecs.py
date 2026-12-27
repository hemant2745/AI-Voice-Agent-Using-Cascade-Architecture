"""Pure NumPy telephony audio codec, resampling, header stripping, and frame slicing helpers."""

from __future__ import annotations

import io
import wave
from typing import Any

import numpy as np

from audio.audio_utils import calculate_pcm_rms, resample_pcm_int16

_MULAW_BIAS = 0x84
_MULAW_CLIP = 32635


def _build_ulaw_decode_table() -> np.ndarray:
    table = np.zeros(256, dtype=np.int16)
    for byte_val in range(256):
        mulaw = (~byte_val) & 0xFF
        sign = mulaw & 0x80
        exponent = (mulaw >> 4) & 0x07
        mantissa = mulaw & 0x0F
        sample = ((mantissa << 3) + _MULAW_BIAS) << exponent
        sample -= _MULAW_BIAS
        table[byte_val] = -sample if sign else sample
    return table


def _build_alaw_decode_table() -> np.ndarray:
    table = np.zeros(256, dtype=np.int16)
    for byte_val in range(256):
        a_val = byte_val ^ 0x55
        t = (a_val & 0x0F) << 4
        seg = (a_val & 0x70) >> 4
        if seg == 0:
            t += 8
        elif seg == 1:
            t += 0x108
        else:
            t += 0x108
            t <<= seg - 1
        table[byte_val] = t if (a_val & 0x80) else -t
    return table


_ULAW_DECODE_LUT = _build_ulaw_decode_table()
_ALAW_DECODE_LUT = _build_alaw_decode_table()


def ulaw_decode(mulaw_bytes: bytes) -> np.ndarray:
    """Decode ITU-T G.711 mu-law (PCMU) bytes to 1D `int16` mono samples."""
    if not mulaw_bytes:
        return np.zeros(0, dtype=np.int16)
    indices = np.frombuffer(mulaw_bytes, dtype=np.uint8)
    return _ULAW_DECODE_LUT[indices]


def ulaw_encode(samples: np.ndarray) -> bytes:
    """Encode 1D `int16` mono samples to ITU-T G.711 mu-law (PCMU) bytes."""
    arr = np.asarray(samples, dtype=np.int16).reshape(-1)
    if arr.size == 0:
        return b""

    # Work in int32 to avoid int16 overflow on -32768
    pcm = arr.astype(np.int32)
    sign = np.where(pcm < 0, 0x80, 0x00)
    magnitude = np.abs(pcm)
    magnitude = np.minimum(magnitude, _MULAW_CLIP) + _MULAW_BIAS

    exponent = np.zeros(arr.size, dtype=np.int32)
    for exp_idx in range(7, 0, -1):
        mask = (magnitude >= (1 << (exp_idx + 7))) & (exponent == 0)
        exponent = np.where(mask, exp_idx, exponent)

    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    encoded = (~(sign | (exponent << 4) | mantissa)) & 0xFF
    return encoded.astype(np.uint8).tobytes()


def alaw_decode(alaw_bytes: bytes) -> np.ndarray:
    """Decode ITU-T G.711 A-law (PCMA) bytes to 1D `int16` mono samples."""
    if not alaw_bytes:
        return np.zeros(0, dtype=np.int16)
    indices = np.frombuffer(alaw_bytes, dtype=np.uint8)
    return _ALAW_DECODE_LUT[indices]


def strip_wav_header_if_present(raw_bytes: bytes) -> tuple[bytes, int | None]:
    """Strip RIFF/WAVE headers if present and return `(raw_pcm_bytes, sample_rate_hz)`."""
    if not raw_bytes:
        return b"", None
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                rate = wf.getframerate()
                ch = wf.getnchannels()
                pcm = wf.readframes(wf.getnframes())
                if ch > 1:
                    arr = np.frombuffer(pcm, dtype="<i2").reshape(-1, ch)
                    mono = np.round(np.mean(arr.astype(np.float64), axis=1)).astype(np.int16)
                    return np.ascontiguousarray(mono, dtype="<i2").tobytes(), rate
                return pcm, rate
        except Exception:  # noqa: BLE001
            # Fallback scan for 'data' subchunk if header lengths are non-standard streaming values
            idx = raw_bytes.find(b"data")
            if idx != -1 and idx + 8 <= len(raw_bytes):
                return raw_bytes[idx + 8 :], None
    return raw_bytes, None


def pcm16_bytes_to_int16(raw_bytes: bytes, *, endianness: str = "little") -> np.ndarray:
    """Decode signed 16-bit PCM bytes cleanly in requested byte order (`little` or `big`)."""
    if not raw_bytes:
        return np.zeros(0, dtype=np.int16)
    aligned = len(raw_bytes) - (len(raw_bytes) % 2)
    if aligned == 0:
        return np.zeros(0, dtype=np.int16)
    dtype_str = "<i2" if endianness == "little" else ">i2"
    arr = np.frombuffer(raw_bytes[:aligned], dtype=dtype_str)
    return np.ascontiguousarray(arr, dtype=np.int16)


def int16_to_pcm16_bytes(samples: np.ndarray, *, endianness: str = "little") -> bytes:
    """Encode 1D `int16` array into little- or big-endian raw PCM16 bytes."""
    arr = np.asarray(samples, dtype=np.int16).reshape(-1)
    if arr.size == 0:
        return b""
    dtype_str = "<i2" if endianness == "little" else ">i2"
    return np.ascontiguousarray(arr, dtype=dtype_str).tobytes()


def convert_inbound_vobiz_audio(
    payload_bytes: bytes,
    *,
    content_type: str = "audio/x-l16",
    input_sample_rate: int | None = None,
    target_sample_rate: int = 16000,
    input_endianness: str = "little",
) -> bytes:
    """Convert incoming Vobiz caller audio frames into 16 kHz mono int16 LE PCM bytes."""
    if not payload_bytes:
        return b""

    raw_body, wav_rate = strip_wav_header_if_present(payload_bytes)
    lower_ct = (content_type or "audio/x-l16").lower()

    if "mulaw" in lower_ct or "pcmu" in lower_ct:
        samples = ulaw_decode(raw_body)
        default_rate = 8000
    elif "alaw" in lower_ct or "pcma" in lower_ct:
        samples = alaw_decode(raw_body)
        default_rate = 8000
    else:
        samples = pcm16_bytes_to_int16(raw_body, endianness=input_endianness)
        default_rate = 16000

    effective_rate = (
        wav_rate
        if wav_rate is not None
        else (int(input_sample_rate) if input_sample_rate and input_sample_rate > 0 else default_rate)
    )

    if samples.size == 0:
        return b""
    if effective_rate != target_sample_rate:
        samples = resample_pcm_int16(
            samples, orig_rate=effective_rate, target_rate=target_sample_rate
        )
    return int16_to_pcm16_bytes(samples, endianness="little")


def normalize_output_samples(
    samples: Any,
    *,
    source_sample_rate: int,
    channels: int = 1,
    endianness: str = "little",
) -> np.ndarray:
    """Convert TTS array or raw/WAV bytes to 1D `int16` mono samples."""
    effective_rate = int(source_sample_rate)
    if isinstance(samples, (bytes, bytearray)):
        pcm_bytes, wav_rate = strip_wav_header_if_present(bytes(samples))
        if wav_rate is not None:
            effective_rate = wav_rate
        arr = pcm16_bytes_to_int16(pcm_bytes, endianness=endianness)
    else:
        raw_arr = np.asarray(samples)
        if raw_arr.ndim == 0 or raw_arr.size == 0:
            return np.zeros(0, dtype=np.int16)
        if raw_arr.ndim == 2 and raw_arr.shape[1] > 1:
            raw_arr = np.round(np.mean(raw_arr.astype(np.float64), axis=1))
        elif raw_arr.ndim == 2:
            raw_arr = raw_arr[:, 0]
        elif channels > 1 and raw_arr.size % channels == 0:
            raw_arr = np.round(
                np.mean(raw_arr.reshape(-1, channels).astype(np.float64), axis=1)
            )
        if np.issubdtype(raw_arr.dtype, np.floating):
            arr = np.round(np.clip(raw_arr, -1.0, 1.0) * 32767.0).astype(np.int16)
        else:
            arr = np.clip(raw_arr, -32768, 32767).astype(np.int16)
    del effective_rate
    return arr


def prepare_outbound_vobiz_frames(
    samples: Any,
    *,
    source_sample_rate: int = 22050,
    channels: int = 1,
    target_content_type: str = "audio/x-l16",
    target_sample_rate: int = 16000,
    frame_duration_ms: int = 20,
    output_endianness: str = "little",
    pad_final_frame: bool = False,
) -> list[bytes]:
    """Resample TTS output, strip any headers, encode, and slice into fixed-duration frames."""
    arr = normalize_output_samples(
        samples,
        source_sample_rate=source_sample_rate,
        channels=channels,
        endianness=output_endianness,
    )
    if arr.size == 0:
        return []

    if source_sample_rate != target_sample_rate:
        arr = resample_pcm_int16(
            arr, orig_rate=source_sample_rate, target_rate=target_sample_rate
        )

    lower_ct = (target_content_type or "audio/x-l16").lower()
    if "mulaw" in lower_ct or "pcmu" in lower_ct:
        raw_encoded = ulaw_encode(arr)
        bytes_per_sample = 1
    else:
        raw_encoded = int16_to_pcm16_bytes(arr, endianness=output_endianness)
        bytes_per_sample = 2

    samples_per_frame = max(1, (target_sample_rate * max(10, int(frame_duration_ms))) // 1000)
    frame_byte_size = samples_per_frame * bytes_per_sample

    frames: list[bytes] = []
    for offset in range(0, len(raw_encoded), frame_byte_size):
        chunk = raw_encoded[offset : offset + frame_byte_size]
        if not chunk:
            continue
        if pad_final_frame and len(chunk) < frame_byte_size:
            pad_byte = b"\xff" if bytes_per_sample == 1 else b"\x00"
            chunk = chunk + (pad_byte * (frame_byte_size - len(chunk)))
        frames.append(chunk)
    return frames


def compute_vobiz_frame_rms(
    frame_bytes: bytes,
    *,
    content_type: str = "audio/x-l16",
    endianness: str = "little",
) -> float:
    """Return PCM RMS amplitude for active playback echo-reference telemetry."""
    if not frame_bytes:
        return 0.0
    lower_ct = (content_type or "audio/x-l16").lower()
    if "mulaw" in lower_ct or "pcmu" in lower_ct:
        decoded = ulaw_decode(frame_bytes)
        if decoded.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(decoded.astype(np.float64) ** 2)))
    if endianness == "little" and len(frame_bytes) % 2 == 0:
        rms, _ = calculate_pcm_rms(frame_bytes)
        return rms
    decoded = pcm16_bytes_to_int16(frame_bytes, endianness=endianness)
    if decoded.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(decoded.astype(np.float64) ** 2)))
