"""Unit tests for MicrophoneInput using mocked sounddevice interfaces."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import sounddevice as sd

from audio.microphone import (
    MicrophoneDeviceNotFoundError,
    MicrophoneError,
    MicrophoneInput,
    list_input_devices,
)


def _fake_devices() -> list[dict[str, Any]]:
    return [
        {
            "name": "Headset Mic",
            "max_input_channels": 1,
            "default_samplerate": 16000.0,
        },
        {
            "name": "System Speakers",
            "max_input_channels": 0,
            "default_samplerate": 48000.0,
        },
        {
            "name": "USB Studio Mic",
            "max_input_channels": 2,
            "default_samplerate": 48000.0,
        },
    ]


def test_device_selection_default_and_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolves system default input device and explicit device index cleanly."""
    monkeypatch.setattr(sd, "query_devices", _fake_devices)
    monkeypatch.setattr(sd, "default", SimpleNamespace(device=(0, 1)))
    monkeypatch.setattr(sd, "check_input_settings", lambda **kwargs: None)

    devices = list_input_devices()
    assert len(devices) == 2
    assert devices[0].is_default is True

    default_mic = MicrophoneInput()
    selected = default_mic.resolve_device()
    assert selected.index == 0
    assert selected.name == "Headset Mic"

    explicit_mic = MicrophoneInput(device_index=2)
    explicit_selected = explicit_mic.resolve_device()
    assert explicit_selected.index == 2
    assert explicit_selected.name == "USB Studio Mic"


def test_invalid_device_index_and_no_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid device index or zero available inputs raise MicrophoneDeviceNotFoundError."""
    monkeypatch.setattr(sd, "query_devices", _fake_devices)
    monkeypatch.setattr(sd, "default", SimpleNamespace(device=(0, 1)))

    bad_mic = MicrophoneInput(device_index=99)
    with pytest.raises(MicrophoneDeviceNotFoundError, match="AUDIO_DEVICE_INDEX=99"):
        bad_mic.resolve_device()

    monkeypatch.setattr(sd, "query_devices", lambda: [])
    no_mic = MicrophoneInput()
    with pytest.raises(MicrophoneDeviceNotFoundError, match="No microphone detected"):
        no_mic.resolve_device()


def test_sample_rate_fallback_enables_resampling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Falls back to device default rate when 16 kHz is rejected by hardware."""
    monkeypatch.setattr(sd, "query_devices", _fake_devices)
    monkeypatch.setattr(sd, "default", SimpleNamespace(device=(2, 1)))

    def fake_check_input_settings(**kwargs: Any) -> None:
        if kwargs["samplerate"] == 16000:
            raise sd.PortAudioError("Invalid sample rate")

    monkeypatch.setattr(sd, "check_input_settings", fake_check_input_settings)

    mic = MicrophoneInput(device_index=2)
    mic.resolve_device()
    assert mic.capture_sample_rate == 48000
    assert mic.needs_resampling is True


def test_channel_fallback_uses_native_channels_when_mono_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Falls back to device native channel count when mono is rejected by hardware."""
    monkeypatch.setattr(sd, "query_devices", _fake_devices)
    monkeypatch.setattr(sd, "default", SimpleNamespace(device=(0, 1)))

    def fake_check_input_settings(**kwargs: Any) -> None:
        if kwargs["channels"] == 1:
            raise sd.PortAudioError("Invalid number of channels")

    monkeypatch.setattr(sd, "check_input_settings", fake_check_input_settings)

    mic = MicrophoneInput(device_index=2)
    mic.resolve_device()
    assert mic.capture_channels == 2
    assert mic.capture_sample_rate == 16000


def test_cli_device_flag_passes_selected_device_and_rejects_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--device CLI argument passes explicit device_index and rejects negative IDs."""
    import main as app_main
    from config.settings import Settings

    assert app_main.run(["--device", "-1"]) == 1
    assert "Device ID must be >= 0" in capsys.readouterr().out

    captured_device_indices: list[int | None] = []

    async def fake_run_realtime_stt(
        _settings: Settings, _logger: Any, *, device_index: int | None = None
    ) -> int:
        captured_device_indices.append(device_index)
        return 0

    monkeypatch.setattr(
        app_main,
        "load_settings",
        lambda **_kwargs: Settings(
            sarvam_api_key="test-key",
            gemini_api_key="test-gemini-key",
            gemini_model="gemini-4-hydrogen",
            audio_device_index=5,
            log_dir=tmp_path,
        ),
    )
    monkeypatch.setattr(app_main, "run_realtime_stt", fake_run_realtime_stt)

    assert app_main.run(["--device", "19"]) == 0
    assert app_main.run([]) == 0
    assert captured_device_indices == [19, None]


def test_bounded_queue_overflow_and_callback_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Callback pushes PCM bytes safely, drops oldest on full queue, and tracks errors."""
    monkeypatch.setattr(sd, "query_devices", _fake_devices)
    monkeypatch.setattr(sd, "default", SimpleNamespace(device=(0, 1)))
    monkeypatch.setattr(sd, "check_input_settings", lambda **kwargs: None)

    class FakeStream:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.active = True
            self.stopped = False
            self.closed = False

        def start(self) -> None:
            self.active = True

        def stop(self) -> None:
            self.stopped = True
            self.active = False

        def close(self) -> None:
            self.closed = True

    created_streams: list[FakeStream] = []

    def make_stream(**kwargs: Any) -> FakeStream:
        stream = FakeStream(**kwargs)
        created_streams.append(stream)
        return stream

    monkeypatch.setattr(sd, "InputStream", make_stream)

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        mic = MicrophoneInput(max_queue_size=2)
        queue = mic.start(loop)
        assert len(created_streams) == 1
        assert mic.is_active is True

        # Push 3 chunks into max_queue_size=2 queue; oldest chunk must be dropped.
        for val in (1, 2, 3):
            samples = np.full((1600, 1), val, dtype=np.int16)
            status = SimpleNamespace(input_overflow=(val == 2))
            mic._audio_callback(samples, 1600, None, status)  # noqa: SLF001

        await asyncio.sleep(0.02)

        assert mic.overflow_count == 1
        assert mic.dropped_chunk_count == 1
        assert mic.callback_count == 3
        assert mic.frames_captured == 4800
        assert mic.chunks_produced == 3
        assert mic.last_peak == 3

        chunk_a = queue.get_nowait()
        chunk_b = queue.get_nowait()
        assert chunk_a is not None and chunk_b is not None
        assert np.frombuffer(chunk_a, dtype="<i2")[0] == 2
        assert np.frombuffer(chunk_b, dtype="<i2")[0] == 3

        # Non-overflow status flags record stream error cleanly.
        mic._audio_callback(  # noqa: SLF001
            np.zeros((1600, 1), dtype=np.int16),
            1600,
            None,
            SimpleNamespace(input_overflow=False),
        )
        assert mic.stream_error is not None

        mic.close()
        await asyncio.sleep(0.02)
        assert created_streams[0].stopped is True
        assert created_streams[0].closed is True
        assert queue.get_nowait() is None

    asyncio.run(exercise())


def test_start_raises_clear_error_on_permission_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PortAudio permission errors during stream start raise MicrophoneError."""
    monkeypatch.setattr(sd, "query_devices", _fake_devices)
    monkeypatch.setattr(sd, "default", SimpleNamespace(device=(0, 1)))
    monkeypatch.setattr(sd, "check_input_settings", lambda **kwargs: None)
    monkeypatch.setattr(
        sd,
        "InputStream",
        lambda **kwargs: (_ for _ in ()).throw(sd.PortAudioError("Permission denied")),
    )

    async def run_failing_start() -> None:
        mic = MicrophoneInput()
        with pytest.raises(MicrophoneError, match="permission denied"):
            mic.start(asyncio.get_running_loop())

    asyncio.run(run_failing_start())
