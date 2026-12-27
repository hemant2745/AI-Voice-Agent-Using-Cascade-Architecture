"""Headless Linux compatibility check: audio modules import cleanly without PortAudio."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_headless_audio_modules_import_without_portaudio() -> None:
    code = """
import sys
sys.modules["sounddevice"] = None
import audio.microphone as mic
import audio.speaker as spk
assert mic.sd is None
assert spk.sd is None
try:
    mic.list_input_devices()
except mic.MicrophoneError as exc:
    assert "PortAudio" in str(exc)
else:
    raise AssertionError("Expected MicrophoneError when PortAudio is absent")

player = spk.SpeakerPlayer()
try:
    player._resolve_output_config(16000, 1)
except spk.SpeakerPlaybackError as exc:
    assert "PortAudio" in str(exc)
else:
    raise AssertionError("Expected SpeakerPlaybackError when PortAudio is absent")
print("HEADLESS_AUDIO_IMPORT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "HEADLESS_AUDIO_IMPORT_OK" in proc.stdout
