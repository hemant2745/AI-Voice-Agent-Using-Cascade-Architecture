"""Audio capture, VAD, PCM processing, and speaker playback package."""

from audio.audio_utils import (
    AudioValidationError,
    calculate_chunk_duration_ms,
    calculate_expected_bytes,
    calculate_expected_samples,
    calculate_pcm_rms,
    format_volume_meter,
    is_pcm_silent,
    pcm_to_base64,
    resample_pcm_int16,
    to_int16_pcm,
    validate_audio_config,
    validate_pcm_chunk,
)
from audio.microphone import (
    AudioDeviceInfo,
    MicrophoneDeviceNotFoundError,
    MicrophoneError,
    MicrophoneInput,
    MicrophoneStreamError,
    format_input_devices,
    get_windows_mic_mute_state,
    list_input_devices,
)
from audio.speaker import PlaybackResult, SpeakerPlaybackError, SpeakerPlayer
from audio.vad import BargeInDetector, VADDecision, VoiceActivityDetector

__all__ = [
    "AudioDeviceInfo",
    "AudioValidationError",
    "BargeInDetector",
    "MicrophoneDeviceNotFoundError",
    "MicrophoneError",
    "MicrophoneInput",
    "MicrophoneStreamError",
    "PlaybackResult",
    "SpeakerPlaybackError",
    "SpeakerPlayer",
    "VADDecision",
    "VoiceActivityDetector",
    "calculate_chunk_duration_ms",
    "calculate_expected_bytes",
    "calculate_expected_samples",
    "calculate_pcm_rms",
    "format_input_devices",
    "format_volume_meter",
    "get_windows_mic_mute_state",
    "is_pcm_silent",
    "list_input_devices",
    "pcm_to_base64",
    "resample_pcm_int16",
    "to_int16_pcm",
    "validate_audio_config",
    "validate_pcm_chunk",
]
