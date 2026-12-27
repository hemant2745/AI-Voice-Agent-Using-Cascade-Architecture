"""Centralized configuration loading and validation."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = BASE_DIR / ".env"
DEFAULT_LOG_DIR = BASE_DIR / "logs"

VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
VALID_STT_MODES = frozenset({"transcribe", "translate", "verbatim", "translit", "codemix"})
VALID_STT_STREAM_TYPES = frozenset({"fast", "balanced", "simulated"})
VALID_STT_ENDPOINTING = frozenset({"vad", "manual"})
VALID_GEMINI_THINKING_LEVELS = frozenset(
    {"minimal", "low", "medium", "high", "xhigh", "default"}
)
SUPPORTED_SARVAM_SAMPLE_RATES = frozenset({8000, 16000})
VALID_TTS_LANGUAGES = frozenset(
    {
        "auto",
        "bn-IN",
        "en-IN",
        "gu-IN",
        "hi-IN",
        "kn-IN",
        "ml-IN",
        "mr-IN",
        "od-IN",
        "pa-IN",
        "ta-IN",
        "te-IN",
    }
)
VALID_TTS_CODECS = frozenset({"wav", "linear16"})
LEGACY_V3_SPEAKER_NAMES = frozenset(
    {
        "shubh",
        "priya",
        "aditya",
        "ritu",
        "neha",
        "rahul",
        "pooja",
        "rohan",
        "simran",
        "kavya",
        "amit",
        "dev",
        "ishita",
        "shreya",
        "ratan",
        "varun",
        "manan",
        "sumit",
        "roopa",
        "kabir",
        "aayan",
        "ashutosh",
        "advait",
        "anand",
        "tanya",
        "tarun",
        "sunny",
        "mani",
        "gokul",
        "vijay",
        "shruti",
        "suhani",
        "mohit",
        "kavitha",
        "rehan",
        "soham",
        "rupali",
    }
)

DEFAULT_PROJECT_NAME = "College Vidya AI Voice Agent"
DEFAULT_AGENT_NAME = "Sara"
DEFAULT_LOG_LEVEL = "INFO"

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_TIMEOUT_SECONDS = 45.0
DEFAULT_GEMINI_FIRST_TOKEN_TIMEOUT_SECONDS = 6.0
DEFAULT_GEMINI_MAX_HISTORY_TURNS = 10
DEFAULT_GEMINI_THINKING_LEVEL = "minimal"
DEFAULT_SARA_SYSTEM_PROMPT_PATH = BASE_DIR / "prompts" / "sara_system_prompt.txt"

DEFAULT_PRIMARY_LLM_PROVIDER = "gemini"
DEFAULT_PRIMARY_LLM_RETRY_LIMIT = 1
DEFAULT_FALLBACK_LLM_ENABLED = False
DEFAULT_FALLBACK_LLM_PROVIDER = ""
DEFAULT_FALLBACK_LLM_MODEL = ""
DEFAULT_FALLBACK_LLM_TIMEOUT_SECONDS = 30.0
DEFAULT_FALLBACK_LLM_RETRY_LIMIT = 1

DEFAULT_SARVAM_STT_MODEL = "saaras:v4"
DEFAULT_SARVAM_STT_LANGUAGE = "auto"
DEFAULT_SARVAM_STT_MODE = "codemix"
DEFAULT_SARVAM_STT_STREAM_TYPE = "fast"
DEFAULT_SARVAM_STT_ENDPOINTING = "vad"
DEFAULT_STT_POST_SPEECH_TAIL_MS = 850

DEFAULT_SARVAM_TTS_MODEL = "bulbul:v4-flash"
DEFAULT_SARVAM_TTS_SPEAKER = "aparna_hi_customer"
DEFAULT_SARVAM_TTS_TIMEOUT_SECONDS = 30.0
DEFAULT_SARVAM_TTS_LANGUAGE_MODE = "auto"
DEFAULT_SARVAM_TTS_OUTPUT_CODEC = "wav"
DEFAULT_SARVAM_TTS_PACE = 1.0
DEFAULT_SARVAM_TTS_PITCH = 0.0
DEFAULT_SARVAM_TTS_LOUDNESS = 1.0
DEFAULT_SARVAM_TTS_TEMPERATURE = 0.6
DEFAULT_TTS_POST_PLAYBACK_DELAY_SECONDS = 0.15
DEFAULT_STREAMING_BACKCHANNEL_ENABLED = False
DEFAULT_STREAMING_BACKCHANNEL_DELAY_SECONDS = 1.35

DEFAULT_AUDIO_SAMPLE_RATE = 16000
DEFAULT_AUDIO_CHANNELS = 1
DEFAULT_AUDIO_CHUNK_DURATION_MS = 100
DEFAULT_AUDIO_QUEUE_SIZE = 50

DEFAULT_AUDIO_NOISE_CANCELLATION_ENABLED = True
DEFAULT_AUDIO_NOISE_CANCELLATION_BACKEND = "webrtc"
DEFAULT_AUDIO_NOISE_CANCELLATION_STRENGTH = "balanced"
DEFAULT_AUDIO_NOISE_CANCELLATION_FAIL_OPEN = True
DEFAULT_AUDIO_NOISE_CANCELLATION_DEBUG = False
VALID_AUDIO_NOISE_CANCELLATION_BACKENDS = frozenset({"webrtc"})
VALID_AUDIO_NOISE_CANCELLATION_STRENGTHS = frozenset(
    {"minimal", "low", "gentle", "moderate", "balanced", "high", "aggressive", "very_high"}
)
_AUDIO_NOISE_CANCELLATION_BACKEND_ALIASES = {
    "webrtc": "webrtc",
    "webrtc_apm": "webrtc",
    "pywebrtc": "webrtc",
    "pywebrtc-audio": "webrtc",
}

DEFAULT_VAD_ENABLED = True
DEFAULT_VAD_RMS_THRESHOLD = 160.0
DEFAULT_VAD_MIN_SPEECH_DURATION_MS = 200
DEFAULT_VAD_SILENCE_DURATION_MS = 600
DEFAULT_VAD_PREROLL_CHUNKS = 3
DEFAULT_VAD_START_HYSTERESIS_RATIO = 1.25
DEFAULT_VAD_BORDERLINE_MIN_CHUNKS = 3
DEFAULT_VAD_ADAPTIVE_NOISE_MULTIPLIER = 1.75
DEFAULT_VAD_POST_PLAYBACK_SETTLE_CHUNKS = 2

DEFAULT_BARGE_IN_ENABLED = True
DEFAULT_BARGE_IN_RMS_THRESHOLD = 800.0
DEFAULT_BARGE_IN_ECHO_RATIO = 1.5
DEFAULT_BARGE_IN_MIN_CONSECUTIVE_CHUNKS = 3
DEFAULT_BARGE_IN_MIN_MEANINGFUL_WORDS = 7
DEFAULT_BARGE_IN_ALLOW_SHORT_STOP_PHRASES = True
DEFAULT_BARGE_IN_ALLOW_SHORT_QUESTIONS = False
DEFAULT_BARGE_IN_SHORT_REPLY_END_WINDOW_SECONDS = 1.5
DEFAULT_BARGE_IN_CANDIDATE_SILENCE_TIMEOUT_MS = 600
DEFAULT_SILENCE_TIMEOUT_SECONDS = 12.0

SUPPORTED_STT_PROVIDERS = frozenset({"sarvam", "gnani"})
SUPPORTED_TTS_PROVIDERS = frozenset({"sarvam", "gnani"})
SUPPORTED_PRIMARY_LLM_PROVIDERS = frozenset(
    {"gemini", "openai", "anthropic", "gnani", "groq", "openai_compatible"}
)
VALID_GNANI_TTS_TRANSPORTS = frozenset({"sse", "ws"})
VALID_GNANI_REASONING_EFFORTS = frozenset({"none", "low", "medium", "high"})

DEFAULT_STT_PROVIDER_ID = "sarvam"
DEFAULT_TTS_PROVIDER_ID = "sarvam"
DEFAULT_GNANI_STT_URL = "wss://api.vachana.ai/stt/v3/stream"
DEFAULT_GNANI_STT_MODEL = "prisma-v3.0"
DEFAULT_GNANI_STT_LANGUAGE = "hi-IN"
DEFAULT_GNANI_LLM_BASE_URL = "https://api.vachana.ai/v1"
DEFAULT_GNANI_LLM_MODEL = "evon-v3.5"
DEFAULT_GNANI_LLM_REASONING_EFFORT = "none"
DEFAULT_GNANI_TTS_TRANSPORT = "sse"
DEFAULT_GNANI_TTS_URL = "wss://api.vachana.ai/api/v1/tts"
DEFAULT_GNANI_TTS_SSE_URL = "https://api.vachana.ai/api/v1/tts/sse"
DEFAULT_GNANI_TTS_REST_URL = "https://api.vachana.ai/api/v1/tts/inference"
DEFAULT_GNANI_TTS_MODEL = "timbre-v3.0"
DEFAULT_GNANI_TTS_VOICE = "Shivani"
DEFAULT_GNANI_TTS_LANGUAGE_MODE = "auto"
DEFAULT_GNANI_TTS_SAMPLE_RATE = 22050
DEFAULT_GNANI_TTS_TIMEOUT_SECONDS = 30.0

STT_DISPLAY_NAMES: dict[str, str] = {
    "sarvam": "Sarvam AI",
    "gnani": "Gnani Prisma",
}
LLM_DISPLAY_NAMES: dict[str, str] = {
    "gemini": "Google Gemini",
    "openai": "OpenAI",
    "anthropic": "Anthropic Claude",
    "gnani": "Gnani Evon",
    "groq": "Groq",
    "openai_compatible": "OpenAI-Compatible",
}
TTS_DISPLAY_NAMES: dict[str, str] = {
    "sarvam": "Sarvam AI - Bulbul v4 Flash",
    "gnani": "Gnani Timbre",
}

STT_PROVIDER = "Sarvam AI"
LLM_PROVIDER = "Google Gemini"
TTS_PROVIDER = "Sarvam AI - Bulbul v4 Flash"


class ConfigurationError(ValueError):
    """Raised when required configuration values are missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Validated application settings loaded from environment variables."""

    sarvam_api_key: str = field(default="", repr=False)
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_timeout_seconds: float = DEFAULT_GEMINI_TIMEOUT_SECONDS
    gemini_first_token_timeout_seconds: float = DEFAULT_GEMINI_FIRST_TOKEN_TIMEOUT_SECONDS
    gemini_max_history_turns: int = DEFAULT_GEMINI_MAX_HISTORY_TURNS
    gemini_thinking_level: str = DEFAULT_GEMINI_THINKING_LEVEL
    agent_prompt_path: Path = DEFAULT_SARA_SYSTEM_PROMPT_PATH
    sara_system_prompt_path: Path = DEFAULT_SARA_SYSTEM_PROMPT_PATH
    project_name: str = DEFAULT_PROJECT_NAME
    agent_id: str = "general"
    agent_name: str = DEFAULT_AGENT_NAME
    agent_runtime_metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    agent_mode_label: str | None = None
    agent_opening_greeting: str | None = None
    agent_fallback_opening_greeting: str | None = None
    agent_context_fields: tuple[str, ...] = ()
    agent_close_on: tuple[str, ...] = ()
    agent_summary_prompt_path: Path | None = None
    agent_summary_schema: str | None = None
    agent_accepts_student_file: bool = False
    agent_role_adapter: str | None = None
    agent_proactive_opening: bool = False
    agent_require_identity_verification: bool = True
    agent_max_output_tokens: int | None = None
    agent_silence_timeout_seconds: float | None = None
    log_level: str = DEFAULT_LOG_LEVEL
    sarvam_stt_model: str = DEFAULT_SARVAM_STT_MODEL
    sarvam_stt_language: str = DEFAULT_SARVAM_STT_LANGUAGE
    sarvam_stt_mode: str = DEFAULT_SARVAM_STT_MODE
    sarvam_stt_stream_type: str = DEFAULT_SARVAM_STT_STREAM_TYPE
    sarvam_stt_endpointing: str = DEFAULT_SARVAM_STT_ENDPOINTING
    sarvam_stt_threshold: float | None = None
    sarvam_stt_silence_duration_ms: int | None = None
    sarvam_stt_min_speech_duration_ms: int | None = None
    stt_post_speech_tail_ms: int = DEFAULT_STT_POST_SPEECH_TAIL_MS
    sarvam_tts_model: str = DEFAULT_SARVAM_TTS_MODEL
    sarvam_tts_speaker: str = DEFAULT_SARVAM_TTS_SPEAKER
    sarvam_tts_timeout_seconds: float = DEFAULT_SARVAM_TTS_TIMEOUT_SECONDS
    sarvam_tts_language_mode: str = DEFAULT_SARVAM_TTS_LANGUAGE_MODE
    sarvam_tts_output_codec: str = DEFAULT_SARVAM_TTS_OUTPUT_CODEC
    sarvam_tts_pace: float = DEFAULT_SARVAM_TTS_PACE
    sarvam_tts_pitch: float = DEFAULT_SARVAM_TTS_PITCH
    sarvam_tts_loudness: float = DEFAULT_SARVAM_TTS_LOUDNESS
    sarvam_tts_temperature: float = DEFAULT_SARVAM_TTS_TEMPERATURE
    tts_post_playback_delay_seconds: float = DEFAULT_TTS_POST_PLAYBACK_DELAY_SECONDS
    streaming_backchannel_enabled: bool = DEFAULT_STREAMING_BACKCHANNEL_ENABLED
    streaming_backchannel_delay_seconds: float = DEFAULT_STREAMING_BACKCHANNEL_DELAY_SECONDS
    audio_sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE
    audio_channels: int = DEFAULT_AUDIO_CHANNELS
    audio_chunk_duration_ms: int = DEFAULT_AUDIO_CHUNK_DURATION_MS
    audio_queue_size: int = DEFAULT_AUDIO_QUEUE_SIZE
    audio_device_index: int | None = None
    audio_noise_cancellation_enabled: bool = DEFAULT_AUDIO_NOISE_CANCELLATION_ENABLED
    audio_noise_cancellation_backend: str = DEFAULT_AUDIO_NOISE_CANCELLATION_BACKEND
    audio_noise_cancellation_strength: str = DEFAULT_AUDIO_NOISE_CANCELLATION_STRENGTH
    audio_noise_cancellation_fail_open: bool = DEFAULT_AUDIO_NOISE_CANCELLATION_FAIL_OPEN
    audio_noise_cancellation_debug: bool = DEFAULT_AUDIO_NOISE_CANCELLATION_DEBUG
    vad_enabled: bool = DEFAULT_VAD_ENABLED
    vad_rms_threshold: float = DEFAULT_VAD_RMS_THRESHOLD
    vad_min_speech_duration_ms: int = DEFAULT_VAD_MIN_SPEECH_DURATION_MS
    vad_silence_duration_ms: int = DEFAULT_VAD_SILENCE_DURATION_MS
    vad_preroll_chunks: int = DEFAULT_VAD_PREROLL_CHUNKS
    vad_start_hysteresis_ratio: float = DEFAULT_VAD_START_HYSTERESIS_RATIO
    vad_borderline_min_chunks: int = DEFAULT_VAD_BORDERLINE_MIN_CHUNKS
    vad_adaptive_noise_multiplier: float = DEFAULT_VAD_ADAPTIVE_NOISE_MULTIPLIER
    vad_post_playback_settle_chunks: int = DEFAULT_VAD_POST_PLAYBACK_SETTLE_CHUNKS
    barge_in_enabled: bool = DEFAULT_BARGE_IN_ENABLED
    barge_in_rms_threshold: float = DEFAULT_BARGE_IN_RMS_THRESHOLD
    barge_in_echo_ratio: float = DEFAULT_BARGE_IN_ECHO_RATIO
    barge_in_min_consecutive_chunks: int = DEFAULT_BARGE_IN_MIN_CONSECUTIVE_CHUNKS
    barge_in_min_meaningful_words: int = DEFAULT_BARGE_IN_MIN_MEANINGFUL_WORDS
    barge_in_allow_short_stop_phrases: bool = DEFAULT_BARGE_IN_ALLOW_SHORT_STOP_PHRASES
    barge_in_allow_short_questions: bool = DEFAULT_BARGE_IN_ALLOW_SHORT_QUESTIONS
    barge_in_short_reply_end_window_seconds: float = (
        DEFAULT_BARGE_IN_SHORT_REPLY_END_WINDOW_SECONDS
    )
    barge_in_candidate_silence_timeout_ms: int = (
        DEFAULT_BARGE_IN_CANDIDATE_SILENCE_TIMEOUT_MS
    )
    barge_in_stop_phrases: tuple[str, ...] = ()
    silence_timeout_seconds: float = DEFAULT_SILENCE_TIMEOUT_SECONDS
    stt_provider: str = STT_PROVIDER
    llm_provider: str = LLM_PROVIDER
    tts_provider: str = TTS_PROVIDER
    primary_llm_provider: str = DEFAULT_PRIMARY_LLM_PROVIDER
    primary_llm_model: str = DEFAULT_GEMINI_MODEL
    primary_llm_timeout_seconds: float = DEFAULT_GEMINI_TIMEOUT_SECONDS
    primary_llm_retry_limit: int = DEFAULT_PRIMARY_LLM_RETRY_LIMIT
    fallback_llm_enabled: bool = DEFAULT_FALLBACK_LLM_ENABLED
    fallback_llm_provider: str = DEFAULT_FALLBACK_LLM_PROVIDER
    fallback_llm_model: str = DEFAULT_FALLBACK_LLM_MODEL
    fallback_llm_timeout_seconds: float = DEFAULT_FALLBACK_LLM_TIMEOUT_SECONDS
    fallback_llm_retry_limit: int = DEFAULT_FALLBACK_LLM_RETRY_LIMIT
    fallback_llm_api_key: str = field(default="", repr=False)
    fallback_llm_base_url: str = ""
    log_dir: Path = DEFAULT_LOG_DIR
    gnani_api_key: str = field(default="", repr=False)
    openai_api_key: str = field(default="", repr=False)
    anthropic_api_key: str = field(default="", repr=False)
    groq_api_key: str = field(default="", repr=False)
    stt_api_key: str = field(default="", repr=False)
    primary_llm_api_key: str = field(default="", repr=False)
    tts_api_key: str = field(default="", repr=False)
    stt_provider_id: str = DEFAULT_STT_PROVIDER_ID
    tts_provider_id: str = DEFAULT_TTS_PROVIDER_ID
    primary_llm_base_url: str = ""
    gnani_stt_url: str = DEFAULT_GNANI_STT_URL
    gnani_stt_model: str = DEFAULT_GNANI_STT_MODEL
    gnani_stt_language: str = DEFAULT_GNANI_STT_LANGUAGE
    gnani_llm_base_url: str = DEFAULT_GNANI_LLM_BASE_URL
    gnani_llm_model: str = DEFAULT_GNANI_LLM_MODEL
    gnani_llm_reasoning_effort: str = DEFAULT_GNANI_LLM_REASONING_EFFORT
    gnani_tts_transport: str = DEFAULT_GNANI_TTS_TRANSPORT
    gnani_tts_url: str = DEFAULT_GNANI_TTS_URL
    gnani_tts_sse_url: str = DEFAULT_GNANI_TTS_SSE_URL
    gnani_tts_rest_url: str = DEFAULT_GNANI_TTS_REST_URL
    gnani_tts_model: str = DEFAULT_GNANI_TTS_MODEL
    gnani_tts_voice: str = DEFAULT_GNANI_TTS_VOICE
    gnani_tts_language_mode: str = DEFAULT_GNANI_TTS_LANGUAGE_MODE
    gnani_tts_sample_rate: int = DEFAULT_GNANI_TTS_SAMPLE_RATE
    gnani_tts_timeout_seconds: float = DEFAULT_GNANI_TTS_TIMEOUT_SECONDS
    summary_llm_provider: str = ""
    summary_llm_model: str = ""
    summary_llm_api_key: str = field(default="", repr=False)
    summary_llm_base_url: str = ""

    def resolved_stt_api_key(self) -> str:
        """Return effective API key for the active STT provider."""
        if self.stt_api_key:
            return self.stt_api_key
        pid = (self.stt_provider_id or DEFAULT_STT_PROVIDER_ID).strip().lower()
        if pid == "gnani":
            return self.gnani_api_key
        return self.sarvam_api_key

    def resolved_tts_api_key(self) -> str:
        """Return effective API key for the active TTS provider."""
        if self.tts_api_key:
            return self.tts_api_key
        pid = (self.tts_provider_id or DEFAULT_TTS_PROVIDER_ID).strip().lower()
        if pid == "gnani":
            return self.gnani_api_key
        return self.sarvam_api_key

    def _key_for_llm_provider(self, provider_id: str, explicit_key: str = "") -> str:
        if explicit_key:
            return explicit_key
        pid = (provider_id or DEFAULT_PRIMARY_LLM_PROVIDER).strip().lower()
        if pid == "gemini":
            return self.gemini_api_key
        if pid == "openai":
            return self.openai_api_key
        if pid == "anthropic":
            return self.anthropic_api_key
        if pid == "gnani":
            return self.gnani_api_key
        if pid == "groq":
            return self.groq_api_key
        return ""

    def resolved_primary_llm_api_key(self) -> str:
        """Return effective API key for the active primary LLM provider."""
        return self._key_for_llm_provider(
            self.primary_llm_provider, self.primary_llm_api_key
        )

    def resolved_primary_llm_base_url(self) -> str:
        """Return effective base URL for the active primary LLM provider."""
        if self.primary_llm_base_url:
            return self.primary_llm_base_url
        if (self.primary_llm_provider or "").strip().lower() == "gnani":
            return self.gnani_llm_base_url
        return ""

    def resolved_summary_llm_config(self) -> tuple[str, str, str, str]:
        """Return `(provider, model, api_key, base_url)` for post-call summary LLM."""
        provider = (
            (self.summary_llm_provider or self.primary_llm_provider or DEFAULT_PRIMARY_LLM_PROVIDER)
            .strip()
            .lower()
        )
        model = (self.summary_llm_model or self.primary_llm_model or self.gemini_model).strip()
        api_key = self._key_for_llm_provider(
            provider,
            self.summary_llm_api_key
            or (self.primary_llm_api_key if provider == (self.primary_llm_provider or "").strip().lower() else ""),
        )
        base_url = self.summary_llm_base_url
        if not base_url and provider == (self.primary_llm_provider or "").strip().lower():
            base_url = self.resolved_primary_llm_base_url()
        elif not base_url and provider == "gnani":
            base_url = self.gnani_llm_base_url
        return provider, model, api_key, base_url

    def collect_secrets(self) -> tuple[str, ...]:
        """Collect all configured non-empty API keys for redaction without exposure."""
        seen: list[str] = []
        for raw in (
            self.sarvam_api_key,
            self.gemini_api_key,
            self.fallback_llm_api_key,
            self.gnani_api_key,
            self.openai_api_key,
            self.anthropic_api_key,
            self.groq_api_key,
            self.stt_api_key,
            self.primary_llm_api_key,
            self.tts_api_key,
            self.summary_llm_api_key,
        ):
            if isinstance(raw, str):
                cleaned = raw.strip()
                if cleaned and cleaned not in seen:
                    seen.append(cleaned)
        return tuple(seen)

    def missing_api_keys(self) -> list[str]:
        """Return the names of required API key variables that are unset."""
        missing: list[str] = []
        stt_id = (self.stt_provider_id or DEFAULT_STT_PROVIDER_ID).strip().lower()
        tts_id = (self.tts_provider_id or DEFAULT_TTS_PROVIDER_ID).strip().lower()
        llm_id = (self.primary_llm_provider or DEFAULT_PRIMARY_LLM_PROVIDER).strip().lower()

        if stt_id == "sarvam" and not self.resolved_stt_api_key():
            missing.append("SARVAM_API_KEY")
        elif stt_id == "gnani" and not self.resolved_stt_api_key():
            if "GNANI_API_KEY" not in missing:
                missing.append("GNANI_API_KEY")

        if tts_id == "sarvam" and not self.resolved_tts_api_key():
            if "SARVAM_API_KEY" not in missing:
                missing.append("SARVAM_API_KEY")
        elif tts_id == "gnani" and not self.resolved_tts_api_key():
            if "GNANI_API_KEY" not in missing:
                missing.append("GNANI_API_KEY")

        if not self._key_for_llm_provider(llm_id, self.primary_llm_api_key):
            llm_key_names = {
                "gemini": "GEMINI_API_KEY",
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "gnani": "GNANI_API_KEY",
                "groq": "GROQ_API_KEY",
                "openai_compatible": "PRIMARY_LLM_API_KEY",
            }
            var_name = llm_key_names.get(llm_id, "PRIMARY_LLM_API_KEY")
            if var_name not in missing:
                missing.append(var_name)
        return missing


def _read_env_str(name: str, default: str = "") -> str:
    """Read and strip an environment variable value."""
    return os.getenv(name, default).strip()


def _parse_int_env(name: str, default: int) -> int:
    """Parse an integer environment variable with a clear ConfigurationError."""
    raw = _read_env_str(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid integer value for {name}: '{raw}'."
        ) from exc


def _parse_float_env(name: str, default: float) -> float:
    """Parse a float environment variable with a clear ConfigurationError."""
    raw = _read_env_str(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid numeric value for {name}: '{raw}'."
        ) from exc


def _parse_optional_float_env(name: str) -> float | None:
    """Parse an optional float environment variable; return None when unset."""
    raw = _read_env_str(name)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid numeric value for {name}: '{raw}'."
        ) from exc


def _parse_optional_int_env(name: str) -> int | None:
    """Parse an optional integer environment variable; return None when unset."""
    raw = _read_env_str(name)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid integer value for {name}: '{raw}'."
        ) from exc


def _parse_bool_env(name: str, default: bool) -> bool:
    """Parse a boolean environment variable with a clear ConfigurationError."""
    raw = _read_env_str(name).lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ConfigurationError(
        f"Invalid boolean value for {name}: '{raw}'. Use true/false."
    )


def _parse_optional_device_index(name: str = "AUDIO_DEVICE_INDEX") -> int | None:
    """Parse an optional non-negative microphone device index."""
    raw = _read_env_str(name)
    if not raw:
        return None
    try:
        index = int(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid integer value for {name}: '{raw}'."
        ) from exc
    if index < 0:
        raise ConfigurationError(
            f"Invalid {name} '{index}'. Device index must be >= 0."
        )
    return index


def load_settings(
    env_path: Path | str | None = None,
    *,
    require_api_keys: bool = True,
    require_gemini: bool = True,
    override_env: bool = False,
) -> Settings:
    """Load and validate application configuration from `.env` and environment.

    Args:
        env_path: Optional path to a `.env` file. Defaults to project root `.env`.
        require_api_keys: When True, missing required provider API keys raise ConfigurationError.
        require_gemini: When True, GEMINI_API_KEY (if require_api_keys=True) and GEMINI_MODEL are required.
        override_env: Whether `.env` entries should overwrite existing env vars.

    Returns:
        A validated `Settings` instance.

    Raises:
        ConfigurationError: If required variables are missing or invalid.
    """
    resolved_env_path = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if resolved_env_path.exists():
        load_dotenv(dotenv_path=resolved_env_path, override=override_env)

    sarvam_api_key = _read_env_str("SARVAM_API_KEY")
    gemini_api_key = _read_env_str("GEMINI_API_KEY")
    gnani_api_key = _read_env_str("GNANI_API_KEY")
    openai_api_key = _read_env_str("OPENAI_API_KEY")
    anthropic_api_key = _read_env_str("ANTHROPIC_API_KEY")
    groq_api_key = _read_env_str("GROQ_API_KEY")
    stt_api_key = _read_env_str("STT_API_KEY")
    primary_llm_api_key = _read_env_str("PRIMARY_LLM_API_KEY")
    tts_api_key = _read_env_str("TTS_API_KEY")
    summary_llm_api_key = _read_env_str("SUMMARY_LLM_API_KEY")

    stt_provider_id = (_read_env_str("STT_PROVIDER") or DEFAULT_STT_PROVIDER_ID).lower()
    if stt_provider_id not in SUPPORTED_STT_PROVIDERS:
        allowed_stt = ", ".join(sorted(SUPPORTED_STT_PROVIDERS))
        raise ConfigurationError(
            f"Unsupported STT_PROVIDER '{stt_provider_id}'. Supported values: {allowed_stt}."
        )

    tts_provider_id = (_read_env_str("TTS_PROVIDER") or DEFAULT_TTS_PROVIDER_ID).lower()
    if tts_provider_id not in SUPPORTED_TTS_PROVIDERS:
        allowed_tts = ", ".join(sorted(SUPPORTED_TTS_PROVIDERS))
        raise ConfigurationError(
            f"Unsupported TTS_PROVIDER '{tts_provider_id}'. Supported values: {allowed_tts}."
        )

    primary_llm_provider = (
        _read_env_str("PRIMARY_LLM_PROVIDER") or DEFAULT_PRIMARY_LLM_PROVIDER
    ).lower()
    if primary_llm_provider not in SUPPORTED_PRIMARY_LLM_PROVIDERS:
        allowed_llm = ", ".join(sorted(SUPPORTED_PRIMARY_LLM_PROVIDERS))
        raise ConfigurationError(
            f"Unsupported PRIMARY_LLM_PROVIDER '{primary_llm_provider}'. Supported values: {allowed_llm}."
        )

    gemini_model = _read_env_str("GEMINI_MODEL")
    gnani_llm_model = _read_env_str("GNANI_LLM_MODEL") or DEFAULT_GNANI_LLM_MODEL
    gnani_llm_base_url = _read_env_str("GNANI_LLM_BASE_URL") or DEFAULT_GNANI_LLM_BASE_URL
    gnani_llm_reasoning_effort = (
        _read_env_str("GNANI_LLM_REASONING_EFFORT") or DEFAULT_GNANI_LLM_REASONING_EFFORT
    ).lower()
    if gnani_llm_reasoning_effort not in VALID_GNANI_REASONING_EFFORTS:
        allowed_effort = ", ".join(sorted(VALID_GNANI_REASONING_EFFORTS))
        raise ConfigurationError(
            f"Invalid GNANI_LLM_REASONING_EFFORT '{gnani_llm_reasoning_effort}'. "
            f"Must be one of: {allowed_effort}."
        )

    primary_llm_base_url = _read_env_str("PRIMARY_LLM_BASE_URL")
    raw_primary_model = _read_env_str("PRIMARY_LLM_MODEL")
    if primary_llm_provider == "gemini":
        primary_llm_model = raw_primary_model or gemini_model
    elif primary_llm_provider == "gnani":
        primary_llm_model = raw_primary_model or gnani_llm_model
    else:
        primary_llm_model = raw_primary_model
        if not gemini_model:
            gemini_model = DEFAULT_GEMINI_MODEL

    project_name = _read_env_str("PROJECT_NAME") or DEFAULT_PROJECT_NAME
    agent_name = _read_env_str("AGENT_NAME") or DEFAULT_AGENT_NAME
    log_level = (_read_env_str("LOG_LEVEL") or DEFAULT_LOG_LEVEL).upper()

    sarvam_stt_model = _read_env_str("SARVAM_STT_MODEL") or DEFAULT_SARVAM_STT_MODEL
    sarvam_stt_language = _read_env_str("SARVAM_STT_LANGUAGE") or DEFAULT_SARVAM_STT_LANGUAGE
    sarvam_stt_mode = (_read_env_str("SARVAM_STT_MODE") or DEFAULT_SARVAM_STT_MODE).lower()
    sarvam_stt_stream_type = (
        _read_env_str("SARVAM_STT_STREAM_TYPE") or DEFAULT_SARVAM_STT_STREAM_TYPE
    ).lower()
    sarvam_stt_endpointing = (
        _read_env_str("SARVAM_STT_ENDPOINTING") or DEFAULT_SARVAM_STT_ENDPOINTING
    ).lower()

    gnani_stt_url = _read_env_str("GNANI_STT_URL") or DEFAULT_GNANI_STT_URL
    gnani_stt_model = (
        _read_env_str("STT_MODEL")
        or _read_env_str("GNANI_STT_MODEL")
        or DEFAULT_GNANI_STT_MODEL
    )
    gnani_stt_language = (
        _read_env_str("STT_LANGUAGE")
        or _read_env_str("GNANI_STT_LANGUAGE")
        or DEFAULT_GNANI_STT_LANGUAGE
    )
    if stt_provider_id == "sarvam":
        sarvam_stt_model = _read_env_str("STT_MODEL") or sarvam_stt_model
        sarvam_stt_language = _read_env_str("STT_LANGUAGE") or sarvam_stt_language

    gnani_tts_transport = (
        _read_env_str("GNANI_TTS_TRANSPORT") or DEFAULT_GNANI_TTS_TRANSPORT
    ).lower()
    if gnani_tts_transport not in VALID_GNANI_TTS_TRANSPORTS:
        allowed_t = ", ".join(sorted(VALID_GNANI_TTS_TRANSPORTS))
        raise ConfigurationError(
            f"Invalid GNANI_TTS_TRANSPORT '{gnani_tts_transport}'. Must be one of: {allowed_t}."
        )
    gnani_tts_url = _read_env_str("GNANI_TTS_URL") or DEFAULT_GNANI_TTS_URL
    gnani_tts_sse_url = _read_env_str("GNANI_TTS_SSE_URL") or DEFAULT_GNANI_TTS_SSE_URL
    gnani_tts_rest_url = _read_env_str("GNANI_TTS_REST_URL") or DEFAULT_GNANI_TTS_REST_URL
    gnani_tts_model = (
        _read_env_str("TTS_MODEL")
        or _read_env_str("GNANI_TTS_MODEL")
        or DEFAULT_GNANI_TTS_MODEL
    )
    gnani_tts_voice = (
        _read_env_str("TTS_VOICE")
        or _read_env_str("GNANI_TTS_VOICE")
        or DEFAULT_GNANI_TTS_VOICE
    )
    gnani_tts_language_mode = (
        _read_env_str("GNANI_TTS_LANGUAGE_MODE") or DEFAULT_GNANI_TTS_LANGUAGE_MODE
    )
    gnani_tts_sample_rate = _parse_int_env(
        "GNANI_TTS_SAMPLE_RATE", DEFAULT_GNANI_TTS_SAMPLE_RATE
    )
    if gnani_tts_sample_rate not in (8000, 16000, 22050, 24000, 44100, 48000):
        raise ConfigurationError(
            f"Invalid GNANI_TTS_SAMPLE_RATE '{gnani_tts_sample_rate}'. "
            "Supported rates: 8000, 16000, 22050, 24000, 44100, 48000 Hz."
        )
    gnani_tts_timeout_seconds = _parse_float_env(
        "GNANI_TTS_TIMEOUT_SECONDS", DEFAULT_GNANI_TTS_TIMEOUT_SECONDS
    )
    if gnani_tts_timeout_seconds <= 0:
        raise ConfigurationError(
            f"Invalid GNANI_TTS_TIMEOUT_SECONDS '{gnani_tts_timeout_seconds}'. Must be > 0."
        )

    missing_vars: list[str] = []
    if require_api_keys:
        if stt_provider_id == "sarvam" and not (stt_api_key or sarvam_api_key):
            missing_vars.append("SARVAM_API_KEY")
        elif stt_provider_id == "gnani" and not (stt_api_key or gnani_api_key):
            missing_vars.append("GNANI_API_KEY")
        if tts_provider_id == "sarvam" and not (tts_api_key or sarvam_api_key):
            if "SARVAM_API_KEY" not in missing_vars:
                missing_vars.append("SARVAM_API_KEY")
        elif tts_provider_id == "gnani" and not (tts_api_key or gnani_api_key):
            if "GNANI_API_KEY" not in missing_vars:
                missing_vars.append("GNANI_API_KEY")

    if require_gemini:
        if primary_llm_provider == "gemini":
            if require_api_keys and not (primary_llm_api_key or gemini_api_key):
                missing_vars.append("GEMINI_API_KEY")
            if not gemini_model:
                missing_vars.append("GEMINI_MODEL")
        else:
            llm_key_env_map = {
                "openai": ("OPENAI_API_KEY", openai_api_key),
                "anthropic": ("ANTHROPIC_API_KEY", anthropic_api_key),
                "gnani": ("GNANI_API_KEY", gnani_api_key),
                "groq": ("GROQ_API_KEY", groq_api_key),
                "openai_compatible": ("PRIMARY_LLM_API_KEY", ""),
            }
            req_key_name, provider_key_val = llm_key_env_map.get(
                primary_llm_provider, ("PRIMARY_LLM_API_KEY", "")
            )
            if require_api_keys and not (primary_llm_api_key or provider_key_val):
                if req_key_name not in missing_vars:
                    missing_vars.append(req_key_name)
            if not primary_llm_model:
                missing_vars.append("PRIMARY_LLM_MODEL")
            if primary_llm_provider == "openai_compatible" and not primary_llm_base_url:
                missing_vars.append("PRIMARY_LLM_BASE_URL")

    if missing_vars:
        joined = ", ".join(missing_vars)
        raise ConfigurationError(
            f"Missing required configuration variable(s): {joined}. "
            "Please configure them in your .env file."
        )

    if log_level not in VALID_LOG_LEVELS:
        allowed = ", ".join(sorted(VALID_LOG_LEVELS))
        raise ConfigurationError(
            f"Invalid LOG_LEVEL '{log_level}'. Must be one of: {allowed}."
        )

    if sarvam_stt_mode not in VALID_STT_MODES:
        allowed_modes = ", ".join(sorted(VALID_STT_MODES))
        raise ConfigurationError(
            f"Invalid SARVAM_STT_MODE '{sarvam_stt_mode}'. Must be one of: {allowed_modes}."
        )

    if sarvam_stt_stream_type not in VALID_STT_STREAM_TYPES:
        allowed_streams = ", ".join(sorted(VALID_STT_STREAM_TYPES))
        raise ConfigurationError(
            f"Invalid SARVAM_STT_STREAM_TYPE '{sarvam_stt_stream_type}'. Must be one of: {allowed_streams}."
        )

    if sarvam_stt_endpointing not in VALID_STT_ENDPOINTING:
        allowed_ep = ", ".join(sorted(VALID_STT_ENDPOINTING))
        raise ConfigurationError(
            f"Invalid SARVAM_STT_ENDPOINTING '{sarvam_stt_endpointing}'. Must be one of: {allowed_ep}."
        )

    sarvam_stt_threshold = _parse_optional_float_env("SARVAM_STT_THRESHOLD")
    if sarvam_stt_threshold is not None and not (0.0 <= sarvam_stt_threshold <= 1.0):
        raise ConfigurationError(
            f"Invalid SARVAM_STT_THRESHOLD '{sarvam_stt_threshold}'. Must be between 0.0 and 1.0."
        )

    sarvam_stt_silence_duration_ms = _parse_optional_int_env("SARVAM_STT_SILENCE_DURATION_MS")
    if sarvam_stt_silence_duration_ms is not None and sarvam_stt_silence_duration_ms < 0:
        raise ConfigurationError(
            f"Invalid SARVAM_STT_SILENCE_DURATION_MS '{sarvam_stt_silence_duration_ms}'. Must be >= 0."
        )

    sarvam_stt_min_speech_duration_ms = _parse_optional_int_env(
        "SARVAM_STT_MIN_SPEECH_DURATION_MS"
    )
    if sarvam_stt_min_speech_duration_ms is not None and sarvam_stt_min_speech_duration_ms < 0:
        raise ConfigurationError(
            f"Invalid SARVAM_STT_MIN_SPEECH_DURATION_MS '{sarvam_stt_min_speech_duration_ms}'. Must be >= 0."
        )

    stt_post_speech_tail_ms = _parse_int_env(
        "STT_POST_SPEECH_TAIL_MS", DEFAULT_STT_POST_SPEECH_TAIL_MS
    )
    if not (0 <= stt_post_speech_tail_ms <= 3000):
        raise ConfigurationError(
            f"Invalid STT_POST_SPEECH_TAIL_MS '{stt_post_speech_tail_ms}'. Must be between 0 and 3000."
        )

    audio_sample_rate = _parse_int_env("AUDIO_SAMPLE_RATE", DEFAULT_AUDIO_SAMPLE_RATE)
    if audio_sample_rate not in SUPPORTED_SARVAM_SAMPLE_RATES:
        supported_rates = ", ".join(str(r) for r in sorted(SUPPORTED_SARVAM_SAMPLE_RATES))
        raise ConfigurationError(
            f"Invalid AUDIO_SAMPLE_RATE '{audio_sample_rate}'. "
            f"Sarvam real-time STT supports: {supported_rates} Hz."
        )

    audio_channels = _parse_int_env("AUDIO_CHANNELS", DEFAULT_AUDIO_CHANNELS)
    if audio_channels != 1:
        raise ConfigurationError(
            f"Invalid AUDIO_CHANNELS '{audio_channels}'. Mono audio (1 channel) is required."
        )

    audio_chunk_duration_ms = _parse_int_env(
        "AUDIO_CHUNK_DURATION_MS", DEFAULT_AUDIO_CHUNK_DURATION_MS
    )
    if not (20 <= audio_chunk_duration_ms <= 500):
        raise ConfigurationError(
            f"Invalid AUDIO_CHUNK_DURATION_MS '{audio_chunk_duration_ms}'. "
            "Must be between 20 and 500 ms."
        )

    audio_device_index = _parse_optional_device_index("AUDIO_DEVICE_INDEX")

    audio_queue_size = _parse_int_env("AUDIO_QUEUE_SIZE", DEFAULT_AUDIO_QUEUE_SIZE)
    if audio_queue_size < 5:
        raise ConfigurationError(
            f"Invalid AUDIO_QUEUE_SIZE '{audio_queue_size}'. Must be >= 5."
        )

    audio_noise_cancellation_enabled = _parse_bool_env(
        "AUDIO_NOISE_CANCELLATION_ENABLED", DEFAULT_AUDIO_NOISE_CANCELLATION_ENABLED
    )
    raw_nc_backend = (
        _read_env_str("AUDIO_NOISE_CANCELLATION_BACKEND")
        or DEFAULT_AUDIO_NOISE_CANCELLATION_BACKEND
    ).lower()
    audio_noise_cancellation_backend = _AUDIO_NOISE_CANCELLATION_BACKEND_ALIASES.get(
        raw_nc_backend, raw_nc_backend
    )
    if audio_noise_cancellation_backend not in VALID_AUDIO_NOISE_CANCELLATION_BACKENDS:
        allowed_nc_backends = ", ".join(sorted(VALID_AUDIO_NOISE_CANCELLATION_BACKENDS))
        raise ConfigurationError(
            f"Invalid AUDIO_NOISE_CANCELLATION_BACKEND '{raw_nc_backend}'. "
            f"Supported backends: {allowed_nc_backends}."
        )
    audio_noise_cancellation_strength = (
        _read_env_str("AUDIO_NOISE_CANCELLATION_STRENGTH")
        or DEFAULT_AUDIO_NOISE_CANCELLATION_STRENGTH
    ).lower()
    if audio_noise_cancellation_strength not in VALID_AUDIO_NOISE_CANCELLATION_STRENGTHS:
        allowed_nc_strengths = ", ".join(sorted(VALID_AUDIO_NOISE_CANCELLATION_STRENGTHS))
        raise ConfigurationError(
            f"Invalid AUDIO_NOISE_CANCELLATION_STRENGTH '{audio_noise_cancellation_strength}'. "
            f"Supported values: {allowed_nc_strengths}."
        )
    audio_noise_cancellation_fail_open = _parse_bool_env(
        "AUDIO_NOISE_CANCELLATION_FAIL_OPEN", DEFAULT_AUDIO_NOISE_CANCELLATION_FAIL_OPEN
    )
    audio_noise_cancellation_debug = _parse_bool_env(
        "AUDIO_NOISE_CANCELLATION_DEBUG", DEFAULT_AUDIO_NOISE_CANCELLATION_DEBUG
    )

    vad_enabled = _parse_bool_env("VAD_ENABLED", DEFAULT_VAD_ENABLED)
    vad_rms_threshold = _parse_float_env("VAD_RMS_THRESHOLD", DEFAULT_VAD_RMS_THRESHOLD)
    if vad_rms_threshold < 0:
        raise ConfigurationError(
            f"Invalid VAD_RMS_THRESHOLD '{vad_rms_threshold}'. Must be >= 0."
        )

    vad_min_speech_duration_ms = _parse_int_env(
        "VAD_MIN_SPEECH_DURATION_MS", DEFAULT_VAD_MIN_SPEECH_DURATION_MS
    )
    if vad_min_speech_duration_ms < 0:
        raise ConfigurationError(
            f"Invalid VAD_MIN_SPEECH_DURATION_MS '{vad_min_speech_duration_ms}'. Must be >= 0."
        )

    vad_silence_duration_ms = _parse_int_env(
        "VAD_SILENCE_DURATION_MS", DEFAULT_VAD_SILENCE_DURATION_MS
    )
    if vad_silence_duration_ms < 100:
        raise ConfigurationError(
            f"Invalid VAD_SILENCE_DURATION_MS '{vad_silence_duration_ms}'. Must be >= 100."
        )

    vad_preroll_chunks = _parse_int_env("VAD_PREROLL_CHUNKS", DEFAULT_VAD_PREROLL_CHUNKS)
    if vad_preroll_chunks < 0:
        raise ConfigurationError(
            f"Invalid VAD_PREROLL_CHUNKS '{vad_preroll_chunks}'. Must be >= 0."
        )

    vad_start_hysteresis_ratio = _parse_float_env(
        "VAD_START_HYSTERESIS_RATIO", DEFAULT_VAD_START_HYSTERESIS_RATIO
    )
    if vad_start_hysteresis_ratio < 1.0:
        raise ConfigurationError(
            f"Invalid VAD_START_HYSTERESIS_RATIO '{vad_start_hysteresis_ratio}'. Must be >= 1.0."
        )

    vad_borderline_min_chunks = _parse_int_env(
        "VAD_BORDERLINE_MIN_CHUNKS", DEFAULT_VAD_BORDERLINE_MIN_CHUNKS
    )
    if vad_borderline_min_chunks < 1:
        raise ConfigurationError(
            f"Invalid VAD_BORDERLINE_MIN_CHUNKS '{vad_borderline_min_chunks}'. Must be >= 1."
        )

    vad_adaptive_noise_multiplier = _parse_float_env(
        "VAD_ADAPTIVE_NOISE_MULTIPLIER", DEFAULT_VAD_ADAPTIVE_NOISE_MULTIPLIER
    )
    if vad_adaptive_noise_multiplier < 0.0:
        raise ConfigurationError(
            f"Invalid VAD_ADAPTIVE_NOISE_MULTIPLIER '{vad_adaptive_noise_multiplier}'. Must be >= 0.0."
        )

    vad_post_playback_settle_chunks = _parse_int_env(
        "VAD_POST_PLAYBACK_SETTLE_CHUNKS", DEFAULT_VAD_POST_PLAYBACK_SETTLE_CHUNKS
    )
    if vad_post_playback_settle_chunks < 0:
        raise ConfigurationError(
            f"Invalid VAD_POST_PLAYBACK_SETTLE_CHUNKS '{vad_post_playback_settle_chunks}'. Must be >= 0."
        )

    barge_in_enabled = _parse_bool_env("BARGE_IN_ENABLED", DEFAULT_BARGE_IN_ENABLED)
    barge_in_rms_threshold = _parse_float_env(
        "BARGE_IN_RMS_THRESHOLD", DEFAULT_BARGE_IN_RMS_THRESHOLD
    )
    if barge_in_rms_threshold <= 0:
        raise ConfigurationError(
            f"Invalid BARGE_IN_RMS_THRESHOLD '{barge_in_rms_threshold}'. Must be > 0."
        )

    barge_in_echo_ratio = _parse_float_env(
        "BARGE_IN_ECHO_RATIO", DEFAULT_BARGE_IN_ECHO_RATIO
    )
    if barge_in_echo_ratio < 1.0:
        raise ConfigurationError(
            f"Invalid BARGE_IN_ECHO_RATIO '{barge_in_echo_ratio}'. Must be >= 1.0."
        )

    barge_in_min_consecutive_chunks = _parse_int_env(
        "BARGE_IN_MIN_CONSECUTIVE_CHUNKS", DEFAULT_BARGE_IN_MIN_CONSECUTIVE_CHUNKS
    )
    if barge_in_min_consecutive_chunks < 1:
        raise ConfigurationError(
            f"Invalid BARGE_IN_MIN_CONSECUTIVE_CHUNKS '{barge_in_min_consecutive_chunks}'. Must be >= 1."
        )

    barge_in_min_meaningful_words = _parse_int_env(
        "BARGE_IN_MIN_MEANINGFUL_WORDS", DEFAULT_BARGE_IN_MIN_MEANINGFUL_WORDS
    )
    if barge_in_min_meaningful_words < 1:
        raise ConfigurationError(
            f"Invalid BARGE_IN_MIN_MEANINGFUL_WORDS '{barge_in_min_meaningful_words}'. Must be >= 1."
        )

    barge_in_allow_short_stop_phrases = _parse_bool_env(
        "BARGE_IN_ALLOW_SHORT_STOP_PHRASES", DEFAULT_BARGE_IN_ALLOW_SHORT_STOP_PHRASES
    )
    barge_in_allow_short_questions = _parse_bool_env(
        "BARGE_IN_ALLOW_SHORT_QUESTIONS", DEFAULT_BARGE_IN_ALLOW_SHORT_QUESTIONS
    )
    barge_in_short_reply_end_window_seconds = _parse_float_env(
        "BARGE_IN_SHORT_REPLY_END_WINDOW_SECONDS",
        DEFAULT_BARGE_IN_SHORT_REPLY_END_WINDOW_SECONDS,
    )
    if barge_in_short_reply_end_window_seconds < 0:
        raise ConfigurationError(
            f"Invalid BARGE_IN_SHORT_REPLY_END_WINDOW_SECONDS '{barge_in_short_reply_end_window_seconds}'. Must be >= 0."
        )
    barge_in_candidate_silence_timeout_ms = _parse_int_env(
        "BARGE_IN_CANDIDATE_SILENCE_TIMEOUT_MS",
        DEFAULT_BARGE_IN_CANDIDATE_SILENCE_TIMEOUT_MS,
    )
    if barge_in_candidate_silence_timeout_ms < 0:
        raise ConfigurationError(
            f"Invalid BARGE_IN_CANDIDATE_SILENCE_TIMEOUT_MS '{barge_in_candidate_silence_timeout_ms}'. Must be >= 0."
        )
    raw_stop_phrases = _read_env_str("BARGE_IN_STOP_PHRASES")
    barge_in_stop_phrases = tuple(
        part.strip().lower()
        for part in raw_stop_phrases.split(",")
        if part.strip()
    )

    silence_timeout_seconds = _parse_float_env(
        "SILENCE_TIMEOUT_SECONDS", DEFAULT_SILENCE_TIMEOUT_SECONDS
    )
    if silence_timeout_seconds < 0:
        raise ConfigurationError(
            f"Invalid SILENCE_TIMEOUT_SECONDS '{silence_timeout_seconds}'. Must be >= 0."
        )

    gemini_timeout_seconds = _parse_float_env(
        "GEMINI_TIMEOUT_SECONDS", DEFAULT_GEMINI_TIMEOUT_SECONDS
    )
    if gemini_timeout_seconds <= 0:
        raise ConfigurationError(
            f"Invalid GEMINI_TIMEOUT_SECONDS '{gemini_timeout_seconds}'. Must be > 0."
        )

    gemini_first_token_timeout_seconds = _parse_float_env(
        "GEMINI_FIRST_TOKEN_TIMEOUT_SECONDS",
        DEFAULT_GEMINI_FIRST_TOKEN_TIMEOUT_SECONDS,
    )
    if gemini_first_token_timeout_seconds <= 0:
        raise ConfigurationError(
            f"Invalid GEMINI_FIRST_TOKEN_TIMEOUT_SECONDS '{gemini_first_token_timeout_seconds}'. Must be > 0."
        )

    gemini_max_history_turns = _parse_int_env(
        "GEMINI_MAX_HISTORY_TURNS", DEFAULT_GEMINI_MAX_HISTORY_TURNS
    )
    if gemini_max_history_turns < 1:
        raise ConfigurationError(
            f"Invalid GEMINI_MAX_HISTORY_TURNS '{gemini_max_history_turns}'. Must be >= 1."
        )

    gemini_thinking_level = (
        _read_env_str("GEMINI_THINKING_LEVEL") or DEFAULT_GEMINI_THINKING_LEVEL
    ).lower()
    if gemini_thinking_level not in VALID_GEMINI_THINKING_LEVELS:
        allowed_thinking = ", ".join(sorted(VALID_GEMINI_THINKING_LEVELS))
        raise ConfigurationError(
            f"Invalid GEMINI_THINKING_LEVEL '{gemini_thinking_level}'. Must be one of: {allowed_thinking}."
        )

    primary_llm_timeout_seconds = _parse_float_env(
        "PRIMARY_LLM_TIMEOUT_SECONDS", gemini_timeout_seconds
    )
    if primary_llm_timeout_seconds <= 0:
        raise ConfigurationError(
            f"Invalid PRIMARY_LLM_TIMEOUT_SECONDS '{primary_llm_timeout_seconds}'. Must be > 0."
        )
    primary_llm_retry_limit = _parse_int_env(
        "PRIMARY_LLM_RETRY_LIMIT", DEFAULT_PRIMARY_LLM_RETRY_LIMIT
    )
    if primary_llm_retry_limit < 0:
        raise ConfigurationError(
            f"Invalid PRIMARY_LLM_RETRY_LIMIT '{primary_llm_retry_limit}'. Must be >= 0."
        )

    summary_llm_provider = _read_env_str("SUMMARY_LLM_PROVIDER").lower()
    if (
        summary_llm_provider
        and summary_llm_provider not in SUPPORTED_PRIMARY_LLM_PROVIDERS
    ):
        allowed_sum = ", ".join(sorted(SUPPORTED_PRIMARY_LLM_PROVIDERS))
        raise ConfigurationError(
            f"Unsupported SUMMARY_LLM_PROVIDER '{summary_llm_provider}'. Supported values: {allowed_sum}."
        )
    summary_llm_model = _read_env_str("SUMMARY_LLM_MODEL")
    summary_llm_base_url = _read_env_str("SUMMARY_LLM_BASE_URL")

    fallback_llm_enabled = _parse_bool_env(
        "FALLBACK_LLM_ENABLED", DEFAULT_FALLBACK_LLM_ENABLED
    )
    fallback_llm_provider = (
        _read_env_str("FALLBACK_LLM_PROVIDER") or DEFAULT_FALLBACK_LLM_PROVIDER
    ).lower()
    fallback_llm_model = (
        _read_env_str("FALLBACK_LLM_MODEL") or DEFAULT_FALLBACK_LLM_MODEL
    )
    fallback_llm_timeout_seconds = _parse_float_env(
        "FALLBACK_LLM_TIMEOUT_SECONDS", DEFAULT_FALLBACK_LLM_TIMEOUT_SECONDS
    )
    if fallback_llm_timeout_seconds <= 0:
        raise ConfigurationError(
            f"Invalid FALLBACK_LLM_TIMEOUT_SECONDS '{fallback_llm_timeout_seconds}'. Must be > 0."
        )
    fallback_llm_retry_limit = _parse_int_env(
        "FALLBACK_LLM_RETRY_LIMIT", DEFAULT_FALLBACK_LLM_RETRY_LIMIT
    )
    if fallback_llm_retry_limit < 0:
        raise ConfigurationError(
            f"Invalid FALLBACK_LLM_RETRY_LIMIT '{fallback_llm_retry_limit}'. Must be >= 0."
        )
    fallback_llm_api_key = _read_env_str("FALLBACK_LLM_API_KEY")
    fallback_llm_base_url = _read_env_str("FALLBACK_LLM_BASE_URL")
    if fallback_llm_enabled and (not fallback_llm_provider or not fallback_llm_model):
        raise ConfigurationError(
            "FALLBACK_LLM_ENABLED is true, but FALLBACK_LLM_PROVIDER and FALLBACK_LLM_MODEL must be configured."
        )
    if (
        fallback_llm_enabled
        and fallback_llm_provider == "gemini"
        and fallback_llm_model.strip().lower() == "gemini-2.5-flash"
    ):
        raise ConfigurationError(
            "FALLBACK_LLM_MODEL='gemini-2.5-flash' is disallowed because it routes to "
            "gemini-3.5-flash-lite; configure an independent fallback model."
        )

    from engine.prompt_loader import load_agent_prompt

    raw_agent_prompt_path = _read_env_str("AGENT_PROMPT_PATH")
    loaded_prompt = load_agent_prompt(raw_agent_prompt_path or None)
    resolved_prompt_path = loaded_prompt.path

    sarvam_tts_model = (
        (_read_env_str("TTS_MODEL") if tts_provider_id == "sarvam" else "")
        or _read_env_str("SARVAM_TTS_MODEL")
        or DEFAULT_SARVAM_TTS_MODEL
    )
    sarvam_tts_speaker = (
        (_read_env_str("TTS_VOICE") if tts_provider_id == "sarvam" else "")
        or _read_env_str("SARVAM_TTS_SPEAKER")
        or DEFAULT_SARVAM_TTS_SPEAKER
    ).lower()
    if sarvam_tts_model == "bulbul:v4-flash" and sarvam_tts_speaker in LEGACY_V3_SPEAKER_NAMES:
        raise ConfigurationError(
            f"Invalid SARVAM_TTS_SPEAKER '{sarvam_tts_speaker}' for model '{sarvam_tts_model}'. "
            "Use a Bulbul v4 persona speaker ID such as 'aparna_hi_customer'."
        )

    sarvam_tts_timeout_seconds = _parse_float_env(
        "SARVAM_TTS_TIMEOUT_SECONDS", DEFAULT_SARVAM_TTS_TIMEOUT_SECONDS
    )
    if sarvam_tts_timeout_seconds <= 0:
        raise ConfigurationError(
            f"Invalid SARVAM_TTS_TIMEOUT_SECONDS '{sarvam_tts_timeout_seconds}'. Must be > 0."
        )

    sarvam_tts_language_mode = (
        _read_env_str("SARVAM_TTS_LANGUAGE_MODE") or DEFAULT_SARVAM_TTS_LANGUAGE_MODE
    )
    if sarvam_tts_language_mode not in VALID_TTS_LANGUAGES:
        allowed_langs = ", ".join(sorted(VALID_TTS_LANGUAGES))
        raise ConfigurationError(
            f"Invalid SARVAM_TTS_LANGUAGE_MODE '{sarvam_tts_language_mode}'. Must be one of: {allowed_langs}."
        )

    sarvam_tts_output_codec = (
        _read_env_str("SARVAM_TTS_OUTPUT_CODEC") or DEFAULT_SARVAM_TTS_OUTPUT_CODEC
    ).lower()
    if sarvam_tts_output_codec not in VALID_TTS_CODECS:
        allowed_codecs = ", ".join(sorted(VALID_TTS_CODECS))
        raise ConfigurationError(
            f"Invalid SARVAM_TTS_OUTPUT_CODEC '{sarvam_tts_output_codec}'. Must be one of: {allowed_codecs}."
        )

    sarvam_tts_pace = _parse_float_env("SARVAM_TTS_PACE", DEFAULT_SARVAM_TTS_PACE)
    if not (0.5 <= sarvam_tts_pace <= 2.0):
        raise ConfigurationError(
            f"Invalid SARVAM_TTS_PACE '{sarvam_tts_pace}'. Must be between 0.5 and 2.0."
        )

    sarvam_tts_pitch = _parse_float_env("SARVAM_TTS_PITCH", DEFAULT_SARVAM_TTS_PITCH)
    if not (-0.5 <= sarvam_tts_pitch <= 0.5):
        raise ConfigurationError(
            f"Invalid SARVAM_TTS_PITCH '{sarvam_tts_pitch}'. Must be between -0.5 and 0.5."
        )

    sarvam_tts_loudness = _parse_float_env(
        "SARVAM_TTS_LOUDNESS", DEFAULT_SARVAM_TTS_LOUDNESS
    )
    if not (0.1 <= sarvam_tts_loudness <= 2.5):
        raise ConfigurationError(
            f"Invalid SARVAM_TTS_LOUDNESS '{sarvam_tts_loudness}'. Must be between 0.1 and 2.5."
        )

    sarvam_tts_temperature = _parse_float_env(
        "SARVAM_TTS_TEMPERATURE", DEFAULT_SARVAM_TTS_TEMPERATURE
    )
    if not (0.01 <= sarvam_tts_temperature <= 1.0):
        raise ConfigurationError(
            f"Invalid SARVAM_TTS_TEMPERATURE '{sarvam_tts_temperature}'. Must be between 0.01 and 1.0."
        )

    tts_post_playback_delay_seconds = _parse_float_env(
        "TTS_POST_PLAYBACK_DELAY_SECONDS", DEFAULT_TTS_POST_PLAYBACK_DELAY_SECONDS
    )
    if tts_post_playback_delay_seconds < 0:
        raise ConfigurationError(
            f"Invalid TTS_POST_PLAYBACK_DELAY_SECONDS '{tts_post_playback_delay_seconds}'. Must be >= 0."
        )

    streaming_backchannel_enabled = _parse_bool_env(
        "STREAMING_BACKCHANNEL_ENABLED",
        DEFAULT_STREAMING_BACKCHANNEL_ENABLED,
    )
    streaming_backchannel_delay_seconds = _parse_float_env(
        "STREAMING_BACKCHANNEL_DELAY_SECONDS",
        DEFAULT_STREAMING_BACKCHANNEL_DELAY_SECONDS,
    )
    if streaming_backchannel_delay_seconds < 0:
        raise ConfigurationError(
            f"Invalid STREAMING_BACKCHANNEL_DELAY_SECONDS '{streaming_backchannel_delay_seconds}'. Must be >= 0."
        )

    return Settings(
        sarvam_api_key=sarvam_api_key,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        gemini_timeout_seconds=gemini_timeout_seconds,
        gemini_first_token_timeout_seconds=gemini_first_token_timeout_seconds,
        gemini_max_history_turns=gemini_max_history_turns,
        gemini_thinking_level=gemini_thinking_level,
        agent_prompt_path=resolved_prompt_path,
        sara_system_prompt_path=resolved_prompt_path,
        project_name=project_name,
        agent_name=agent_name,
        log_level=log_level,
        sarvam_stt_model=sarvam_stt_model,
        sarvam_stt_language=sarvam_stt_language,
        sarvam_stt_mode=sarvam_stt_mode,
        sarvam_stt_stream_type=sarvam_stt_stream_type,
        sarvam_stt_endpointing=sarvam_stt_endpointing,
        sarvam_stt_threshold=sarvam_stt_threshold,
        sarvam_stt_silence_duration_ms=sarvam_stt_silence_duration_ms,
        sarvam_stt_min_speech_duration_ms=sarvam_stt_min_speech_duration_ms,
        stt_post_speech_tail_ms=stt_post_speech_tail_ms,
        sarvam_tts_model=sarvam_tts_model,
        sarvam_tts_speaker=sarvam_tts_speaker,
        sarvam_tts_timeout_seconds=sarvam_tts_timeout_seconds,
        sarvam_tts_language_mode=sarvam_tts_language_mode,
        sarvam_tts_output_codec=sarvam_tts_output_codec,
        sarvam_tts_pace=sarvam_tts_pace,
        sarvam_tts_pitch=sarvam_tts_pitch,
        sarvam_tts_loudness=sarvam_tts_loudness,
        sarvam_tts_temperature=sarvam_tts_temperature,
        tts_post_playback_delay_seconds=tts_post_playback_delay_seconds,
        streaming_backchannel_enabled=streaming_backchannel_enabled,
        streaming_backchannel_delay_seconds=streaming_backchannel_delay_seconds,
        audio_sample_rate=audio_sample_rate,
        audio_channels=audio_channels,
        audio_chunk_duration_ms=audio_chunk_duration_ms,
        audio_queue_size=audio_queue_size,
        audio_device_index=audio_device_index,
        audio_noise_cancellation_enabled=audio_noise_cancellation_enabled,
        audio_noise_cancellation_backend=audio_noise_cancellation_backend,
        audio_noise_cancellation_strength=audio_noise_cancellation_strength,
        audio_noise_cancellation_fail_open=audio_noise_cancellation_fail_open,
        audio_noise_cancellation_debug=audio_noise_cancellation_debug,
        vad_enabled=vad_enabled,
        vad_rms_threshold=vad_rms_threshold,
        vad_min_speech_duration_ms=vad_min_speech_duration_ms,
        vad_silence_duration_ms=vad_silence_duration_ms,
        vad_preroll_chunks=vad_preroll_chunks,
        vad_start_hysteresis_ratio=vad_start_hysteresis_ratio,
        vad_borderline_min_chunks=vad_borderline_min_chunks,
        vad_adaptive_noise_multiplier=vad_adaptive_noise_multiplier,
        vad_post_playback_settle_chunks=vad_post_playback_settle_chunks,
        barge_in_enabled=barge_in_enabled,
        barge_in_rms_threshold=barge_in_rms_threshold,
        barge_in_echo_ratio=barge_in_echo_ratio,
        barge_in_min_consecutive_chunks=barge_in_min_consecutive_chunks,
        barge_in_min_meaningful_words=barge_in_min_meaningful_words,
        barge_in_allow_short_stop_phrases=barge_in_allow_short_stop_phrases,
        barge_in_allow_short_questions=barge_in_allow_short_questions,
        barge_in_short_reply_end_window_seconds=barge_in_short_reply_end_window_seconds,
        barge_in_candidate_silence_timeout_ms=barge_in_candidate_silence_timeout_ms,
        barge_in_stop_phrases=barge_in_stop_phrases,
        silence_timeout_seconds=silence_timeout_seconds,
        stt_provider=STT_DISPLAY_NAMES.get(stt_provider_id, STT_PROVIDER),
        llm_provider=LLM_DISPLAY_NAMES.get(primary_llm_provider, LLM_PROVIDER),
        tts_provider=TTS_DISPLAY_NAMES.get(tts_provider_id, TTS_PROVIDER),
        primary_llm_provider=primary_llm_provider,
        primary_llm_model=primary_llm_model,
        primary_llm_timeout_seconds=primary_llm_timeout_seconds,
        primary_llm_retry_limit=primary_llm_retry_limit,
        fallback_llm_enabled=fallback_llm_enabled,
        fallback_llm_provider=fallback_llm_provider,
        fallback_llm_model=fallback_llm_model,
        fallback_llm_timeout_seconds=fallback_llm_timeout_seconds,
        fallback_llm_retry_limit=fallback_llm_retry_limit,
        fallback_llm_api_key=fallback_llm_api_key,
        fallback_llm_base_url=fallback_llm_base_url,
        log_dir=DEFAULT_LOG_DIR,
        gnani_api_key=gnani_api_key,
        openai_api_key=openai_api_key,
        anthropic_api_key=anthropic_api_key,
        groq_api_key=groq_api_key,
        stt_api_key=stt_api_key,
        primary_llm_api_key=primary_llm_api_key,
        tts_api_key=tts_api_key,
        stt_provider_id=stt_provider_id,
        tts_provider_id=tts_provider_id,
        primary_llm_base_url=primary_llm_base_url,
        gnani_stt_url=gnani_stt_url,
        gnani_stt_model=gnani_stt_model,
        gnani_stt_language=gnani_stt_language,
        gnani_llm_base_url=gnani_llm_base_url,
        gnani_llm_model=gnani_llm_model,
        gnani_llm_reasoning_effort=gnani_llm_reasoning_effort,
        gnani_tts_transport=gnani_tts_transport,
        gnani_tts_url=gnani_tts_url,
        gnani_tts_sse_url=gnani_tts_sse_url,
        gnani_tts_rest_url=gnani_tts_rest_url,
        gnani_tts_model=gnani_tts_model,
        gnani_tts_voice=gnani_tts_voice,
        gnani_tts_language_mode=gnani_tts_language_mode,
        gnani_tts_sample_rate=gnani_tts_sample_rate,
        gnani_tts_timeout_seconds=gnani_tts_timeout_seconds,
        summary_llm_provider=summary_llm_provider,
        summary_llm_model=summary_llm_model,
        summary_llm_api_key=summary_llm_api_key,
        summary_llm_base_url=summary_llm_base_url,
    )
