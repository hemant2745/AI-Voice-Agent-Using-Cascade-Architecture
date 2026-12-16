# College Vidya Post Admission AI Voice Agent (Sara)

Phase 5 two-way real-time conversational voice engine (**Microphone + Local VAD → Sarvam STT → Google Gemini → Sarvam TTS → Interruptible Speaker + Barge-In / Echo Guard**) for **Sara**, a terminal-based Python AI voice agent for College Vidya.

> **Current Status:** Phase 5 complete — explicit conversation state machine, local RMS Voice Activity Detection with preroll preservation, interruptible chunked speaker playback, energy-gated barge-in, half-duplex echo suppression with configurable tail delay, and generation-ID staleness protection.

## Technology Stack

- **Language:** Python 3.12
- **Package Manager:** UV
- **STT:** Sarvam AI (`sarvamai==0.1.50`), `saaras:v4` via Realtime Streaming WebSocket API
- **LLM:** Google Gemini (`google-genai==3.6.1`) via Interactions API (`store=false`)
- **TTS:** Sarvam AI (`sarvamai==0.1.50`), `bulbul:v4-flash` (`speaker="aparna_hi_customer"`)
- **Audio Input, VAD & Interruptible Playback:** `sounddevice`, `numpy` (mono 16-bit PCM capture + 50 ms chunked WAV playback)
- **Async Orchestration:** Python `asyncio`
- **Configuration & Logging:** `python-dotenv`, built-in `logging`
- **Testing:** `pytest` (dev dependency)

No agent frameworks or web frameworks are used.

## Installation

```powershell
cd College-Vidya-Post-Admission-Agent
uv sync
```

## Environment Configuration

Copy `.env.example` to `.env` and configure your keys and settings:

```env
SARVAM_API_KEY=your_sarvam_api_key
GEMINI_API_KEY=your_gemini_api_key

GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TIMEOUT_SECONDS=45
GEMINI_MAX_HISTORY_TURNS=10

PROJECT_NAME=College Vidya AI Voice Agent
AGENT_NAME=Sara
LOG_LEVEL=INFO

SARVAM_STT_MODEL=saaras:v4
SARVAM_STT_LANGUAGE=auto
SARVAM_STT_MODE=codemix
SARVAM_STT_STREAM_TYPE=fast
SARVAM_STT_ENDPOINTING=vad

SARVAM_TTS_MODEL=bulbul:v4-flash
SARVAM_TTS_SPEAKER=aparna_hi_customer
SARVAM_TTS_TIMEOUT_SECONDS=30
SARVAM_TTS_LANGUAGE_MODE=auto
SARVAM_TTS_OUTPUT_CODEC=wav
SARVAM_TTS_PACE=1.0
SARVAM_TTS_PITCH=0.0
SARVAM_TTS_LOUDNESS=1.0
SARVAM_TTS_TEMPERATURE=0.6
TTS_POST_PLAYBACK_DELAY_SECONDS=0.35

AUDIO_SAMPLE_RATE=16000
AUDIO_CHANNELS=1
AUDIO_CHUNK_DURATION_MS=100
AUDIO_QUEUE_SIZE=50
AUDIO_DEVICE_INDEX=

VAD_ENABLED=true
VAD_RMS_THRESHOLD=100.0
VAD_MIN_SPEECH_DURATION_MS=200
VAD_SILENCE_DURATION_MS=800
VAD_PREROLL_CHUNKS=3

BARGE_IN_ENABLED=true
BARGE_IN_RMS_THRESHOLD=800.0
BARGE_IN_ECHO_RATIO=1.5
BARGE_IN_MIN_CONSECUTIVE_CHUNKS=2
```

## Architecture Overview (Phase 5)

- **Conversation State Machine ([conversation/state.py](file:///d:/post%20admission%20tool%20python/College-Vidya-Post-Admission-Agent/conversation/state.py)):** Enforces valid transitions across `IDLE`, `LISTENING`, `USER_SPEAKING`, `PROCESSING`, `GENERATING_SPEECH`, `SPEAKING`, `INTERRUPTED`, `ERROR`, and `SHUTTING_DOWN`, and tracks monotonic `generation_id` values to discard stale responses after interruptions.
- **Local VAD & Barge-In ([audio/vad.py](file:///d:/post%20admission%20tool%20python/College-Vidya-Post-Admission-Agent/audio/vad.py)):** Filters brief background noise spikes (`< VAD_MIN_SPEECH_DURATION_MS`), preserves speech onset via a preroll ring buffer (`VAD_PREROLL_CHUNKS`), waits `VAD_SILENCE_DURATION_MS` before ending speech, and detects sustained loud user interruptions during speaker playback.
- **Interruptible Speaker Playback ([audio/speaker.py](file:///d:/post%20admission%20tool%20python/College-Vidya-Post-Admission-Agent/audio/speaker.py)):** Streams WAV audio in 50 ms blocks under a playback lock (preventing overlapping speech), reports output underflows, exposes live playback RMS, and stops within <=50 ms on barge-in or Ctrl+C.
- **Echo Guard Limitation:** Without hardware/DSP acoustic echo cancellation (AEC), Sara uses a half-duplex echo guard during speaker playback + `TTS_POST_PLAYBACK_DELAY_SECONDS` tail delay combined with an energy-gated barge-in threshold (`max(BARGE_IN_RMS_THRESHOLD, playback_rms * BARGE_IN_ECHO_RATIO)`). If speaker volume is set very high right next to the laptop mic, echo can still trigger barge-in; tune `BARGE_IN_RMS_THRESHOLD` / `BARGE_IN_ECHO_RATIO`, lower speaker volume, or set `BARGE_IN_ENABLED=false` for strict half-duplex mode.

## Running Sara

List available microphone devices:

```powershell
uv run python agent.py --list-devices
```

Run Sara with microphone Device 9:

```powershell
uv run python agent.py --device 9
```

## Running Tests

### Run the Full Test Suite

```powershell
uv run pytest -v
```

### Independent Provider Connectivity Checks

- **Sarvam STT:** `uv run python tests/test_sarvam_connection.py`
- **Sarvam TTS (English & Hindi):** `uv run python tests/test_sarvam_tts_connection.py --play`
- **Google Gemini:** `uv run python tests/test_gemini_connection.py`

## Project Structure

```text
College-Vidya-Post-Admission-Agent/
├── agent.py                        # Primary terminal entry point
├── main.py                         # Async two-way voice conversation engine
├── pyproject.toml                  # Project metadata and dependencies
├── uv.lock                         # Locked dependency graph
├── .env                            # Local secrets & settings (gitignored)
├── .env.example                    # Environment variable template
├── .gitignore                      # Git exclusion rules
├── README.md                       # Project documentation
├── prompts/
│   └── sara_system_prompt.txt      # Sara's system instruction
├── config/
│   ├── __init__.py
│   ├── logger.py                   # Console & file logging setup
│   └── settings.py                 # Centralized .env validation
├── audio/
│   ├── __init__.py
│   ├── audio_utils.py              # 16-bit PCM conversion, resampling, RMS, validation
│   ├── microphone.py               # sounddevice capture & bounded asyncio queue
│   ├── speaker.py                  # Interruptible sounddevice OutputStream playback
│   └── vad.py                      # Local RMS VAD & energy-gated barge-in detector
├── conversation/
│   ├── __init__.py
│   ├── filters.py                  # Conservative filler transcript filter
│   └── state.py                    # Explicit state machine & generation IDs
├── services/
│   ├── __init__.py
│   ├── sarvam_stt.py               # AsyncSarvamAI Saaras v4 WebSocket client
│   ├── gemini_llm.py               # Gemini Interactions API client (store=false)
│   └── sarvam_tts.py               # AsyncSarvamAI Bulbul v4 Flash TTS client
├── workflows/                      # Future phase
├── storage/                        # Future phase
├── logs/                           # Runtime logs (gitignored)
├── call_outputs/                   # Future phase outputs (gitignored)
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_audio_utils.py
    ├── test_microphone.py
    ├── test_sarvam_stt.py
    ├── test_sarvam_connection.py
    ├── test_gemini_llm.py
    ├── test_gemini_connection.py
    ├── test_sarvam_tts.py
    ├── test_sarvam_tts_connection.py
    └── test_voice_engine.py
```

## API Key Security

- Never commit `.env` or hardcode API keys in code, tests, or documentation.
- Logging automatically redacts configured API keys and never prints authentication headers.
