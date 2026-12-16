# Full Codebase Architecture & Low-Latency Conversation Audit

**Project:** College Vidya Sara Voice Agent (`college-vidya-post-admission-agent`)  
**Path:** `D:\post admission tool python\College-Vidya-Post-Admission-Agent`  
**Audit Date:** 2026-12-04  
**Audit Mode:** Strictly Read-Only Static Inspection (no code modified, no tests/Git/live APIs executed)

---

## 1. Executive Summary

The College Vidya Sara Voice Agent is a pure-Python 3.12 `asyncio` conversational voice system built around a **cascade pipeline**:

`MicrophoneInput (sounddevice)` → `VoiceActivityDetector / BargeInDetector` → `SarvamSTT (saaras:v4 WebSocket)` → `ConversationEngine + InputSecurityGate` → `FallbackLLMRouter / GeminiLLM (gemini-4-hydrogen, non-streaming Interactions API)` → `OutputSecurityGate` → `SarvamTTS (bulbul:v4-flash, non-streaming HTTP)` → `SpeakerPlayer (sounddevice 50 ms blocks)`.

The architecture already has strong foundations for low-latency operation: a persistent streaming STT WebSocket, a reused `genai.Client` and `AsyncSarvamAI` client, non-blocking `asyncio.to_thread` audio playback with 50 ms abortable blocks, energy-gated barge-in with preroll preservation, cooperative `generation_id` fencing, and a non-blocking single-writer SQLite thread pool.

However, **four structural cascade bottlenecks** prevent it from achieving minimum conversational latency today:
1. **Non-streaming LLM (`GeminiLLM`):** `interactions.create(..., store=False)` waits for the entire LLM response before returning.
2. **Non-streaming, full-turn TTS (`SarvamTTS`):** `text_to_speech.convert(...)` waits for the full LLM text and synthesizes the entire WAV payload before `SpeakerPlayer.play()` begins.
3. **End-of-speech waiting (`VAD_SILENCE_DURATION_MS=900` ms + server `endpointing="vad"`):** Local VAD buffers 200 ms onset (`VAD_MIN_SPEECH_DURATION_MS`) and trails 900 ms silence, while Sarvam's server-side VAD independently determines finalization with no client-side speech-end hint.
4. **Fixed post-playback tail delay (`TTS_POST_PLAYBACK_DELAY_SECONDS=0.35` s):** Adds 350 ms to turn-taking latency after every non-interrupted utterance while `playback_active` remains set.

**Overall Readiness Verdict:** **PARTIALLY READY — MEASUREMENT GAPS**  
The pure-Python `asyncio` architecture is fundamentally sound and **can** achieve low-latency, fluent conversations via incremental LLM→sentence-TTS pipelining without replacing the framework (no LiveKit/Pipecat/WebRTC rewrite needed). However, per-turn monotonic latency instrumentation (p50/p95/p99 across STT, LLM TTFT, and TTS first-byte) is currently missing, so exact runtime millisecond breakdowns are **Not verified**.

---

## 2. Project Scope & Inspection Coverage

- **Inspected:** All production Python packages (`main.py`, `agent.py`, `list_mics.py`, `audio/`, `config/`, `conversation/`, `engine/`, `llm/`, `security/`, `services/`, `storage/`, `workflows/`), `pyproject.toml`, `.env.example`, `README.md`, `agents/pre_counselling_profile.json`, `prompts/sara_system_prompt.txt`, `docs/POST_CALL_SUMMARY_CONTRACT.md`, and relevant test files (`tests/test_voice_engine.py`, `tests/test_identity_privacy_security.py`, `tests/test_prompt_loader.py`, `tests/test_microphone.py`).
- **Excluded / Not Read:** `.env` (secrets), `storage/call_records.db` (binary), `uv.lock`, and live provider endpoints.
- **Not Verified Statically:** Live network RTT, Sarvam Saaras v4 server-side endpointing latency, Gemini `gemini-4-hydrogen` time-to-first-token (TTFT), and Sarvam Bulbul v4 Flash synthesis latency.

---

## 3. Complete Project Directory & File Inventory

| Directory/File | Responsibility | Important classes/functions | Audit status |
|---|---|---|---|
| `main.py` | Runtime orchestrator, CLI, audio/VAD/STT/LLM/TTS workers, summary export | `_TerminalPipelineDisplay`, `_gate_microphone_audio`, `_speak_tts_text`, `_llm_tts_worker`, `_run_streaming_session`, `run_realtime_stt`, `main` | Inspected |
| `agent.py` | Thin CLI launcher delegating to `main.main()` | `main` | Inspected |
| `list_mics.py` | Standalone diagnostic script listing PortAudio host APIs/devices | Top-level script | Inspected |
| `pyproject.toml` | Project metadata, Python `>=3.12`, dependencies (`google-genai`, `sarvamai`, `sounddevice`, `numpy`, `python-dotenv`, `requests`) | `[project]`, `[tool.pytest.ini_options]` | Inspected |
| `.env.example` | Environment variable template (non-secret defaults) | — | Inspected |
| `README.md` | Phase 5 architecture and usage documentation | — | Inspected |
| `agents/pre_counselling_profile.json` | Pre-Counselling agent profile metadata | — | Inspected |
| `audio/audio_utils.py` | 16-bit PCM validation, mono collapse, linear resampling, RMS/peak | `validate_audio_config`, `resample_pcm_int16`, `to_int16_pcm`, `calculate_pcm_rms` | Inspected |
| `audio/microphone.py` | `sounddevice.InputStream` capture into bounded `asyncio.Queue` | `MicrophoneInput`, `list_input_devices`, `get_windows_mic_mute_state` | Inspected |
| `audio/speaker.py` | Interruptible 50 ms chunked WAV playback via `asyncio.to_thread` | `SpeakerPlayer`, `PlaybackResult`, `_prepare_output_array` | Inspected |
| `audio/vad.py` | Local RMS VAD with preroll + energy-gated barge-in detector | `VoiceActivityDetector`, `BargeInDetector`, `VADDecision` | Inspected |
| `config/settings.py` | `.env` loading, validation, typed `Settings` dataclass | `Settings`, `load_settings`, `ConfigurationError` | Inspected |
| `config/logger.py` | Console + UTF-8 file logging with credential redaction filter | `setup_logging`, `_CredentialRedactionFilter` | Inspected |
| `conversation/state.py` | Finite-state machine and monotonic `generation_id` fencing | `ConversationState`, `ConversationStateManager`, `ALLOWED_TRANSITIONS` | Inspected |
| `conversation/filters.py` | Conservative filler/punctuation transcript filtering | `is_punctuation_only`, `sanitize_partial_transcript`, `is_meaningless_filler` | Inspected |
| `engine/conversation_engine.py` | Unified turn orchestration, prompt composition, output gating | `ConversationEngine`, `WorkflowRoleAdapter`, `compose_system_instruction` | Inspected |
| `engine/post_admission_adapter.py` | Post-Admission stage/context adapter with `SecurityPolicy` | `PostAdmissionContextAdapter`, `build_post_admission_runtime_context` | Inspected |
| `engine/pre_counselling_adapter.py` | Pre-Counselling stage/intent adapter | `PreCounsellingAdapter`, `_classify_pre_counselling_intent` | Inspected |
| `engine/post_call_summary.py` | Stateless post-call summary generation & JSON export | `generate_post_call_summary`, `export_post_call_summary_json`, `parse_llm_summary_json` | Inspected |
| `engine/agent_config.py` | Agent profile loading & settings overrides | `AgentProfile`, `load_agent_profile_from_file`, `apply_agent_profile_to_settings` | Inspected |
| `engine/prompt_loader.py` | Relative/UTF-8 prompt loading and validation | `load_agent_prompt`, `resolve_prompt_path`, `LoadedPrompt` | Inspected |
| `llm/base.py`, `llm/models.py`, `llm/errors.py` | Provider protocol, request/response models, error classification | `LLMProvider`, `LLMRequest`, `LLMResponse`, `classify_llm_error` | Inspected |
| `llm/router.py` | Primary/fallback routing, retry policy, shared bounded history | `FallbackLLMRouter` | Inspected |
| `llm/providers/gemini.py` | `GeminiProvider` adapter over `GeminiLLM` | `GeminiProvider` | Inspected |
| `services/gemini_llm.py` | Gemini Interactions API client (`store=False`, 503 retries) | `GeminiLLM`, `ConversationTurn`, `build_input_steps` | Inspected |
| `services/sarvam_stt.py` | Sarvam Saaras v4 WebSocket streaming STT client | `SarvamSTT`, `TranscriptEvent` | Inspected |
| `services/sarvam_tts.py` | Sarvam Bulbul v4 Flash HTTP TTS client & WAV decoder | `SarvamTTS`, `TTSResult`, `split_tts_text`, `decode_tts_audio` | Inspected |
| `security/input_gate.py` | Authoritative Python identity & negation/contradiction gate | `InputSecurityGate`, `classify_identity_against_names`, `_has_safety_negation_token` | Inspected |
| `security/output_gate.py` | Post-LLM privacy firewall & metadata tag stripper | `OutputSecurityGate`, `OutputGateResult` | Inspected |
| `security/normalization.py` | Unicode NFC normalization & `[WORKFLOW_STATE]` parser | `normalize_for_privacy_check`, `strip_and_parse_workflow_metadata` | Inspected |
| `security/policy.py`, `security/state.py` | Immutable security policy & mutable session security flags | `SecurityPolicy`, `SecurityState` | Inspected |
| `storage/database.py` | Non-blocking single-worker SQLite WAL persistence | `SQLiteCallStorage` | Inspected |
| `storage/models.py` | Storage records, secret redaction, call ID sanitization | `CallSessionRecord`, `CallMessageRecord`, `sanitize_error_message` | Inspected |
| `storage/reporting.py` | JSON/CSV session & aggregate report exports | `export_session_json`, `export_calls_csv`, `export_transcripts_csv` | Inspected |
| `workflows/post_admission.py` | Legacy/programmatic Post-Admission workflow state machine | `PostAdmissionWorkflow` | Inspected |
| `workflows/context_builder.py` | Stage-scoped trusted runtime context serializer | `build_trusted_runtime_context` | Inspected |
| `workflows/stages.py`, `workflows/models.py` | Stage enums, transitions, student/mentor/document models | `PostAdmissionStage`, `StudentContext`, `WorkflowSessionState` | Inspected |
| `prompts/*.txt` | System and summary prompts | `sara_system_prompt.txt`, `pre_counselling_*.txt`, `post_admission_summary_prompt.txt` | Inspected (`sara_system_prompt.txt` full; others existence/size) |
| `tests/test_*.py` | 29 pytest test suites (unit, security, integration, connection) | — | Inspected (targeted) |

### Unused, Duplicated, Legacy, or Disconnected Modules
1. **`list_mics.py`**: Standalone script with no `main` guard; unreferenced anywhere, superseded by `main.py --list-devices`.
2. **`FallbackLLMRouter` fallback path (`main.py:2037–2058`, `config/settings.py:93–97`)**: `FALLBACK_LLM_*` settings are validated, but only `GeminiProvider` exists in `llm/providers/` and `main.py` raises `LLMConfigurationError` if `fallback_llm_enabled` is `True`.
3. **`Settings.primary_llm_retry_limit` (`config/settings.py:92`)**: Ignored by `main.py:2055`, which hardcodes `primary_retry_limit=0` on `FallbackLLMRouter` while `GeminiLLM` runs its own 503 retry loop (`DEFAULT_MAX_503_RETRIES=2`).
4. **`WorkflowRoleAdapter` (`engine/conversation_engine.py:130–222`) & `PostAdmissionWorkflow` (`workflows/post_admission.py`)**: CLI `run()` only uses `PostAdmissionContextAdapter` (`main.py:2791–2799`); `PostAdmissionWorkflow` is only reachable programmatically/in tests.
5. **Shadowed/dead code in `workflows/stages.py` (`L9–14`, `L30–199`)**: Imports `_THIRD_PARTY_RELATION_TOKENS`, `_TOKEN_RE`, `_WRONG_PERSON_PHRASES` from `security.input_gate` then immediately redefines them; `_BARE_AMBIGUOUS_TOKENS`, `_EXPLICIT_SELF_CONFIRM_PHRASES`, `_NEGATION_TOKENS`, and `_SAFE_AFFIRMATION_TOKENS` are unused.
6. **Disconnected `call_sessions.conversation_summary` column (`storage/database.py:49, 349–430`)**: Defined in SQLite schema and `CallSessionRecord`, never populated by `finalize_session()` (summary runs afterward and writes only to `exports/*.json`).
7. **Unused imports/params in `main.py`**: `LLMServiceError` (`L57`), `OutputGateResult` (`L61`), `GeminiServiceError` (`L71`); `_llm_tts_worker` parameters `security_gate` / `security_state` (`L1261–1262`) are never passed by `run_realtime_stt`.

---

## 4. Architecture Overview

The runtime is a single-process Python 3.12 `asyncio` application with one dedicated background thread for PortAudio speaker output (`asyncio.to_thread`), one PortAudio C-callback thread for microphone capture (`call_soon_threadsafe`), and one dedicated thread for SQLite writes/reads (`ThreadPoolExecutor(max_workers=1)`).

**Core Runtime Tasks (`run_realtime_stt` + `_run_streaming_session`):**
- `gate_task` (`_gate_microphone_audio`): Consumes `raw_audio_queue`, runs half-duplex echo suppression + `BargeInDetector` during `playback_active`, or `VoiceActivityDetector` otherwise, and pushes chunks to `stt_audio_queue`.
- `sender_task` (`SarvamSTT.stream_audio`): Consumes `stt_audio_queue`, Base64-encodes PCM, and sends over the persistent Sarvam WebSocket.
- `receiver_task` (`SarvamSTT.receive_transcripts`): Receives Sarvam events and calls `_TerminalPipelineDisplay.handle_event()`, which tracks utterance lifecycles and pushes finalized transcripts to `transcript_queue`.
- `monitor_task` (`_monitor_microphone`): Polls `mic.is_active` and `mic.stream_error` every `0.5s`.
- `worker_task` (`_llm_tts_worker`): Plays opening greeting, consumes `transcript_queue`, runs `ConversationEngine.prepare_turn` → `generate_and_evaluate` → `_speak_tts_text`, and schedules async SQLite message persistence (`pending_storage_tasks`).

---

## 5. Complete Conversation Lifecycle (End-to-End Trace)

1. **Microphone initialization** (`main.py:1968–1986`, `audio/microphone.py:300–386`): Sync. `MicrophoneInput.resolve_device()` queries PortAudio, tests candidate sample rates/channels via `sd.check_input_settings()`, and selects e.g. `16000 Hz` or `48000 Hz` (`1 ch`, `int16`).
2. **Audio capture** (`audio/microphone.py:432–470, 472–526`): `mic.start(loop)` opens `sd.InputStream` with `100 ms` `blocksize`. PortAudio invokes `_audio_callback()` on its real-time C thread.
3. **Resampling & channel conversion** (`audio/audio_utils.py:110–181`): Sync inside `_audio_callback()`. `_to_mono_array()` averages channels if `>1`; `resample_pcm_int16()` linearly interpolates (`np.interp`) e.g. `48000 Hz` → `16000 Hz` little-endian `int16` bytes.
4. **Audio buffering & chunking** (`audio/microphone.py:388–430`): `_loop.call_soon_threadsafe(self._enqueue_chunk, ...)` pushes `100 ms` (`3200 B`) chunks onto `raw_audio_queue` (`asyncio.Queue(maxsize=50)`), dropping oldest on overflow.
5. **VAD & speech-start detection** (`main.py:748–779`, `audio/vad.py:80–120`): Async task `_gate_microphone_audio` runs `vad.process_chunk()`. Buffers `3` preroll chunks (`300 ms`); requires `>= 200 ms` (`2` chunks) above `VAD_RMS_THRESHOLD=160.0` before emitting `speech_started=True` and flushing preroll + candidate chunks to `stt_audio_queue`.
6. **Speech-end detection** (`audio/vad.py:121–165`): Continues forwarding chunks while `rms >= continue_threshold` (`88.0` when `160.0`), then counts `VAD_SILENCE_DURATION_MS=900 ms` (`9` chunks) of silence before emitting `speech_ended=True` (`USER_SPEAKING -> LISTENING`).
7. **Barge-in detection** (`main.py:668–730`, `audio/vad.py:256–368`): While `playback_active.is_set()`, `_gate_microphone_audio` drops mic chunks unless `speaker.is_playing` is True and `BargeInDetector` sees `2` consecutive chunks (`200 ms`) `>= max(800.0, min(playback_rms * 1.5, 1600.0), bg_noise * 2.5)`. On trigger: `state_manager.interrupt()`, `speaker.stop()`, `playback_active.clear()`, `vad.seed_speech()`, forwards `preserved` preroll chunks (`4` chunks).
8. **STT streaming connection** (`services/sarvam_stt.py:254–339`): Async persistent WebSocket (`saaras:v4`, `mode=codemix`, `stream_type=fast`, `endpointing=vad`, `linear16`, `16000 Hz`). `stream_audio()` sends chunks continuously as `RealtimeAudioInput`.
9. **Partial transcript generation** (`services/sarvam_stt.py:341–377`, `main.py:559–569`): `receive_transcripts` dispatches `partial` to `handle_event()`, which tracks `utterance_idx` (`"started"`), resets silence timer, and prints `[PARTIAL]` (display-only; never triggers LLM).
10. **Final transcript generation** (`main.py:571–636`): Sarvam server VAD emits `vad_speech_end` followed by `final`.
11. **Transcript filtering & stale utterance handling** (`main.py:577–614`, `conversation/filters.py:51–81`): Deduplicates by `(utterance_idx, text)` and `_seen_utterance_set`; discards `stale` or `<= _stale_watermark_idx` pre-playback utterances; filters punctuation/meaningless fillers; enqueues `(turn_id, gen_id, text)` onto `transcript_queue` (`maxsize=20`).
12. **Identity & security checks** (`engine/conversation_engine.py:353–417`, `security/input_gate.py:257–507`): Sync, in-memory. `_llm_tts_worker` calls `ConversationEngine.prepare_turn()`, which runs `InputSecurityGate.evaluate()` (strict full-name + token-aware Devanagari/English negation check). Pre-verification or wrong-person produces a deterministic `forced_reply` (zero LLM call).
13. **Conversation history construction** (`llm/router.py:285–328`, `services/gemini_llm.py:324–347`): Sync/async under `self._request_lock`. `FallbackLLMRouter` passes `system_prompt` + bounded `self._history` (`max_history_turns * 2`) + current `user_text` to `GeminiProvider`.
14. **LLM request creation & generation** (`services/gemini_llm.py:349–457`): Async (`aio.interactions.create` or `asyncio.to_thread` fallback). Non-streaming `interactions.create(..., store=False)` with `45s` timeout (+`2.0s` `wait_for`, +`2.5s` in `GeminiProvider`) and up to `2` retries on HTTP `503`.
15. **Response streaming:** **Not implemented** (waits for complete LLM response).
16. **Output security gate** (`engine/conversation_engine.py:539–570`, `security/output_gate.py:94–196`): Sync. Strips `[WORKFLOW_STATE]`, redacts secrets, checks `never_disclose_values` and pre-verification `protected_values`, and syncs/resets LLM history if blocked/sanitized.
17. **TTS request creation & audio generation** (`main.py:855–960`, `services/sarvam_tts.py:283–373`): Async HTTP call (`AsyncSarvamAI.text_to_speech.convert`) for the complete reply (`bulbul:v4-flash`, `aparna_hi_customer`, `wav`, `30s` timeout). Splits only if `> 2400` chars. **Non-streaming**: waits for complete audio.
18. **Audio buffering & speaker playback** (`audio/speaker.py:173–303`): `SpeakerPlayer.play()` acquires `_play_lock` and runs `_play_blocking()` in `asyncio.to_thread`, writing `50 ms` `int16` blocks to `sd.OutputStream`.
19. **Playback completion & next-turn readiness** (`main.py:983–1015`): Waits `TTS_POST_PLAYBACK_DELAY_SECONDS=0.35s`, calls `mark_open_utterances_stale()`, clears `playback_active`, transitions `SPEAKING -> LISTENING`, and updates `tracker.mark_activity()`.
20. **Call termination** (`main.py:1718–1723, 2286–2442`): `CALL_CLOSURE` sets `stop_event`, cancels `worker_task` and streaming tasks, drains `pending_storage_tasks`, finalizes SQLite session.
21. **Post-call summary & export** (`main.py:1069–1211, 2415–2431`, `engine/post_call_summary.py:793–924`): Runs sequentially in `finally` before closing resources; up to `15s` isolated summary LLM call (or deterministic/redacted fallback) + sync JSON write to `exports/`.

---

## 6. Component-by-Component Technical Analysis (Table A)

| Component | File | Responsibility | Current implementation | Status |
|---|---|---|---|---|
| Microphone Capture | `audio/microphone.py` | 16-bit PCM capture & resampling | `sd.InputStream` + `to_int16_pcm` → `asyncio.Queue(50)` | Verified |
| Local VAD & Barge-In | `audio/vad.py` | Speech gating & interruption detection | RMS threshold (`160`), `200 ms` onset, `900 ms` silence, `2`-chunk barge-in | Verified |
| Streaming STT | `services/sarvam_stt.py` | Persistent Saaras v4 WebSocket | `saaras:v4`, `codemix`, `fast`, `endpointing=vad`, no flush sent | Verified |
| Display & Utterance Gate | `main.py` | Transcript dedup & stale-utterance filter | Bounded `256` dict + monotonic `_stale_watermark_idx` | Verified |
| Conversation Engine | `engine/conversation_engine.py` | Turn prep, LLM call, output gate | Serial per-turn orchestration + `generation_id` checks | Verified |
| LLM Router & Client | `llm/router.py`, `services/gemini_llm.py` | Gemini Interactions API (`store=False`) | Non-streaming `interactions.create`, `gemini-4-hydrogen`, `45s` timeout | Verified |
| Security Gates | `security/input_gate.py`, `security/output_gate.py` | Identity verification & privacy firewall | Deterministic token/regex checks; `output_gate` re-normalizes per value | Verified |
| TTS Client | `services/sarvam_tts.py` | Bulbul v4 Flash audio synthesis | Non-streaming HTTP `text_to_speech.convert` (`wav`, `30s` timeout) | Verified |
| Speaker Output | `audio/speaker.py` | Interruptible WAV playback | `asyncio.to_thread` + `50 ms` `sd.OutputStream.write()` | Verified |
| Persistence & Summary | `storage/database.py`, `engine/post_call_summary.py` | SQLite WAL & post-call JSON | 1-thread `ThreadPoolExecutor` (`queue=256`); summary runs at shutdown | Verified |

---

## 7. End-to-End Latency Breakdown

| Stage | Current implementation | Potential latency source | Evidence | Optimization opportunity |
|---|---|---|---|---|
| Microphone capture | `100 ms` `sd.InputStream` blocksize | Fixed `100 ms` framing delay | `config/settings.py:118` | Reduce to `40–60 ms` (valid `20..500 ms`) |
| Audio buffering | `raw_audio_queue(50)` + `stt_audio_queue(50)` | Negligible (`queue_size=0–1` in logs) | `audio/microphone.py:195`, `main.py:1827` | Keep bounded |
| VAD | `200 ms` onset + `300 ms` preroll | `200 ms` local gating (preroll preserves onset) | `config/settings.py:123,125` | Minor (`100–200 ms`) |
| End-of-speech detection | `900 ms` local silence + Sarvam `vad` | **Major:** `900 ms` wait + server VAD lag | `config/settings.py:124`, `services/sarvam_stt.py:270` | Tune `600–700 ms` / send `RealtimeSpeechEnd` |
| STT | Persistent WebSocket (`saaras:v4`, `fast`) | Network RTT + server finalization | `services/sarvam_stt.py:265–273` | **Not verified** (needs timing) |
| Final transcript delivery | `handle_event()` → `transcript_queue(20)` | Negligible in-process queue | `main.py:571–636, 2085` | None needed |
| Security checks | `InputSecurityGate` + `OutputSecurityGate` | Re-normalizing `protected_values` every turn | `security/output_gate.py:49–62, 160–174` | Pre-normalize policy values in `__init__` |
| Conversation preparation | `PostAdmissionContextAdapter.prepare_turn` | Negligible (`<1 ms` in-memory) | `engine/post_admission_adapter.py:572` | None needed |
| LLM | Non-streaming `interactions.create` | **Critical:** Waits for 100% completion | `services/gemini_llm.py:395–415` | Switch to streaming LLM |
| First response token | Not streamed | **Critical:** Blocked until full response | `services/gemini_llm.py:395` | Stream tokens/sentences immediately |
| TTS | Non-streaming `text_to_speech.convert` | **Critical:** Waits for full WAV synthesis | `services/sarvam_tts.py:322–335` | Sentence-level pipelined TTS (or streaming TTS) |
| First audio chunk | Entire WAV decoded before `play()` | **Critical:** Blocked until full WAV ready | `services/sarvam_tts.py:342`, `main.py:973` | Play first sentence while synthesizing next |
| Playback startup | `asyncio.to_thread` + `50 ms` `OutputStream` | Thread wakeup + `check_output_settings` per call | `audio/speaker.py:159, 189–212` | Cache resolved output device config |
| Complete response playback | Sequential `50 ms` chunk writes | Normal playback duration | `audio/speaker.py:19, 213` | Sentence-level queuing |
| Next-turn readiness | `post_playback_delay_s = 0.35s` | **Artificial `350 ms` sleep** before clearing guard | `config/settings.py:114`, `main.py:987–988` | Tune down (`0.15–0.20s`) or adaptive tail |

### Key Latency Distinctions (Measurement Status)
1. **Turn-end latency** (user's final word → agent starts responding): **Not verified** (missing word-end timestamp; structurally `>= Sarvam endpointing + LLM + TTS`).
2. **First-token latency** (LLM request → first token): **Not verified** (non-streaming API; only total `GeminiLLM` wall-clock is logged).
3. **First-audio latency** (TTS initiated → first audible frame): **Not verified** (only total `SarvamTTS` HTTP duration is logged, e.g. `1.15s–2.53s` in `agent.log`).
4. **Total response latency** (user speech end → first audible audio): **Not verified** across percentiles; single observed turns in `agent.log` show ~`1s` STT finalization + `0.95s` Gemini + `1.15s–2.53s` TTS = ~`3.1s–4.5s`.
5. **Turn-taking latency** (agent playback end → ready for next user turn): **`>= 350 ms`** (`TTS_POST_PLAYBACK_DELAY_SECONDS=0.35` fixed sleep before `playback_active.clear()`).

---

## 8. STT Audit — Sarvam Saaras v4

- **Persistent WebSocket:** Yes, `SarvamSTT.connect()` opens one WebSocket reused across all turns until error/close.
- **Chunk transmission:** Continuous `100 ms` PCM chunks whenever `not playback_active` and local VAD is in speech (or `VAD_ENABLED=false`).
- **Partials:** Received and sanitized for terminal display only; never trigger LLM or speculative work.
- **Speech-end signaling:** **Not sent** between turns. Although the installed `sarvamai` SDK exposes `send_realtime_speech_end(RealtimeSpeechEnd)` and `send_realtime_flush(RealtimeFlush)`, `SarvamSTT` relies solely on `endpointing="vad"` (`sarvam_stt.py:270`).
- **Duplicate/stale handling:** Handled cleanly by `_TerminalPipelineDisplay` (`MAX_TRACKED_UTTERANCES=256`, `_stale_watermark_idx`, `_seen_utterance_set`).

---

## 9. LLM Audit — Gemini & Fallback Routing

- **Active Model:** `GEMINI_MODEL=gemini-4-hydrogen` (`config/settings.py:86`, `.env.example:4`).
- **Client Reuse & Connection:** Single `genai.Client` reused across turns; `store=False` stateless Interactions API (`services/gemini_llm.py:267, 398`).
- **History & Prompt:** Full bounded history (`max_history_turns=10`, up to 20 messages) + system instruction + stage-scoped `TRUSTED RUNTIME CONTEXT` sent on every turn.
- **Non-streaming & Serialized:** `interactions.create()` waits for the full reply; `_request_lock` (`asyncio.Lock`) serializes calls.
- **Retry/Fallback Overhead:** SDK retries disabled (`attempts=1`); `GeminiLLM` retries HTTP `503` up to `2` times (`1s`, `2s` + jitter). `FallbackLLMRouter` has `fallback_enabled=False` (`fallback=None`).
- **Incremental generation:** Not currently supported; `GeminiLLM` returns `str` only after complete generation.

---

## 10. TTS & Audio Playback Audit

- **Invocation:** Once per complete reply via `SarvamTTS.synthesize()` (`bulbul:v4-flash`, `aparna_hi_customer`, `wav`). Only splits if `len(text) > 2400` chars (`services/sarvam_tts.py:33`).
- **Streaming:** **Not implemented**; waits for full HTTP response, decodes full WAV, then calls `SpeakerPlayer.play()`.
- **SpeakerPlayer:** Non-blocking to event loop (`asyncio.to_thread`), writes `50 ms` chunks, supports immediate abort (`stream.abort()`, `<= 50 ms` stop latency).
- **Per-playback overhead:** `_resolve_output_config()` (`audio/speaker.py:102–171`) re-queries `sd.query_devices()` and `sd.check_output_settings()` on every single `play()` call instead of caching the resolved output config.
- **Cancellation:** `speaker.stop()` + `should_continue(gen_id)` aborts playback immediately, though an in-flight `SarvamTTS.synthesize()` HTTP request is only discarded *after* it returns (`main.py:944–951`) unless cancelled at shutdown.

---

## 11. VAD, Barge-In & Natural Turn-Taking

- **Onset:** `200 ms` (`2` chunks) above `160.0` RMS; `300 ms` preroll preserves first syllables.
- **Barge-in:** Triggers in `200 ms` (`2` chunks) above `max(800.0, min(playback_rms * 1.5, 1600.0), bg_noise * 2.5)`, stops speaker within `<= 50 ms`, calls `vad.seed_speech()`, and forwards `4` preserved chunks (`400 ms`).
- **Echo Guard:** Half-duplex suppression during `playback_active` + `0.35s` post-playback tail delay prevents acoustic echo from entering STT.
- **Trade-off:** `900 ms` local silence timeout + `350 ms` post-playback delay improve stability against cutting off mid-thought pauses or speaker tail echo, at the cost of ~`1.25s` of structural waiting.

---

## 12. Async & Concurrency Audit

- **Well-isolated:** PortAudio callbacks, `SpeakerPlayer` blocking writes (`to_thread`), and SQLite (`ThreadPoolExecutor(max_workers=1)`) do not block the `asyncio` event loop.
- **Unnecessary serialization:**
  1. `_llm_tts_worker` processes `LLM → OutputGate → TTS → Speaker` strictly sequentially per turn.
  2. `SpeakerPlayer._resolve_output_config()` re-queries PortAudio on every playback.
  3. `_finalize_and_export_post_call_summary()` runs synchronously inside `finally` at shutdown (up to `15s` LLM timeout + sync file I/O).
- **Safe overlap opportunity:** Pipeline LLM sentence streaming directly into TTS synthesis (sentence 1 TTS starts as soon as sentence 1 finishes generating, while LLM generates sentence 2; sentence 1 plays while sentence 2 synthesizes), gated by `generation_id` and `OutputSecurityGate` per-sentence/chunk.

---

## 13. Security Versus Latency

- **Input Gate (`security/input_gate.py`):** $O(N)$ token/regex checks (`< 1 ms`). Must **never** be bypassed or run on unverified partial transcripts.
- **Output Gate (`security/output_gate.py`):** Runs after LLM response; **redundant** $O(K \cdot (N + M))$ and $O(P \cdot (N + M_p))$ string normalizations because `never_disclose_values` and `protected_values` are re-normalized on every turn (`output_gate.py:49–62, 160–174`). Pre-normalizing in `OutputSecurityGate.__init__()` reduces this to a fast $O(N)$ scan without weakening any privacy guarantee.
- **Streaming + Security:** If LLM streaming is adopted later, pre-verification turns can remain deterministic/non-streamed (already `forced_reply`, `0 ms` LLM latency!), and post-verification streaming chunks must still pass `OutputSecurityGate` (at minimum `never_disclose_values` such as mentor phone) before TTS!

---

## 14. Existing Instrumentation & Observability (Table D: Measurement Gaps)

Logs record wall-clock second-resolution timestamps (`%(asctime)s`, no milliseconds) for `VAD speech start`, `VAD speech end`, `Final transcript`, `Gemini response in Xs`, `Sarvam TTS succeeded in Xs`, `Starting/Finished speaker playback`, and `Barge-in triggered`.

| Metric | Required timestamps | Currently available? | Instrumentation needed |
|---|---|---|---|
| **Turn-end latency** | `t_vad_speech_end`, `t_playback_start` (correlated by `turn_id`) | **No** (no `turn_id` on VAD, no ms precision) | `time.perf_counter()` per `turn_id` at VAD end & playback block 0 |
| **LLM First-token (TTFT)** | `t_llm_req`, `t_llm_first_token`, `t_llm_done` | **No** (non-streaming; total only) | Streaming LLM `t_llm_first_token` |
| **TTS First-audio** | `t_tts_req`, `t_tts_first_audio` | **No** (total HTTP only) | `t_tts_first_audio` on first playable PCM chunk |
| **Total response latency** | `t_stt_final` + `t_llm` + `t_tts` + `t_play_start` | **Partial** (second-level logs only, no p50/p95/p99) | Structured `TurnLatencyMetrics` record → p50/p95/p99 summary |
| **Turn-taking latency** | `t_play_end`, `t_playback_cleared` | **Partial** (`0.35s` fixed config) | Monotonic `t_play_end` → `t_listening_resumed` |

---

## 15. Verified Bottlenecks (Table B)

| Priority | Bottleneck | Evidence | Expected impact | Risk |
|---|---|---|---|---|
| **P0** | Non-streaming LLM (`interactions.create`) | `services/gemini_llm.py:395–415` | High (waits for 100% of LLM text before TTS starts) | Medium (requires streaming + `OutputSecurityGate` alignment) |
| **P0** | Non-streaming, full-turn TTS (`text_to_speech.convert`) | `services/sarvam_tts.py:322–342`, `main.py:973` | High (waits for 100% of WAV audio before playback starts) | Medium (requires sentence-pipelined TTS queue) |
| **P1** | `900 ms` local VAD silence + uncoordinated server VAD | `config/settings.py:124`, `services/sarvam_stt.py:270` | High (`~0.9–1.0s` end-of-speech wait every turn) | Medium (cutting too low risks mid-sentence splits) |
| **P1** | Fixed `0.35s` post-playback delay | `config/settings.py:114`, `main.py:987–988` | Medium (`350 ms` dead air every turn) | Low–Medium (echo tail bleed if reduced too far) |
| **P2** | Re-querying PortAudio devices on every `SpeakerPlayer.play()` | `audio/speaker.py:102–171, 189` | Low–Medium (OS audio query overhead on every utterance) | Low (cache per `SpeakerPlayer` instance) |
| **P2** | Redundant `OutputSecurityGate` re-normalization | `security/output_gate.py:49–62, 160–174` | Low (CPU overhead per turn) | Very Low |

---

## 16. Potential Bottlenecks Requiring Measurement

1. **Sarvam STT server-side endpointing delay** (`endpointing="vad"` vs `send_realtime_speech_end`): **Not verified** without live `perf_counter()` instrumentation.
2. **Gemini `gemini-4-hydrogen` TTFT vs total generation time**: **Not verified** (currently only total `0.95s` observed in `agent.log`).
3. **Sarvam Bulbul v4 Flash per-sentence vs full-reply synthesis time**: **Not verified** (observed `1.15s–2.53s` for full replies in `agent.log`).
4. **Audio chunk duration (`100 ms` vs `40–60 ms`)**: **Not verified** whether smaller chunks measurably improve STT partial/final responsiveness.

---

## 17. Prioritized Optimization Roadmap (Table C)

| Phase | Task | Files affected | Dependencies | Validation |
|---|---|---|---|---|
| **P0-1 (Measure)** | Add monotonic `perf_counter()` `TurnLatencyMetrics` (p50/p95/p99) | `main.py`, `services/*` | None | Offline unit test + 10-turn live baseline |
| **P0-2 (LLM+TTS Pipeline)** | Stream Gemini text → sentence splitter → pipelined `SarvamTTS` & `SpeakerPlayer` queue (post-verification turns, keeping `OutputSecurityGate` + `generation_id` abort) | `services/gemini_llm.py`, `llm/router.py`, `main.py`, `audio/speaker.py` | P0-1 baseline | Offline mocked streaming + barge-in tests |
| **P1-1 (Endpointing)** | Tune `VAD_SILENCE_DURATION_MS` (e.g., `600–700 ms`) & evaluate `send_realtime_speech_end` on local VAD end | `config/settings.py`, `services/sarvam_stt.py`, `main.py` | P0-1 baseline | Live Hindi/Hinglish/English turn-taking test |
| **P1-2 (Turn-taking)** | Reduce `TTS_POST_PLAYBACK_DELAY_SECONDS` (e.g., `0.15–0.20s`) & cache `SpeakerPlayer._resolve_output_config()` | `config/settings.py`, `audio/speaker.py` | Barge-in echo check | Echo-rejection test on Device 18 |
| **P2-1 (Gate/Cleanup)** | Pre-normalize `SecurityPolicy` values in `OutputSecurityGate.__init__`; remove dead code | `security/output_gate.py`, `workflows/stages.py`, `main.py` | None | Full offline test suite (`pytest`) |

---

## 18. Proposed Target Architecture & Decisions (Table E)

**Can the current pure-Python `asyncio` architecture achieve the objective?**  
**Yes.** Replacing the framework with LiveKit/Pipecat/WebRTC is **not** required for a single-user local-mic/speaker voice agent. Converting the serial `LLM → TTS → Speaker` stage into a **streaming sentence-level pipeline** (with `generation_id` cancellation and `OutputSecurityGate` enforcement) addresses the dominant latency bottleneck directly inside the existing `asyncio` architecture.

| Decision | Recommendation | Reason | Trade-off |
|---|---|---|---|
| Framework | Keep pure-Python `asyncio` + `sounddevice` | Low overhead, deterministic security, 528 passing tests | Local desktop audio only (no WebRTC browser transport) |
| LLM → TTS | Sentence-level streaming pipeline | Cuts first-audio wait from `(full LLM + full TTS)` to `(first sentence LLM + first sentence TTS)` | Requires sentence-level `OutputSecurityGate` buffering for `never_disclose_values` |
| Pre-verification turns | Keep deterministic `forced_reply` | Already `0 ms` LLM latency and 100% privacy-safe | None |
| Security gates | Keep Python-authoritative; pre-normalize `OutputSecurityGate` | Zero compromise on privacy/identity | Negligible (`<1 ms`) |

---

## 19. Target Architecture Diagram (Critical Path)

```mermaid
flowchart LR
    Mic["MicrophoneInput (40-100ms PCM)"] --> Gate["_gate_microphone_audio (VAD / Barge-In)"]
    Gate --> STT["SarvamSTT (Persistent WebSocket)"]
    STT --> Display["Utterance Lifecycle Gate (Stale Filter)"]
    Display --> Engine["ConversationEngine + InputSecurityGate"]
    Engine -->|Pre-verified: 0ms LLM| TTSQueue
    Engine -->|Verified: Streaming| LLM["Gemini Streaming (Sentence Splitter)"]
    LLM --> OutGate["OutputSecurityGate (Per-Sentence)"]
    OutGate --> TTSQueue["Async Sentence Queue (generation_id fenced)"]
    TTSQueue --> TTS["SarvamTTS (Sentence HTTP / Stream)"]
    TTS --> Play["SpeakerPlayer (50ms Abortable Blocks)"]
```

---

## 20. Risk Assessment

- **Premature sentence playback leaking protected info:** Mitigated by keeping pre-verification turns deterministic (`forced_reply`) and running `OutputSecurityGate` on every sentence before TTS.
- **Cut-off user speech from aggressive VAD tuning:** Mitigated by establishing P0-1 baseline metrics first and tuning `VAD_SILENCE_DURATION_MS` incrementally on Hinglish/Hindi pauses.
- **Echo trigger on reduced `post_playback_delay_s`:** Mitigated by validating on Device 18 Realtek WASAPI against `BargeInDetector` logs.

---

## 21. Validation Strategy

1. **Offline:** Run full `uv run --python 3.12 pytest -m "not live"` after any future optimization phase (preserving all 528+ tests, especially `test_identity_privacy_security.py` and `test_voice_engine.py`).
2. **Instrumented Benchmark:** Collect `TurnLatencyMetrics` across >= 20 live turns (English + Hindi + Hinglish + barge-in) to compare p50/p95/p99 before and after each phase.

---

## 22. Final Readiness Verdict

1. **Is the current architecture fundamentally suitable for fluent, low-latency conversations?** **Yes** — its `asyncio` + persistent STT WebSocket + 50 ms abortable playback + `generation_id` fencing are solid; it only needs incremental LLM→TTS pipelining and endpointing tuning.
2. **Five biggest verified latency bottlenecks:** (1) Non-streaming `GeminiLLM`, (2) Non-streaming full-reply `SarvamTTS`, (3) `900 ms` local VAD silence + uncoordinated server VAD, (4) `350 ms` fixed `TTS_POST_PLAYBACK_DELAY_SECONDS`, (5) Per-playback `SpeakerPlayer._resolve_output_config()` PortAudio re-querying.
3. **Bottlenecks that are hypotheses needing measurement:** Exact Sarvam STT server endpointing lag, Gemini `gemini-4-hydrogen` TTFT vs total time, Sarvam Bulbul v4 Flash per-sentence vs full-reply synthesis time, and `100 ms` vs `50 ms` chunk size impact.
4. **Single highest-impact improvement to implement first:** Add `TurnLatencyMetrics` instrumentation (to measure baseline), immediately followed by **sentence-level streaming LLM → pipelined TTS playback** for post-verification turns.
5. **Can we achieve the objective without replacing the current architecture?** **Yes.**
6. **Implementation phases:** Phase 1 (Instrumentation) → Phase 2 (Streaming LLM + Sentence-Pipelined TTS) → Phase 3 (VAD/Endpointing & Post-Playback Tail Tuning) → Phase 4 (`SpeakerPlayer` caching & `OutputSecurityGate` pre-normalization).
7. **What must never be compromised:** Python-authoritative identity verification (`InputSecurityGate`), pre-verification privacy (`protected_values` / deterministic `forced_reply`), `never_disclose_values` (`OutputSecurityGate`), wrong-person lockdown + Gemini history reset, and barge-in/stale-utterance safety.

**Overall Verdict:** **`PARTIALLY READY — MEASUREMENT GAPS`**
