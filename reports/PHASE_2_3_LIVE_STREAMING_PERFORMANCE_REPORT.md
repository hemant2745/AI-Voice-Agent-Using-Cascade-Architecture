# Phase 2.3 — Live Streaming Performance & Audio Gap Validation Report

**Project:** College Vidya Sara Voice Agent  
**Repository:** `D:\post admission tool python\College-Vidya-Post-Admission-Agent`  
**Status:** Ready for Manual Live Validation (No live provider calls or production edits performed in this phase)

---

## 1. Executive Verdict

**PRE-LIVE CHECK: READY FOR MANUAL LIVE VALIDATION**

Offline code inspection confirms that Phase 2.2 concurrent sentence streaming (`GeminiLLM.generate_reply_stream()` → `IncrementalSentenceSplitter` → `OutputSecurityGate` → `sentence_queue(8)` → single-worker `SarvamTTS.synthesize()` → `audio_queue(4)` → `SpeakerPlayer.play()`) preserves generation ownership, continuous `playback_active` / `SPEAKING` state, staged history commits, and 503 fallback storage contracts.

Live runtime performance—specifically Gemini `stream=True` SSE delta payloads, `first_audio_ms` reduction vs. the `3.08 s` Phase 1 baseline, and Windows WASAPI `inter_sentence_gap_ms`—remains **pending manual live execution**.

---

## 2. Exact Files and Functions Inspected

- [`main.py`](file:///D:/post%20admission%20tool%20python/College-Vidya-Post-Admission-Agent/main.py): `TurnLatencyMetrics`, `_speak_tts_text()`, `_speak_tts_stream()` (`_task_a_llm_and_split`, `_task_b_tts`, `_task_c_playback`), `_llm_tts_worker()`, `run_realtime_stt()`, `_parse_args()`
- [`services/gemini_llm.py`](file:///D:/post%20admission%20tool%20python/College-Vidya-Post-Admission-Agent/services/gemini_llm.py): `_extract_stream_event()`, `GeminiLLM.generate_reply_stream()`
- [`llm/providers/gemini.py`](file:///D:/post%20admission%20tool%20python/College-Vidya-Post-Admission-Agent/llm/providers/gemini.py): `GeminiProvider.generate_stream()`
- [`llm/router.py`](file:///D:/post%20admission%20tool%20python/College-Vidya-Post-Admission-Agent/llm/router.py): `FallbackLLMRouter.generate_stream()`, `FallbackLLMRouter.commit_streamed_turn()`
- [`engine/conversation_engine.py`](file:///D:/post%20admission%20tool%20python/College-Vidya-Post-Admission-Agent/engine/conversation_engine.py): `ConversationEngine.is_streaming_eligible()`, `evaluate_stream_sentence()`, `stream_llm_deltas()`, `finalize_streamed_turn()`
- [`conversation/sentence_splitter.py`](file:///D:/post%20admission%20tool%20python/College-Vidya-Post-Admission-Agent/conversation/sentence_splitter.py): `IncrementalSentenceSplitter.push()`, `flush()`, `reset()`
- [`tests/test_streaming_pipeline.py`](file:///D:/post%20admission%20tool%20python/College-Vidya-Post-Admission-Agent/tests/test_streaming_pipeline.py): Offline mocked pipeline test suite

---

## 3. Metric Definitions (Verified in `TurnLatencyMetrics`, `main.py`)

| Metric | Code Definition | Unit | Notes |
| :--- | :--- | :--- | :--- |
| `llm_ttft_ms` | `t_llm_first_token - t_llm_request` | `ms` | `None` on non-streaming/forced turns |
| `first_sentence_ms` | `t_first_sentence - t_llm_request` | `ms` | Time until 1st sentence enters `sentence_queue` |
| `first_tts_request_ms` | `t_tts_request - t_stt_final` | `ms` | Time from STT final to 1st `tts.synthesize()` call |
| `first_tts_ready_ms` | `t_tts_done - t_stt_final` | `ms` | Time from STT final to 1st `TTSResult` ready |
| `first_audio_ms` | `t_play_start - t_stt_final` | `ms` | **Primary KPI** (Phase 1 baseline: `~3080 ms`) |
| `inter_sentence_gap_ms` | Max `(t_next_play_start - prev_play_done)` | `ms` | Max gap between consecutive sentences in a turn |
| `total_turn_ms` | `t_playback_cleared - t_stt_final` | `ms` | STT final to `playback_active.clear()` |
| `tts_failures` | Count of `SarvamTTSError` in `_task_b_tts` | `int` | `0` on healthy turns |
| `interrupted` | `(not speak_ok) or was_interrupted` | `bool` | `True` on barge-in or error abort |
| `streaming_used` | `bool` | `bool` | `True` only when `_speak_tts_stream()` ran |

---

## 4. Live Test Procedure

Run from `D:\post admission tool python\College-Vidya-Post-Admission-Agent` using your configured microphone:

### Step 4.1 — Verify Microphone Device (Optional)
```powershell
cd "D:\post admission tool python\College-Vidya-Post-Admission-Agent"
.\.venv\Scripts\python.exe main.py --list-devices
```

### Step 4.2 — Pre-Counselling Mode (Streaming Active Turns)
```powershell
cd "D:\post admission tool python\College-Vidya-Post-Admission-Agent"
.\.venv\Scripts\python.exe main.py --agent sara_pre_counselling
```
Perform at least 5 turns covering:
1. Short confirmation (e.g., `"Haan ji, main bol raha hoon"`).
2. Multi-sentence English query (e.g., `"Can you explain the MBA admission process and fee structure in detail?"`).
3. Multi-sentence Hindi / Hinglish query (e.g., `"Mujhe online MBA ke placement support aur EMI options ke baare mein bataiye."`).
4. Mid-sentence barge-in: interrupt Sara while she is speaking Sentence 1 or Sentence 2, then ask a follow-up question.
5. Closure / end-of-call (`Ctrl+C` or `"Not interested"` farewell) to inspect the printed `Turn Latency Summary` table.

### Step 4.3 — Post-Admission Mode (Buffered Pre-Verification & `never_disclose` Safety)
```powershell
cd "D:\post admission tool python\College-Vidya-Post-Admission-Agent"
.\.venv\Scripts\python.exe main.py --student-file student_sample.json
```
Perform at least 5 turns covering:
1. Pre-verification turn (must stay buffered: `streaming_used: false`).
2. Identity verification turn + post-verification queries (short + long, Hindi/English/Hinglish).
3. Barge-in during Sara's response, followed by another turn.
4. End call cleanly to capture the `Turn Latency Summary` table.

---

## 5. Expected Log Evidence

Structured JSON latency lines (`INFO` level) in the session log file:
- **Streaming turn (Pre-Counselling):**
  `{"event": "turn_latency", "turn_id": 2, "forced_reply": false, "streaming_used": true, "stt_to_llm_ms": ..., "llm_ttft_ms": ..., "first_sentence_ms": ..., "llm_duration_ms": ..., "first_tts_request_ms": ..., "first_tts_ready_ms": ..., "tts_duration_ms": ..., "first_audio_ms": ..., "inter_sentence_gap_ms": ..., "total_turn_ms": ..., "queued_sentences": 2, "tts_failures": 0, "interrupted": false}`
- **Buffered / Forced turn (Post-Admission unverified / `never_disclose` active / `forced_reply`):**
  `"streaming_used": false` with `llm_ttft_ms: null`, `first_sentence_ms: null`, `inter_sentence_gap_ms: null`.
- **Console markers:**
  `[TURN 001] TTS generating audio...` → `[TURN 001] TTS audio generated successfully.` → `[TURN 001] Playing Sara's voice...` → `[TURN 001] Playback completed.` (once per turn, not duplicated per sentence).

Grep command after your live runs:
```powershell
Select-String -Path "D:\post admission tool python\College-Vidya-Post-Admission-Agent\logs\*.log" -Pattern '"event": "turn_latency"'
```

---

## 6. Security and Reliability Findings (Code-Verified)

- **Post-Admission unverified:** `is_streaming_eligible()` returns `False` → remains buffered via `generate_and_evaluate()`.
- **Post-Admission with `never_disclose_values`:** `is_streaming_eligible()` returns `False` → remains buffered so cross-sentence digit/contact leaks cannot occur.
- **Full-response validation before history commit:** `ConversationEngine.finalize_streamed_turn()` runs `OutputSecurityGate.evaluate(full_raw)` before `FallbackLLMRouter.commit_streamed_turn()`.
- **Static 503 fallback:** Pre-yield 503 runs `evaluate_output(GEMINI_503_FALLBACK_TEXT)`, speaks via `_speak_tts_text()`, persists `response_source="fallback"`, and does not mutate router history.
- **Stale audio prevention:** `_still_valid()` checks `active_state.is_generation_current(gen_id)` and `not active_engine.wrong_person_detected()` at every stage; turn-local queues are drained in `finally:`.

---

## 7. Known Limitations

- `google-genai==3.6.1` `InteractionSSEEvent` runtime delta field names have not yet been exercised against a live Gemini endpoint.
- `SpeakerPlayer.play()` opens and closes a PortAudio `sd.OutputStream` per sentence; if `inter_sentence_gap_ms` is audibly disruptive on Windows WASAPI, Phase 2.4/3 can evaluate `SpeakerPlayer.play_stream()`.

---

## 8. Performance Baseline Template (Fill After Live Run)

| Mode | Turn | `streaming_used` | `llm_ttft_ms` | `first_sentence_ms` | `first_audio_ms` | `inter_sentence_gap_ms` | `total_turn_ms` | `queued_sentences` | `interrupted` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pre-Counselling | 1 | | | | | | | | |
| Pre-Counselling | 2 | | | | | | | | |
| Pre-Counselling | 3 | | | | | | | | |
| Post-Admission | 1 | | | | | | | | |
| Post-Admission | 2 | | | | | | | | |

---

## 9. Evidence-Based Optimization Recommendations

*(To be completed only after live measurements are supplied and bottlenecks are classified across: Provider latency, LLM streaming latency, Sentence splitting delay, TTS synthesis latency, Queue/backpressure delay, Playback initialization delay, Inter-sentence playback gap, or Microphone/VAD delay.)*

---

## 10. Final Go/No-Go Decision

**PENDING USER LIVE LOGS** — Execute Section 4 commands and paste the `turn_latency` log lines + `Turn Latency Summary` table (and any audible gap/barge-in observations) to complete the Phase 2.3 decision gate.
