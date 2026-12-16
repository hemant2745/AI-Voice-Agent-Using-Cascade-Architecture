# Phase 2.5 — Post-Admission Sara: STT Accuracy & End-to-End Conversational Fluency Investigation Report

**Project:** `D:\post admission tool python\College-Vidya-Post-Admission-Agent`  
**Mode:** Read-only diagnostic investigation (no application source, prompts, configuration, or tests modified)  
**Verified Baseline Protected:** Microphone initialization, Sarvam STT/TTS connectivity, identity-first opening and identity verification, Python-authoritative student information, and Phase 2.4 barge-in interruption (`audio/vad.py`).

---

## 1. Executive Summary

The latest live Post-Admission session (`logs/agent.log`, `13:28:43–13:29:44`) demonstrates that the core Phase 2.4 voice-pipeline baseline is operational: two live barge-in interruptions (`13:28:49` and `13:29:36`) cleanly stopped speaker playback, preserved 4 audio onset chunks (`preserved_chunks=4`), incremented `generation_id` (`0 -> 1 -> 2`), and kept subsequent STT utterances flowing without crashes or echo lockouts.

However, end-to-end conversational fluency and perceived STT quality are degraded by four primary bottlenecks:

1. **All Post-Admission turns run non-streaming (`streaming_used: false`)**, forcing the pipeline to wait for the entire Gemini response (`~1.12–1.47 s`) and full-utterance Sarvam TTS synthesis (`~1.64–2.73 s`) before playing the first audio sample (`first_audio_ms` = **2,759–4,193 ms**).
2. **Overly long, monologue-like spoken responses (`14.72 s` to `20.96 s` audio duration)** invite frequent user barge-ins (e.g., Turn 3 interrupted at `7.70 s`), which in turn produce short truncated post-barge-in user fragments (`"हम लोग"` in Turn 4).
3. **Unstable streaming partial hypotheses (`"Gmail Arab Sharma"`, `"Amazon Prime Video"`-style hallucinations)** occur upstream in Sarvam `saaras:v4` (`stream_type="fast"`, `mode="codemix"`, `language="auto"`). Crucially, **Confirmed:** partials are *only* rendered to the terminal display (`_TerminalPipelineDisplay.handle_event()`) and never enter `ConversationEngine`, `GeminiLLM`, or `InputSecurityGate`. Still, partial instability hurts operator/user observability and correlates with premature or delayed VAD/endpointing boundaries on code-mixed Hindi-English speech.
4. **Delayed or fragmented STT finalization on code-mixed turns & missing observability metrics:** `logs/agent.log` records a ~12-second gap on Turn 3 (`vad_speech_start utterance=2` at `13:29:14` to `vad_speech_end utterance=2` at `13:29:26`, `final="हाँ जी।"`), and `TurnLatencyMetrics` starts measuring at `t_stt_final`, leaving speech-end-to-finalization latency and partial-vs-final drift unmeasured in structured logs.

**Good news on the baseline:** The verified Phase 2.4 barge-in mechanism in `audio/vad.py` is working as designed and **does not need to be modified**.

---

## 2. Complete STT Pipeline Architecture

1. **Microphone Capture & Local Gating (`main.py` — `_gate_microphone_audio()`, `audio/vad.py`):**
   - Captures `16000 Hz`, `1`-channel, `linear16` PCM in `100 ms` chunks (`config/settings.py` L116–118).
   - Local `VoiceActivityDetector` (`DEFAULT_VAD_RMS_THRESHOLD = 160.0`, `DEFAULT_VAD_MIN_SPEECH_DURATION_MS = 200`, `DEFAULT_VAD_SILENCE_DURATION_MS = 900`, `DEFAULT_VAD_PREROLL_CHUNKS = 3`) gates audio forwarded to `stt_audio_queue`.
   - When `playback_active` is true, barge-in detection evaluates `DEFAULT_BARGE_IN_RMS_THRESHOLD = 800.0`, `DEFAULT_BARGE_IN_ECHO_RATIO = 1.5`, and `DEFAULT_BARGE_IN_MIN_CONSECUTIVE_CHUNKS = 2`, preserving recent speech chunks (`preserved_chunks=4` observed in live barge-ins) on interruption so the user's opening syllable reaches STT.

2. **Sarvam Realtime STT Streaming (`services/sarvam_stt.py` — `SarvamSTT.connect()`, `stream_audio()`, `parse_event()`):**
   - Connects with `config/settings.py` defaults (L99–103):
     - `sarvam_stt_model = "saaras:v4"`
     - `sarvam_stt_language = "auto"`
     - `sarvam_stt_mode = "codemix"`
     - `sarvam_stt_stream_type = "fast"`
     - `sarvam_stt_endpointing = "vad"`
     - `encoding = "linear16"`, `sample_rate = "16000"`
   - `stream_audio()` (L298–320) drains `stt_audio_queue` and sends `100 ms` PCM chunks to Sarvam.
   - `parse_event()` (L157–252) normalizes server events into `TranscriptEvent`:
     - `RealtimeTranscriptPartial` -> `kind="partial"` (`text`, `language`, `utterance_idx`)
     - `RealtimeTranscriptFinal` -> `kind="final"` (`text`, `language`, `language_confidence`, `utterance_idx`)
     - `RealtimeVadSpeechStart` / `RealtimeVadSpeechEnd` -> `kind="vad_speech_start"` / `"vad_speech_end"`
     - `RealtimeSessionBegin` / `RealtimeSessionEnd` / `RealtimeError`

3. **Display, Stale-Utterance Filtering, and Enqueueing (`main.py` — `_TerminalPipelineDisplay.handle_event()`, `_enqueue_final_transcript()`):**
   - `kind="partial"` updates the live terminal line (`[PARTIAL] ...`) only; it is **not** persisted to `logs/agent.log` and **not** sent to the LLM worker queue.
   - `kind="vad_speech_start"` / `"vad_speech_end"` track open utterance IDs against playback watermarks (`mark_open_utterances_stale()`).
   - `kind="final"` passes playback/stale filtering and enters the sequential LLM/TTS worker queue via `_enqueue_final_transcript()`.

---

## 3. Complete Conversation-to-Audio Response Architecture

1. **Sequential Worker (`main.py` — `_llm_tts_worker()`):**
   - Dequeues finalized user transcripts one turn at a time in FIFO order, tagging each turn with the current `generation_id`.
2. **Post-Admission Workflow & Security Gates (`engine/post_admission_adapter.py`, `engine/conversation_engine.py`, `security/input_gate.py`, `security/output_gate.py`):**
   - `PostAdmissionContextAdapter` configures `never_disclose_values=(student.mentor.contact,)` (`engine/post_admission_adapter.py` L108–117).
   - `ConversationEngine.is_streaming_eligible()` returns `False` whenever `never_disclose_values` is non-empty so `OutputSecurityGate` can inspect the complete response before any audio is synthesized.
   - Deterministic identity classification / `prepare_turn()` handles ambiguous or identity-verification turns before Gemini is called.
3. **LLM Inference & Full-Response TTS (`_speak_tts_text()` / `_speak_tts_stream()`):**
   - Because `streaming_used: false`, Gemini completes the entire turn (`llm_duration_ms`), `OutputSecurityGate` validates the full text, and then Sarvam TTS (`bulbul:v4-flash`, `speaker="aparna_hi_customer"`) synthesizes the entire reply in one batch (`tts_duration_ms`) before `SpeakerPlayer` starts playback.
   - After playback ends (or is interrupted by barge-in), `DEFAULT_TTS_POST_PLAYBACK_DELAY_SECONDS = 0.35` guards the post-playback tail.

---

## 4. Root Causes Ranked by Impact and Confidence

| Rank | Root Cause | Confidence | Impact on Fluency / Accuracy |
| :--- | :--- | :--- | :--- |
| **1** | **Non-streaming full-turn LLM + full-turn TTS pipeline in Post-Admission (`streaming_used: false`)** | **Confirmed** | Causes **2.76–4.19 s** `first_audio_ms` latency; TTS batch synthesis accounts for **60–68%** of pre-audio wait. |
| **2** | **Long, multi-sentence monologue responses (`14.72–20.96 s` audio)** | **Confirmed** | Induces user barge-ins mid-reply (Turn 3 cut off at `7.70 s`), causing fragmented follow-up turns (`"हम लोग"`). |
| **3** | **Upstream Sarvam `saaras:v4` `fast` + `codemix` + `auto` partial-hypothesis instability on short/barge-in onsets** | **Confirmed** (code path) / **Likely** (acoustic cause) | Produces noisy partial text (`"Gmail Arab Sharma"`, `"Amazon Prime Video"`); does **not** corrupt LLM input (finals are clean), but degrades terminal UX and reflects early ASR decoding sensitivity. |
| **4** | **Code-mixed VAD / endpointing boundary mismatch (`900 ms` local silence vs. Sarvam `"vad"` endpointing)** | **Confirmed** (12 s gap in log) / **Likely** (endpointing interaction) | Turn 3 shows a 12-second span between `vad_speech_start utterance=2` (`13:29:14`) and `vad_speech_end utterance=2` (`13:29:26`) across a brief utterance (`"हाँ जी।"`), and Turn 4 finalized on a 2-word fragment (`"हम लोग"`). |
| **5** | **Missing observability for STT endpointing latency and partial-vs-final drift** | **Confirmed** | `TurnLatencyMetrics` begins at `t_stt_final`; `logs/agent.log` omits partial text, blocking quantitative tuning of endpointing and partial stability. |

---

## 5. Evidence from Logs and Source References

- **Latest live session (`logs/agent.log`, L17260–17404, `13:28:43–13:29:44`):**
  - **Turn 1 (`L17271–17276`):** Barge-in 1 triggered (`mic_rms=1270.0, peak=8079, noise_est=66.6, playback_rms=5825.2, threshold=800.0, consecutive=2/2, preserved_chunks=4`); `generation_id` `0 -> 1`; Turn 1 playback stopped (`duration=6.25s, interrupted=True`). `turn_latency`: `streaming_used: false`, `queue_wait_ms: 0.06`, `stt_to_llm_ms: 1.12`, `llm_duration_ms: 1132.19`, `tts_duration_ms: 2463.14`, `first_audio_ms: 3597.25`, `total_turn_ms: 9937.38`.
  - **Turn 2 (`L17279–17318`):** `vad_speech_end utterance=1` at `13:28:53`, `final utterance=1 lang=hi-IN`: `"जी मैं आरव शर्मा बात कर रहा हूँ, बताइए। अच्छा एक बात बताइए, मेरी classes कब से start होंगी?"` (`TURN 002`). Local `VAD speech end detected (speech_ms=2600, silence_ms=900)`. `turn_latency`: `streaming_used: false`, `queue_wait_ms: 0.04`, `stt_to_llm_ms: 0.37`, `llm_duration_ms: 1466.37`, `tts_duration_ms: 2725.16`, `first_audio_ms: 4192.53`, `total_turn_ms: 19544.16` (`audio_duration=14.72s`).
  - **Turn 3 (`L17320–17366`):** `13:29:13` local VAD speech start (`rms=1002.0`); `13:29:14` Sarvam `vad_speech_start utterance=2`; `13:29:15` local VAD speech end (`speech_ms=600, silence_ms=900`); `13:29:26` second local VAD speech start (`rms=172.5`) -> `13:29:26` Sarvam `vad_speech_end utterance=2` & `final utterance=2` (`"हाँ जी।"` -> `TURN 003`). Gemini took `1.12s` (`chars=336`), TTS `1.64s` (`audio_duration=20.96s`). Barge-in 2 triggered at `L17359–17360` (`mic_rms=944.6, peak=3606, noise_est=67.4, playback_rms=5947.4, threshold=800.0, consecutive=2/2, preserved_chunks=4`), `generation_id` `1 -> 2`, playback stopped (`duration=7.70s, interrupted=True`). `turn_latency`: `streaming_used: false`, `queue_wait_ms: 0.06`, `stt_to_llm_ms: 0.3`, `llm_duration_ms: 1119.26`, `tts_duration_ms: 1638.97`, `first_audio_ms: 2759.12`, `total_turn_ms: 10530.92`.
  - **Turn 4 (`L17367–17385`):** `13:29:36` `vad_speech_start utterance=3`, `13:29:38` `vad_speech_end utterance=3` -> `final utterance=3` (`"हम लोग"` -> `TURN 004`). Gemini `0.92s` (`chars=111`), TTS `1.14s` (`audio_duration=6.80s`).

- **Source References:**
  - `services/sarvam_stt.py`: `SarvamSTT.connect()` (L265–273), `parse_event()` (L157–252), `stream_audio()` (L298–320).
  - `config/settings.py`: `DEFAULT_SARVAM_STT_*` (L99–103), `DEFAULT_VAD_*` (L121–125), `DEFAULT_BARGE_IN_*` (L127–130).
  - `engine/post_admission_adapter.py`: `never_disclose_values=(student.mentor.contact,)` (L108–117).
  - `engine/conversation_engine.py`: `is_streaming_eligible()`.
  - `main.py`: `_TerminalPipelineDisplay.handle_event()` (L691–701), `_gate_microphone_audio()`, `_enqueue_final_transcript()`, `_llm_tts_worker()`, `TurnLatencyMetrics`.

---

## 6. STT Partial-versus-Final Transcript Analysis

- **Confirmed architectural isolation:** In `main.py` (`_TerminalPipelineDisplay.handle_event()`, L691–701), `kind="partial"` events only update the terminal UI (`[PARTIAL] ...`) and never pass to `ConversationEngine`, `InputSecurityGate`, or `GeminiLLM`. All conversational turns use `kind="final"` exclusively.
- **Why partials diverge from finals:**
  - `SarvamSTT.connect()` uses `stream_type="fast"` with `mode="codemix"` and `language_code="auto"`.
  - During the first few `100 ms` frames (especially right after a `preserved_chunks=4` barge-in onset or code-switched proper nouns like `[REDACTED_STUDENT_NAME]` / `"Gmail Arab Sharma"` / `"Amazon Prime Video"`), `fast` streaming hypotheses lack right-hand acoustic context and emit phonetically similar English brand/word guesses.
  - Once Sarvam receives full utterance context and finalizes (`RealtimeTranscriptFinal`), the final transcript recovers cleanly (e.g., Turn 2 `"जी मैं आरव शर्मा बात कर रहा हूँ..."`).
  - `sanitize_partial_transcript()` only cleans formatting/display characters and cannot correct upstream ASR word hypotheses.

---

## 7. Language and Code-Mixing Analysis

- **Observed behavior (`logs/agent.log`):**
  - Turn 2 (`lang=hi-IN`) seamlessly mixed Devanagari Hindi and English (`"मेरी classes कब से start होंगी?"`), showing that `mode="codemix"` with `language="auto"` produces accurate **final** transcripts when given sufficient speech duration (`speech_ms=2600`).
  - **Likely cause of partial drift:** With `language_code="auto"` and `stream_type="fast"`, short initial bursts (e.g., 400 ms post-barge-in onset or 1–2 word Hindi phrases) trigger English/Hinglish phonetic collisions in partial hypotheses before language identification stabilizes on `hi-IN`.
  - **Unverified (requires controlled A/B testing):** Whether `sarvam_stt_language="hi-IN"` (or `"en-IN"`) with `mode="codemix"` reduces early partial hallucinations without hurting English-heavy code-mixed utterances.

---

## 8. Barge-In-to-Next-Turn Continuity Analysis

- **Confirmed working baseline:** Both live barge-ins (`13:28:49` and `13:29:36`) incremented `generation_id` (`0 -> 1 -> 2`), stopped speaker playback immediately, preserved 4 onset chunks (`preserved_chunks=4`), and maintained valid `history_turns` (`2 -> 3 -> 4 -> 5`).
- **Continuity gap identified (Confirmed in logs):**
  - When the user interrupted Turn 3's 20.96 s monologue at `7.70 s`, the immediately following utterance (`utterance=3`) finalized after ~2 seconds as `"हम लोग"` (`TURN 004`).
  - **Why this feels choppy:**
    1. Sara's 20.96 s reply is too long for spoken turn-taking, forcing the user to interrupt mid-thought.
    2. When the user interrupts with a brief filler or start-of-thought (`"हम लोग"`), Sarvam's VAD endpointing finalizes that 2-word fragment immediately, triggering a full Gemini + TTS turn before the user finishes their actual question.
    3. Meanwhile, Turn 3 (`utterance=2`) also exhibited an unexplained 12-second span between `vad_speech_start` (`13:29:14`) and `vad_speech_end` (`13:29:26`) when local VAD closed at `13:29:15` (`speech_ms=600, silence_ms=900`) and Sarvam waited until a second `rms=172.5` event at `13:29:26` to finalize `"हाँ जी।"`.

---

## 9. End-to-End Latency Breakdown

Measured from `logs/agent.log` (`turn_latency` events):

| Turn | `streaming_used` | `queue_wait_ms` | `stt_to_llm_ms` | `llm_duration_ms` | `tts_duration_ms` | **`first_audio_ms`** | `audio_duration` | `total_turn_ms` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Turn 1** | `false` | `0.06` | `1.12` | `1,132.19` | `2,463.14` | **3,597.25** | `6.25 s` (barge-in) | `9,937.38` |
| **Turn 2** | `false` | `0.04` | `0.37` | `1,466.37` | `2,725.16` | **4,192.53** | `14.72 s` | `19,544.16` |
| **Turn 3** | `false` | `0.06` | `0.30` | `1,119.26` | `1,638.97` | **2,759.12** | `20.96 s` (`7.70 s` barge-in) | `10,530.92` |

**Key takeaway:** `queue_wait_ms` (`< 0.1 ms`) and `stt_to_llm_ms` (`<= 1.12 ms`) are negligible. **100% of the 2.76–4.19 s user-perceived silence** comes from sequential **non-streaming Gemini (`0.92–1.47 s`) + full-reply Sarvam TTS (`1.64–2.73 s`)**.

---

## 10. Existing Metrics vs. Missing Metrics

- **Existing metrics (`TurnLatencyMetrics` in `main.py`):**
  - `streaming_used`
  - `queue_wait_ms`
  - `stt_to_llm_ms`
  - `llm_duration_ms`
  - `tts_duration_ms`
  - `first_audio_ms`
  - `total_turn_ms`
- **Missing metrics (Confirmed gaps):**
  1. **STT endpointing / finalization latency:** Time from local `VAD speech end` (or Sarvam `vad_speech_end`) to `t_stt_final` is not tracked in `TurnLatencyMetrics`.
  2. **Partial-transcript telemetry:** Partial transcripts are printed to stdout only and never logged with utterance IDs, timestamps, or final-vs-partial diff stats in `logs/agent.log`.
  3. **Post-barge-in fragment / premature-endpointing counter:** No metric tracks short fragments (e.g., `<= 2` words) finalized right after a barge-in.

---

## 11. Minimal Recommended Fixes (Ordered by Priority)

1. **Priority 1 — Enable sentence-level / chunked TTS streaming (or safe streaming eligibility) for Post-Admission (`first_audio_ms` reduction):**
   - Currently `PostAdmissionContextAdapter` disables all streaming because `never_disclose_values` contains `student.mentor.contact`.
   - Instead of buffering the entire multi-sentence LLM + TTS response, stream Gemini text through a sentence-boundary buffer that runs `OutputSecurityGate` per completed sentence (checking `never_disclose_values` before sending each sentence to TTS), or synthesize sentence-by-sentence in `_speak_tts_stream()` so Sentence 1 plays in ~1.2–1.6 s instead of 3.6–4.2 s.
2. **Priority 2 — Enforce concise spoken-turn length in Post-Admission prompt/response shaping:**
   - Limit spoken Post-Admission replies to 1–2 short, natural conversational sentences (~5–8 s audio) with a clear check-in question, preventing 15–21 s monologues that trigger barge-ins.
3. **Priority 3 — Add STT endpointing latency & partial-vs-final diagnostic logging:**
   - Record `vad_end_to_stt_final_ms` in `TurnLatencyMetrics` and log partial-to-final progression (at `DEBUG` level, PII-safe) in `_TerminalPipelineDisplay.handle_event()` so endpointing delays (like Turn 3's 12 s gap) can be measured directly.
4. **Priority 4 — Tune Sarvam STT language / endpointing & short-fragment handling (after Priority 3 telemetry):**
   - Evaluate `sarvam_stt_language` (`"hi-IN"` vs `"auto"`) and `sarvam_stt_stream_type` with `mode="codemix"` to reduce `"Gmail Arab Sharma"`-style partial hallucinations, and consider brief continuation/debounce handling for 1–2 word post-barge-in fragments (`"हम लोग"`).

---

## 12. Files That Each Proposed Fix Would Modify

- **Priority 1 (Sentence-level gated streaming TTS):**
  - `engine/conversation_engine.py` (sentence-buffered streaming gate for `never_disclose_values`)
  - `engine/post_admission_adapter.py` (allow sentence-gated streaming)
  - `main.py` (`_llm_tts_worker()` / `_speak_tts_stream()`)
  - `tests/test_post_admission_workflow.py` / `tests/test_conversation_engine.py`
- **Priority 2 (Concise spoken response shaping):**
  - `prompts/post_admission_prompt.txt` (or Post-Admission prompt section in `engine/post_admission_adapter.py`)
- **Priority 3 (Observability metrics):**
  - `main.py` (`TurnLatencyMetrics`, `_TerminalPipelineDisplay.handle_event()`)
- **Priority 4 (STT config & post-barge-in fragment tuning):**
  - `config/settings.py` / `.env.example` (STT defaults if tuned)
  - `main.py` (optional post-barge-in short-fragment grace window)
- **Untouched:** `audio/vad.py` and `audio/speaker.py` (verified Phase 2.4 barge-in baseline remains untouched).

---

## 13. Regression Risks and How to Prevent Them

- **Security / PII leak during streaming (Priority 1):** Never stream raw unvalidated tokens to TTS when `never_disclose_values` is non-empty; buffer to complete sentences (or safe clauses) and run `OutputSecurityGate` *before* each sentence's TTS call. Verify with existing `OutputSecurityGate` and `test_post_admission_workflow.py` tests.
- **Barge-in / generation_id race (Priority 1 & 4):** Check `generation_id` before every sentence TTS synthesis and playback chunk, preserving Phase 2.4 FIFO/barge-in invariants.
- **Identity-gate bypass (Priority 2 & 4):** Keep deterministic `prepare_turn()` / identity classification untouched and verified against `test_conversation_engine.py` and `test_post_admission_workflow.py`.
- **STT silence-tail cutoff (Priority 4):** Do not shrink `DEFAULT_VAD_SILENCE_DURATION_MS` (`900 ms`) without measuring `vad_end_to_stt_final_ms` first, or mid-sentence pauses in Hindi-English speech will split prematurely.

---

## 14. Staged Implementation Plan with Measurable Acceptance Criteria

- **Stage 2.5A — Observability & Concise Prompting (Low Risk):**
  - Add `vad_end_to_stt_final_ms` to `TurnLatencyMetrics` and debug-level partial/final correlation logs; tighten Post-Admission spoken response length guidance.
  - *Acceptance criteria:* All existing offline tests pass; live session average `audio_duration` drops below `9.0 s` per turn; `vad_end_to_stt_final_ms` is recorded on 100% of turns.
- **Stage 2.5B — Sentence-Gated Streaming TTS for Post-Admission (High Impact):**
  - Enable sentence-buffered `OutputSecurityGate` + `_speak_tts_stream()` when `never_disclose_values` is set.
  - *Acceptance criteria:* Zero `never_disclose_values` leaks in security tests; `first_audio_ms` drops from `2.76–4.19 s` to `<= 1.8 s` on Post-Admission turns; barge-in interrupts queued sentences cleanly via `generation_id`.
- **Stage 2.5C — STT Language/Endpointing & Post-Barge-In Fragment Tuning:**
  - Use Stage 2.5A telemetry to A/B test `sarvam_stt_language` / `stream_type` and post-barge-in short-fragment handling.
  - *Acceptance criteria:* Reduced partial hallucination rate without increasing `vad_end_to_stt_final_ms` or breaking English/Hindi code-mixing finals; `audio/vad.py` barge-in tests remain 100% unchanged and passing.
