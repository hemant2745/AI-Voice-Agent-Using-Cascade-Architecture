# Phase 2.5A — Implementation Report: STT Observability & Concise Conversation Improvement

**Project:** `D:\post admission tool python\College-Vidya-Post-Admission-Agent`  
**Verified Baseline Protected:** `audio/vad.py`, `services/sarvam_stt.py`, `services/sarvam_tts.py`, barge-in thresholds/adaptive noise/echo-floor/preroll, generation-ID invalidation, utterance stale-filtering, identity-first verification, `OutputSecurityGate`, `never_disclose_values`, and Pre-Counselling behavior were all left untouched.

---

## 1. Exact Files Modified / Created

- **Modified:** `D:\post admission tool python\College-Vidya-Post-Admission-Agent\main.py`
- **Modified:** `D:\post admission tool python\College-Vidya-Post-Admission-Agent\prompts\sara_system_prompt.txt`
- **Created:** `D:\post admission tool python\College-Vidya-Post-Admission-Agent\tests\test_stt_observability_phase25a.py`
- **Created:** `D:\post admission tool python\College-Vidya-Post-Admission-Agent\reports\PHASE_2_5A_IMPLEMENTATION_REPORT.md`

---

## 2. Exact Implementation Details

### `main.py`
1. **Independent Local VAD vs. Sarvam VAD Timestamp Tracking:**
   - Added `_UtteranceDiagnostics` dataclass to track per-utterance Sarvam VAD timestamps (`sarvam_vad_speech_start_ts`, `sarvam_vad_speech_end_ts`) and partial-transcript counters (`first_partial_ts`, `partial_count`, `final_count`, `partial_char_count`, `partial_language`), keyed by `utterance_idx` and bounded by `MAX_TRACKED_UTTERANCES = 256`.
   - Added `on_local_vad_speech_start()` and `on_local_vad_speech_end()` on `_TerminalPipelineDisplay`, called from `_gate_microphone_audio()` when local `VoiceActivityDetector` emits `decision.speech_started` and `decision.speech_ended`.
   - Kept local VAD timestamps (`_local_vad_speech_start_ts`, `_local_vad_speech_end_ts`) strictly separate from Sarvam VAD timestamps. Local VAD end is consumed at most once by an accepted `final` transcript (and discarded if `local_vad_end_ts > now_perf`), and cleared on `on_local_vad_speech_start()`, `mark_open_utterances_stale()`, and `reset_for_reconnect()` so timestamps never leak across utterances, playback boundaries, or reconnects.
2. **Per-Turn Timing Propagation:**
   - Added optional `on_final_transcript_timing` callback and `call_id` parameter to `_TerminalPipelineDisplay.__init__` (both defaulting to `None` for backwards compatibility).
   - Wired `_record_turn_stt_timing()` and `turn_stt_timing_meta` in `run_realtime_stt()` and `_llm_tts_worker()` (with cleanup on call closure, queue backpressure drop, and worker exit).
3. **Reconnect Cleanup:**
   - In `_TerminalPipelineDisplay.reset_for_reconnect()`, any open tracked utterances with `partial_count > 0` and `final_count == 0` emit a privacy-safe `stt_utterance_diagnostics` log event with `final_arrived=False` and `outcome="no_final"`, followed by clearing `_utterance_diagnostics`, `_local_vad_speech_start_ts`, and `_local_vad_speech_end_ts`.

---

## 3. New Metric Definitions

Added to `TurnLatencyMetrics` (`main.py`) and exported in `TurnLatencyMetrics.to_log_dict()` using `_non_negative_delta_ms(start, end)` (returns `None` if either timestamp is `None` or `end < start`):

- `vad_speech_start_timestamp`: Monotonic `perf_counter()` timestamp when Sarvam `vad_speech_start` was received for this utterance (`None` if missing).
- `vad_speech_end_timestamp`: Monotonic `perf_counter()` timestamp when Sarvam `vad_speech_end` was received for this utterance (`None` if missing).
- `stt_final_timestamp`: Existing `t_stt_final` monotonic `perf_counter()` timestamp when the finalized transcript was accepted (`None` if unset).
- `speech_to_final_ms`: Elapsed ms from `vad_speech_start_timestamp` to `stt_final_timestamp` for the same `utterance_idx`.
- `sarvam_vad_end_to_final_ms`: Elapsed ms from `vad_speech_end_timestamp` to `stt_final_timestamp` for the same `utterance_idx`.
- `local_vad_end_to_final_ms`: Elapsed ms from the correlated `local_vad_speech_end_timestamp` to `stt_final_timestamp`.

**Preserved existing metrics (definitions unchanged):**
- `queue_wait_ms` (`t_stt_final` -> `t_worker_dequeue`, final-to-dequeue latency)
- `stt_to_llm_ms` (`t_stt_final` -> `t_llm_request`, final-to-LLM-start latency; does **not** include upstream STT speech/endpointing time)
- `llm_duration_ms`, `tts_duration_ms`, `first_audio_ms`, `total_turn_ms`, `llm_ttft_ms`, `first_sentence_ms`, `first_tts_request_ms`, `first_tts_ready_ms`, `inter_sentence_gap_ms`.

---

## 4. Privacy Guarantees

`_TerminalPipelineDisplay._emit_utterance_diagnostics()` logs `event="stt_utterance_diagnostics"` as JSON with only:
- `call_id`, `turn_id`, `utterance_id`, `event_timestamp` (UTC ISO-8601)
- `partial_count`, `final_count`, `partial_to_final_ms`
- `partial_char_count`, `final_char_count`
- `partial_language`, `final_language`, `final_language_confidence`
- `final_arrived`, `outcome` (`"accepted"`, `"stale"`, `"rejected_playback"`, `"rejected_filler"`, `"duplicate"`, or `"no_final"`)

**Zero** raw partial text, **zero** raw final text, **zero** transcript hashes, **zero** student/mentor PII, and **zero** credentials are persisted in `stt_utterance_diagnostics`. Partial transcripts remain strictly display/diagnostic-only and never reach `ConversationEngine` or `GeminiLLM`.

---

## 5. Prompt Changes (`prompts/sara_system_prompt.txt`)

Made a minimal, surgical edit in Section `2. CONVERSATION PRINCIPLES` (lines 10–13):
- Replaced `- Usually keep replies to 2–4 short sentences per turn.` with:
  - `- Prefer 1–2 short, direct, natural spoken sentences per turn; give additional detail only when the student explicitly asks for it.`
  - `- Avoid repeating information already communicated, avoid long explanations or checklist-style monologues, and leave space for the student to speak instead of filling every silence.`
- Preserved all 7 Post-Admission stages, identity-first verification, privacy boundaries, mentor/document/feedback rules, and closure behavior unchanged.

---

## 6. Regression Coverage Added (`tests/test_stt_observability_phase25a.py`)

Added 6 focused offline tests covering:
1. `test_local_vad_and_sarvam_vad_tracked_independently` — verifies separate tracking and non-negative metrics.
2. `test_utterance_correlation_does_not_leak_across_utterances` — verifies utterance 1 timestamps do not bleed into utterance 2.
3. `test_missing_and_out_of_order_timestamps_never_negative` — verifies `None` on missing/out-of-order timestamps while preserving existing `TurnLatencyMetrics` fields.
4. `test_reconnect_cleanup_resets_state_and_emits_no_final_diag` — verifies `reset_for_reconnect()` emits `outcome="no_final"` and clears VAD state.
5. `test_partials_never_enter_llm_and_diagnostics_have_no_pii_or_raw_text` — verifies partials never trigger `on_final_transcript` and diagnostic JSON excludes all raw text and PII.
6. `test_post_admission_prompt_preserves_stages_and_conciseness_rules` — verifies all 7 stages and privacy boundaries remain intact alongside the conciseness guidance.

---

## 7. Static Validation Performed

- Ran `python -m py_compile "College-Vidya-Post-Admission-Agent\main.py" "College-Vidya-Post-Admission-Agent\tests\test_stt_observability_phase25a.py"` — exited with code `0` (no syntax errors).
- `pytest` was **not** run, per Phase 2.5A instructions.

---

## 8. Remaining Limitations

- Local `VoiceActivityDetector` does not receive Sarvam's `utterance_idx`; therefore `local_vad_end_to_final_ms` uses a single-use local VAD end timestamp cleared on new local speech, playback completion, or reconnect, and reports `None` whenever local VAD did not fire (e.g., `vad=None`) or was already consumed.
- `first_audio_ms` in Post-Admission remains non-streaming (`streaming_used: false`) until Stage 2.5B.

---

## 9. PowerShell Commands for Manual Test Execution

Run from `D:\post admission tool python\College-Vidya-Post-Admission-Agent`:

### Focused Phase 2.5A + Utterance + Workflow + Conversation Engine Tests
```powershell
cd "D:\post admission tool python\College-Vidya-Post-Admission-Agent"
python -m pytest tests/test_stt_observability_phase25a.py tests/test_utterance_lifecycle.py tests/test_post_admission_workflow.py tests/test_conversation_engine.py -v
```

### Full Offline Suite
```powershell
cd "D:\post admission tool python\College-Vidya-Post-Admission-Agent"
python -m pytest -q
```
