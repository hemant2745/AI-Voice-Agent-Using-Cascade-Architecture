# Phase 2.5A.1 — Missing Sarvam VAD-End Events Investigation Report

**Project:** `D:\post admission tool python\College-Vidya-Post-Admission-Agent`  
**Mode:** Strictly READ-ONLY investigation (no source, config, prompt, or test files modified)  
**Session Analyzed:** `call_id="5eb5016c-7bf9-4be3-ba94-271ce6df6c35"` in `logs/agent.log` (L17661–17908)

---

## 1. Executive Summary & Exact Root Cause (Confirmed)

Sarvam **did** send `vad_speech_end` events for both Turn 5 (`utterance=4`) and Turn 8 (`utterance=7`), and both utterances were accepted and processed normally. The `sarvam_vad_end_to_final_ms = null` and inflated `speech_to_final_ms` (`20,886.04 ms` / `7,707.97 ms`) are **confirmed measurement bugs in `_TerminalPipelineDisplay.handle_event()` (`main.py` L1059–1074)**, not dropped network events or an endpointing bottleneck:

1. **Why `vad_speech_end_timestamp` was `null`:** Both `utterance=4` (Turn 5) and `utterance=7` (Turn 8) opened (`vad_speech_start`) **before** a Sara TTS playback. When that playback finished normally, `mark_open_utterances_stale()` (`main.py` L762–777) transitioned each `"started"` utterance to `"stale_open"` and called `_advance_stale_watermark(uid)`, setting `_stale_watermark_idx = uid` (`4` for Turn 5, `7` for Turn 8). When the user spoke again after playback and Sarvam sent `vad_speech_end`:
   - `_track_utterance_end(uid)` promoted `_utterance_states[uid]` from `"stale_open"` to `"post_playback_active"` so the upcoming `final` would be accepted.
   - However, the diagnostics guard immediately below (`main.py` L1062–1072) checked `event.utterance_idx > self._stale_watermark_idx`. Because `uid == _stale_watermark_idx` (`4 > 4` is `False`, `7 > 7` is `False`), `diag.sarvam_vad_speech_end_ts` was **skipped** and remained `None`.
2. **Why `speech_to_final_ms` and `partial_to_final_ms` were 20.89 s and 7.71 s:** `mark_open_utterances_stale()` does not reset `sarvam_vad_speech_start_ts` or `first_partial_ts` in `_utterance_diagnostics[uid]`. Thus, `speech_to_final_ms` and `partial_to_final_ms` measured from the **pre-playback** onset across the entire TTS playback + echo-guard window to the **post-playback** `final`.
3. **Why `local_vad_end_to_final_ms` was `null`:** In both turns, post-playback speech finalized on Sarvam before local `VoiceActivityDetector`'s `900 ms` silence timeout fired (and any pre-playback local VAD end was properly cleared by `mark_open_utterances_stale()`).

**Endpointing is NOT a bottleneck:** Normal turns in the same call finalized in **134.54–262.37 ms** after Sarvam `vad_speech_end` (Turn 4: `134.54 ms`, Turn 6: `254.11 ms`, Turn 7: `262.37 ms`), and Turns 5 and 8 both finalized within `< 1 s` of their actual post-playback `vad_speech_end`.

---

## 2. Evidence for Turn 5 and Turn 8 (`logs/agent.log`)

*(Raw transcript text and student identifiers are omitted/redacted.)*

### Turn 5 (`utterance=4`, `turn_id=5`)
- **15:15:26 (`L17734`):** Local `VAD speech start detected`.
- **15:15:27 (`L17737–17738`):** `Incoming Sarvam event: type=vad_speech_start utterance=4` -> `_utterance_states[4] = "started"`, `sarvam_vad_speech_start_ts = 60822.1220581`.
- **15:15:29 (`L17739–17740`):** Local `VAD speech end detected (speech_ms=1700, silence_ms=900)`. Sarvam has not yet ended `utterance=4`.
- **15:15:41–15:15:46 (`L17743–17757`):** Silence reprompt TTS (`[TURN ---]`) plays for `3.76 s` and completes (`interrupted=False`). `mark_open_utterances_stale()` sets `_utterance_states[4] = "stale_open"`, sets `_stale_watermark_idx = 4`, and clears `_local_vad_speech_start_ts` / `_local_vad_speech_end_ts`.
- **15:15:47 (`L17759–17760`):** Post-playback local `VAD speech start detected` (`on_local_vad_speech_start()`).
- **15:15:47 (`L17761–17762`):** `Incoming Sarvam event: type=vad_speech_end utterance=4`. `_track_utterance_end(4)` promotes state to `"post_playback_active"`, but `4 > 4` is `False`, so `sarvam_vad_speech_end_ts` is **not recorded**.
- **15:15:48 (`L17763–17764`, `L17788`):** `Incoming Sarvam event: type=final utterance=4` -> `stt_utterance_diagnostics` logs `partial_to_final_ms = 20671.08`, and `turn_latency` logs `speech_to_final_ms = 20886.04`, `vad_speech_end_timestamp = null`, `sarvam_vad_end_to_final_ms = null`, `local_vad_end_to_final_ms = null`.

### Turn 8 (`utterance=7`, `turn_id=8`)
- **15:15:59 (`L17832–17835`):** While Turn 7 is in `PROCESSING`, local `VAD speech start` and Sarvam `vad_speech_start utterance=7` arrive -> `_utterance_states[7] = "started"`, `sarvam_vad_speech_start_ts = 60854.1981976`.
- **15:16:00–15:16:05 (`L17843–17854`):** Turn 7 TTS plays for `5.04 s` (`interrupted=False`). `mark_open_utterances_stale()` sets `_utterance_states[7] = "stale_open"`, sets `_stale_watermark_idx = 7`, and clears local VAD timestamps.
- **15:16:06 (`L17858–17859`):** Post-playback local `VAD speech start detected`.
- **15:16:06 (`L17860–17861`):** `Incoming Sarvam event: type=vad_speech_end utterance=7`. `_track_utterance_end(7)` promotes state to `"post_playback_active"`, but `7 > 7` is `False`, so `sarvam_vad_speech_end_ts` is **not recorded**.
- **15:16:06 (`L17862–17863`, `L17894`):** `Incoming Sarvam event: type=final utterance=7` -> `stt_utterance_diagnostics` logs `partial_to_final_ms = 7549.15`, and `turn_latency` logs `speech_to_final_ms = 7707.97`, `vad_speech_end_timestamp = null`, `sarvam_vad_end_to_final_ms = null`, `local_vad_end_to_final_ms = null`.

---

## 3. Event Lifecycle & Timestamp Correlation

1. `SarvamSTT.parse_event()` (`services/sarvam_stt.py`) parses `vad_speech_start`, `vad_speech_end`, `partial`, and `final` into `TranscriptEvent` with `utterance_idx`.
2. `_TerminalPipelineDisplay.handle_event()` (`main.py`):
   - `vad_speech_start` (L1040–1057): stores `sarvam_vad_speech_start_ts` in `_utterance_diagnostics[utterance_idx]` if `utterance_idx > _stale_watermark_idx`.
   - `vad_speech_end` (L1059–1074): calls `_track_utterance_end(utterance_idx)` (which **does** promote `"stale_open"` -> `"post_playback_active"`), then gates `sarvam_vad_speech_end_ts` behind `utterance_idx > _stale_watermark_idx` (which **rejects** `"post_playback_active"` utterances because `_stale_watermark_idx == utterance_idx`).
   - `final` (L867–1038): pops `_utterance_diagnostics[utterance_idx]`, forwards `vad_speech_start_timestamp`, `vad_speech_end_timestamp`, `local_vad_speech_end_timestamp`, and `stt_final_timestamp` to `TurnLatencyMetrics`.
3. **Reconnect & playback cleanup:** `reset_for_reconnect()` clears `_utterance_diagnostics` and local VAD timestamps cleanly (not involved in Turns 5 or 8, which had no reconnect). `mark_open_utterances_stale()` clears local VAD timestamps (working as intended) but leaves pre-playback `sarvam_vad_speech_start_ts` and `first_partial_ts` attached to `"stale_open"` utterances.

---

## 4. Assessment of Metrics & Logging Gaps

- **`speech_to_final_ms` and `partial_to_final_ms`:** Currently measure the intended interval *only* when an utterance starts and ends within a single listening window. When an utterance spans across TTS playback (`"stale_open"` -> `"post_playback_active"`), they include the entire TTS playback + silence/echo-guard duration and cannot distinguish actual speech duration from playback/reprompt idle time.
- **Logging gaps:** `stt_utterance_diagnostics` does not currently record `reopened_post_playback` (whether the utterance transitioned through `"stale_open"` -> `"post_playback_active"`) or `post_playback_resume_ts`, making playback-spanning utterances look identical to long continuous speech in JSON telemetry.

---

## 5. Minimal Recommended Fix (Requires Approval Before Implementation)

1. **Record `sarvam_vad_speech_end_ts` for `"post_playback_active"` utterances (`main.py` L1062–1072):**
   - Update the `vad_speech_end` diagnostics guard to also allow recording `diag.sarvam_vad_speech_end_ts = now_perf` when `self._utterance_states.get(event.utterance_idx) == "post_playback_active"`.
2. **Prevent playback-gap inflation on reopened utterances (`main.py`):**
   - When `_utterance_states[uid]` transitions from `"stale_open"` to `"post_playback_active"` (on post-playback `partial` or `vad_speech_end`), reset `diag.sarvam_vad_speech_start_ts` / `diag.first_partial_ts` to `None` (or track `reopened_post_playback: bool` and `post_playback_resume_ts` separately) so `speech_to_final_ms` and `partial_to_final_ms` do not include pre-playback TTS duration.

---

## 6. Risks & Validation Plan

- **Risks:** Very low; changes are confined to `_TerminalPipelineDisplay` diagnostics in `main.py` and do not affect `audio/vad.py`, barge-in, stale-utterance filtering, or LLM/security paths.
- **Validation Plan (after approval):**
  1. Add offline unit tests in `tests/test_stt_observability_phase25a.py` simulating: `vad_speech_start(uid=4)` -> playback -> `mark_open_utterances_stale()` -> `vad_speech_end(uid=4)` -> `final(uid=4)`, asserting `sarvam_vad_end_to_final_ms` is populated (non-null, `>= 0.0`) and `speech_to_final_ms` does not include playback time.
  2. Run `python -m pytest tests/test_stt_observability_phase25a.py tests/test_utterance_lifecycle.py -v` and the full offline suite `python -m pytest -q`.
