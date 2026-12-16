# Phase 2.6.1 — Post-Admission Sara Conversational Quality Audit

**Repository:** `D:\post admission tool python\College-Vidya-Post-Admission-Agent`  
**Scope:** Exclusively `sara_post_admission` (READ-ONLY audit; no files edited, no `pytest`/`git`/live API calls run).  
**Evidence:** Source inspection of `engine/post_admission_adapter.py`, `engine/conversation_engine.py`, `services/gemini_llm.py`, `conversation/filters.py`, `prompts/sara_system_prompt.txt`, `main.py`, and live session logs in `logs/agent.log` (`13:28:43–13:29:44` and `call_id="5eb5016c-7bf9-4be3-ba94-271ce6df6c35"` at `15:15:08–15:16:21`).

---

## 1. Findings Grouped by Severity

### Critical / High
1. **[HIGH — Confirmed] Interrupted TTS playback leaves full unheard assistant monologues in `GeminiLLM._history` while Python's stage does not advance.**
   - `GeminiLLM.generate_reply()` (`services/gemini_llm.py` L517–518) appends `(user_text, full_reply_text)` to `self._history` immediately when Gemini returns, *before* TTS playback starts.
   - When the user barges in during playback, `PostAdmissionContextAdapter.finalize_turn(interrupted=True)` (`engine/post_admission_adapter.py` L735–736) keeps `self._stage` unchanged, creating a state split: runtime context tells Gemini `Current Stage: congratulations`, while `self._history` claims Sara already delivered the entire `20.00 s` speech.
2. **[HIGH — Confirmed] Speech fragments (e.g., `"I mean,"`, `"हम लोग"`) and minor ASR misrecognitions trigger generic fallbacks or confused standalone turns.**
   - `is_meaningless_filler()` (`conversation/filters.py` L68–81) only filters pure hesitation sounds (`"hmm"`, `"uh"`, `"हम्म"`). Fragments with real words reach `ConversationEngine.prepare_turn()` (`main.py` L983–995) with no fragment detection or interruption context.
   - During `IDENTITY_VERIFICATION`, any non-matching fragment or ASR-garbled name (`"I mean,"`, `"Haan, main Aarav sir..."`) hits `_stage_safe_fallback()` (`engine/post_admission_adapter.py` L621), repeating the exact same identity question verbatim across consecutive turns.
   - Post-verification fragments (`"हम लोग"`) reach Gemini without any signal that the previous assistant turn was interrupted mid-speech, yielding generic clarification replies (`prompts/sara_system_prompt.txt` L17).
3. **[HIGH — Confirmed] Stage progression vs. off-stage questions/complaints is brittle and can advance the wrong stage or drop stage context.**
   - `build_post_admission_runtime_context()` (`engine/post_admission_adapter.py` L289–365) replaces the current stage's context with `Active Topic Focus: <early_topic>` when `detect_early_topic()` triggers, yet `finalize_turn(interrupted=False)` (`L738–755`) still unconditionally advances `self._stage` (`CONGRATULATIONS -> RECORDING_DISCLOSURE -> COUNSELOR_FEEDBACK`, etc.) even if the turn only answered an off-stage question.
   - Deterministic `forced_reply` turns (`engine/conversation_engine.py` L500–502) are never recorded in `GeminiLLM._history`, leaving Gemini blind to deterministic clarifications/fallbacks Sara already spoke.

### Medium
4. **[MEDIUM — Confirmed] Prompt stage instructions conflict with the 1–2 sentence conciseness rule, producing 14–20 s monologues.**
   - Despite `prompts/sara_system_prompt.txt` L10 preferring `1–2 short, direct, natural spoken sentences per turn`, Stage 2 (`L36–38`) instructs Gemini to congratulate using full name, program, university, *and* explain the purpose of the verification/welcome call. Turn 5 in `logs/agent.log` (`L17772–17779`) produced **`301` chars / `20.00 s` audio**, triggering an immediate barge-in at `0.15 s`.
   - `LLMRequest` in `ConversationEngine` / `PostAdmissionContextAdapter` applies no spoken-length budget or anti-repetition hint after interruptions.
5. **[MEDIUM — Likely] Busy/deferral phrases like `"बाद में।"` can miss `is_busy_student_response()` after verification.**
   - In `logs/agent.log` (`L17864–17878`), Turn 8 `"बाद में।"` went to Gemini and produced a `139`-char (`8.24 s`) response rather than a crisp callback-time confirmation.

### Low / Verified Intact
6. **[VERIFIED INTACT] Identity verification, privacy gates, and factual boundaries.**
   - `InputSecurityGate` (`awaiting_identity=True`), wrong-person lockdown + history reset, `never_disclose_values=(student.mentor.contact,)`, and `OutputSecurityGate` (`engine/post_admission_adapter.py` L266–285, L579–622, L704–728) are all enforced in Python before TTS.

---

## 2. Exact Files and Functions Involved

- `engine/post_admission_adapter.py`: `build_post_admission_runtime_context()` (L245–370), `PostAdmissionContextAdapter.prepare_turn()` (L548–702), `evaluate_output()` (L704–728), `finalize_turn()` (L730–756), `_stage_safe_fallback()` (L517–531).
- `engine/conversation_engine.py`: `ConversationEngine.prepare_turn()` (L354–418), `generate_and_evaluate()` (L481–592), `_sync_sanitized_or_reset()` (L429–479), `finalize_turn()` (L594–602).
- `services/gemini_llm.py`: `GeminiLLM.generate_reply()` (L419–527), `replace_last_assistant_message()` / `reset_conversation_history()` (L361–393).
- `conversation/filters.py`: `is_meaningless_filler()` (L68–81).
- `prompts/sara_system_prompt.txt`: Section 2 (`L8–17`) and Section 4 Stages 1–7 (`L28–62`).
- `main.py`: `_llm_tts_worker()` (`L2518–2795`) and `_TerminalPipelineDisplay.handle_event()` (`L983–995`).

---

## 3. Concrete Conversation Examples from `logs/agent.log`

1. **Identity-Stage Repetition on Fragment + ASR Name Drift (`call_id="5eb5016c-..."`, L17650–17732):**
   - **Turn 1:** Sara's opening is barged in at `0.40 s`.
   - **Turn 2 (`L17667–17669`):** User fragment `"I mean,"` -> `IDENTITY_VERIFICATION` deterministic `_stage_safe_fallback()` (`2.00 s` audio).
   - **Turn 3 (`L17693–17695`):** `"Haan ji."` -> deterministic `_stage_safe_fallback()` again (`1.68 s` audio).
   - **Turn 4 (`L17719–17721`):** User confirms with slightly garbled STT surname -> still rejected by deterministic gate -> `_stage_safe_fallback()` a third time (`1.84 s` audio).
   - **Impact:** Four consecutive identity prompts before Turn 5 finally verifies.
2. **20-Second Monologue -> Immediate 0.15 s Barge-In -> History/Stage Split (`L17765–17788`):**
   - **Turn 5 (`L17765`):** Identity verified -> `CONGRATULATIONS`. Gemini generates `301` chars (`20.00 s` TTS audio).
   - **Barge-in (`L17782–17787`):** User interrupts at `0.15 s` (`interrupted=True`). `GeminiLLM._history` already committed all `301` chars, while `finalize_turn(interrupted=True)` keeps `_stage = CONGRATULATIONS`.
3. **Post-Barge-In Fragment `"हम लोग"` (`13:29:36`, L17359–17385):**
   - User interrupts Turn 3's `20.96 s` monologue at `7.70 s`, then says `"हम लोग"` (`TURN 004`). With no interruption marker in history/context, Gemini receives `"हम लोग"` cold and produces a `111`-char (`6.80 s`) generic reply.

---

## 4. Root Causes: Confirmed vs. Hypotheses

- **Confirmed:**
  1. `GeminiLLM.generate_reply()` commits the full assistant reply *before* playback; `finalize_turn(interrupted=True)` does not sync/truncate `self._history` to reflect interruption.
  2. `forced_reply` turns bypass `GeminiLLM._history`.
  3. `build_post_admission_runtime_context()` drops current-stage context on `early_topic`, while `finalize_turn()` still advances `self._stage`.
  4. `sara_system_prompt.txt` Stage 2 bundles multiple facts + call-purpose explanation into one turn, overriding the 1–2 sentence rule.
  5. Fragments with real words (`"I mean,"`, `"हम लोग"`) bypass `is_meaningless_filler()` and reach `prepare_turn()` with no fragment/interruption metadata.
- **Hypotheses (Require Validation in Implementation):**
  - *Hypothesis 1:* Replacing/annotating an interrupted assistant turn in `GeminiLLM._history` (e.g., `"[Interrupted after ~Xs; student interrupted]"`) + passing `interrupted_previous_turn=True` in runtime context will eliminate post-barge-in repetition and stage confusion.
  - *Hypothesis 2:* Distinguishing "identity-stage incomplete fragment" from "ambiguous yes" will let Sara give a short, natural acknowledgement/re-ask instead of repeating the full verbatim fallback.

---

## 5. Minimal Implementation Plan (3 Batches)

### Batch 1 — History & Interruption Continuity (`services/gemini_llm.py`, `engine/conversation_engine.py`, `main.py`)
- Add `interrupted` handling after playback in `_llm_tts_worker()` / `ConversationEngine.finalize_turn()`: when `interrupted=True`, update the last assistant entry in `GeminiLLM._history` via `replace_last_assistant_message()` (marking it as interrupted/truncated) so Gemini does not assume the student heard the full `20 s` monologue.
- Optionally record deterministic `forced_reply` turns in `GeminiLLM._history` (only when `not privacy_blocked` and `not wrong_person_detected`) so Gemini sees prior clarifications.
- Pass `last_turn_interrupted` / `interrupted_stage` into `PostAdmissionContextAdapter.prepare_turn()` runtime context.

### Batch 2 — Stage/Topic State & Fragment Awareness (`engine/post_admission_adapter.py`)
- Track whether the current turn actually addressed the active stage vs. an `early_topic` or unresolved user question/complaint; do **not** advance `self._stage` in `finalize_turn()` when the turn was an off-stage tangent, and keep the current stage's context visible alongside `Active Topic Focus` so Sara can answer the student's question *and* resume smoothly.
- Add conservative incomplete-fragment detection (e.g., trailing conjunctions/short interrupted fragments like `"I mean,"`, `"हम लोग"`) to inject a `User Speech Note: likely incomplete/interrupted fragment` hint into runtime context (post-verification) or a shorter, non-repetitive prompt in `IDENTITY_VERIFICATION`—without weakening `InputSecurityGate`.

### Batch 3 — Concise Spoken Turns (`prompts/sara_system_prompt.txt`, `engine/post_admission_adapter.py`)
- Tighten Stage 2 (`CONGRATULATIONS`) and Stage 4 (`MENTOR_INTRO_AND_SUPPORT`) prompt wording so each turn delivers one key point in 1–2 short spoken sentences (`<= ~8–10 s` audio) rather than multi-clause monologues, while keeping all mandatory disclosures and 7 stages intact.

---

## 6. Required Regression Scenarios

1. **Interrupted playback history sync:** Gemini generates `300`-char reply -> TTS interrupted at `0.5 s` -> `GeminiLLM._history` marks last assistant turn interrupted, `_stage` stays in current stage, next turn does not repeat verbatim or hallucinate completion.
2. **Post-barge-in fragment (`"हम लोग"` / `"I mean,"`):** Context-aware recovery tied to the interrupted turn; `IDENTITY_VERIFICATION` still blocks premature disclosure.
3. **Off-stage question/complaint during onboarding:** Student asks about mentor or documents during `CONGRATULATIONS` or `COUNSELOR_FEEDBACK` -> Sara answers using authorized context, `_stage` does not skip prematurely, and next turn resumes onboarding cleanly.
4. **Forced-reply history continuity & wrong-person safety:** Forced replies respect `InputSecurityGate`/`OutputSecurityGate`, and `WRONG_PERSON` still triggers full history reset and lockdown.
5. **Privacy & factual boundaries:** `student.mentor.contact` never leaks, unverified turns never disclose university/program/mentor, and `audio/vad.py` barge-in remains untouched.

---

## 7. Risks to Identity, Privacy, History, and Onboarding Stages

- **Identity & Privacy Risk:** Committing `forced_reply` or fragments to `GeminiLLM._history` before `InputSecurityGate` could leak pre-verification context if wrong-person lockdown triggers later. **Mitigation:** Never commit `WRONG_PERSON` / `privacy_blocked` turns to history, and preserve `on_history_reset()` on wrong-person/revocation.
- **History Drift Risk:** Mutating `self._history` on interruption must stay synchronized with `FallbackLLMRouter` active provider history. **Mitigation:** Reuse `ConversationEngine._sync_sanitized_or_reset()` / `replace_last_assistant_message()`.
- **Onboarding Stage Regression:** Pausing stage advancement on off-stage questions could stall a stage if a student answers *and* asks a question in the same turn. **Mitigation:** Only defer advancement when `early_topic` is active without stage-completion evidence.
