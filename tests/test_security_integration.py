"""Phase 9.2.3.2 integration tests for independent security gate, router history sync, TTS, and SQLite."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

import main as app_main
from config.settings import Settings
from conversation.state import ConversationState, ConversationStateManager
from llm import (
    FallbackLLMRouter,
    GeminiProvider,
    LLMResponse,
    LLMTimeoutError,
)
from security import OutputGateAction, OutputSecurityGate, SecurityPolicy, SecurityState
from services.gemini_llm import ConversationTurn
from services.sarvam_tts import TTSResult
from storage import SQLiteCallStorage
from workflows import PostAdmissionStage, PostAdmissionWorkflow, StudentContext


class _FakeProvider:
    def __init__(self, provider_name: str, model_name: str, outcomes: list[Any]) -> None:
        self._provider_name = provider_name
        self._model_name = model_name
        self._outcomes = list(outcomes)
        self.calls = 0

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    async def generate(self, _request: Any) -> LLMResponse:
        self.calls += 1
        out = self._outcomes.pop(0)
        if isinstance(out, BaseException):
            raise out
        return out

    async def close(self) -> None:
        return None


class _FakeTTS:
    def __init__(self, spoken: list[str]) -> None:
        self._spoken = spoken

    async def synthesize(self, text: str, **_kw: Any) -> TTSResult:
        self._spoken.append(text)
        return TTSResult(
            samples=np.full(400, 250, dtype=np.int16),
            sample_rate=16000,
            channels=1,
            language_code="en-IN",
            duration_seconds=0.02,
        )


class _FakeSpeaker:
    is_playing = False
    current_playback_rms = 0.0

    def stop(self) -> None:
        return None

    async def play(self, *_a: Any, **_kw: Any) -> Any:
        return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)


class _DummyDisplay:
    def print_line(self, _line: str) -> None:
        return None


async def _run_worker_async(
    *,
    turns: list[tuple[int, int, str]],
    llm: Any,
    spoken: list[str],
    state_manager: ConversationStateManager | None = None,
    workflow: PostAdmissionWorkflow | None = None,
    storage: SQLiteCallStorage | None = None,
    session_id: str | None = None,
    secrets_to_redact: tuple[str, ...] = (),
    security_gate: OutputSecurityGate | None = None,
    security_state: SecurityState | None = None,
) -> None:
    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    for item in turns:
        q.put_nowait(item)
    q.put_nowait(None)

    pending_storage_tasks: set[asyncio.Task[None]] = set()
    await app_main._llm_tts_worker(
        q,
        llm,
        _FakeTTS(spoken),  # type: ignore[arg-type]
        _FakeSpeaker(),  # type: ignore[arg-type]
        _DummyDisplay(),  # type: ignore[arg-type]
        asyncio.Event(),
        0.0,
        "Sara",
        logging.getLogger("test_security_integration"),
        asyncio.Event(),
        state_manager=state_manager,
        workflow=workflow,
        storage=storage,
        session_id=session_id,
        secrets_to_redact=secrets_to_redact,
        pending_storage_tasks=pending_storage_tasks,
        silence_timeout_seconds=0.0,
        security_gate=security_gate,
        security_state=security_state,
    )
    if pending_storage_tasks:
        await asyncio.gather(*list(pending_storage_tasks), return_exceptions=True)


def _run_worker(**kwargs: Any) -> None:
    asyncio.run(_run_worker_async(**kwargs))


def test_general_mode_secret_redaction_metadata_and_history_sync(tmp_path: Path) -> None:
    """Cases 1, 2, 7, 12: GENERAL mode strips metadata, redacts secrets, and syncs TTS, SQLite, and router history."""
    db_path = tmp_path / "general_sec.db"
    primary = _FakeProvider(
        "gemini",
        "gemini-4-hydrogen",
        [
            LLMResponse(
                text='Here is help with secret_key_abc! [WORKFLOW_STATE]{"stage":"hack"}[/WORKFLOW_STATE]',
                provider="gemini",
                model="gemini-4-hydrogen",
                latency_seconds=0.01,
            )
        ],
    )
    router = FallbackLLMRouter(primary=primary)
    spoken: list[str] = []

    async def _scenario() -> list[tuple[Any, ...]]:
        storage = SQLiteCallStorage(db_path, secrets_to_redact=("secret_key_abc",))
        await storage.initialize()
        try:
            await storage.start_session(session_id="sess-gen-1", mode=app_main.CallMode.GENERAL)
            await _run_worker_async(
                turns=[(1, 0, "Help me")],
                llm=router,
                spoken=spoken,
                storage=storage,
                session_id="sess-gen-1",
                secrets_to_redact=("secret_key_abc",),
            )
        finally:
            await storage.close()

        conn = sqlite3.connect(str(db_path))
        try:
            return conn.execute(
                "SELECT speaker, message_text, privacy_blocked "
                "FROM transcript_messages WHERE session_id = ? "
                "ORDER BY turn_number, created_at",
                ("sess-gen-1",),
            ).fetchall()
        finally:
            conn.close()

    rows = asyncio.run(_scenario())

    assert len(spoken) == 1
    assert "secret_key_abc" not in spoken[0]
    assert "[WORKFLOW_STATE]" not in spoken[0]
    assert "[REDACTED]" in spoken[0]
    # Case 7: SANITIZED response replaces raw assistant history
    assert router.history[-1].text == spoken[0]

    # Case 12: SQLite stores only the sanitized final text
    assert rows[-1][0] == "sara"
    assert rows[-1][1] == spoken[0]
    assert "secret_key_abc" not in rows[-1][1]
    assert rows[-1][2] == 0


def test_general_mode_never_disclose_blocks_and_replaces_history() -> None:
    """Case 3: GENERAL mode enforces never_disclose_values without requiring identity verification."""
    primary = _FakeProvider(
        "gemini",
        "gemini-4-hydrogen",
        [
            LLMResponse(
                text="You can call +91-9800011223 directly.",
                provider="gemini",
                model="gemini-4-hydrogen",
                latency_seconds=0.01,
            )
        ],
    )
    router = FallbackLLMRouter(primary=primary)
    gate = OutputSecurityGate(
        SecurityPolicy(require_identity_verification=False, never_disclose_values=("+91-9800011223",))
    )
    spoken: list[str] = []
    _run_worker(
        turns=[(1, 0, "Need contact")],
        llm=router,
        spoken=spoken,
        security_gate=gate,
        security_state=SecurityState(identity_verified=False),
    )
    assert len(spoken) == 1
    assert "9800011223" not in spoken[0]
    assert router.history[-1].text == spoken[0]


def test_fallback_provider_response_gated_and_underlying_gemini_synced() -> None:
    """Cases 5, 9, 10: Fallback LLM leak is blocked, replaces router + Gemini history, and keeps prior turns."""
    class _StatefulGemini:
        model = "gemini-4-hydrogen"
        system_prompt = ""

        def __init__(self) -> None:
            self._history: list[ConversationTurn] = []

        def seed_opening_greeting(self, text: str, *, anchor_text: str = "") -> None:
            self._history.append(ConversationTurn(role="user", text=anchor_text))
            self._history.append(ConversationTurn(role="assistant", text=text))

        def reset_conversation_history(self) -> None:
            self._history.clear()

        async def generate_reply(self, _user_text: str, **_kw: Any) -> str:
            raise LLMTimeoutError("primary down", provider="gemini")

        async def close(self) -> None:
            return None

    legacy_gemini = _StatefulGemini()
    primary = GeminiProvider(legacy_gemini)
    fallback = _FakeProvider(
        "backup",
        "backup-mini",
        [
            LLMResponse(
                text="Reach Rohan at 9 8 0 0 0 1 1 2 2 3.",
                provider="backup",
                model="backup-mini",
                latency_seconds=0.01,
            )
        ],
    )
    router = FallbackLLMRouter(primary=primary, fallback=fallback, fallback_enabled=True)

    student = StudentContext.from_dict(
        {
            "student_id": "CV-923-FB",
            "full_name": "Aarav Sharma",
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
            "mentor": {
                "name": "Rohan Mehta",
                "contact": "+91-9800011223",
                "is_verified": True,
                "contact_verified": True,
            },
        }
    )
    wf = PostAdmissionWorkflow(student, on_history_reset=router.reset_conversation_history)
    # Advance to MENTOR_INTRO_AND_SUPPORT
    wf.get_opening_greeting()
    wf.prepare_turn("Yes")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Yes, Aarav Sharma speaking.")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Thank you.")
    wf.finalize_turn(interrupted=False)
    wf.prepare_turn("Counselor was great.")
    assert wf.stage == PostAdmissionStage.MENTOR_INTRO_AND_SUPPORT

    # Put worker in a clean queue (opening already played in setup above? Use stage directly via prepare_turn)
    wf_runtime = PostAdmissionWorkflow(student, on_history_reset=router.reset_conversation_history)
    spoken: list[str] = []
    # Run full turns through _llm_tts_worker: Yes -> Aarav -> Thank you -> Counselor was great
    # Set primary to succeed on CONGRATULATIONS/RECORDING_DISCLOSURE, then timeout on MENTOR_INTRO_AND_SUPPORT
    class _SeqGemini(_StatefulGemini):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def generate_reply(self, _user_text: str, **_kw: Any) -> str:
            self.calls += 1
            if self.calls <= 2:
                return f"Safe reply {self.calls}"
            raise LLMTimeoutError("primary down", provider="gemini")

    seq_gemini = _SeqGemini()
    router2 = FallbackLLMRouter(
        primary=GeminiProvider(seq_gemini), fallback=fallback, fallback_enabled=True
    )
    wf2 = PostAdmissionWorkflow(student, on_history_reset=router2.reset_conversation_history)
    _run_worker(
        turns=[
            (1, 0, "Yes"),
            (2, 0, "Yes, Aarav Sharma speaking."),
            (3, 0, "Thank you."),
            (4, 0, "Counselor was great."),
        ],
        llm=router2,
        spoken=spoken,
        workflow=wf2,
    )
    # Case 11: Mentor-stage privacy response preserves progression -> DOCUMENT_FOLLOWUP
    assert wf2.stage == PostAdmissionStage.DOCUMENT_FOLLOWUP
    assert "9 8 0 0 0 1 1 2 2 3" not in spoken[-1]
    assert "appropriate channel" in spoken[-1]
    # Case 9 & 10: Router & underlying Gemini history keep prior turns and store safe fallback, not leak
    assert router2.history[-1].text == spoken[-1]
    assert seq_gemini._history[-1].text == spoken[-1]
    assert len(router2.history) == len(seq_gemini._history)


def test_post_admission_pre_verification_blocked_resets_history_and_forced_no_mutation() -> None:
    """Cases 4, 6, 8: Pre-verification BLOCKED resets history; forced_reply does not mutate router history."""
    class _BreachGemini:
        model = "gemini-4-hydrogen"
        system_prompt = ""

        def __init__(self) -> None:
            self._history: list[ConversationTurn] = []

        def seed_opening_greeting(self, text: str, *, anchor_text: str = "") -> None:
            self._history.append(ConversationTurn(role="user", text=anchor_text))
            self._history.append(ConversationTurn(role="assistant", text=text))

        def reset_conversation_history(self) -> None:
            self._history.clear()

        async def generate_reply(self, _user_text: str, **_kw: Any) -> str:
            return "You are admitted to Amity University Online!"

        async def close(self) -> None:
            return None

    breach_gemini = _BreachGemini()
    router = FallbackLLMRouter(primary=GeminiProvider(breach_gemini))
    student = StudentContext.from_dict(
        {
            "student_id": "CV-923-PRE",
            "full_name": "Aarav Sharma",
            "university_name": "Amity University Online",
            "program_name": "Online MBA",
        }
    )
    wf = PostAdmissionWorkflow(student, on_history_reset=router.reset_conversation_history)

    # Case 6: Forced reply (ambiguous availability) leaves router history unchanged (only opening seeded)
    spoken: list[str] = []
    _run_worker(turns=[(1, 0, "Who is this?")], llm=router, spoken=spoken, workflow=wf)
    assert len(spoken) == 2  # opening + forced clarification
    assert len(router.history) == 2  # only opening greeting

    # Case 8: Pre-verification BLOCKED in Router -> resets history completely
    # Simulate direct router commit then gate block via GENERAL/POST_ADMISSION
    res_eval = wf.evaluate_output("Welcome to Amity University Online!")
    assert res_eval.action == OutputGateAction.BLOCKED
    assert wf._last_reply_privacy_blocked is True

    # Also test full worker pre-verification breach in GENERAL/pre-verif state with custom router
    breach_router = FallbackLLMRouter(primary=GeminiProvider(_BreachGemini()))
    breach_gate = OutputSecurityGate(
        SecurityPolicy(
            require_identity_verification=True,
            protected_values=("Amity University Online",),
        )
    )
    spoken_pre: list[str] = []
    _run_worker(
        turns=[(1, 0, "Hello")],
        llm=breach_router,
        spoken=spoken_pre,
        security_gate=breach_gate,
        security_state=SecurityState(identity_verified=False),
    )
    assert "Amity University Online" not in spoken_pre[0]
    assert len(breach_router.history) == 0


def test_stale_generation_does_not_modify_history_tts_or_sqlite(tmp_path: Path) -> None:
    """Case 13: Stale generation is discarded before history sync, SQLite persistence, and TTS."""
    state_mgr = ConversationStateManager()
    state_mgr.transition(ConversationState.LISTENING, reason="init")

    primary = _FakeProvider(
        "gemini",
        "gemini-4-hydrogen",
        [LLMResponse(text="First reply", provider="gemini", model="gemini-4-hydrogen", latency_seconds=0.01)],
    )
    router = FallbackLLMRouter(
        primary=primary,
        is_generation_current=state_mgr.is_generation_current,
    )
    asyncio.run(router.generate_response("Hi", turn_id=1, generation_id=0))

    # User barges in -> generation_id advances from 0 to 1
    state_mgr.start_new_generation()
    changed = asyncio.run(router.replace_last_assistant_message("Stale replacement", generation_id=0))
    assert changed is False
    assert router.history[-1].text == "First reply"

    # Worker skips stale turn (gen_id=0 < current=1) without TTS or SQLite assistant insert
    db_path = tmp_path / "stale.db"
    spoken: list[str] = []

    async def _stale_scenario() -> list[tuple[Any, ...]]:
        storage = SQLiteCallStorage(db_path)
        await storage.initialize()
        try:
            await storage.start_session(session_id="sess-stale", mode=app_main.CallMode.GENERAL)
            await _run_worker_async(
                turns=[(1, 0, "Obsolete utterance")],
                llm=router,
                spoken=spoken,
                state_manager=state_mgr,
                storage=storage,
                session_id="sess-stale",
            )
        finally:
            await storage.close()

        conn = sqlite3.connect(str(db_path))
        try:
            return conn.execute(
                "SELECT message_id, speaker, message_text "
                "FROM transcript_messages WHERE session_id = ? "
                "ORDER BY turn_number, created_at",
                ("sess-stale",),
            ).fetchall()
        finally:
            conn.close()

    rows = asyncio.run(_stale_scenario())
    assert spoken == []
    assert rows == []


def test_legacy_test_double_without_replace_method_compatible() -> None:
    """Case 14: Legacy FakeGemini without replace_last_assistant_message still works and resets on BLOCKED."""
    class _LegacyFake:
        def __init__(self) -> None:
            self.resets = 0
            self.calls = 0

        def seed_opening_greeting(self, _t: str) -> None:
            return None

        async def generate_reply(self, _user_text: str, **_kw: Any) -> str:
            self.calls += 1
            if self.calls == 1:
                return 'Clean [WORKFLOW_STATE]{"x":1}[/WORKFLOW_STATE]'
            return "Leak +91-9800011223"

        def reset_conversation_history(self) -> None:
            self.resets += 1

        async def close(self) -> None:
            return None

    legacy = _LegacyFake()
    gate = OutputSecurityGate(
        SecurityPolicy(require_identity_verification=False, never_disclose_values=("+91-9800011223",))
    )
    spoken: list[str] = []
    _run_worker(
        turns=[(1, 0, "Turn 1"), (2, 0, "Turn 2")],
        llm=legacy,
        spoken=spoken,
        security_gate=gate,
        security_state=SecurityState(identity_verified=False),
    )
    assert spoken[0] == "Clean"
    assert "9800011223" not in spoken[1]
    assert legacy.resets == 2


def test_history_replacement_false_and_exception_trigger_safe_reset() -> None:
    """When replace_last_assistant_message returns False or raises, history is reset safely."""
    class _FailingReplaceRouter:
        def __init__(self, *, mode: str) -> None:
            self._mode = mode
            self.resets = 0
            self.calls = 0

        def seed_opening_greeting(self, _t: str) -> None:
            return None

        async def generate_reply(self, _user_text: str, **_kw: Any) -> str:
            self.calls += 1
            if self.calls == 1:
                return 'Sanitized turn [WORKFLOW_STATE]{"a":1}[/WORKFLOW_STATE]'
            return "Blocked contact +91-9800011223"

        async def replace_last_assistant_message(
            self, _text: str, generation_id: int | None = None
        ) -> bool:
            if self._mode == "false":
                return False
            raise RuntimeError("boom")

        def reset_conversation_history(self) -> None:
            self.resets += 1

        async def close(self) -> None:
            return None

    gate = OutputSecurityGate(
        SecurityPolicy(require_identity_verification=False, never_disclose_values=("+91-9800011223",))
    )

    for mode in ("false", "raise"):
        r = _FailingReplaceRouter(mode=mode)
        spoken: list[str] = []
        _run_worker(
            turns=[(1, 0, "One"), (2, 0, "Two")],
            llm=r,
            spoken=spoken,
            security_gate=gate,
            security_state=SecurityState(identity_verified=False),
        )
        assert spoken[0] == "Sanitized turn"
        assert "9800011223" not in spoken[1]
        assert r.resets == 2


def test_static_503_fallback_passes_through_output_gate_without_history_mutation(
    tmp_path: Path,
) -> None:
    """Static 503 fallback passes through OutputSecurityGate, speaks once, persists, and does not touch router history."""
    from llm import LLMServiceError

    primary = _FakeProvider(
        "gemini",
        "gemini-4-hydrogen",
        [LLMServiceError("503 down", provider="gemini", status_code=503, retryable=False)],
    )
    router = FallbackLLMRouter(primary=primary, fallback_enabled=False)
    router.seed_opening_greeting("Hello!")

    db_path = tmp_path / "static_503.db"
    spoken: list[str] = []

    async def _fallback_scenario() -> list[tuple[Any, ...]]:
        storage = SQLiteCallStorage(db_path)
        await storage.initialize()
        try:
            await storage.start_session(session_id="sess-503", mode=app_main.CallMode.GENERAL)
            await _run_worker_async(
                turns=[(1, 0, "Hi")],
                llm=router,
                spoken=spoken,
                storage=storage,
                session_id="sess-503",
            )
        finally:
            await storage.close()

        conn = sqlite3.connect(str(db_path))
        try:
            return conn.execute(
                "SELECT speaker, message_text, response_source "
                "FROM transcript_messages WHERE session_id = ? "
                "ORDER BY turn_number, created_at",
                ("sess-503",),
            ).fetchall()
        finally:
            conn.close()

    rows = asyncio.run(_fallback_scenario())

    assert spoken == [app_main.GEMINI_503_FALLBACK_TEXT]
    # Router history remains only the seeded opening greeting.
    assert len(router.history) == 2
    assert rows[-1] == ("sara", app_main.GEMINI_503_FALLBACK_TEXT, "fallback")


def test_sanitize_llm_reply_backward_compat_and_credential_redaction() -> None:
    """sanitize_llm_reply() redacts standard credentials and evaluate_output() redacts configured secrets."""
    student = StudentContext.from_dict(
        {"student_id": "CV-CRED-1", "full_name": "Aarav Sharma"}
    )
    wf = PostAdmissionWorkflow(student)
    wf.state.identity_verified = True

    cred_out = wf.sanitize_llm_reply("Using Bearer secret_tok_9999 and sk-abc1234567890.")
    assert "secret_tok_9999" not in cred_out
    assert "sk-abc1234567890" not in cred_out
    assert "[REDACTED]" in cred_out

    eval_out = wf.evaluate_output(
        "Runtime secret my_runtime_secret_key", secrets=("my_runtime_secret_key",)
    )
    assert eval_out.action == OutputGateAction.SANITIZED
    assert "my_runtime_secret_key" not in eval_out.text
    assert "[REDACTED]" in eval_out.text

    # Also verify router history does not retain Bearer or sk- credentials in runtime pipeline.
    primary = _FakeProvider(
        "gemini",
        "gemini-4-hydrogen",
        [
            LLMResponse(
                text="Header Bearer secret_tok_9999 and sk-abc1234567890",
                provider="gemini",
                model="gemini-4-hydrogen",
                latency_seconds=0.01,
            )
        ],
    )
    router = FallbackLLMRouter(primary=primary)
    spoken: list[str] = []
    _run_worker(turns=[(1, 0, "Status?")], llm=router, spoken=spoken)
    assert "secret_tok_9999" not in spoken[0]
    assert "sk-abc1234567890" not in spoken[0]
    assert "secret_tok_9999" not in router.history[-1].text
    assert "sk-abc1234567890" not in router.history[-1].text
    assert router.history[-1].text == spoken[0]
