"""Tests for the standalone Creator Club voice agent profile, prompt, and CLI wiring."""

from __future__ import annotations

from pathlib import Path

from config.settings import BASE_DIR, Settings
from engine import apply_context_to_settings, load_agent_profile_from_file, load_context_file
import main as app_main


def _base_settings(tmp_path: Path) -> Settings:
    return Settings(
        sarvam_api_key="test-sarvam-key",
        gemini_api_key="test-gemini-key",
        gemini_model="gemini-3.5-flash-lite",
        primary_llm_model="gemini-3.5-flash-lite",
        agent_name="Sara",
        log_dir=tmp_path / "logs",
    )


def test_creator_club_profile_loads_and_isolates_settings(tmp_path: Path) -> None:
    base = _base_settings(tmp_path)
    loaded = load_agent_profile_from_file(
        "agents/creator_club_profile.json",
        base_settings=base,
        base_dir=BASE_DIR,
    )

    assert loaded.profile.agent_id == "sara_creator_club"
    assert loaded.profile.agent_name == "Sara"
    assert loaded.settings.agent_id == "sara_creator_club"
    assert loaded.settings.agent_prompt_path.name == "creator_club_system_prompt.txt"
    assert loaded.settings.agent_runtime_metadata.get("role") == "creator_club"
    assert loaded.settings.agent_runtime_metadata.get("proactive_opening") is True

    # Base settings remain untouched
    assert base.agent_id != "sara_creator_club"
    assert app_main._resolve_runtime_agent_id(loaded.settings) is None


def test_creator_club_prompt_includes_required_pitch_points(tmp_path: Path) -> None:
    base = _base_settings(tmp_path)
    loaded = load_agent_profile_from_file(
        "agents/creator_club_profile.json",
        base_settings=base,
        base_dir=BASE_DIR,
    )
    prompt_lower = loaded.loaded_prompt.text.lower()

    for expected in (
        "creators club",
        "40–50 seconds",
        "social media platform",
        "cash rewards",
        "briefs",
        "referral link",
        "28%",
        "2035",
        "50%",
        "mentor",
        "interested",
        "whatsapp",
        "tutorial video",
        "script",
        "student name",
        "1 minute",
        "free",
    ):
        assert expected in prompt_lower


def test_cli_resolves_creator_club_aliases_and_banner(tmp_path: Path) -> None:
    base = _base_settings(tmp_path)

    for argv in (
        ["--agent", "creator_club"],
        ["--agent", "sara_creator_club"],
        ["--agent-profile", "agents/creator_club_profile.json"],
    ):
        args = app_main._parse_args(argv)
        loaded = app_main._resolve_cli_agent_profile(args, base_settings=base)
        ctx_file = load_context_file(
            "context_creator_club_sample.json",
            context_fields=loaded.profile.context_fields,
            base_dir=BASE_DIR,
        )
        loaded_settings = apply_context_to_settings(loaded.settings, ctx_file)
        assert loaded.profile.agent_id == "sara_creator_club"
        assert (
            app_main._resolve_agent_mode_label(
                loaded_settings.agent_name, loaded_settings.agent_runtime_metadata
            )
            == "Creator Club"
        )
        assert (
            app_main._format_banner_title(
                loaded_settings.agent_name, loaded_settings.agent_runtime_metadata
            )
            == "COLLEGE VIDYA - SARA (CREATOR CLUB)"
        )
        ctx = app_main._build_general_mode_runtime_context(
            loaded_settings.agent_runtime_metadata
        )
        assert "Agent Role: creator_club" in ctx
        assert "Student Name: Aarav Sharma" in ctx


def test_creator_club_latency_optimizations(tmp_path: Path) -> None:
    """Verify instant opening config, first-clause soft split, and max_output_tokens."""
    from conversation.sentence_splitter import IncrementalSentenceSplitter
    from services.gemini_llm import GeminiLLM

    base = _base_settings(tmp_path)
    loaded = load_agent_profile_from_file(
        "agents/creator_club_profile.json",
        base_settings=base,
        base_dir=BASE_DIR,
    )
    ctx_file = load_context_file(
        "context_creator_club_sample.json",
        context_fields=loaded.profile.context_fields,
        base_dir=BASE_DIR,
    )
    settings_with_ctx = apply_context_to_settings(loaded.settings, ctx_file)
    meta = settings_with_ctx.agent_runtime_metadata
    assert isinstance(meta.get("opening_greeting"), str)
    assert "Aarav Sharma" in meta["opening_greeting"]
    assert meta.get("student_name") == "Aarav Sharma"
    assert meta.get("max_output_tokens") == 220

    llm = GeminiLLM(loaded.settings, client_factory=lambda _k: object())
    gen_cfg = llm._build_generation_config()
    assert gen_cfg is not None
    assert gen_cfg.get("max_output_tokens") == 220

    # First-chunk soft split flushes early at natural comma/dash once >= 40 chars.
    splitter = IncrementalSentenceSplitter(
        max_chars=120,
        soft_split_min_chars=60,
        first_chunk_soft_split_min_chars=40,
    )
    first_emitted = splitter.push(
        "नमस्ते, मैं College Vidya से Sara बात कर रही हूँ, और आज एक खास offer है। "
    )
    assert len(first_emitted) >= 1
    assert len(first_emitted[0]) < 65


def test_creator_club_accepts_enrolled_student_dataset_without_post_admission_adapter(
    tmp_path: Path, monkeypatch
) -> None:
    """Passing a student dataset updates Creator Club's name confirmation without PostAdmissionContextAdapter."""
    from workflows.models import StudentContext

    base = _base_settings(tmp_path)
    loaded = load_agent_profile_from_file(
        "agents/creator_club_profile.json",
        base_settings=base,
        base_dir=BASE_DIR,
    )
    student = StudentContext(student_id="CV-CC-99", full_name="Priya Nair")
    captured: dict[str, object] = {}

    async def _fake_run_realtime_stt(settings, logger, *, device_index=None, student=None, **_kw):
        is_cc = settings.agent_runtime_metadata.get("role") == "creator_club"
        if is_cc and student is not None:
            captured["student_name"] = student.full_name
            captured["is_creator_club"] = is_cc
        return 0

    monkeypatch.setattr(app_main, "load_settings", lambda **_kw: base)
    monkeypatch.setattr(app_main, "run_realtime_stt", _fake_run_realtime_stt)
    monkeypatch.setattr(
        StudentContext,
        "from_json_file",
        classmethod(lambda cls, _p: student),
    )

    rc = app_main.run(["--agent", "creator_club", "--student-file", "dummy.json"])
    assert rc == 0
    assert captured["is_creator_club"] is True
    assert captured["student_name"] == "Priya Nair"
    assert loaded.profile.agent_id == "sara_creator_club"


def test_creator_club_static_opening_skips_llm_and_splits_tts(tmp_path: Path) -> None:
    """Creator Club speaks its configured opening_greeting with 0 Gemini calls and split TTS."""
    import asyncio
    import logging
    from types import SimpleNamespace

    import numpy as np
    from engine import ConversationEngine
    from llm import FallbackLLMRouter

    base = _base_settings(tmp_path)
    loaded = load_agent_profile_from_file(
        "agents/creator_club_profile.json",
        base_settings=base,
        base_dir=BASE_DIR,
    )

    class _FailIfCalledProvider:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

        async def generate(self, req):  # pragma: no cover - must never be called for opening
            raise AssertionError(f"Static opening should skip Gemini LLM: {req}")

    class _RecordingTTS:
        def __init__(self) -> None:
            self.chunks: list[str] = []

        async def synthesize(self, text: str, **_kw):
            self.chunks.append(text)
            return SimpleNamespace(
                samples=np.full(50, 10, dtype=np.int16),
                sample_rate=16000,
                channels=1,
                language_code="hi-IN",
                duration_seconds=0.01,
            )

    class _FakeSpeaker:
        is_playing = False
        current_playback_rms = 0.0

        def stop(self) -> None:
            return None

        async def play(self, *_a, **_kw):
            return SimpleNamespace(duration_seconds=0.01, interrupted=False, underflow_count=0)

    router = FallbackLLMRouter(
        primary=_FailIfCalledProvider(),  # type: ignore[arg-type]
        system_prompt=loaded.loaded_prompt.text,
    )
    engine = ConversationEngine(router, loaded_prompt=loaded.loaded_prompt)
    tts = _RecordingTTS()
    q: asyncio.Queue[tuple[int, int, str] | None] = asyncio.Queue()
    q.put_nowait(None)

    asyncio.run(
        app_main._llm_tts_worker(
            q,
            router,  # type: ignore[arg-type]
            tts,  # type: ignore[arg-type]
            _FakeSpeaker(),  # type: ignore[arg-type]
            SimpleNamespace(print_line=lambda _l: None),  # type: ignore[arg-type]
            asyncio.Event(),
            0.0,
            "Sara",
            logging.getLogger("test_creator_club_opening"),
            asyncio.Event(),
            silence_timeout_seconds=0.0,
            engine=engine,
            runtime_metadata=loaded.settings.agent_runtime_metadata,
        )
    )

    assert len(tts.chunks) >= 2
    assert len(tts.chunks[0]) < 75
    assert len(router.history) == 2
    assert router.history[1].role == "assistant"
    assert router.history[1].text == loaded.settings.agent_runtime_metadata["opening_greeting"]
