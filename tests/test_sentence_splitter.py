"""Offline unit tests for IncrementalSentenceSplitter."""

from __future__ import annotations

from conversation.sentence_splitter import IncrementalSentenceSplitter


def _run_chunks(
    splitter: IncrementalSentenceSplitter, chunks: list[str]
) -> list[str]:
    out: list[str] = []
    for chunk in chunks:
        out.extend(splitter.push(chunk))
    tail = splitter.flush()
    if tail is not None:
        out.append(tail)
    return out


def test_english_question_exclamation_and_multiple_sentences() -> None:
    splitter = IncrementalSentenceSplitter()
    result = _run_chunks(
        splitter,
        [
            "Hello there, how can I help you today? ",
            "Your admission is completely verified! ",
            "Please check your student portal for updates.",
        ],
    )
    assert result == [
        "Hello there, how can I help you today?",
        "Your admission is completely verified!",
        "Please check your student portal for updates.",
    ]


def test_hindi_danda_and_double_danda() -> None:
    splitter = IncrementalSentenceSplitter()
    result = _run_chunks(
        splitter,
        [
            "नमस्ते, मैं कॉलेज विद्या से सारा बोल रही हूँ। ",
            "आपका प्रवेश अब पूरी तरह से सत्यापित हो गया है॥ ",
            "क्या मैं आपकी कोई और मदद कर सकती हूँ?",
        ],
    )
    assert result == [
        "नमस्ते, मैं कॉलेज विद्या से सारा बोल रही हूँ।",
        "आपका प्रवेश अब पूरी तरह से सत्यापित हो गया है॥",
        "क्या मैं आपकी कोई और मदद कर सकती हूँ?",
    ]


def test_hinglish_and_devanagari_combining_marks() -> None:
    splitter = IncrementalSentenceSplitter()
    result = _run_chunks(
        splitter,
        [
            "Aapki university की विद्यार्थी portal ID activate हो चुकी है। ",
            "Aap abhi login karke apni classes check कर सकते हैं।",
        ],
    )
    assert result == [
        "Aapki university की विद्यार्थी portal ID activate हो चुकी है।",
        "Aap abhi login karke apni classes check कर सकते हैं।",
    ]


def test_decimals_versions_and_ellipses_do_not_false_split() -> None:
    splitter = IncrementalSentenceSplitter()
    result = _run_chunks(
        splitter,
        [
            "Your score is 98.6 percent and CGPA is 3.5 or 10.00 total. ",
            "We upgraded to bulbul v4.1.2 today... please wait a moment! ",
            "Everything is ready now.",
        ],
    )
    assert result == [
        "Your score is 98.6 percent and CGPA is 3.5 or 10.00 total.",
        "We upgraded to bulbul v4.1.2 today... please wait a moment!",
        "Everything is ready now.",
    ]


def test_abbreviations_case_insensitive_do_not_split() -> None:
    splitter = IncrementalSentenceSplitter()
    result = _run_chunks(
        splitter,
        [
            "Please contact dr. Sharma or Mr. Verma and Mrs. Rao. ",
            "Fee is Rs. 5000 e.g. for semester one, i.e. tuition, etc. vs. hostel.",
        ],
    )
    assert result == [
        "Please contact dr. Sharma or Mr. Verma and Mrs. Rao.",
        "Fee is Rs. 5000 e.g. for semester one, i.e. tuition, etc. vs. hostel.",
    ]


def test_short_fragment_merging_and_flush() -> None:
    splitter = IncrementalSentenceSplitter(min_chars=20, min_words=3)
    # "Ji." and "Ok." are too short to emit standalone; they merge into the next clause.
    emitted_during_push = splitter.push("Ji. Ok. Your mentor will call you back shortly. ")
    assert emitted_during_push == ["Ji. Ok. Your mentor will call you back shortly."]

    # Short trailing text must still be emitted by flush() without data loss.
    assert splitter.push("Thanks!") == []
    assert splitter.flush() == "Thanks!"


def test_max_length_splitting_without_mid_word_break() -> None:
    splitter = IncrementalSentenceSplitter(max_chars=80, soft_split_min_chars=40)
    long_text = (
        "Welcome to College Vidya post admission support, where your dedicated "
        "academic mentor will guide you through every single onboarding step "
        "without any confusion at all "
    )
    emitted = splitter.push(long_text)
    tail = splitter.flush()
    all_parts = emitted + ([tail] if tail else [])

    assert len(emitted) >= 1
    for part in emitted:
        assert len(part) <= 80
    # Rejoining all parts preserves every word with no mid-word split or loss.
    assert " ".join(all_parts).split() == long_text.split()


def test_arbitrary_chunk_boundaries_and_multiple_sentences_in_one_chunk() -> None:
    full = (
        "Hello, I am Sara from College Vidya! "
        "आपका एडमिशन कन्फर्म हो गया है। "
        "Let me know if you have any questions."
    )
    # Feed 2 characters at a time across every boundary.
    char_chunks = [full[i : i + 2] for i in range(0, len(full), 2)]
    by_two = _run_chunks(IncrementalSentenceSplitter(), char_chunks)
    one_shot = _run_chunks(IncrementalSentenceSplitter(), [full])
    assert by_two == one_shot == [
        "Hello, I am Sara from College Vidya!",
        "आपका एडमिशन कन्फर्म हो गया है।",
        "Let me know if you have any questions.",
    ]


def test_workflow_metadata_single_and_split_chunks() -> None:
    splitter = IncrementalSentenceSplitter()
    # Single chunk with metadata
    out1 = _run_chunks(
        splitter,
        [
            'Your fee receipt is ready. [WORKFLOW_STATE]{"stage": "lms"}[/WORKFLOW_STATE] '
            "Please check your email."
        ],
    )
    assert out1 == [
        "Your fee receipt is ready.",
        "Please check your email.",
    ]

    # Split metadata across multiple chunks
    splitter.reset()
    p1 = splitter.push("Your fee receipt is ready. [WORK")
    assert p1 == ["Your fee receipt is ready."]
    p2 = splitter.push('FLOW_STATE]{"stage": "lms"')
    assert p2 == []
    p3 = splitter.push("}[/WORKFLOW_STATE] Please check your email.")
    tail = splitter.flush()
    assert p2 == []
    assert p3 + ([tail] if tail else []) == ["Please check your email."]
    assert "WORKFLOW_STATE" not in " ".join(p1 + p2 + p3 + ([tail] if tail else []))


def test_unclosed_metadata_held_back_during_push_and_reset() -> None:
    splitter = IncrementalSentenceSplitter()
    assert splitter.push("First complete sentence here. [WORKFLOW_STATE]{\"partial\":") == [
        "First complete sentence here."
    ]
    # Nothing from unclosed metadata is emitted during push()
    assert splitter.push(" still unclosed text.") == []

    # reset() clears buffer cleanly
    splitter.reset()
    assert splitter.flush() is None


def test_immediate_emission_for_danda_question_exclamation_without_trailing_space() -> None:
    """Chunks ending in '।', '॥', '?', or '!' emit immediately when min guards pass."""
    for sentence in (
        "क्या आपने अपना diploma complete कर लिया है।",
        "आपका प्रवेश अब पूरी तरह से सत्यापित हो गया है॥",
        "क्या आप ये free mentorship session लेना चाहेंगे?",
        "Your post admission verification is complete!",
    ):
        splitter = IncrementalSentenceSplitter()
        emitted = splitter.push(sentence)
        assert emitted == [sentence]
        assert splitter.flush() is None


def test_closing_quotes_emit_immediately_and_incomplete_quotes_stay_buffered() -> None:
    """Terminator followed by closing quote emits immediately; open quotes wait until closed."""
    splitter = IncrementalSentenceSplitter()
    assert splitter.push('उसने पूछा, "क्या आप अभी जॉब करते हैं?"') == [
        'उसने पूछा, "क्या आप अभी जॉब करते हैं?"'
    ]
    assert splitter.flush() is None

    splitter.reset()
    assert splitter.push('उन्होंने कहा, "आज कॉल आ सकती है।') == []
    assert splitter.push(' कृपया तैयार रहें।"') == [
        'उन्होंने कहा, "आज कॉल आ सकती है। कृपया तैयार रहें।"'
    ]
    assert splitter.flush() is None

    # Apostrophes inside words do not trap quotes open.
    splitter.reset()
    assert splitter.push("Don't worry, aren't you joining today?") == [
        "Don't worry, aren't you joining today?"
    ]


def test_ascii_period_decimal_abbreviation_and_url_stay_strict() -> None:
    """ASCII period, decimals, abbreviations, ellipses, and URLs never split at chunk boundary."""
    splitter = IncrementalSentenceSplitter()
    assert splitter.push("He completed B.Tech.") == []
    assert splitter.push(" from Dr.") == []
    assert splitter.push(" Sharma with 3.5 CGPA... please check https://example.com/page?") == []
    assert splitter.push("id=1 right now.") == []
    assert splitter.flush() == (
        "He completed B.Tech. from Dr. Sharma with 3.5 CGPA... please check "
        "https://example.com/page?id=1 right now."
    )
