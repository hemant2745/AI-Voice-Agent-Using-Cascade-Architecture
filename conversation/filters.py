"""Conservative transcript filtering helpers (separate from STT)."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[^\s.,!?।\"'`~-]+")
_LATIN_FILLER_RE = re.compile(r"^(?:h+m+|u+m+|u+h+|m+h*m+|e+r+|a+h+)$")
_DEVANAGARI_FILLER_RE = re.compile(
    r"^(?:ह+(?:म्|म)+|हं|हुं|उ+(?:म्|म)+|अं|आह|ओह)$"
)
_LEADING_REPEAT_PUNCT_RE = re.compile(r"^(?:[.,!?;:\-…।]+(?:\s+|$)){2,}|^[.,!?;:…।]{2,}\s*")

_EXACT_FILLERS = frozenset(
    {
        "hmm",
        "hm",
        "umm",
        "um",
        "uh",
        "er",
        "ah",
        "mm",
        "mmm",
        "mhm",
        "हम्म",
        "हम्",
        "हं",
        "हुं",
        "उम",
        "उम्म",
        "अं",
        "आह",
        "ओह",
    }
)

_VALID_SHORT_RESPONSES = frozenset(
    {
        "yes",
        "no",
        "yeah",
        "yep",
        "nope",
        "ok",
        "okay",
        "sure",
        "fine",
        "good",
        "great",
        "thanks",
        "thank you",
        "haan",
        "han",
        "haan ji",
        "han ji",
        "ji",
        "ji haan",
        "nahi",
        "nahin",
        "theek hai",
        "thik hai",
        "bataiye",
        "boliye",
        "हाँ",
        "हां",
        "हाँ जी",
        "हां जी",
        "जी",
        "जी हाँ",
        "नहीं",
        "ठीक है",
        "बताइए",
        "बोलिए",
        "धन्यवाद",
    }
)

_INCOMPLETE_FRAGMENT_PHRASES = frozenset(
    {
        "i mean",
        "i was",
        "i just",
        "we were",
        "and then",
        "or maybe",
        "actually",
        "however",
        "because",
        "so basically",
        "like i",
        "um i",
        "hum log",
        "ham log",
        "aur phir",
        "main toh",
        "mera matlab",
        "lekin",
        "kyunki",
        "हम लोग",
        "मैं तो",
        "और फिर",
        "मेरा मतलब",
        "लेकिन",
        "क्योंकि",
        "तो फिर",
        "मतलब",
    }
)

_QUESTION_STARTERS = frozenset(
    {
        "what",
        "when",
        "where",
        "why",
        "how",
        "who",
        "which",
        "can",
        "could",
        "will",
        "would",
        "is",
        "are",
        "do",
        "does",
        "kya",
        "kab",
        "kahan",
        "kaise",
        "kyun",
        "kyon",
        "kaun",
        "क्या",
        "कब",
        "कहाँ",
        "कैसे",
        "क्यों",
        "कौन",
    }
)

_TRAILING_ELLIPSIS_RE = re.compile(r"(?:\.{2,}|…)\s*$")


def _is_filler_token(token: str) -> bool:
    """Return True only if a single normalized token is a pure hesitation sound."""
    lowered = token.lower()
    if lowered in _EXACT_FILLERS:
        return True
    if _LATIN_FILLER_RE.match(lowered):
        return True
    if _DEVANAGARI_FILLER_RE.match(lowered):
        return True
    return False


def is_punctuation_only(text: str) -> bool:
    """Return True if `text` contains no alphanumeric characters (English/Devanagari)."""
    cleaned = text.strip()
    if not cleaned:
        return True
    return not any(ch.isalnum() for ch in cleaned)


def sanitize_partial_transcript(text: str) -> str:
    """Trim repeated noise punctuation at the start of partial transcripts."""
    cleaned = text.strip()
    if is_punctuation_only(cleaned):
        return ""
    stripped = _LEADING_REPEAT_PUNCT_RE.sub("", cleaned).strip()
    return stripped if not is_punctuation_only(stripped) else ""


def is_meaningless_filler(text: str) -> bool:
    """Return True if `text` consists exclusively of repeated filler sounds or punctuation.

    Meaningful short answers such as "हाँ", "नहीं", "जी", "Okay", "Yes", "No",
    "Hi", or "Hello" always return False. Legitimate repeated words are preserved.
    """
    if is_punctuation_only(text):
        return True

    tokens = _TOKEN_RE.findall(text.strip())
    if not tokens:
        return True

    return all(_is_filler_token(token) for token in tokens)


def is_valid_short_response(text: str) -> bool:
    """Return True when normalized `text` matches a known valid short answer/ack."""
    tokens = _TOKEN_RE.findall(text.strip())
    if not tokens:
        return False
    normalized = " ".join(tok.lower() for tok in tokens)
    return normalized in _VALID_SHORT_RESPONSES


def is_incomplete_speech_fragment(
    text: str,
    *,
    after_interruption: bool = False,
) -> bool:
    """Return True only when `text` is a clearly unfinished speech fragment.

    Valid short responses ("हाँ", "नहीं", "जी", "ठीक है", "Yes", "No", "Okay")
    and complete short questions ("?" or question words with >= 2 tokens)
    always return False.
    """
    cleaned = text.strip()
    if not cleaned or is_punctuation_only(cleaned) or is_meaningless_filler(cleaned):
        return False

    if "?" in cleaned:
        return False

    tokens = _TOKEN_RE.findall(cleaned)
    if not tokens:
        return False

    normalized = " ".join(tok.lower() for tok in tokens)
    if normalized in _VALID_SHORT_RESPONSES:
        return False

    if len(tokens) >= 2 and tokens[0].lower() in _QUESTION_STARTERS:
        return False

    if _TRAILING_ELLIPSIS_RE.search(cleaned):
        return len(tokens) <= 4

    if normalized in _INCOMPLETE_FRAGMENT_PHRASES:
        return True

    if after_interruption and cleaned.endswith(",") and len(tokens) <= 3:
        return True

    return False
