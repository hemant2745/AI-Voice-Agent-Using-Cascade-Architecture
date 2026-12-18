"""Workflow-independent text normalization and metadata-tag stripping helpers."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

METADATA_TAG_RE = re.compile(
    r"\s*\[WORKFLOW_STATE\](.*?)\[/WORKFLOW_STATE\]\s*",
    re.DOTALL,
)


def normalize_for_privacy_check(text: str) -> str:
    """Lowercase, collapse whitespace, strip punctuation for robust substring matching."""
    lowered = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"[\s\-_/,\.]+", " ", lowered).strip()


def strip_and_parse_workflow_metadata(
    raw_reply: str,
) -> tuple[str, dict[str, Any]]:
    """Strip any `[WORKFLOW_STATE]...[/WORKFLOW_STATE]` tag cleanly before TTS."""
    match = METADATA_TAG_RE.search(raw_reply)
    if not match:
        return raw_reply.strip(), {}

    clean_reply = METADATA_TAG_RE.sub("", raw_reply).strip()
    payload_text = match.group(1).strip()
    try:
        parsed = json.loads(payload_text)
        return clean_reply, parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return clean_reply, {}


_SINGLE_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "shunya": "0",
    "shoonya": "0",
    "शून्य": "0",
    "शुन्य": "0",
    "सिफर": "0",
    "जीरो": "0",
    "ज़िरो": "0",
    "ज़ेरो": "0",
    "one": "1",
    "ek": "1",
    "एक": "1",
    "वन": "1",
    "two": "2",
    "do": "2",
    "दो": "2",
    "टू": "2",
    "three": "3",
    "teen": "3",
    "tin": "3",
    "तीन": "3",
    "थ्री": "3",
    "four": "4",
    "char": "4",
    "chaar": "4",
    "चार": "4",
    "फोर": "4",
    "five": "5",
    "paanch": "5",
    "panch": "5",
    "पांच": "5",
    "पाँच": "5",
    "फाइव": "5",
    "six": "6",
    "chhe": "6",
    "che": "6",
    "छह": "6",
    "छः": "6",
    "छै": "6",
    "सिक्स": "6",
    "seven": "7",
    "saat": "7",
    "sat": "7",
    "सात": "7",
    "सेवन": "7",
    "eight": "8",
    "aath": "8",
    "ath": "8",
    "आठ": "8",
    "एट": "8",
    "nine": "9",
    "nau": "9",
    "नौ": "9",
    "नाइन": "9",
}
_REPEAT_WORD_MULTIPLIER: dict[str, int] = {
    "double": 2,
    "triple": 3,
    "डबल": 2,
    "ट्रिपल": 3,
}
_TOKEN_DIGIT_SPLIT_RE = re.compile(r"[a-zA-Z\u0900-\u097f]+|[0-9\u0966-\u096f]+")


def normalize_unicode_digits(text: str) -> str:
    """Convert Unicode decimal digits (e.g. Devanagari ०-९) to ASCII 0-9."""
    if not text:
        return ""
    out: list[str] = []
    for ch in text:
        if "0" <= ch <= "9":
            out.append(ch)
        elif ch.isdigit():
            try:
                out.append(str(unicodedata.digit(ch)))
            except (TypeError, ValueError):
                out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def extract_digits_including_words(text: str) -> str:
    """Extract ASCII digit stream from numeric characters and English/Hindi digit words."""
    if not text:
        return ""
    normalized = normalize_unicode_digits(unicodedata.normalize("NFC", text))
    digits: list[str] = []
    pending_repeat = 1
    for tok in _TOKEN_DIGIT_SPLIT_RE.findall(normalized):
        if tok.isdigit():
            if pending_repeat > 1:
                digits.append(tok[0] * pending_repeat)
                if len(tok) > 1:
                    digits.append(tok[1:])
                pending_repeat = 1
            else:
                digits.append(tok)
            continue
        low = tok.lower()
        if low in _REPEAT_WORD_MULTIPLIER:
            pending_repeat = _REPEAT_WORD_MULTIPLIER[low]
            continue
        mapped = _SINGLE_DIGIT_WORDS.get(low) or _SINGLE_DIGIT_WORDS.get(tok)
        if mapped is not None:
            digits.append(mapped * pending_repeat)
            pending_repeat = 1
        else:
            pending_repeat = 1
    return "".join(digits)


def extract_trailing_digits_including_words(text: str) -> str:
    """Extract contiguous trailing digits/digit-words at the end of `text`."""
    if not text:
        return ""
    normalized = normalize_unicode_digits(unicodedata.normalize("NFC", text))
    parts = re.findall(r"[a-zA-Z\u0900-\u097f]+|[0-9]+|[^\s\w]", normalized)
    # Strip trailing punctuation characters from the end before scanning backward.
    while parts and not re.match(r"^[a-zA-Z\u0900-\u097f0-9]+$", parts[-1]):
        parts.pop()
    trailing: list[str] = []
    for tok in reversed(parts):
        low = tok.lower()
        if (
            tok.isdigit()
            or low in _SINGLE_DIGIT_WORDS
            or tok in _SINGLE_DIGIT_WORDS
            or low in _REPEAT_WORD_MULTIPLIER
            or tok in _REPEAT_WORD_MULTIPLIER
        ):
            trailing.append(tok)
        else:
            break
    if not trailing:
        return ""
    return extract_digits_including_words(" ".join(reversed(trailing)))
