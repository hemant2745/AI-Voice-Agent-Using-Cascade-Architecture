"""Incremental sentence splitter for Hindi, English, and Hinglish LLM streams."""

from __future__ import annotations

from security.normalization import METADATA_TAG_RE, strip_and_parse_workflow_metadata

_METADATA_OPEN = "[WORKFLOW_STATE]"
_SENTENCE_TERMINATORS = frozenset({"।", "॥", ".", "?", "!"})
_SOFT_BREAK_PUNCTUATION = frozenset({",", ";", "—", "–", ":"})
_ABBREVIATIONS = frozenset(
    {
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "sr",
        "jr",
        "st",
        "no",
        "rs",
        "e.g",
        "i.e",
        "etc",
        "vs",
    }
)


def _preceding_abbrev_token(text: str, dot_index: int) -> str:
    """Extract the alphabetic/dotted token immediately preceding `text[dot_index]`."""
    start = dot_index - 1
    while start >= 0 and (text[start].isalpha() or text[start] == "."):
        start -= 1
    return text[start + 1 : dot_index].strip(".").lower()


def _trailing_metadata_prefix_index(text: str) -> int | None:
    """Return index of a trailing partial `[WORKFLOW_STATE]` prefix, if any."""
    last_bracket = text.rfind("[")
    if last_bracket < 0:
        return None
    tail = text[last_bracket:]
    if len(tail) < len(_METADATA_OPEN) and _METADATA_OPEN.startswith(tail):
        return last_bracket
    return None


class IncrementalSentenceSplitter:
    """Stateful chunk-to-sentence splitter with Hindi/English/Hinglish & metadata guards."""

    def __init__(
        self,
        *,
        min_chars: int = 20,
        min_words: int = 3,
        max_chars: int = 220,
        soft_split_min_chars: int = 120,
        first_chunk_soft_split_min_chars: int | None = None,
    ) -> None:
        if min_chars < 0:
            raise ValueError("min_chars must be >= 0.")
        if min_words < 0:
            raise ValueError("min_words must be >= 0.")
        if max_chars < 20:
            raise ValueError("max_chars must be >= 20.")
        if soft_split_min_chars < 1 or soft_split_min_chars >= max_chars:
            raise ValueError("soft_split_min_chars must be in [1, max_chars).")
        if first_chunk_soft_split_min_chars is not None and (
            first_chunk_soft_split_min_chars < 10
            or first_chunk_soft_split_min_chars >= max_chars
        ):
            raise ValueError("first_chunk_soft_split_min_chars must be in [10, max_chars).")

        self._min_chars = min_chars
        self._min_words = min_words
        self._max_chars = max_chars
        self._soft_split_min_chars = soft_split_min_chars
        self._first_chunk_soft_split_min_chars = first_chunk_soft_split_min_chars
        self._emitted_count = 0
        self._buffer = ""

    def reset(self) -> None:
        """Clear any buffered partial text."""
        self._buffer = ""
        self._emitted_count = 0

    def _strip_complete_metadata(self) -> None:
        """Remove complete `[WORKFLOW_STATE]...[/WORKFLOW_STATE]` blocks from buffer."""
        if METADATA_TAG_RE.search(self._buffer):
            self._buffer = METADATA_TAG_RE.sub(" ", self._buffer)

    def _safe_prefix_length(self) -> int:
        """Return length of buffer prefix guaranteed free of incomplete metadata tags."""
        open_idx = self._buffer.find(_METADATA_OPEN)
        if open_idx >= 0:
            return open_idx
        partial_idx = _trailing_metadata_prefix_index(self._buffer)
        if partial_idx is not None:
            return partial_idx
        return len(self._buffer)

    def _is_sentence_boundary(self, text: str, idx: int) -> bool:
        """Return True when `text[idx]` is a valid end-of-sentence terminator."""
        ch = text[idx]
        if ch not in _SENTENCE_TERMINATORS:
            return False

        # Require trailing whitespace so decimals, domains, ellipses, and
        # mid-token chunk boundaries are not split prematurely.
        if idx + 1 >= len(text) or not text[idx + 1].isspace():
            return False

        if ch == ".":
            if idx > 0 and text[idx - 1] == ".":
                return False
            if idx > 0 and text[idx - 1].isdigit() and idx + 1 < len(text) and text[idx + 1].isdigit():
                return False
            token = _preceding_abbrev_token(text, idx)
            if token in _ABBREVIATIONS:
                return False

        return True

    def _find_max_length_split(self, text: str) -> int | None:
        """Find a word-safe split index when `text` exceeds `max_chars`."""
        limit = min(self._max_chars, len(text))
        floor = min(self._soft_split_min_chars, limit - 1)

        # 1. Prefer clause punctuation followed by whitespace in [floor, limit).
        for idx in range(limit - 1, floor - 1, -1):
            if text[idx] in _SOFT_BREAK_PUNCTUATION and idx + 1 < len(text) and text[idx + 1].isspace():
                return idx + 1

        # 2. Prefer any whitespace in [floor, limit).
        for idx in range(limit - 1, floor - 1, -1):
            if text[idx].isspace():
                return idx

        # 3. Fallback to earlier whitespace so we never split mid-word.
        for idx in range(floor - 1, 0, -1):
            if text[idx].isspace():
                return idx

        return None

    def push(self, chunk: str) -> list[str]:
        """Append `chunk` and return any complete, speakable sentences."""
        if not chunk:
            return []

        self._buffer += chunk
        emitted: list[str] = []

        while True:
            self._strip_complete_metadata()
            safe_len = self._safe_prefix_length()
            safe_prefix = self._buffer[:safe_len]
            if not safe_prefix.strip():
                break

            split_at: int | None = None
            allow_first_soft = (
                self._emitted_count == 0
                and self._first_chunk_soft_split_min_chars is not None
            )
            for idx in range(len(safe_prefix)):
                is_hard = self._is_sentence_boundary(safe_prefix, idx)
                is_first_soft = (
                    allow_first_soft
                    and safe_prefix[idx] in _SOFT_BREAK_PUNCTUATION
                    and idx + 1 < len(safe_prefix)
                    and safe_prefix[idx + 1].isspace()
                )
                if not (is_hard or is_first_soft):
                    continue
                candidate = safe_prefix[: idx + 1].strip()
                req_chars = (
                    self._first_chunk_soft_split_min_chars
                    if is_first_soft and not is_hard
                    else self._min_chars
                )
                if (
                    req_chars is not None
                    and len(candidate) >= req_chars
                    and len(candidate.split()) >= self._min_words
                ):
                    split_at = idx + 1
                    break

            if split_at is None and len(safe_prefix.lstrip()) > self._max_chars:
                split_at = self._find_max_length_split(safe_prefix)

            if split_at is None:
                break

            sentence = safe_prefix[:split_at].strip()
            remainder = self._buffer[split_at:].lstrip()
            self._buffer = remainder
            if sentence:
                self._emitted_count += 1
                emitted.append(sentence)

        return emitted

    def flush(self) -> str | None:
        """Flush and return any remaining speakable text at end-of-stream."""
        if not self._buffer:
            return None
        cleaned, _ = strip_and_parse_workflow_metadata(self._buffer)
        self._buffer = ""
        return cleaned or None
