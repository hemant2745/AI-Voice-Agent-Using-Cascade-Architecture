"""Incremental sentence splitter for Hindi, English, and Hinglish LLM streams."""

from __future__ import annotations

from security.normalization import METADATA_TAG_RE, strip_and_parse_workflow_metadata

_METADATA_OPEN = "[WORKFLOW_STATE]"
_SENTENCE_TERMINATORS = frozenset({"।", "॥", ".", "?", "!"})
_IMMEDIATE_TERMINATORS = frozenset({"।", "॥", "?", "!"})
_CLOSING_QUOTES = frozenset({'"', "'", "”", "’"})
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
        "b.tech",
        "m.tech",
        "ph.d",
    }
)


def _quote_state_at(text: str, end_exclusive: int) -> tuple[bool, bool, bool]:
    """Return `(straight_double_open, curly_double_open, single_quote_open)` over `text[:end_exclusive]`."""
    straight_double_open = False
    curly_double_depth = 0
    single_open = False
    curly_single_depth = 0

    for idx in range(min(end_exclusive, len(text))):
        ch = text[idx]
        if ch == '"':
            straight_double_open = not straight_double_open
        elif ch == "“":
            curly_double_depth += 1
        elif ch == "”":
            if curly_double_depth > 0:
                curly_double_depth -= 1
        elif ch == "‘":
            curly_single_depth += 1
        elif ch == "’":
            # Only close an explicit opening single quote; avoid treating English apostrophes as quotes.
            if curly_single_depth > 0 and not (idx > 0 and text[idx - 1].isalnum()):
                curly_single_depth -= 1
        elif ch == "'":
            if single_open:
                # Internal apostrophes inside contractions (don't/I'm) do not close/open quotes.
                if not (
                    idx > 0
                    and idx + 1 < len(text)
                    and text[idx - 1].isalnum()
                    and text[idx + 1].isalnum()
                ):
                    single_open = False
            else:
                if not (idx > 0 and text[idx - 1].isalnum()):
                    single_open = True

    return (
        straight_double_open,
        curly_double_depth > 0,
        single_open or curly_single_depth > 0,
    )


def _has_unclosed_quote(text: str, end_exclusive: int) -> bool:
    """Return True when `text[:end_exclusive]` is inside an open quotation."""
    return any(_quote_state_at(text, end_exclusive))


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

    def _hard_boundary_split_end(self, text: str, idx: int) -> int | None:
        """Return exclusive split end index if `text[idx]` completes a sentence, else None."""
        ch = text[idx]
        if ch not in _SENTENCE_TERMINATORS:
            return None

        if ch == ".":
            # Require trailing whitespace so decimals, domains, ellipses, and
            # mid-token chunk boundaries are not split prematurely.
            if idx + 1 >= len(text) or not text[idx + 1].isspace():
                return None
            if idx > 0 and text[idx - 1] == ".":
                return None
            if (
                idx > 0
                and text[idx - 1].isdigit()
                and idx + 1 < len(text)
                and text[idx + 1].isdigit()
            ):
                return None
            token = _preceding_abbrev_token(text, idx)
            if token in _ABBREVIATIONS:
                return None
            if _has_unclosed_quote(text, idx + 1):
                return None
            return idx + 1

        # Unambiguous non-ASCII/question/exclamation terminators ('।', '॥', '?', '!')
        end_idx = idx + 1
        while end_idx < len(text) and text[end_idx] in _IMMEDIATE_TERMINATORS:
            end_idx += 1

        # Consume any closing quotation marks that immediately close an open quote.
        while end_idx < len(text) and text[end_idx] in _CLOSING_QUOTES:
            st_dbl, cu_dbl, sgl = _quote_state_at(text, end_idx)
            nxt = text[end_idx]
            if (
                (nxt == '"' and st_dbl)
                or (nxt == "”" and cu_dbl)
                or (nxt in ("'", "’") and sgl)
            ):
                end_idx += 1
            else:
                break

        if _has_unclosed_quote(text, end_idx):
            return None

        if end_idx < len(text) and not text[end_idx].isspace():
            return None

        # Never split inside a URL token before query parameters (e.g. 'https://site?id=1').
        prefix = text[: idx + 1].rstrip()
        last_token = prefix.rsplit(None, 1)[-1].lower() if prefix else ""
        if "://" in last_token or last_token.startswith("www."):
            return None

        return end_idx

    def _is_sentence_boundary(self, text: str, idx: int) -> bool:
        """Return True when `text[idx]` is a valid end-of-sentence terminator."""
        return self._hard_boundary_split_end(text, idx) is not None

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
                hard_end = self._hard_boundary_split_end(safe_prefix, idx)
                is_hard = hard_end is not None
                is_first_soft = (
                    allow_first_soft
                    and safe_prefix[idx] in _SOFT_BREAK_PUNCTUATION
                    and idx + 1 < len(safe_prefix)
                    and safe_prefix[idx + 1].isspace()
                    and not _has_unclosed_quote(safe_prefix, idx + 1)
                )
                if not (is_hard or is_first_soft):
                    continue
                candidate_end = hard_end if hard_end is not None else (idx + 1)
                candidate = safe_prefix[:candidate_end].strip()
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
                    split_at = candidate_end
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
