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
