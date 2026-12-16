"""Configurable UTF-8 agent prompt loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from config.settings import (
    BASE_DIR,
    DEFAULT_SARA_SYSTEM_PROMPT_PATH,
    ConfigurationError,
)


@dataclass(frozen=True)
class LoadedPrompt:
    """Validated prompt text and resolved source metadata."""

    path: Path
    text: str
    is_default: bool


def resolve_prompt_path(
    raw_path: Path | str | None,
    *,
    base_dir: Path = BASE_DIR,
    default_path: Path = DEFAULT_SARA_SYSTEM_PROMPT_PATH,
) -> Path:
    """Resolve an agent prompt path relative to `base_dir` (never `cwd`)."""
    if raw_path is None:
        return default_path.resolve()
    text = str(raw_path).strip()
    if not text:
        return default_path.resolve()
    candidate = Path(text)
    if candidate.is_absolute():
        return candidate.resolve()
    return (base_dir / candidate).resolve()


def load_agent_prompt(
    prompt_path: Path | str | None = None,
    *,
    base_dir: Path = BASE_DIR,
    default_path: Path = DEFAULT_SARA_SYSTEM_PROMPT_PATH,
) -> LoadedPrompt:
    """Load and validate a UTF-8 agent prompt file without silent fallback."""
    resolved = resolve_prompt_path(
        prompt_path,
        base_dir=base_dir,
        default_path=default_path,
    )
    resolved_default = default_path.resolve()
    is_default = resolved == resolved_default

    if not resolved.exists():
        raise ConfigurationError(f"Agent prompt file not found: '{resolved}'.")
    if not resolved.is_file():
        raise ConfigurationError(f"Agent prompt path is not a file: '{resolved}'.")

    try:
        raw_content = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigurationError(
            f"Unable to read UTF-8 agent prompt file '{resolved}': {exc}"
        ) from exc

    cleaned = raw_content.strip()
    if not cleaned:
        raise ConfigurationError(f"Agent prompt file '{resolved}' is empty.")

    return LoadedPrompt(path=resolved, text=cleaned, is_default=is_default)
