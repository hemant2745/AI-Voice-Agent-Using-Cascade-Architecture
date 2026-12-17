"""Logging configuration for console and file outputs."""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path

from config.settings import DEFAULT_LOG_DIR, VALID_LOG_LEVELS

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
APP_LOGGER_NAME = "college_vidya_agent"
DEFAULT_LOG_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_LOG_BACKUP_COUNT = 5


class _CredentialRedactionFilter(logging.Filter):
    """Best-effort filter that redacts known secret values from log messages."""

    def __init__(self, secrets: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._secrets = tuple(s for s in secrets if s)

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._secrets:
            return True
        rendered = record.getMessage()
        redacted = rendered
        for secret in self._secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
        if redacted != rendered:
            record.msg = redacted
            record.args = ()
        return True


def setup_logging(
    log_level: str = "INFO",
    log_dir: Path | str | None = None,
    log_filename: str = "agent.log",
    secrets_to_redact: tuple[str, ...] = (),
    console_level: str | None = None,
    max_bytes: int = DEFAULT_LOG_MAX_BYTES,
    backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
) -> logging.Logger:
    """Configure console and rotating file logging using Python's built-in logging module.

    Args:
        log_level: Desired logging level name (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_dir: Directory where log files are written. Defaults to `logs/`.
        log_filename: Name of the log file created inside `log_dir`.
        secrets_to_redact: Optional tuple of sensitive strings to mask if emitted.
        console_level: Optional separate level for console output. Defaults to `log_level`.
        max_bytes: Maximum size per log file before rotation (default: 10 MB).
        backup_count: Number of rotated backup files to retain (default: 5).

    Returns:
        Configured application logger.
    """
    normalized_level = log_level.strip().upper()
    if normalized_level not in VALID_LOG_LEVELS:
        normalized_level = "INFO"

    normalized_console_level = (
        console_level.strip().upper()
        if console_level and console_level.strip().upper() in VALID_LOG_LEVELS
        else normalized_level
    )

    resolved_log_dir = Path(log_dir) if log_dir is not None else DEFAULT_LOG_DIR
    resolved_log_dir.mkdir(parents=True, exist_ok=True)
    log_file_path = resolved_log_dir / log_filename

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)
    redaction_filter = _CredentialRedactionFilter(secrets_to_redact)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, normalized_console_level))
    console_handler.setFormatter(formatter)
    console_handler.addFilter(redaction_filter)

    file_handler = logging.handlers.RotatingFileHandler(
        log_file_path,
        maxBytes=max(1, int(max_bytes)),
        backupCount=max(0, int(backup_count)),
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redaction_filter)

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, normalized_level))
    for existing_handler in list(root_logger.handlers):
        root_logger.removeHandler(existing_handler)
        existing_handler.close()

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    # Keep third-party HTTP transport logs quieter than application logs unless debugging.
    if normalized_level != "DEBUG":
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)

    return logging.getLogger(APP_LOGGER_NAME)
