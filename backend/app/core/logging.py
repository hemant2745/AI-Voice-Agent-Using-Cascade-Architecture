from __future__ import annotations

import logging
import sys

from app.core.security import redact_sensitive_text


class _RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)
        return True


def configure_backend_logging(level_name: str = "INFO") -> logging.Logger:
    """Configure isolated logger for the backend API without touching Cascade loggers."""
    logger = logging.getLogger("cv_platform_backend")
    level = getattr(logging, level_name.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
            )
        )
        handler.addFilter(_RedactingFilter())
        logger.addHandler(handler)
    return logger
