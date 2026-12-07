"""Structured logging and secret redaction utilities."""

from __future__ import annotations

import logging
import re
from typing import Iterable

import structlog

_SECRET_PATTERNS = [
    re.compile(r"apify_api_[A-Za-z0-9]+"),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"tvly-[A-Za-z0-9_-]{12,}"),
]


def redact(text: str, known_secrets: Iterable[str] = ()) -> str:
    """Mask known secrets and common API token formats in log strings."""
    cleaned = text
    for secret in known_secrets:
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "***REDACTED***")
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("***REDACTED***", cleaned)
    return cleaned


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structlog for clean CLI and JSON-friendly logging."""
    logging.basicConfig(format="%(message)s", level=level)
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a bound structlog logger."""
    return structlog.get_logger(name)
