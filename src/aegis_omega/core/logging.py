"""Structured JSON logging with secret masking."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime

_MASK_PATTERNS = [
    re.compile(r"(password[\"']?\s*[:=]\s*[\"']?)([^\s\"',}]+)", re.I),
    re.compile(r"(token[\"']?\s*[:=]\s*[\"']?)([^\s\"',}]+)", re.I),
    re.compile(r"(secret[\"']?\s*[:=]\s*[\"']?)([^\s\"',}]+)", re.I),
    re.compile(r"(postgresql://[^:]+:)([^@]+)(@)", re.I),
]


def mask_secrets(text: str) -> str:
    for pat in _MASK_PATTERNS:
        text = pat.sub(
            lambda m: m.group(1) + "***" + (m.group(3) if m.lastindex and m.lastindex >= 3 else ""),
            text,
        )
    return text


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": mask_secrets(record.getMessage()),
        }
        extra = getattr(record, "aegis", None)
        if isinstance(extra, dict):
            payload.update({k: v for k, v in extra.items() if k not in payload})
        if record.exc_info and record.exc_info[0] is not None:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level: int = logging.INFO, stream=None) -> None:
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_event(logger: logging.Logger, msg: str, **fields) -> None:
    logger.info(msg, extra={"aegis": fields})
