"""Deterministic identifier and idempotency-key generation."""

from __future__ import annotations

import hashlib
import uuid


def new_uuid() -> str:
    return uuid.uuid4().hex


def idempotency_key(
    symbol: str,
    action: str,
    strategy_id: str,
    signal_bar_time: int,
    direction: str,
) -> str:
    """Deterministic key: one signal on one bar can produce at most one order.

    Two identical submissions (retry, crash-replay, duplicated event) collapse
    to the same key and are rejected by the ledger's unique index.
    """
    raw = f"{symbol}|{action}|{strategy_id}|{signal_bar_time}|{direction}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def agent_id(kind: str, name: str) -> str:
    return f"{kind}.{name}"
