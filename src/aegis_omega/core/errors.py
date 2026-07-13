"""Platform exception hierarchy."""

from __future__ import annotations


class AegisError(Exception):
    """Base class for all platform errors."""


class ConfigError(AegisError):
    """Invalid or missing configuration."""


class DataIntegrityError(AegisError):
    """Market data failed validation and must not reach strategies."""


class BrokerError(AegisError):
    """Broker adapter failure."""


class BrokerUnavailableError(BrokerError):
    """The MetaTrader5 package or terminal is not available in this environment."""


class RiskVetoError(AegisError):
    """Risk authority refused an action."""


class ExecutionError(AegisError):
    """Order execution failure."""


class StaleSignalError(ExecutionError):
    """Signal exceeded its maximum age before submission."""


class DuplicateOrderError(ExecutionError):
    """Idempotency key already used — duplicate submission prevented."""


class LiveInterlockError(AegisError):
    """LIVE mode prerequisites not satisfied."""


class AuditQuarantineError(AegisError):
    """Self-audit quarantined the strategy/model; deployment blocked."""
