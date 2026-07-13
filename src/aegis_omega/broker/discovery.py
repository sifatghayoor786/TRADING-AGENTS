"""Broker & MT5 Discovery Agent.

Verifies terminal/account state, distinguishes demo from live, refuses
execution on investor (read-only) credentials, and resolves the trading
universe against dynamically discovered broker symbols.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..core.agent import AgentBase
from ..core.errors import BrokerError
from ..core.logging import get_logger
from .base import AccountInfo, BrokerAdapter, SymbolSpec

log = get_logger(__name__)


@dataclass
class DiscoveryResult:
    connected: bool
    account: AccountInfo | None
    resolved: dict[str, SymbolSpec] = field(default_factory=dict)   # canonical -> spec
    unresolved: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    is_demo: bool | None = None
    execution_permitted: bool = False


class DiscoveryAgent(AgentBase):
    kind = "broker"
    name = "discovery"
    version = "1.1.0"
    purpose = "Verify terminal/account state and resolve the trading universe against broker symbols."

    def __init__(self, adapter: BrokerAdapter, investor_password_configured: bool = False, **kw) -> None:
        super().__init__(**kw)
        self.adapter = adapter
        self._investor_configured = investor_password_configured

    def discover(self, requested_universe: list[str]) -> DiscoveryResult:
        t0 = time.monotonic()
        status = self.adapter.status()
        if not status.connected:
            status = self.adapter.connect()
        if not status.connected:
            self.mark_error()
            return DiscoveryResult(False, None, warnings=[f"connect failed: {status.detail}"])

        try:
            account = self.adapter.account()
        except BrokerError as exc:
            self.mark_error()
            return DiscoveryResult(False, None, warnings=[f"account unavailable: {exc}"])

        warnings: list[str] = []
        execution_permitted = True
        if self._investor_configured or account.investor_mode:
            execution_permitted = False
            warnings.append("investor/read-only credentials — ALL execution refused")
        if not account.trade_allowed:
            execution_permitted = False
            warnings.append("account trade permission disabled at broker")

        specs = {s.canonical: s for s in self.adapter.discover_symbols()}
        resolved: dict[str, SymbolSpec] = {}
        unresolved: list[str] = []
        for canonical in requested_universe:
            spec = specs.get(canonical)
            if spec is None:
                unresolved.append(canonical)
                continue
            if not spec.trade_allowed:
                warnings.append(f"{canonical}: mapped to {spec.broker_name} but trading disabled")
            resolved[canonical] = spec

        if unresolved:
            warnings.append(f"unresolved symbols (not offered by broker): {', '.join(unresolved)}")

        self.observe_latency(t0)
        self.mark_success()
        return DiscoveryResult(
            connected=True, account=account, resolved=resolved, unresolved=unresolved,
            warnings=warnings, is_demo=account.is_demo, execution_permitted=execution_permitted,
        )
