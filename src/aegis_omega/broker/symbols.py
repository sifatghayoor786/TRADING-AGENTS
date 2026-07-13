"""Broker symbol normalization.

Brokers decorate symbols with suffixes/prefixes (EURUSDm, EURUSD.a,
EURUSD.pro, mEURUSD) and rename metals (GOLD, GOLDm for XAUUSD). We
resolve every broker symbol to a canonical name and remember the mapping.
"""

from __future__ import annotations

import re

CANONICAL_FX = {
    "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "NZDUSD", "USDCAD",
    "EURGBP", "EURJPY", "EURCHF", "EURAUD", "EURCAD", "EURNZD",
    "GBPJPY", "GBPCHF", "GBPAUD", "GBPCAD", "GBPNZD",
    "AUDJPY", "AUDCAD", "AUDCHF", "AUDNZD",
    "NZDJPY", "NZDCAD", "NZDCHF",
    "CADJPY", "CADCHF", "CHFJPY",
}

METAL_ALIASES = {
    "XAUUSD": "XAUUSD", "GOLD": "XAUUSD", "GOLDSPOT": "XAUUSD", "XAU": "XAUUSD",
    "XAGUSD": "XAGUSD", "SILVER": "XAGUSD", "XAG": "XAGUSD",
}

_SUFFIX_RE = re.compile(r"^(?P<core>[A-Z]{6}|XAUUSD|XAGUSD|GOLD|SILVER)(?P<suffix>[._\-]?[A-Za-z0-9]{0,6})$")


def canonicalize(broker_symbol: str) -> str | None:
    """Map a broker symbol to its canonical name, or None if unrecognized."""
    s = broker_symbol.strip().upper()
    if s in METAL_ALIASES:
        return METAL_ALIASES[s]
    if s in CANONICAL_FX:
        return s
    m = _SUFFIX_RE.match(s)
    if m:
        core = m.group("core")
        if core in METAL_ALIASES:
            return METAL_ALIASES[core]
        if core in CANONICAL_FX:
            return core
    # prefix form, e.g. mEURUSD / fxEURUSD
    for core in sorted(CANONICAL_FX | set(METAL_ALIASES), key=len, reverse=True):
        if s.endswith(core):
            prefix = s[: -len(core)]
            if len(prefix) <= 3 and (prefix.isalnum() or prefix in ("", ".", "_")):
                return METAL_ALIASES.get(core, core)
    return None


def split_currencies(canonical: str) -> tuple[str, str]:
    if canonical in ("XAUUSD", "XAGUSD"):
        return canonical[:3], "USD"
    if len(canonical) == 6:
        return canonical[:3], canonical[3:]
    return canonical, ""


class SymbolResolver:
    """Bidirectional canonical <-> broker symbol map built from discovery."""

    def __init__(self) -> None:
        self._to_broker: dict[str, str] = {}
        self._to_canonical: dict[str, str] = {}

    def register(self, broker_symbol: str) -> str | None:
        canonical = canonicalize(broker_symbol)
        if canonical is None:
            return None
        existing = self._to_broker.get(canonical)
        # Prefer the shortest broker name (usually the primary listing).
        if existing is None or len(broker_symbol) < len(existing):
            self._to_broker[canonical] = broker_symbol
        self._to_canonical[broker_symbol] = canonical
        return canonical

    def broker_name(self, canonical: str) -> str | None:
        return self._to_broker.get(canonical)

    def canonical_name(self, broker_symbol: str) -> str | None:
        return self._to_canonical.get(broker_symbol) or canonicalize(broker_symbol)

    def known_canonicals(self) -> list[str]:
        return sorted(self._to_broker)
