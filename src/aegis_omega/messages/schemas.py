"""Typed inter-agent message schemas.

Agents never exchange free-form text; every message crossing an agent
boundary is one of these validated Pydantic models. Each carries the
producing agent's identity, version, timestamp, confidence/uncertainty
and structured evidence, so the ledger can replay any decision.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class Action(str, Enum):
    OPEN_LONG = "OPEN_LONG"
    OPEN_SHORT = "OPEN_SHORT"
    PLACE_BUY_LIMIT = "PLACE_BUY_LIMIT"
    PLACE_SELL_LIMIT = "PLACE_SELL_LIMIT"
    PLACE_BUY_STOP = "PLACE_BUY_STOP"
    PLACE_SELL_STOP = "PLACE_SELL_STOP"
    HOLD = "HOLD"
    REJECT = "REJECT"
    CANCEL = "CANCEL"
    MODIFY = "MODIFY"
    PARTIAL_CLOSE = "PARTIAL_CLOSE"
    CLOSE = "CLOSE"
    EMERGENCY_CLOSE = "EMERGENCY_CLOSE"


class RegimeLabel(str, Enum):
    STRONG_TREND = "STRONG_TREND"
    WEAK_TREND = "WEAK_TREND"
    ORDERLY_PULLBACK_TREND = "ORDERLY_PULLBACK_TREND"
    RANGE = "RANGE"
    COMPRESSED_RANGE = "COMPRESSED_RANGE"
    VOLATILITY_EXPANSION = "VOLATILITY_EXPANSION"
    BREAKOUT_TRANSITION = "BREAKOUT_TRANSITION"
    REVERSAL_TRANSITION = "REVERSAL_TRANSITION"
    POST_NEWS_INSTABILITY = "POST_NEWS_INSTABILITY"
    ILLIQUID = "ILLIQUID"
    SPREAD_DISTORTED = "SPREAD_DISTORTED"
    ABNORMAL = "ABNORMAL"
    UNKNOWN = "UNKNOWN"


class SessionName(str, Enum):
    SYDNEY = "SYDNEY"
    TOKYO = "TOKYO"
    LONDON = "LONDON"
    NEWYORK = "NEWYORK"
    LONDON_NY_OVERLAP = "LONDON_NY_OVERLAP"
    TOKYO_LONDON_OVERLAP = "TOKYO_LONDON_OVERLAP"
    ROLLOVER = "ROLLOVER"
    CLOSED = "CLOSED"


class AgentEnvelope(BaseModel):
    """Provenance stamp attached to every agent output."""

    agent_id: str
    agent_version: str = "1.0.0"
    ts_utc: float  # epoch seconds
    latency_ms: float = 0.0
    model_version: str | None = None


class Evidence(BaseModel):
    """A single structured, citable piece of evidence."""

    key: str                       # e.g. "displacement_score"
    value: float | str | bool
    direction: str = "neutral"     # supports | opposes | neutral
    weight: float = Field(default=1.0, ge=0)
    note: str = ""


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------


class TickMsg(BaseModel):
    symbol: str
    ts_utc: float
    bid: float
    ask: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread(self) -> float:
        return self.ask - self.bid

    @model_validator(mode="after")
    def _sane(self) -> "TickMsg":
        if self.bid <= 0 or self.ask <= 0:
            raise ValueError("non-positive quote")
        if self.ask < self.bid:
            raise ValueError("crossed quote: ask < bid")
        return self


class BarMsg(BaseModel):
    symbol: str
    timeframe: str
    ts_open: int          # epoch seconds, UTC, bar open
    open: float
    high: float
    low: float
    close: float
    tick_volume: float = 0.0
    real_volume: float = 0.0
    spread_points: float = 0.0
    complete: bool = True

    @model_validator(mode="after")
    def _valid_ohlc(self) -> "BarMsg":
        if not (self.low <= self.open <= self.high and self.low <= self.close <= self.high):
            raise ValueError(f"impossible OHLC for {self.symbol}: {self.open}/{self.high}/{self.low}/{self.close}")
        if self.high < self.low:
            raise ValueError("high < low")
        return self


# ---------------------------------------------------------------------------
# Analysis reports
# ---------------------------------------------------------------------------


class StructureReport(BaseModel):
    envelope: AgentEnvelope
    symbol: str
    timeframe: str
    trend_direction: int = 0          # +1 up, -1 down, 0 none
    trend_maturity: float = 0.0       # 0 fresh .. 1 exhausted
    last_bos_direction: int = 0
    choch: bool = False
    swing_high: float | None = None
    swing_low: float | None = None
    range_high: float | None = None
    range_low: float | None = None
    equilibrium: float | None = None
    premium: bool | None = None       # price in premium half of range
    in_discount: bool | None = None
    distance_to_liquidity_atr: float | None = None
    fvg_above: tuple[float, float] | None = None
    fvg_below: tuple[float, float] | None = None
    equal_highs: bool = False
    equal_lows: bool = False
    evidence: list[Evidence] = Field(default_factory=list)


class RegimeReport(BaseModel):
    envelope: AgentEnvelope
    symbol: str
    timeframe: str
    label: RegimeLabel
    probabilities: dict[str, float] = Field(default_factory=dict)
    confidence: float = Field(ge=0, le=1)
    features: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _probs_sane(self) -> "RegimeReport":
        if self.probabilities:
            total = sum(self.probabilities.values())
            if not (0.99 <= total <= 1.01):
                raise ValueError(f"regime probabilities must sum to 1, got {total}")
        return self


class SessionReport(BaseModel):
    envelope: AgentEnvelope
    session: SessionName
    seconds_to_next_transition: float
    is_rollover_window: bool = False
    is_friday_close_window: bool = False
    is_monday_open_window: bool = False
    holiday: bool = False


class LiquidityReport(BaseModel):
    envelope: AgentEnvelope
    symbol: str
    spread_points: float
    spread_percentile: float = Field(ge=0, le=100)
    spread_accelerating: bool = False
    tick_rate_per_s: float = 0.0
    quote_instability: float = 0.0
    slippage_risk_points: float = 0.0
    rejection_probability: float = Field(default=0.0, ge=0, le=1)
    latency_ms: float = 0.0
    veto: bool = False
    veto_reason: str = ""


class ExposureReport(BaseModel):
    envelope: AgentEnvelope
    currency_exposure: dict[str, float] = Field(default_factory=dict)  # signed risk units
    gross_exposure_pct: float = 0.0
    net_exposure_pct: float = 0.0
    portfolio_heat_pct: float = 0.0
    open_positions: int = 0
    correlated_clusters: list[list[str]] = Field(default_factory=list)
    max_pair_correlation: float = 0.0


# ---------------------------------------------------------------------------
# Trade lifecycle
# ---------------------------------------------------------------------------


class TradeProposal(BaseModel):
    """A strategy agent's typed trade candidate."""

    envelope: AgentEnvelope
    proposal_id: str
    strategy_id: str
    symbol: str
    timeframe: str
    direction: Direction
    order_action: Action
    entry_price: float | None = None      # None = market
    stop_price: float
    target_price: float | None = None
    expiry_s: float = 300.0               # signal time-to-live
    signal_bar_time: int = 0
    confidence: float = Field(ge=0, le=1)
    uncertainty: float = Field(ge=0, le=1)
    expected_holding_s: float = 3600.0
    max_acceptable_spread_points: float = 30.0
    regime_context: RegimeLabel = RegimeLabel.UNKNOWN
    session_context: SessionName = SessionName.CLOSED
    evidence: list[Evidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def _stop_on_correct_side(self) -> "TradeProposal":
        ref = self.entry_price
        if ref is not None:
            if self.direction == Direction.LONG and self.stop_price >= ref:
                raise ValueError("long stop must be below entry")
            if self.direction == Direction.SHORT and self.stop_price <= ref:
                raise ValueError("short stop must be above entry")
        return self


class DebateArgument(BaseModel):
    agent_id: str
    stance: str                    # support | oppose | critic
    score: float                   # signed: + supports, - opposes
    evidence: list[Evidence] = Field(default_factory=list)
    fatal: bool = False            # a fatal opposing finding vetoes the trade
    reasons: list[str] = Field(default_factory=list)


class ConsensusResult(BaseModel):
    proposal_id: str
    approve: bool
    weighted_score: float
    support_score: float
    oppose_score: float
    critic_score: float
    reliability_weight: float
    fatal_objections: list[str] = Field(default_factory=list)
    arguments: list[DebateArgument] = Field(default_factory=list)


class DebateRecord(BaseModel):
    envelope: AgentEnvelope
    proposal: TradeProposal
    consensus: ConsensusResult
    cost_estimate_points: float = 0.0
    edge_estimate_points: float = 0.0
    cost_ratio: float = 0.0        # cost / expected edge


class RiskVerdict(BaseModel):
    envelope: AgentEnvelope
    proposal_id: str
    approved: bool
    volume: float = 0.0
    risk_amount: float = 0.0
    risk_pct: float = 0.0
    checks: dict[str, bool] = Field(default_factory=dict)
    veto_reasons: list[str] = Field(default_factory=list)
    breaker_tripped: str | None = None


class Decision(BaseModel):
    """Supreme Trade Supervisor's final machine-readable ruling."""

    envelope: AgentEnvelope
    decision_id: str
    idempotency_key: str
    action: Action
    symbol: str
    volume: float = 0.0
    entry_price: float | None = None
    stop_price: float | None = None
    target_price: float | None = None
    expiry_s: float = 300.0
    confidence: float = 0.0
    uncertainty: float = 1.0
    supporting_agents: list[str] = Field(default_factory=list)
    opposing_agents: list[str] = Field(default_factory=list)
    vetoes: list[str] = Field(default_factory=list)
    risk_status: str = "UNCHECKED"
    execution_status: str = "PENDING"
    rejection_reason: str = ""
    proposal_id: str | None = None
    strategy_id: str | None = None
    signal_bar_time: int = 0


class OrderRequest(BaseModel):
    idempotency_key: str
    decision_id: str
    symbol: str
    action: Action
    direction: Direction
    volume: float
    entry_price: float | None = None
    stop_price: float | None = None
    target_price: float | None = None
    deviation_points: int = 10
    magic: int = 902_501
    comment: str = "AEGIS"
    created_ts: float = 0.0
    expiry_s: float = 300.0


class OrderResultMsg(BaseModel):
    idempotency_key: str
    accepted: bool
    broker_order_id: str | None = None
    position_id: str | None = None
    fill_price: float | None = None
    filled_volume: float = 0.0
    requested_volume: float = 0.0
    slippage_points: float = 0.0
    retcode: int = 0
    retcode_text: str = ""
    partial: bool = False
    raw: dict[str, Any] = Field(default_factory=dict)
