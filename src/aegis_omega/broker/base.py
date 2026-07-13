"""Broker adapter contract shared by the real MT5 bridge and the simulator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..messages.schemas import BarMsg, OrderRequest, OrderResultMsg, TickMsg


@dataclass(frozen=True)
class SymbolSpec:
    """Normalized instrument specification as discovered from the broker."""

    broker_name: str          # e.g. "EURUSD.pro"
    canonical: str            # e.g. "EURUSD"
    digits: int
    point: float
    tick_size: float
    tick_value: float         # account-currency value of one tick for 1.0 lot
    contract_size: float
    volume_min: float
    volume_max: float
    volume_step: float
    stops_level_points: int   # broker minimum stop distance
    freeze_level_points: int
    spread_typical_points: float
    filling_modes: tuple[str, ...] = ("IOC",)
    trade_allowed: bool = True
    execution_type: str = "MARKET"   # MARKET | INSTANT | EXCHANGE | REQUEST
    margin_currency: str = "USD"
    profit_currency: str = "USD"
    base_currency: str = ""
    quote_currency: str = ""
    session_open_hour_utc: int = 0
    session_close_hour_utc: int = 24

    def normalize_volume(self, volume: float) -> float:
        """Clamp and snap a volume to the broker's lot grid (round down)."""
        if volume < self.volume_min:
            return 0.0
        v = min(volume, self.volume_max)
        steps = int(round((v - self.volume_min) / self.volume_step + 1e-9))
        v = self.volume_min + steps * self.volume_step
        if v > volume + 1e-12:  # never round size UP past what risk allowed
            v -= self.volume_step
        return 0.0 if v < self.volume_min - 1e-12 else round(v, 8)

    def normalize_price(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, self.digits)

    def points(self, price_delta: float) -> float:
        return price_delta / self.point


@dataclass
class AccountInfo:
    login: str
    server: str
    broker: str
    currency: str
    balance: float
    equity: float
    margin: float
    margin_free: float
    margin_level: float       # percent; 0 when no positions
    leverage: int
    is_demo: bool
    trade_allowed: bool
    investor_mode: bool = False


@dataclass
class BrokerPosition:
    position_id: str
    symbol: str
    direction: str            # LONG | SHORT
    volume: float
    entry_price: float
    stop_price: float | None
    target_price: float | None
    open_ts: float
    magic: int
    unrealized_pnl: float = 0.0
    swap: float = 0.0
    commission: float = 0.0
    comment: str = ""


@dataclass
class BrokerPendingOrder:
    order_id: str
    symbol: str
    action: str
    volume: float
    price: float
    stop_price: float | None
    target_price: float | None
    created_ts: float
    expiry_ts: float | None
    magic: int


@dataclass
class ClosedTrade:
    position_id: str
    symbol: str
    direction: str
    volume: float
    entry_price: float
    exit_price: float
    open_ts: float
    close_ts: float
    gross_pnl: float
    commission: float
    swap: float
    slippage_points: float
    reason: str = ""
    strategy_id: str = ""
    magic: int = 0
    mae_points: float = 0.0
    mfe_points: float = 0.0


@dataclass
class ConnectionStatus:
    connected: bool
    terminal_ok: bool = False
    account_ok: bool = False
    detail: str = ""
    server_time_utc: float | None = None


class BrokerAdapter(ABC):
    """Everything the platform needs from a broker, in one interface."""

    @abstractmethod
    def connect(self) -> ConnectionStatus: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def status(self) -> ConnectionStatus: ...

    @abstractmethod
    def account(self) -> AccountInfo: ...

    @abstractmethod
    def discover_symbols(self) -> list[SymbolSpec]: ...

    @abstractmethod
    def symbol_spec(self, canonical: str) -> SymbolSpec | None: ...

    @abstractmethod
    def tick(self, canonical: str) -> TickMsg | None: ...

    @abstractmethod
    def bars(self, canonical: str, timeframe: str, count: int) -> list[BarMsg]: ...

    @abstractmethod
    def submit(self, request: OrderRequest) -> OrderResultMsg: ...

    @abstractmethod
    def modify_position(
        self, position_id: str, stop_price: float | None, target_price: float | None
    ) -> OrderResultMsg: ...

    @abstractmethod
    def close_position(self, position_id: str, volume: float | None = None) -> OrderResultMsg: ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> OrderResultMsg: ...

    @abstractmethod
    def positions(self) -> list[BrokerPosition]: ...

    @abstractmethod
    def pending_orders(self) -> list[BrokerPendingOrder]: ...

    @abstractmethod
    def closed_trades_since(self, ts_utc: float) -> list[ClosedTrade]: ...


@dataclass
class MarginModel:
    """Simple margin calculation used by the simulator and pre-checks."""

    leverage: int = 100

    def required_margin(self, spec: SymbolSpec, volume: float, price: float) -> float:
        notional = spec.contract_size * volume * price
        # For USD-quote pairs notional is already in account currency terms;
        # for others this is an approximation refined by live account data.
        if spec.quote_currency and spec.quote_currency != "USD" and spec.base_currency == "USD":
            notional = spec.contract_size * volume  # USDJPY etc: notional in USD
        return notional / max(self.leverage, 1)
