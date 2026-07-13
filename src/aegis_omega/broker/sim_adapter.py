"""Deterministic simulated broker.

Implements the full :class:`BrokerAdapter` contract with realistic
semantics — bid/ask spread, configurable slippage, commission, swap,
margin accounting, minimum stop distances, lot normalization, pending
order triggering, SL/TP monitoring, rejections and optional partial
fills. It backs PAPER mode, the event-driven backtester and the entire
execution test suite. All randomness is seeded, so runs are reproducible.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

from ..messages.schemas import Action, BarMsg, Direction, OrderRequest, OrderResultMsg, TickMsg
from .base import (
    AccountInfo,
    BrokerAdapter,
    BrokerPendingOrder,
    BrokerPosition,
    ClosedTrade,
    ConnectionStatus,
    MarginModel,
    SymbolSpec,
)
from .symbols import split_currencies


def make_spec(
    canonical: str,
    digits: int = 5,
    spread_points: float = 10,
    stops_level_points: int = 20,
    contract_size: float = 100_000,
    volume_min: float = 0.01,
    volume_max: float = 100.0,
    volume_step: float = 0.01,
    tick_value: float | None = None,
) -> SymbolSpec:
    base, quote = split_currencies(canonical)
    point = 10 ** -digits
    return SymbolSpec(
        broker_name=canonical,
        canonical=canonical,
        digits=digits,
        point=point,
        tick_size=point,
        tick_value=tick_value if tick_value is not None else contract_size * point,
        contract_size=contract_size,
        volume_min=volume_min,
        volume_max=volume_max,
        volume_step=volume_step,
        stops_level_points=stops_level_points,
        freeze_level_points=stops_level_points // 2,
        spread_typical_points=spread_points,
        filling_modes=("IOC", "FOK"),
        trade_allowed=True,
        base_currency=base,
        quote_currency=quote,
    )


DEFAULT_SPECS = {
    "EURUSD": make_spec("EURUSD", 5, 8),
    "GBPUSD": make_spec("GBPUSD", 5, 12),
    "USDJPY": make_spec("USDJPY", 3, 10, tick_value=0.65),
    "USDCHF": make_spec("USDCHF", 5, 12, tick_value=1.1),
    "AUDUSD": make_spec("AUDUSD", 5, 10),
    "NZDUSD": make_spec("NZDUSD", 5, 14),
    "USDCAD": make_spec("USDCAD", 5, 14, tick_value=0.73),
    "EURGBP": make_spec("EURGBP", 5, 12, tick_value=1.27),
    "EURJPY": make_spec("EURJPY", 3, 14, tick_value=0.65),
    "GBPJPY": make_spec("GBPJPY", 3, 20, tick_value=0.65),
    "AUDJPY": make_spec("AUDJPY", 3, 16, tick_value=0.65),
    "XAUUSD": make_spec("XAUUSD", 2, 25, 30, contract_size=100, tick_value=1.0),
    "XAGUSD": make_spec("XAGUSD", 3, 30, 30, contract_size=5000, tick_value=5.0),
}


@dataclass
class SimConfig:
    initial_balance: float = 10_000.0
    currency: str = "USD"
    leverage: int = 100
    commission_per_lot_side: float = 3.0     # account currency per 1.0 lot per side
    swap_long_points_per_day: float = -0.5
    swap_short_points_per_day: float = -0.3
    slippage_mean_points: float = 1.0
    slippage_std_points: float = 1.0
    reject_probability: float = 0.0
    partial_fill_probability: float = 0.0
    min_margin_level_stopout: float = 50.0   # percent
    seed: int = 42


@dataclass
class _SimPosition:
    position_id: str
    symbol: str
    direction: str
    volume: float
    entry_price: float
    stop_price: float | None
    target_price: float | None
    open_ts: float
    magic: int
    commission: float
    swap: float = 0.0
    comment: str = ""
    mae_points: float = 0.0
    mfe_points: float = 0.0
    last_swap_day: int = field(default=0)


class SimBrokerAdapter(BrokerAdapter):
    """Event-driven simulated broker. Feed prices via :meth:`set_tick` or
    :meth:`process_bar`; positions are marked, SL/TP and pending orders are
    triggered, margin/stop-out is enforced on every update."""

    def __init__(self, config: SimConfig | None = None, specs: dict[str, SymbolSpec] | None = None):
        self.config = config or SimConfig()
        self._specs = dict(specs or DEFAULT_SPECS)
        self._rng = random.Random(self.config.seed)
        self._margin_model = MarginModel(leverage=self.config.leverage)
        self._ticks: dict[str, TickMsg] = {}
        self._bars: dict[tuple[str, str], list[BarMsg]] = {}
        self._positions: dict[str, _SimPosition] = {}
        self._pending: dict[str, BrokerPendingOrder] = {}
        self._pending_meta: dict[str, OrderRequest] = {}
        self._closed: list[ClosedTrade] = []
        self._balance = self.config.initial_balance
        self._seq = itertools.count(1)
        self._connected = False
        self._now = 0.0

    # ------------------------------------------------------------------ #
    # Connection / account                                               #
    # ------------------------------------------------------------------ #

    def connect(self) -> ConnectionStatus:
        self._connected = True
        return ConnectionStatus(True, True, True, detail="simulated broker", server_time_utc=self._now)

    def disconnect(self) -> None:
        self._connected = False

    def status(self) -> ConnectionStatus:
        return ConnectionStatus(self._connected, self._connected, self._connected,
                                detail="simulated broker", server_time_utc=self._now)

    def account(self) -> AccountInfo:
        equity = self._balance + sum(self._unrealized(p) for p in self._positions.values())
        margin = sum(self._position_margin(p) for p in self._positions.values())
        margin_level = (equity / margin * 100.0) if margin > 0 else 0.0
        return AccountInfo(
            login="SIM-0001", server="AegisSim", broker="Aegis Simulated Broker",
            currency=self.config.currency, balance=round(self._balance, 2),
            equity=round(equity, 2), margin=round(margin, 2),
            margin_free=round(equity - margin, 2), margin_level=round(margin_level, 2),
            leverage=self.config.leverage, is_demo=True, trade_allowed=True,
        )

    # ------------------------------------------------------------------ #
    # Discovery & data                                                    #
    # ------------------------------------------------------------------ #

    def discover_symbols(self) -> list[SymbolSpec]:
        return list(self._specs.values())

    def symbol_spec(self, canonical: str) -> SymbolSpec | None:
        return self._specs.get(canonical)

    def add_symbol(self, spec: SymbolSpec) -> None:
        self._specs[spec.canonical] = spec

    def tick(self, canonical: str) -> TickMsg | None:
        return self._ticks.get(canonical)

    def bars(self, canonical: str, timeframe: str, count: int) -> list[BarMsg]:
        series = self._bars.get((canonical, timeframe), [])
        return series[-count:]

    # ---- price feed --------------------------------------------------------

    def set_tick(self, tick: TickMsg) -> None:
        """Push a new quote and run the matching engine."""
        self._now = max(self._now, tick.ts_utc)
        self._ticks[tick.symbol] = tick
        self._trigger_pending(tick)
        self._monitor_positions(tick)
        self._apply_swap(tick)
        self._check_stopout()

    def process_bar(self, bar: BarMsg) -> None:
        """Feed a completed bar: stores it and walks OHLC path as ticks
        (O -> H -> L -> C for up bars, O -> L -> H -> C for down bars) so
        stops/targets/pendings trigger intrabar deterministically. Tick
        timestamps span the bar so the final (close) tick lands at bar end
        — downstream staleness checks then see fresh data, as they would
        against a live feed."""
        from ..data.bars import TIMEFRAME_SECONDS
        self._bars.setdefault((bar.symbol, bar.timeframe), []).append(bar)
        spec = self._specs.get(bar.symbol)
        half_spread = (spec.spread_typical_points * spec.point / 2) if spec else 0.0
        duration = TIMEFRAME_SECONDS.get(bar.timeframe, 60)
        up = bar.close >= bar.open
        path = (bar.open, bar.high, bar.low, bar.close) if up else (bar.open, bar.low, bar.high, bar.close)
        offsets = (0, duration // 3, 2 * duration // 3, duration - 1)
        for mid, off in zip(path, offsets, strict=True):
            self.set_tick(
                TickMsg(symbol=bar.symbol, ts_utc=bar.ts_open + off,
                        bid=mid - half_spread, ask=mid + half_spread)
            )

    # ------------------------------------------------------------------ #
    # Trading                                                             #
    # ------------------------------------------------------------------ #

    def submit(self, request: OrderRequest) -> OrderResultMsg:
        spec = self._specs.get(request.symbol)
        if spec is None:
            return self._reject(request, "unknown symbol")
        tick = self._ticks.get(request.symbol)
        if tick is None:
            return self._reject(request, "no market price")
        volume = spec.normalize_volume(request.volume)
        if volume <= 0:
            return self._reject(request, "volume below minimum")
        if self._rng.random() < self.config.reject_probability:
            return self._reject(request, "simulated broker rejection", retcode=10006)

        if request.action in (Action.OPEN_LONG, Action.OPEN_SHORT):
            return self._fill_market(request, spec, tick, volume)
        if request.action in (
            Action.PLACE_BUY_LIMIT, Action.PLACE_SELL_LIMIT,
            Action.PLACE_BUY_STOP, Action.PLACE_SELL_STOP,
        ):
            return self._place_pending(request, spec, tick, volume)
        return self._reject(request, f"unsupported action {request.action}")

    def _fill_market(self, request: OrderRequest, spec: SymbolSpec, tick: TickMsg, volume: float) -> OrderResultMsg:
        is_long = request.action == Action.OPEN_LONG or request.direction == Direction.LONG
        ref = tick.ask if is_long else tick.bid
        slip_pts = max(0.0, self._rng.gauss(self.config.slippage_mean_points, self.config.slippage_std_points))
        fill = ref + slip_pts * spec.point if is_long else ref - slip_pts * spec.point
        fill = spec.normalize_price(fill)

        if request.stop_price is not None and spec.stops_level_points > 0:
            if abs(fill - request.stop_price) < spec.stops_level_points * spec.point:
                return self._reject(request, "stop inside stops_level", retcode=10016)

        margin = self._margin_model.required_margin(spec, volume, fill)
        acct = self.account()
        if margin > acct.margin_free:
            return self._reject(request, "insufficient margin", retcode=10019)

        filled = volume
        partial = False
        if self.config.partial_fill_probability > 0 and self._rng.random() < self.config.partial_fill_probability:
            filled = spec.normalize_volume(volume / 2)
            partial = filled > 0 and filled < volume
            if filled <= 0:
                filled = volume
                partial = False

        commission = self.config.commission_per_lot_side * filled
        self._balance -= commission
        pos_id = f"SIM{next(self._seq):07d}"
        self._positions[pos_id] = _SimPosition(
            position_id=pos_id, symbol=request.symbol,
            direction="LONG" if is_long else "SHORT",
            volume=filled, entry_price=fill,
            stop_price=request.stop_price, target_price=request.target_price,
            open_ts=self._now, magic=request.magic, commission=commission,
            comment=request.comment, last_swap_day=int(self._now // 86400),
        )
        return OrderResultMsg(
            idempotency_key=request.idempotency_key, accepted=True,
            broker_order_id=pos_id, position_id=pos_id, fill_price=fill,
            filled_volume=filled, requested_volume=volume,
            slippage_points=slip_pts, retcode=10009, retcode_text="DONE",
            partial=partial,
        )

    def _place_pending(self, request: OrderRequest, spec: SymbolSpec, tick: TickMsg, volume: float) -> OrderResultMsg:
        if request.entry_price is None:
            return self._reject(request, "pending order requires entry price")
        price = spec.normalize_price(request.entry_price)
        mid = tick.mid
        valid = {
            Action.PLACE_BUY_LIMIT: price < mid,
            Action.PLACE_SELL_LIMIT: price > mid,
            Action.PLACE_BUY_STOP: price > mid,
            Action.PLACE_SELL_STOP: price < mid,
        }
        if not valid[request.action]:
            return self._reject(request, f"{request.action.value} on wrong side of market", retcode=10015)
        order_id = f"SIMO{next(self._seq):06d}"
        self._pending[order_id] = BrokerPendingOrder(
            order_id=order_id, symbol=request.symbol, action=request.action.value,
            volume=volume, price=price, stop_price=request.stop_price,
            target_price=request.target_price, created_ts=self._now,
            expiry_ts=(self._now + request.expiry_s) if request.expiry_s > 0 else None,
            magic=request.magic,
        )
        self._pending_meta[order_id] = request
        return OrderResultMsg(
            idempotency_key=request.idempotency_key, accepted=True,
            broker_order_id=order_id, requested_volume=volume,
            retcode=10009, retcode_text="PLACED",
        )

    def modify_position(self, position_id: str, stop_price: float | None, target_price: float | None) -> OrderResultMsg:
        pos = self._positions.get(position_id)
        if pos is None:
            return OrderResultMsg(idempotency_key="", accepted=False, retcode_text="position not found")
        spec = self._specs[pos.symbol]
        tick = self._ticks.get(pos.symbol)
        if stop_price is not None and tick is not None:
            ref = tick.bid if pos.direction == "LONG" else tick.ask
            if abs(ref - stop_price) < spec.freeze_level_points * spec.point:
                return OrderResultMsg(idempotency_key="", accepted=False, retcode=10017,
                                      retcode_text="stop inside freeze level")
        if stop_price is not None:
            pos.stop_price = spec.normalize_price(stop_price)
        if target_price is not None:
            pos.target_price = spec.normalize_price(target_price)
        return OrderResultMsg(idempotency_key="", accepted=True, position_id=position_id, retcode_text="DONE")

    def close_position(self, position_id: str, volume: float | None = None) -> OrderResultMsg:
        pos = self._positions.get(position_id)
        if pos is None:
            return OrderResultMsg(idempotency_key="", accepted=False, retcode_text="position not found")
        tick = self._ticks.get(pos.symbol)
        if tick is None:
            return OrderResultMsg(idempotency_key="", accepted=False, retcode_text="no market price")
        spec = self._specs[pos.symbol]
        exit_price = tick.bid if pos.direction == "LONG" else tick.ask
        close_vol = pos.volume if volume is None else min(spec.normalize_volume(volume) or pos.volume, pos.volume)
        self._realize(pos, close_vol, spec.normalize_price(exit_price), reason="manual_close")
        return OrderResultMsg(
            idempotency_key="", accepted=True, position_id=position_id,
            fill_price=exit_price, filled_volume=close_vol, retcode_text="DONE",
        )

    def cancel_order(self, order_id: str) -> OrderResultMsg:
        if order_id in self._pending:
            del self._pending[order_id]
            self._pending_meta.pop(order_id, None)
            return OrderResultMsg(idempotency_key="", accepted=True, broker_order_id=order_id, retcode_text="DONE")
        return OrderResultMsg(idempotency_key="", accepted=False, retcode_text="order not found")

    # ------------------------------------------------------------------ #
    # State                                                               #
    # ------------------------------------------------------------------ #

    def positions(self) -> list[BrokerPosition]:
        return [
            BrokerPosition(
                position_id=p.position_id, symbol=p.symbol, direction=p.direction,
                volume=p.volume, entry_price=p.entry_price, stop_price=p.stop_price,
                target_price=p.target_price, open_ts=p.open_ts, magic=p.magic,
                unrealized_pnl=round(self._unrealized(p), 2), swap=p.swap,
                commission=p.commission, comment=p.comment,
            )
            for p in self._positions.values()
        ]

    def pending_orders(self) -> list[BrokerPendingOrder]:
        return list(self._pending.values())

    def closed_trades_since(self, ts_utc: float) -> list[ClosedTrade]:
        return [t for t in self._closed if t.close_ts >= ts_utc]

    # ------------------------------------------------------------------ #
    # Matching engine internals                                           #
    # ------------------------------------------------------------------ #

    def _pnl_per_point(self, spec: SymbolSpec, volume: float) -> float:
        return spec.tick_value * (spec.point / spec.tick_size) * volume

    def _unrealized(self, pos: _SimPosition) -> float:
        tick = self._ticks.get(pos.symbol)
        if tick is None:
            return 0.0
        spec = self._specs[pos.symbol]
        cur = tick.bid if pos.direction == "LONG" else tick.ask
        delta = (cur - pos.entry_price) if pos.direction == "LONG" else (pos.entry_price - cur)
        return (delta / spec.point) * self._pnl_per_point(spec, pos.volume) + pos.swap

    def _position_margin(self, pos: _SimPosition) -> float:
        return self._margin_model.required_margin(self._specs[pos.symbol], pos.volume, pos.entry_price)

    def _monitor_positions(self, tick: TickMsg) -> None:
        spec = self._specs.get(tick.symbol)
        if spec is None:
            return
        for pos in [p for p in self._positions.values() if p.symbol == tick.symbol]:
            cur = tick.bid if pos.direction == "LONG" else tick.ask
            excursion = (cur - pos.entry_price) if pos.direction == "LONG" else (pos.entry_price - cur)
            pts = excursion / spec.point
            pos.mfe_points = max(pos.mfe_points, pts)
            pos.mae_points = min(pos.mae_points, pts)
            if pos.stop_price is not None:
                hit = cur <= pos.stop_price if pos.direction == "LONG" else cur >= pos.stop_price
                if hit:
                    self._realize(pos, pos.volume, pos.stop_price, reason="stop_loss")
                    continue
            if pos.target_price is not None:
                hit = cur >= pos.target_price if pos.direction == "LONG" else cur <= pos.target_price
                if hit:
                    self._realize(pos, pos.volume, pos.target_price, reason="take_profit")

    def _trigger_pending(self, tick: TickMsg) -> None:
        for oid in list(self._pending):
            order = self._pending[oid]
            if order.symbol != tick.symbol:
                continue
            if order.expiry_ts is not None and self._now > order.expiry_ts:
                del self._pending[oid]
                self._pending_meta.pop(oid, None)
                continue
            a = order.action
            triggered = (
                (a == "PLACE_BUY_LIMIT" and tick.ask <= order.price)
                or (a == "PLACE_SELL_LIMIT" and tick.bid >= order.price)
                or (a == "PLACE_BUY_STOP" and tick.ask >= order.price)
                or (a == "PLACE_SELL_STOP" and tick.bid <= order.price)
            )
            if not triggered:
                continue
            request = self._pending_meta.pop(oid)
            del self._pending[oid]
            market = request.model_copy(
                update={
                    "action": Action.OPEN_LONG if "BUY" in a else Action.OPEN_SHORT,
                    "direction": Direction.LONG if "BUY" in a else Direction.SHORT,
                    "idempotency_key": request.idempotency_key + ":fill",
                }
            )
            self._fill_market(market, self._specs[order.symbol], tick, order.volume)

    def _apply_swap(self, tick: TickMsg) -> None:
        day = int(self._now // 86400)
        for pos in self._positions.values():
            if pos.symbol != tick.symbol or day <= pos.last_swap_day:
                continue
            spec = self._specs[pos.symbol]
            days = day - pos.last_swap_day
            rate = (self.config.swap_long_points_per_day if pos.direction == "LONG"
                    else self.config.swap_short_points_per_day)
            pos.swap += rate * days * self._pnl_per_point(spec, pos.volume)
            pos.last_swap_day = day

    def _check_stopout(self) -> None:
        acct = self.account()
        if acct.margin <= 0 or acct.margin_level >= self.config.min_margin_level_stopout:
            return
        # Stop-out: close the most losing position first, repeat until level recovers.
        while self._positions:
            acct = self.account()
            if acct.margin <= 0 or acct.margin_level >= self.config.min_margin_level_stopout:
                break
            worst = min(self._positions.values(), key=self._unrealized)
            tick = self._ticks.get(worst.symbol)
            if tick is None:
                break
            exit_price = tick.bid if worst.direction == "LONG" else tick.ask
            self._realize(worst, worst.volume, exit_price, reason="stop_out")

    def _realize(self, pos: _SimPosition, volume: float, exit_price: float, reason: str) -> None:
        spec = self._specs[pos.symbol]
        delta = (exit_price - pos.entry_price) if pos.direction == "LONG" else (pos.entry_price - exit_price)
        fraction = volume / pos.volume
        gross = (delta / spec.point) * self._pnl_per_point(spec, volume)
        swap_part = pos.swap * fraction
        close_commission = self.config.commission_per_lot_side * volume
        self._balance += gross + swap_part - close_commission
        self._closed.append(
            ClosedTrade(
                position_id=pos.position_id, symbol=pos.symbol, direction=pos.direction,
                volume=volume, entry_price=pos.entry_price, exit_price=exit_price,
                open_ts=pos.open_ts, close_ts=self._now, gross_pnl=round(gross, 2),
                commission=round(pos.commission * fraction + close_commission, 2),
                swap=round(swap_part, 2), slippage_points=0.0, reason=reason,
                magic=pos.magic, mae_points=pos.mae_points, mfe_points=pos.mfe_points,
                strategy_id=pos.comment,
            )
        )
        remaining = pos.volume - volume
        if remaining <= spec.volume_min - 1e-12:
            self._positions.pop(pos.position_id, None)
        else:
            pos.volume = round(remaining, 8)
            pos.swap -= swap_part

    def _reject(self, request: OrderRequest, reason: str, retcode: int = 10013) -> OrderResultMsg:
        return OrderResultMsg(
            idempotency_key=request.idempotency_key, accepted=False,
            requested_volume=request.volume, retcode=retcode, retcode_text=reason,
        )
