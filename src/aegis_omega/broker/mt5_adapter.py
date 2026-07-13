"""Production MetaTrader 5 adapter.

Complete integration against the official ``MetaTrader5`` Python package
(Windows-only). The import is lazy so the rest of the platform runs on any
OS; on non-Windows hosts :class:`MT5Adapter` raises
:class:`BrokerUnavailableError` at connect time with exact setup guidance.

Everything the platform needs is implemented here: terminal/account
verification, demo-vs-live detection, dynamic symbol discovery with
suffix resolution, filling-mode negotiation, lot/price normalization,
margin validation, order submission with retry-on-requote, position
modification/closing, pending orders, and deal history retrieval.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

from ..core.logging import get_logger
from ..core.errors import BrokerUnavailableError
from ..messages.schemas import Action, BarMsg, Direction, OrderRequest, OrderResultMsg, TickMsg
from .base import (
    AccountInfo,
    BrokerAdapter,
    BrokerPendingOrder,
    BrokerPosition,
    ClosedTrade,
    ConnectionStatus,
    SymbolSpec,
)
from .symbols import SymbolResolver, split_currencies

log = get_logger(__name__)

_TIMEFRAME_MAP = {
    "M1": 1, "M2": 2, "M3": 3, "M5": 5, "M15": 15, "M30": 30,
    "H1": 16385, "H4": 16388, "D1": 16408,
}

_RETRYABLE_RETCODES = {10004, 10006, 10018, 10021, 10024, 10031}  # requote/reject/busy/off-quotes
_MAX_SUBMIT_ATTEMPTS = 3


def _import_mt5():
    try:
        import MetaTrader5 as mt5  # type: ignore
        return mt5
    except ImportError as exc:
        raise BrokerUnavailableError(
            "The 'MetaTrader5' package is not installed or not supported on this OS. "
            "It requires Windows with an installed MT5 terminal. "
            "Install with: pip install MetaTrader5  (see docs/SETUP_WINDOWS.md)"
        ) from exc


class MT5Adapter(BrokerAdapter):
    def __init__(
        self,
        terminal_path: str = "",
        login: str = "",
        password: str = "",
        server: str = "",
        magic: int = 902_501,
    ) -> None:
        self._terminal_path = terminal_path
        self._login = login
        self._password = password
        self._server = server
        self._magic = magic
        self._mt5 = None
        self._resolver = SymbolResolver()
        self._specs: dict[str, SymbolSpec] = {}
        self._connected = False

    # ------------------------------------------------------------------ #
    # Connection                                                          #
    # ------------------------------------------------------------------ #

    def connect(self) -> ConnectionStatus:
        mt5 = _import_mt5()
        self._mt5 = mt5
        kwargs: dict = {}
        if self._terminal_path:
            kwargs["path"] = self._terminal_path
        if self._login:
            kwargs.update(login=int(self._login), password=self._password, server=self._server)
        if not mt5.initialize(**kwargs):
            code, desc = mt5.last_error()
            return ConnectionStatus(False, detail=f"mt5.initialize failed: {code} {desc}")

        term = mt5.terminal_info()
        acct = mt5.account_info()
        if term is None or acct is None:
            mt5.shutdown()
            return ConnectionStatus(False, detail="terminal_info/account_info unavailable")
        if not term.connected:
            return ConnectionStatus(False, terminal_ok=True, detail="terminal not connected to broker")
        self._connected = True
        # Measure broker clock via the freshest available tick.
        server_time = None
        for probe in ("EURUSD", "XAUUSD"):
            t = mt5.symbol_info_tick(probe)
            if t is not None:
                server_time = float(t.time)
                break
        return ConnectionStatus(
            True, terminal_ok=True, account_ok=True,
            detail=f"connected: {acct.server} login={acct.login} demo={self._is_demo(acct)}",
            server_time_utc=server_time,
        )

    def disconnect(self) -> None:
        if self._mt5 is not None and self._connected:
            self._mt5.shutdown()
        self._connected = False

    def status(self) -> ConnectionStatus:
        if not self._connected or self._mt5 is None:
            return ConnectionStatus(False, detail="not connected")
        term = self._mt5.terminal_info()
        if term is None or not term.connected:
            return ConnectionStatus(False, terminal_ok=term is not None, detail="terminal lost broker link")
        return ConnectionStatus(True, terminal_ok=True, account_ok=self._mt5.account_info() is not None)

    @staticmethod
    def _is_demo(acct) -> bool:
        # ACCOUNT_TRADE_MODE_DEMO == 0
        return getattr(acct, "trade_mode", 0) == 0

    def account(self) -> AccountInfo:
        mt5 = self._require()
        a = mt5.account_info()
        if a is None:
            raise BrokerUnavailableError("account_info unavailable")
        return AccountInfo(
            login=str(a.login),
            server=a.server,
            broker=a.company,
            currency=a.currency,
            balance=float(a.balance),
            equity=float(a.equity),
            margin=float(a.margin),
            margin_free=float(a.margin_free),
            margin_level=float(a.margin_level or 0.0),
            leverage=int(a.leverage),
            is_demo=self._is_demo(a),
            trade_allowed=bool(a.trade_allowed),
            investor_mode=not bool(a.trade_allowed),
        )

    # ------------------------------------------------------------------ #
    # Discovery                                                           #
    # ------------------------------------------------------------------ #

    def discover_symbols(self) -> list[SymbolSpec]:
        mt5 = self._require()
        specs: list[SymbolSpec] = []
        for info in mt5.symbols_get() or []:
            canonical = self._resolver.register(info.name)
            if canonical is None:
                continue
            if not mt5.symbol_select(info.name, True):
                continue
            info = mt5.symbol_info(info.name) or info
            base, quote = split_currencies(canonical)
            filling = self._filling_modes(info)
            spec = SymbolSpec(
                broker_name=info.name,
                canonical=canonical,
                digits=int(info.digits),
                point=float(info.point),
                tick_size=float(info.trade_tick_size or info.point),
                tick_value=float(info.trade_tick_value or 0.0),
                contract_size=float(info.trade_contract_size or 100_000),
                volume_min=float(info.volume_min or 0.01),
                volume_max=float(info.volume_max or 100.0),
                volume_step=float(info.volume_step or 0.01),
                stops_level_points=int(info.trade_stops_level or 0),
                freeze_level_points=int(info.trade_freeze_level or 0),
                spread_typical_points=float(info.spread or 0),
                filling_modes=filling,
                trade_allowed=info.trade_mode == 4,  # SYMBOL_TRADE_MODE_FULL
                execution_type=self._execution_type(info),
                margin_currency=getattr(info, "currency_margin", "USD"),
                profit_currency=getattr(info, "currency_profit", quote or "USD"),
                base_currency=base,
                quote_currency=quote,
            )
            existing = self._specs.get(canonical)
            if existing is None or len(spec.broker_name) < len(existing.broker_name):
                self._specs[canonical] = spec
        specs = list(self._specs.values())
        log.info("discovered %d canonical symbols", len(specs))
        return specs

    @staticmethod
    def _filling_modes(info) -> tuple[str, ...]:
        modes = []
        fm = getattr(info, "filling_mode", 0)
        if fm & 1:
            modes.append("FOK")
        if fm & 2:
            modes.append("IOC")
        if not modes:
            modes.append("RETURN")
        return tuple(modes)

    @staticmethod
    def _execution_type(info) -> str:
        return {0: "REQUEST", 1: "INSTANT", 2: "MARKET", 3: "EXCHANGE"}.get(
            getattr(info, "trade_exemode", 2), "MARKET"
        )

    def symbol_spec(self, canonical: str) -> SymbolSpec | None:
        return self._specs.get(canonical)

    # ------------------------------------------------------------------ #
    # Market data                                                         #
    # ------------------------------------------------------------------ #

    def tick(self, canonical: str) -> TickMsg | None:
        mt5 = self._require()
        broker = self._resolver.broker_name(canonical) or canonical
        t = mt5.symbol_info_tick(broker)
        if t is None or t.bid <= 0 or t.ask <= 0:
            return None
        return TickMsg(symbol=canonical, ts_utc=float(t.time), bid=float(t.bid), ask=float(t.ask))

    def bars(self, canonical: str, timeframe: str, count: int) -> list[BarMsg]:
        mt5 = self._require()
        tf = _TIMEFRAME_MAP.get(timeframe)
        if tf is None:
            raise ValueError(f"unsupported MT5 timeframe {timeframe}; synthesize from M1")
        broker = self._resolver.broker_name(canonical) or canonical
        rates = mt5.copy_rates_from_pos(broker, tf, 0, count)
        out: list[BarMsg] = []
        for r in rates if rates is not None else []:
            out.append(
                BarMsg(
                    symbol=canonical,
                    timeframe=timeframe,
                    ts_open=int(r["time"]),
                    open=float(r["open"]),
                    high=float(r["high"]),
                    low=float(r["low"]),
                    close=float(r["close"]),
                    tick_volume=float(r["tick_volume"]),
                    real_volume=float(r["real_volume"]),
                    spread_points=float(r["spread"]),
                )
            )
        # MT5 returns the forming bar last: mark it incomplete.
        if out:
            out[-1] = out[-1].model_copy(update={"complete": False})
        return out

    def history_range(self, canonical: str, timeframe: str, start: datetime, end: datetime) -> list[BarMsg]:
        mt5 = self._require()
        tf = _TIMEFRAME_MAP[timeframe]
        broker = self._resolver.broker_name(canonical) or canonical
        rates = mt5.copy_rates_range(broker, tf, start.astimezone(UTC), end.astimezone(UTC))
        return [
            BarMsg(
                symbol=canonical, timeframe=timeframe, ts_open=int(r["time"]),
                open=float(r["open"]), high=float(r["high"]), low=float(r["low"]),
                close=float(r["close"]), tick_volume=float(r["tick_volume"]),
                real_volume=float(r["real_volume"]), spread_points=float(r["spread"]),
            )
            for r in (rates if rates is not None else [])
        ]

    # ------------------------------------------------------------------ #
    # Trading                                                             #
    # ------------------------------------------------------------------ #

    def submit(self, request: OrderRequest) -> OrderResultMsg:
        mt5 = self._require()
        spec = self._specs.get(request.symbol)
        if spec is None:
            return self._fail(request, "symbol not discovered")
        if not spec.trade_allowed:
            return self._fail(request, f"trading disabled for {request.symbol}")

        broker = spec.broker_name
        volume = spec.normalize_volume(request.volume)
        if volume <= 0:
            return self._fail(request, f"volume {request.volume} below broker minimum")

        tick = mt5.symbol_info_tick(broker)
        if tick is None:
            return self._fail(request, "no current tick")

        is_market = request.action in (Action.OPEN_LONG, Action.OPEN_SHORT)
        order_type, price = self._order_type_and_price(mt5, request, tick, spec)
        if order_type is None:
            return self._fail(request, f"unsupported action {request.action}")

        # Enforce broker minimum stop distance before sending.
        if request.stop_price is not None and spec.stops_level_points > 0:
            min_dist = spec.stops_level_points * spec.point
            if abs(price - request.stop_price) < min_dist:
                return self._fail(request, f"stop inside broker stops_level ({spec.stops_level_points} pts)")

        # Margin pre-check with the terminal's own calculator.
        margin = mt5.order_calc_margin(order_type, broker, volume, price)
        acct = mt5.account_info()
        if margin is not None and acct is not None and margin > acct.margin_free:
            return self._fail(request, f"insufficient free margin: need {margin:.2f}, have {acct.margin_free:.2f}")

        req = {
            "action": mt5.TRADE_ACTION_DEAL if is_market else mt5.TRADE_ACTION_PENDING,
            "symbol": broker,
            "volume": volume,
            "type": order_type,
            "price": spec.normalize_price(price),
            "deviation": request.deviation_points,
            "magic": request.magic,
            "comment": (request.comment or "AEGIS")[:26] + "|" + request.idempotency_key[:5],
            "type_time": mt5.ORDER_TIME_GTC,
        }
        if request.stop_price is not None:
            req["sl"] = spec.normalize_price(request.stop_price)
        if request.target_price is not None:
            req["tp"] = spec.normalize_price(request.target_price)
        if not is_market and request.expiry_s > 0:
            req["type_time"] = mt5.ORDER_TIME_SPECIFIED
            req["expiration"] = int(time.time() + request.expiry_s)
        req["type_filling"] = self._pick_filling(mt5, spec)

        last = None
        for attempt in range(_MAX_SUBMIT_ATTEMPTS):
            result = mt5.order_send(req)
            last = result
            if result is None:
                code, desc = mt5.last_error()
                return self._fail(request, f"order_send returned None: {code} {desc}")
            if result.retcode == mt5.TRADE_RETCODE_DONE or result.retcode == getattr(
                mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010
            ):
                fill = float(result.price or price)
                slippage_pts = abs(fill - price) / spec.point if is_market else 0.0
                filled = float(result.volume or volume)
                return OrderResultMsg(
                    idempotency_key=request.idempotency_key,
                    accepted=True,
                    broker_order_id=str(result.order),
                    position_id=str(getattr(result, "deal", "") or result.order),
                    fill_price=fill,
                    filled_volume=filled,
                    requested_volume=volume,
                    slippage_points=slippage_pts,
                    retcode=int(result.retcode),
                    retcode_text="DONE" if filled >= volume else "PARTIAL",
                    partial=filled < volume - 1e-9,
                    raw={"request": {k: str(v) for k, v in req.items()}},
                )
            if result.retcode in _RETRYABLE_RETCODES and attempt < _MAX_SUBMIT_ATTEMPTS - 1:
                time.sleep(0.25 * (attempt + 1))
                fresh = mt5.symbol_info_tick(broker)
                if fresh is not None and is_market:
                    req["price"] = fresh.ask if order_type == mt5.ORDER_TYPE_BUY else fresh.bid
                continue
            break
        return OrderResultMsg(
            idempotency_key=request.idempotency_key,
            accepted=False,
            requested_volume=volume,
            retcode=int(last.retcode) if last is not None else -1,
            retcode_text=str(getattr(last, "comment", "unknown")),
        )

    @staticmethod
    def _order_type_and_price(mt5, request: OrderRequest, tick, spec) -> tuple[int | None, float]:
        a = request.action
        if a == Action.OPEN_LONG:
            return mt5.ORDER_TYPE_BUY, float(tick.ask)
        if a == Action.OPEN_SHORT:
            return mt5.ORDER_TYPE_SELL, float(tick.bid)
        entry = request.entry_price or 0.0
        mapping = {
            Action.PLACE_BUY_LIMIT: mt5.ORDER_TYPE_BUY_LIMIT,
            Action.PLACE_SELL_LIMIT: mt5.ORDER_TYPE_SELL_LIMIT,
            Action.PLACE_BUY_STOP: mt5.ORDER_TYPE_BUY_STOP,
            Action.PLACE_SELL_STOP: mt5.ORDER_TYPE_SELL_STOP,
        }
        return mapping.get(a), entry

    @staticmethod
    def _pick_filling(mt5, spec: SymbolSpec) -> int:
        if "IOC" in spec.filling_modes:
            return mt5.ORDER_FILLING_IOC
        if "FOK" in spec.filling_modes:
            return mt5.ORDER_FILLING_FOK
        return mt5.ORDER_FILLING_RETURN

    def modify_position(
        self, position_id: str, stop_price: float | None, target_price: float | None
    ) -> OrderResultMsg:
        mt5 = self._require()
        pos = self._find_position(position_id)
        if pos is None:
            return OrderResultMsg(idempotency_key="", accepted=False, retcode_text="position not found")
        spec = self._specs.get(pos.symbol)
        req = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": int(position_id),
            "symbol": self._resolver.broker_name(pos.symbol) or pos.symbol,
            "sl": spec.normalize_price(stop_price) if (spec and stop_price) else (stop_price or 0.0),
            "tp": spec.normalize_price(target_price) if (spec and target_price) else (target_price or 0.0),
        }
        result = mt5.order_send(req)
        ok = result is not None and result.retcode == mt5.TRADE_RETCODE_DONE
        return OrderResultMsg(
            idempotency_key="", accepted=ok, position_id=position_id,
            retcode=int(result.retcode) if result else -1,
            retcode_text="DONE" if ok else str(getattr(result, "comment", "modify failed")),
        )

    def close_position(self, position_id: str, volume: float | None = None) -> OrderResultMsg:
        mt5 = self._require()
        pos = self._find_position(position_id)
        if pos is None:
            return OrderResultMsg(idempotency_key="", accepted=False, retcode_text="position not found")
        spec = self._specs.get(pos.symbol)
        broker = self._resolver.broker_name(pos.symbol) or pos.symbol
        tick = mt5.symbol_info_tick(broker)
        if tick is None:
            return OrderResultMsg(idempotency_key="", accepted=False, retcode_text="no tick")
        close_vol = volume if volume is not None else pos.volume
        if spec:
            close_vol = spec.normalize_volume(close_vol) or pos.volume
        is_long = pos.direction == Direction.LONG.value
        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": int(position_id),
            "symbol": broker,
            "volume": close_vol,
            "type": mt5.ORDER_TYPE_SELL if is_long else mt5.ORDER_TYPE_BUY,
            "price": float(tick.bid if is_long else tick.ask),
            "deviation": 20,
            "magic": self._magic,
            "comment": "AEGIS_CLOSE",
            "type_filling": self._pick_filling(mt5, spec) if spec else mt5.ORDER_FILLING_IOC,
        }
        result = mt5.order_send(req)
        ok = result is not None and result.retcode == mt5.TRADE_RETCODE_DONE
        return OrderResultMsg(
            idempotency_key="", accepted=ok, position_id=position_id,
            fill_price=float(result.price) if ok else None,
            filled_volume=float(result.volume) if ok else 0.0,
            retcode=int(result.retcode) if result else -1,
            retcode_text="DONE" if ok else str(getattr(result, "comment", "close failed")),
        )

    def cancel_order(self, order_id: str) -> OrderResultMsg:
        mt5 = self._require()
        result = mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": int(order_id)})
        ok = result is not None and result.retcode == mt5.TRADE_RETCODE_DONE
        return OrderResultMsg(
            idempotency_key="", accepted=ok, broker_order_id=order_id,
            retcode=int(result.retcode) if result else -1,
            retcode_text="DONE" if ok else "cancel failed",
        )

    # ------------------------------------------------------------------ #
    # State                                                               #
    # ------------------------------------------------------------------ #

    def positions(self) -> list[BrokerPosition]:
        mt5 = self._require()
        out = []
        for p in mt5.positions_get() or []:
            canonical = self._resolver.canonical_name(p.symbol) or p.symbol
            out.append(
                BrokerPosition(
                    position_id=str(p.ticket),
                    symbol=canonical,
                    direction="LONG" if p.type == 0 else "SHORT",
                    volume=float(p.volume),
                    entry_price=float(p.price_open),
                    stop_price=float(p.sl) or None,
                    target_price=float(p.tp) or None,
                    open_ts=float(p.time),
                    magic=int(p.magic),
                    unrealized_pnl=float(p.profit),
                    swap=float(p.swap),
                    comment=p.comment,
                )
            )
        return out

    def _find_position(self, position_id: str) -> BrokerPosition | None:
        for p in self.positions():
            if p.position_id == position_id:
                return p
        return None

    def pending_orders(self) -> list[BrokerPendingOrder]:
        mt5 = self._require()
        out = []
        type_names = {2: "PLACE_BUY_LIMIT", 3: "PLACE_SELL_LIMIT", 4: "PLACE_BUY_STOP", 5: "PLACE_SELL_STOP"}
        for o in mt5.orders_get() or []:
            out.append(
                BrokerPendingOrder(
                    order_id=str(o.ticket),
                    symbol=self._resolver.canonical_name(o.symbol) or o.symbol,
                    action=type_names.get(o.type, str(o.type)),
                    volume=float(o.volume_current),
                    price=float(o.price_open),
                    stop_price=float(o.sl) or None,
                    target_price=float(o.tp) or None,
                    created_ts=float(o.time_setup),
                    expiry_ts=float(o.time_expiration) or None,
                    magic=int(o.magic),
                )
            )
        return out

    def closed_trades_since(self, ts_utc: float) -> list[ClosedTrade]:
        mt5 = self._require()
        deals = mt5.history_deals_get(datetime.fromtimestamp(ts_utc, UTC), datetime.now(UTC)) or []
        by_pos: dict[int, list] = {}
        for d in deals:
            if d.entry in (1, 3):  # DEAL_ENTRY_OUT / OUT_BY
                by_pos.setdefault(d.position_id, []).append(d)
        out: list[ClosedTrade] = []
        for pos_id, exits in by_pos.items():
            entry_deals = [d for d in deals if d.position_id == pos_id and d.entry == 0]
            if not entry_deals:
                continue
            e = entry_deals[0]
            x = exits[-1]
            canonical = self._resolver.canonical_name(e.symbol) or e.symbol
            out.append(
                ClosedTrade(
                    position_id=str(pos_id),
                    symbol=canonical,
                    direction="LONG" if e.type == 0 else "SHORT",
                    volume=float(e.volume),
                    entry_price=float(e.price),
                    exit_price=float(x.price),
                    open_ts=float(e.time),
                    close_ts=float(x.time),
                    gross_pnl=sum(float(d.profit) for d in exits),
                    commission=sum(float(d.commission) for d in deals if d.position_id == pos_id),
                    swap=sum(float(d.swap) for d in exits),
                    slippage_points=0.0,
                    magic=int(e.magic),
                    reason=str(getattr(x, "reason", "")),
                )
            )
        return out

    # ------------------------------------------------------------------ #

    def _require(self):
        if self._mt5 is None or not self._connected:
            raise BrokerUnavailableError("MT5 adapter not connected — call connect() first")
        return self._mt5

    def _fail(self, request: OrderRequest, reason: str) -> OrderResultMsg:
        log.warning("order rejected pre-send: %s", reason)
        return OrderResultMsg(
            idempotency_key=request.idempotency_key, accepted=False,
            requested_volume=request.volume, retcode=-1, retcode_text=reason,
        )
