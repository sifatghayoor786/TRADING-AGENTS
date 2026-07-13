"""Telegram operations channel (optional).

Notifications for lifecycle/risk/order events plus an admin command set.
Only the configured admin chat ID may issue commands; destructive
commands additionally require a two-step confirmation (/close_all →
/confirm_close_all within 60 s). The transport is injectable, so the
whole module is tested without network access.
"""

from __future__ import annotations

import time

import httpx

from ..core.agent import AgentBase
from ..core.logging import get_logger

log = get_logger(__name__)

_DESTRUCTIVE = {"/close_all", "/halt"}


class TelegramClient:
    """Minimal Bot API client with pluggable transport for tests."""

    def __init__(self, token: str, transport: httpx.BaseTransport | None = None) -> None:
        self._base = f"https://api.telegram.org/bot{token}"
        self._client = httpx.Client(transport=transport, timeout=10.0)

    def send_message(self, chat_id: str, text: str) -> bool:
        try:
            r = self._client.post(f"{self._base}/sendMessage",
                                  json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"})
            return r.status_code == 200
        except httpx.HTTPError as exc:
            log.warning("telegram send failed: %s", exc)
            return False

    def get_updates(self, offset: int = 0) -> list[dict]:
        try:
            r = self._client.get(f"{self._base}/getUpdates",
                                 params={"offset": offset, "timeout": 0})
            if r.status_code != 200:
                return []
            return r.json().get("result", [])
        except httpx.HTTPError:
            return []


class TelegramOps(AgentBase):
    kind = "ops"
    name = "telegram"
    version = "1.1.0"
    purpose = "Operator notifications and authenticated admin commands over Telegram."

    def __init__(self, client: TelegramClient, admin_chat_id: str, platform=None,
                 confirm_window_s: float = 60.0, **kw) -> None:
        super().__init__(**kw)
        self.client = client
        self.admin_chat_id = str(admin_chat_id)
        self.platform = platform
        self.confirm_window_s = confirm_window_s
        self._pending_confirm: dict[str, float] = {}
        self._offset = 0

    # ---- notifications ------------------------------------------------------

    def notify(self, text: str) -> bool:
        return self.client.send_message(self.admin_chat_id, text)

    def notify_startup(self, mode: str, profile: str) -> None:
        self.notify(f"🟢 *AEGIS started* — mode `{mode}`, profile `{profile}`")

    def notify_shutdown(self) -> None:
        self.notify("⚪ *AEGIS stopped*")

    def notify_connection_failure(self, detail: str) -> None:
        self.notify(f"🔌 *Connection failure*: {detail}")

    def notify_risk_breach(self, breaker: str, reason: str) -> None:
        self.notify(f"🛑 *Risk breaker tripped*: `{breaker}` — {reason}")

    def notify_order(self, symbol: str, action: str, volume: float, price: float | None) -> None:
        self.notify(f"📥 *Order* {action} `{symbol}` vol {volume} @ {price if price else 'mkt'}")

    def notify_closed(self, symbol: str, net_pnl: float, reason: str) -> None:
        emoji = "✅" if net_pnl >= 0 else "❌"
        self.notify(f"{emoji} *Closed* `{symbol}` net {net_pnl:.2f} ({reason})")

    def notify_emergency_halt(self, reason: str) -> None:
        self.notify(f"🚨 *EMERGENCY HALT*: {reason}")

    def notify_audit(self, severity: str, detail: str) -> None:
        self.notify(f"🔍 *Audit {severity}*: {detail}")

    def notify_daily_summary(self, summary: dict) -> None:
        lines = "\n".join(f"`{k}`: {v}" for k, v in summary.items())
        self.notify(f"📊 *Daily summary*\n{lines}")

    # ---- command handling ----------------------------------------------------

    def handle_command(self, chat_id: str, text: str, now: float | None = None) -> str:
        """Process one command; returns the reply text (also sent)."""
        now = now if now is not None else time.time()
        if str(chat_id) != self.admin_chat_id:
            log.warning("telegram command from unauthorized chat %s", chat_id)
            return ""      # silence for unauthorized chats

        cmd = text.strip().split()[0].lower() if text.strip() else ""
        reply = self._dispatch(cmd, now)
        if reply:
            self.client.send_message(chat_id, reply)
        self.mark_success()
        return reply

    def _dispatch(self, cmd: str, now: float) -> str:
        p = self.platform
        if cmd in _DESTRUCTIVE:
            self._pending_confirm[cmd] = now
            return (f"⚠️ `{cmd}` is destructive. Send `/confirm{cmd.replace('/', '_')}` "
                    f"within {int(self.confirm_window_s)}s to execute.")
        if cmd.startswith("/confirm_"):
            original = "/" + cmd[len("/confirm_"):]
            issued = self._pending_confirm.pop(original, None)
            if issued is None or now - issued > self.confirm_window_s:
                return "No pending confirmation (expired or never requested)."
            return self._execute_destructive(original)

        if p is None:
            return "platform not attached"
        if cmd == "/status":
            s = p.orchestrator.status()
            acct = p.adapter.account()
            return (f"state `{s.state.value}` mode `{s.mode.value}`\n"
                    f"balance {acct.balance:.2f} equity {acct.equity:.2f} "
                    f"margin level {acct.margin_level:.0f}%\n"
                    f"signals: {s.candidate_signals} cand / {s.approved_signals} appr "
                    f"/ {s.rejected_signals} rej")
        if cmd == "/positions":
            pos = p.adapter.positions()
            if not pos:
                return "no open positions"
            return "\n".join(f"`{x.symbol}` {x.direction} {x.volume} @ {x.entry_price} "
                             f"uP&L {x.unrealized_pnl:.2f}" for x in pos)
        if cmd == "/risk":
            c = p.risk.counters
            b = p.risk.breaker
            return (f"daily P&L {c.realized_pnl_today:.2f} weekly {c.realized_pnl_week:.2f}\n"
                    f"trades today {c.trades_today} consec losses {c.consecutive_losses}\n"
                    f"breaker: {'🛑 ' + b.name if b.tripped else 'clear'}")
        if cmd == "/agents":
            agents = p.orchestrator.status().agents
            unhealthy = [a for a in agents if a["health"] != "HEALTHY"]
            return (f"{len(agents)} agents, {len(agents) - len(unhealthy)} healthy" +
                    ("".join(f"\n⚠️ `{a['agent_id']}` {a['health']}" for a in unhealthy[:10])))
        if cmd == "/performance":
            s = p.attribution.summary()
            return (f"dataset `{s.dataset}`\ntrades {s.n_trades} net {s.net_pnl:.2f}\n"
                    f"win rate {s.win_rate:.1%} PF {s.profit_factor} "
                    f"maxDD {s.max_drawdown:.2f}")
        if cmd == "/pause":
            p.orchestrator.pause()
            return "paused"
        if cmd == "/resume":
            p.orchestrator.resume()
            return f"state `{p.orchestrator.state.value}`"
        if cmd == "/safe":
            p.orchestrator.enter_safe_mode("telegram operator")
            return "SAFE mode engaged"
        return ("commands: /status /positions /risk /agents /performance "
                "/pause /resume /safe /halt /close_all")

    def _execute_destructive(self, cmd: str) -> str:
        p = self.platform
        if p is None:
            return "platform not attached"
        if cmd == "/close_all":
            results = p.execution.emergency_close_all(p.clock.ts())
            return f"closed {sum(1 for r in results if r.accepted)}/{len(results)} positions"
        if cmd == "/halt":
            p.orchestrator.enter_safe_mode("telegram halt")
            p.execution.emergency_close_all(p.clock.ts())
            return "halted: SAFE mode + positions flattened"
        return "unknown destructive command"

    # ---- polling loop --------------------------------------------------------

    def poll_once(self) -> int:
        updates = self.client.get_updates(self._offset)
        handled = 0
        for u in updates:
            self._offset = max(self._offset, u.get("update_id", 0) + 1)
            msg = u.get("message") or {}
            chat = str((msg.get("chat") or {}).get("id", ""))
            text = msg.get("text", "")
            if text.startswith("/"):
                self.handle_command(chat, text)
                handled += 1
        return handled
