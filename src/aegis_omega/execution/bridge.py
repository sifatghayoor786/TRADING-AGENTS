"""File bridge to the AegisOmegaExecutor MQL5 safety EA.

The EA runs inside the MT5 terminal and reads command files from
``MQL5/Files/AEGIS/`` (terminal sandbox). Each command is a single JSON
object authenticated with an HMAC-SHA256 tag over its canonical body
using the shared secret, carries a UTC timestamp (staleness check) and
a unique command id (duplicate rejection). Acknowledgements are written
back as ``<id>.ack.json``.

This bridge is transport-complete and unit-tested; end-to-end operation
requires a Windows terminal running the compiled EA (documented in
docs/SETUP_WINDOWS.md).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from pathlib import Path

from ..messages.schemas import OrderRequest

PROTOCOL_VERSION = 1


def canonical_body(payload: dict) -> str:
    """Deterministic serialization used on both sides for the auth tag."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def sign(payload: dict, secret: str) -> str:
    return hmac.new(secret.encode(), canonical_body(payload).encode(), hashlib.sha256).hexdigest()


class EABridge:
    def __init__(self, files_dir: str | Path, shared_secret: str, magic: int = 902_501) -> None:
        if not shared_secret:
            raise ValueError("EA bridge requires a shared secret (AEGIS_EA_SHARED_SECRET)")
        self.dir = Path(files_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.secret = shared_secret
        self.magic = magic

    # ---- outbound ------------------------------------------------------------

    def write_command(self, command: str, params: dict, command_id: str,
                      ts: float | None = None) -> Path:
        payload = {
            "v": PROTOCOL_VERSION,
            "id": command_id,
            "ts": int(ts if ts is not None else time.time()),
            "cmd": command,
            "magic": self.magic,
            "params": params,
        }
        envelope = {"body": payload, "sig": sign(payload, self.secret)}
        path = self.dir / f"{command_id}.cmd.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(envelope))
        tmp.rename(path)          # atomic publish: EA never sees partial files
        return path

    def send_order(self, request: OrderRequest, ts: float | None = None) -> Path:
        return self.write_command("order", {
            "symbol": request.symbol,
            "action": request.action.value,
            "volume": request.volume,
            "entry": request.entry_price,
            "sl": request.stop_price,
            "tp": request.target_price,
            "deviation": request.deviation_points,
            "comment": request.comment,
            "expiry_s": request.expiry_s,
        }, command_id=request.idempotency_key, ts=ts)

    def send_close_all(self, command_id: str, ts: float | None = None) -> Path:
        return self.write_command("close_all", {}, command_id, ts)

    def send_heartbeat(self, ts: float | None = None) -> Path:
        t = int(ts if ts is not None else time.time())
        path = self.dir / "heartbeat.json"
        payload = {"v": PROTOCOL_VERSION, "ts": t}
        envelope = {"body": payload, "sig": sign(payload, self.secret)}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(envelope))
        tmp.rename(path)
        return path

    # ---- inbound ---------------------------------------------------------------

    def read_ack(self, command_id: str) -> dict | None:
        path = self.dir / f"{command_id}.ack.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        body = data.get("body", {})
        if sign(body, self.secret) != data.get("sig", ""):
            return {"error": "ack signature invalid", "raw": data}
        return body

    @staticmethod
    def verify(envelope: dict, secret: str, max_age_s: float = 30.0,
               seen_ids: set[str] | None = None, now: float | None = None) -> tuple[bool, str]:
        """Reference implementation of the EA-side validation sequence
        (mirrored in MQL5): signature -> staleness -> duplicate."""
        body = envelope.get("body")
        if not isinstance(body, dict):
            return False, "missing body"
        if sign(body, secret) != envelope.get("sig", ""):
            return False, "bad signature"
        now = now if now is not None else time.time()
        if abs(now - float(body.get("ts", 0))) > max_age_s:
            return False, "stale command"
        cid = str(body.get("id", ""))
        if seen_ids is not None:
            if cid in seen_ids:
                return False, "duplicate command"
            seen_ids.add(cid)
        return True, "ok"
