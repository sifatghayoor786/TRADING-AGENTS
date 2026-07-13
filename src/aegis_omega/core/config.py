"""Configuration: environment settings, operating profiles and live-mode interlocks.

All secrets are read from the environment / `.env` and are masked when the
configuration is serialized for logs, the API or the ledger.
"""

from __future__ import annotations

import json
import secrets
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .errors import ConfigError, LiveInterlockError
from .modes import HIGH_THROUGHPUT_ALLOWED_MODES, Mode, Profile

LIVE_CONFIRM_PHRASE = "I UNDERSTAND LIVE TRADING RISKS REAL MONEY"

_SECRET_FIELDS = frozenset(
    {
        "mt5_password",
        "api_admin_token",
        "telegram_bot_token",
        "ea_shared_secret",
        "database_url",
        "live_confirm_phrase",
    }
)


class ProfileConfig(BaseModel):
    """A complete operating profile. Values are validated risk envelopes,
    not suggestions — the Risk Authority enforces them unconditionally."""

    name: Profile
    risk_per_trade_pct: float = Field(gt=0, le=1.0)
    min_confidence: float = Field(ge=0, le=1)
    max_uncertainty: float = Field(ge=0, le=1)
    symbols: list[str]
    timeframes: list[str]
    strategies: list[str] | None = None  # None = all registered strategies
    max_open_positions: int = Field(gt=0)
    max_portfolio_heat_pct: float = Field(gt=0, le=20.0)
    max_daily_trades: int = Field(gt=0)
    max_orders_per_minute: int = Field(gt=0)
    cooldown_seconds: int = Field(ge=0)
    max_spread_percentile: float = Field(ge=0, le=100)
    max_slippage_points: float = Field(ge=0)
    block_minutes_before_high_impact: int = Field(ge=0)
    block_minutes_after_high_impact: int = Field(ge=0)
    evaluation_interval_seconds: float = Field(gt=0)

    @field_validator("symbols")
    @classmethod
    def _non_empty_universe(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("profile universe must not be empty")
        return v


class Settings(BaseSettings):
    """Environment-driven settings (prefix ``AEGIS_``)."""

    model_config = SettingsConfigDict(
        env_prefix="AEGIS_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    mode: Mode = Mode.PAPER
    profile: Profile = Profile.BALANCED

    # MT5 terminal
    mt5_terminal_path: str = ""
    mt5_login: str = ""
    mt5_password: str = ""
    mt5_server: str = ""
    mt5_investor_password: bool = False

    # Live interlocks
    enable_live: bool = False
    live_confirm_phrase: str = ""

    # Storage / API
    database_url: str = "sqlite:///aegis.db"
    api_host: str = "127.0.0.1"
    api_port: int = 8787
    api_admin_token: str = ""

    # Telegram
    telegram_enabled: bool = False
    telegram_bot_token: str = ""
    telegram_admin_chat_id: str = ""

    # EA bridge
    ea_shared_secret: str = ""

    # Calendar
    calendar_provider: str = "file"
    calendar_file: str = "configs/calendar.sample.json"

    @model_validator(mode="after")
    def _validate(self) -> "Settings":
        if self.mode == Mode.LIVE:
            self.assert_live_allowed()
        if self.telegram_enabled and not self.telegram_bot_token:
            raise ConfigError("AEGIS_TELEGRAM_ENABLED requires AEGIS_TELEGRAM_BOT_TOKEN")
        return self

    # ---- live interlocks ---------------------------------------------------

    def assert_live_allowed(self) -> None:
        """Every condition must hold before LIVE mode may activate. Fail closed."""
        problems: list[str] = []
        if not self.enable_live:
            problems.append("AEGIS_ENABLE_LIVE is not true")
        if self.live_confirm_phrase != LIVE_CONFIRM_PHRASE:
            problems.append("AEGIS_LIVE_CONFIRM_PHRASE does not match the required phrase")
        if self.mt5_investor_password:
            problems.append("investor (read-only) password configured — execution refused")
        if not self.api_admin_token:
            problems.append("AEGIS_API_ADMIN_TOKEN must be set so dashboard controls are authenticated")
        if problems:
            raise LiveInterlockError("LIVE mode blocked: " + "; ".join(problems))

    def assert_profile_allowed(self) -> None:
        if (
            self.profile == Profile.HIGH_THROUGHPUT_RESEARCH
            and self.mode not in HIGH_THROUGHPUT_ALLOWED_MODES
        ):
            raise ConfigError(
                "HIGH_THROUGHPUT_RESEARCH profile is only permitted in "
                "RESEARCH/BACKTEST/PAPER/DEMO modes"
            )

    # ---- serialization -----------------------------------------------------

    def masked(self) -> dict[str, Any]:
        """Configuration dictionary with all secrets masked, safe for logs."""
        out: dict[str, Any] = {}
        for key, value in self.model_dump().items():
            if key in _SECRET_FIELDS and value:
                out[key] = "***MASKED***"
            else:
                out[key] = value
        return out


# --------------------------------------------------------------------------
# Built-in operating profiles. External JSON overrides in configs/profiles/
# take precedence when present.
# --------------------------------------------------------------------------

FX_MAJORS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "NZDUSD", "USDCAD"]
FX_CROSSES = [
    "EURGBP", "EURJPY", "EURCHF", "EURAUD", "EURCAD", "EURNZD",
    "GBPJPY", "GBPCHF", "GBPAUD", "GBPCAD", "GBPNZD",
    "AUDJPY", "AUDCAD", "AUDCHF", "AUDNZD",
    "NZDJPY", "NZDCAD", "NZDCHF",
    "CADJPY", "CADCHF", "CHFJPY",
]
METALS = ["XAUUSD", "XAGUSD"]
FULL_UNIVERSE = FX_MAJORS + FX_CROSSES + METALS

BUILTIN_PROFILES: dict[Profile, ProfileConfig] = {
    Profile.CONSERVATIVE: ProfileConfig(
        name=Profile.CONSERVATIVE,
        risk_per_trade_pct=0.25,
        min_confidence=0.70,
        max_uncertainty=0.25,
        symbols=FX_MAJORS + ["XAUUSD"],
        timeframes=["M5", "M15", "H1", "H4", "D1"],
        strategies=[
            "trend_continuation", "deep_pullback", "breakout_acceptance",
            "range_rotation", "mtf_continuation",
        ],
        max_open_positions=3,
        max_portfolio_heat_pct=1.0,
        max_daily_trades=15,
        max_orders_per_minute=3,
        cooldown_seconds=300,
        max_spread_percentile=60,
        max_slippage_points=15,
        block_minutes_before_high_impact=30,
        block_minutes_after_high_impact=20,
        evaluation_interval_seconds=5.0,
    ),
    Profile.BALANCED: ProfileConfig(
        name=Profile.BALANCED,
        risk_per_trade_pct=0.5,
        min_confidence=0.60,
        max_uncertainty=0.35,
        symbols=FX_MAJORS + ["EURJPY", "GBPJPY", "EURGBP", "AUDJPY", "XAUUSD"],
        timeframes=["M1", "M5", "M15", "M30", "H1", "H4", "D1"],
        strategies=None,
        max_open_positions=6,
        max_portfolio_heat_pct=2.5,
        max_daily_trades=60,
        max_orders_per_minute=6,
        cooldown_seconds=120,
        max_spread_percentile=75,
        max_slippage_points=20,
        block_minutes_before_high_impact=20,
        block_minutes_after_high_impact=15,
        evaluation_interval_seconds=2.0,
    ),
    Profile.ACTIVE: ProfileConfig(
        name=Profile.ACTIVE,
        risk_per_trade_pct=0.5,
        min_confidence=0.55,
        max_uncertainty=0.40,
        symbols=FULL_UNIVERSE,
        timeframes=["M1", "M2", "M3", "M5", "M15", "M30", "H1", "H4", "D1"],
        strategies=None,
        max_open_positions=10,
        max_portfolio_heat_pct=4.0,
        max_daily_trades=150,
        max_orders_per_minute=10,
        cooldown_seconds=60,
        max_spread_percentile=80,
        max_slippage_points=25,
        block_minutes_before_high_impact=15,
        block_minutes_after_high_impact=10,
        evaluation_interval_seconds=1.0,
    ),
    Profile.HIGH_THROUGHPUT_RESEARCH: ProfileConfig(
        name=Profile.HIGH_THROUGHPUT_RESEARCH,
        risk_per_trade_pct=0.25,
        min_confidence=0.52,
        max_uncertainty=0.45,
        symbols=FULL_UNIVERSE,
        timeframes=["M1", "M2", "M3", "M5", "M15", "M30", "H1", "H4", "D1"],
        strategies=None,
        max_open_positions=20,
        max_portfolio_heat_pct=5.0,
        max_daily_trades=500,           # capacity ceiling, never a quota
        max_orders_per_minute=20,
        cooldown_seconds=20,
        max_spread_percentile=85,
        max_slippage_points=30,
        block_minutes_before_high_impact=15,
        block_minutes_after_high_impact=10,
        evaluation_interval_seconds=0.5,
    ),
}


def load_profile(profile: Profile, config_dir: str | Path = "configs/profiles") -> ProfileConfig:
    """Load a profile, preferring a JSON override file over the built-in."""
    path = Path(config_dir) / f"{profile.value.lower()}.json"
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ConfigError(f"invalid profile JSON at {path}: {exc}") from exc
        data.setdefault("name", profile.value)
        return ProfileConfig.model_validate(data)
    return BUILTIN_PROFILES[profile]


def generate_admin_token() -> str:
    return secrets.token_urlsafe(32)
