"""Risk limit configuration — the envelope the Risk Authority enforces."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RiskLimits(BaseModel):
    risk_per_trade_pct: float = Field(default=0.5, gt=0, le=2.0)
    max_open_risk_pct: float = Field(default=3.0, gt=0, le=20.0)        # sum of open stop-risk
    max_portfolio_heat_pct: float = Field(default=2.5, gt=0, le=20.0)
    max_currency_exposure_pct: float = Field(default=2.0, gt=0)
    max_correlated_exposure_pct: float = Field(default=2.0, gt=0)
    max_open_positions: int = Field(default=6, gt=0)
    max_positions_per_symbol: int = Field(default=1, gt=0)
    max_orders_per_minute: int = Field(default=6, gt=0)
    max_daily_trades: int = Field(default=60, gt=0)
    max_daily_loss_pct: float = Field(default=2.0, gt=0)
    max_weekly_loss_pct: float = Field(default=5.0, gt=0)
    max_drawdown_pct: float = Field(default=10.0, gt=0)
    max_margin_utilization_pct: float = Field(default=30.0, gt=0, le=100)
    min_margin_level_pct: float = Field(default=400.0, gt=0)
    consecutive_loss_breaker: int = Field(default=6, gt=0)
    abnormal_slippage_points: float = Field(default=40.0, gt=0)
    abnormal_slippage_count: int = Field(default=3, gt=0)
    execution_error_breaker: int = Field(default=5, gt=0)
    stale_data_seconds: float = Field(default=45.0, gt=0)
    instrument_risk_caps_pct: dict[str, float] = Field(default_factory=dict)
    strategy_risk_caps_pct: dict[str, float] = Field(default_factory=dict)
    session_risk_caps_pct: dict[str, float] = Field(default_factory=dict)

    @classmethod
    def from_profile(cls, profile) -> "RiskLimits":
        return cls(
            risk_per_trade_pct=profile.risk_per_trade_pct,
            max_portfolio_heat_pct=profile.max_portfolio_heat_pct,
            max_open_risk_pct=min(profile.max_portfolio_heat_pct * 1.5, 20.0),
            max_open_positions=profile.max_open_positions,
            max_daily_trades=profile.max_daily_trades,
            max_orders_per_minute=profile.max_orders_per_minute,
        )
