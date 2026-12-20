"""Multi-signal trend sleeve (H8): trend + breakout + volume gate + funding crowding.

The signal definitions are transcribed from the frozen pre-registration
config/research/tsmom-multisignal-study-v1.json and must not change without a
new study version. Risk is delegated to the SAME machinery as the H7 sleeve
(``tsmom.risk_weights``) so the two differ only in their signals.

Every input comes from a ``MarketWindow`` (closed bars; funding events
already known at the decision bar's close). The composite per asset:

    score = mean(trend [, breakout])          in [-1, 1]
    score = max(0, score)                     long / cash
    score = 0 if volume included and not confirmed
    score = score * factor if crowding included and funding is crowded
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from quant_platform.portfolio.backtest import MarketWindow
from quant_platform.portfolio.tsmom import (
    AssetDiagnostics,
    RiskBudget,
    WeightDecision,
    risk_weights,
    trailing_window,
    trend_strength,
)

SIGNALS = ("trend", "breakout", "volume", "crowding")


class MultiSignalConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    signals: tuple[str, ...]
    trend_lookbacks_bars: tuple[int, ...] = (42, 84, 168, 336)
    breakout_channel_bars: int = Field(default=120, ge=2)
    volume_fast_bars: int = Field(default=42, ge=1)
    volume_slow_bars: int = Field(default=360, ge=2)
    crowding_mean_hours: float = Field(default=72.0, gt=0)
    crowding_history_days: float = Field(default=365.0, gt=0)
    crowding_quantile: float = Field(default=0.9, gt=0, lt=1)
    crowding_factor: float = Field(default=0.5, ge=0, le=1)
    vol_window_bars: int = Field(default=360, ge=10)
    target_vol_annual: float = Field(default=0.20, gt=0, le=1.0)
    max_weight_per_asset: float = Field(default=0.5, gt=0, le=1.0)
    max_gross: float = Field(default=1.0, gt=0, le=1.0)
    long_only: bool = True
    rebalance_band: float = Field(default=0.10, ge=0, lt=0.5)
    periods_per_year: float = Field(default=2190.0, gt=0)

    @field_validator("signals")
    @classmethod
    def _signals(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not v or v[0] != "trend" or len(set(v)) != len(v) or any(s not in SIGNALS for s in v):
            raise ValueError(f"signals must start with 'trend', be unique, and come from {SIGNALS}")
        return v

    @field_validator("long_only")
    @classmethod
    def _long_only(cls, v: bool) -> bool:
        if not v:
            raise ValueError("the H8 sleeve is long/cash only")
        return v

    @property
    def risk_budget(self) -> RiskBudget:
        return RiskBudget(
            vol_window=self.vol_window_bars, periods_per_year=self.periods_per_year,
            target_vol_annual=self.target_vol_annual,
            max_weight_per_asset=self.max_weight_per_asset, max_gross=self.max_gross,
        )

    @property
    def history_required(self) -> int:
        need = [max(self.trend_lookbacks_bars), self.vol_window_bars]
        if "breakout" in self.signals:
            need.append(self.breakout_channel_bars - 1)
        if "volume" in self.signals:
            need.append(self.volume_slow_bars - 1)
        return max(need) + 1

    @property
    def funding_events_required(self) -> int:
        """Known funding events to pass per decision (0 without crowding),
        sized for the densest schedule loaders accept (1h) over history + mean window."""
        if "crowding" not in self.signals:
            return 0
        hours = self.crowding_history_days * 24 + self.crowding_mean_hours
        return math.ceil(hours / MIN_FUNDING_INTERVAL_HOURS) + 1


def breakout_score(closes: Sequence[float], channel: int) -> float:
    window = closes[-channel:]
    hi, lo = max(window), min(window)
    if hi == lo:
        return 0.0
    return 2.0 * (closes[-1] - lo) / (hi - lo) - 1.0


def volume_confirmed(volumes: Sequence[float], fast: int, slow: int) -> bool:
    return math.fsum(volumes[-fast:]) / fast > math.fsum(volumes[-slow:]) / slow


MIN_FUNDING_INTERVAL_HOURS = 1  # densest schedule the event budget is sized for


def funding_crowded(
    events: Sequence[tuple[str, float]], decision_bar: str, cfg: MultiSignalConfig
) -> bool | None:
    """True if the trailing-72h mean funding is at/above the trailing-year
    ``crowding_quantile`` of the same statistic evaluated at each event of the
    year; None (inactive) when the events do not reach back a full year."""
    if not events:
        return None
    now = datetime.fromisoformat(decision_bar)
    horizon = cfg.crowding_history_days * 86400.0
    span = cfg.crowding_mean_hours * 3600.0
    # parse from the newest event backwards, only as far as the statistic needs
    secs: list[float] = []
    rates: list[float] = []
    for stamp, rate in reversed(events):
        age = (datetime.fromisoformat(stamp) - now).total_seconds()  # <= 0
        secs.append(age)
        rates.append(rate)
        if age <= -(horizon + span):
            break
    secs.reverse()
    rates.reverse()
    if secs[0] > -horizon:
        return None
    # sliding 72h window over events: means[i] = mean of events in (t_i - 72h, t_i]
    means = []
    lo = 0
    acc = 0.0
    for i, r in enumerate(rates):
        acc += r
        while secs[lo] <= secs[i] - span:
            acc -= rates[lo]
            lo += 1
        means.append(acc / (i - lo + 1))
    reference = sorted(m for m, t in zip(means, secs, strict=True) if t > -horizon)
    if not reference:
        return None
    # empirical (lower) quantile, no interpolation: deterministic and simple
    q = reference[min(len(reference) - 1, int(cfg.crowding_quantile * len(reference)))]
    return means[-1] >= q


def multisignal_weights(window: MarketWindow, cfg: MultiSignalConfig) -> WeightDecision:
    need = cfg.history_required
    scores: dict[str, float] = {}
    windows: dict[str, list[float]] = {}
    diagnostics: dict[str, AssetDiagnostics] = {}
    for symbol in sorted(window.closes):
        closes = trailing_window(window.closes[symbol], need)
        vols = trailing_window_nonneg(window.volumes[symbol], need)
        if closes is None or vols is None:
            diagnostics[symbol] = AssetDiagnostics(eligible=False, strength=0.0, vol_annual=None)
            continue
        parts = [trend_strength(closes, cfg.trend_lookbacks_bars)]
        if "breakout" in cfg.signals:
            parts.append(breakout_score(closes, cfg.breakout_channel_bars))
        score = max(0.0, math.fsum(parts) / len(parts))
        if "volume" in cfg.signals and not volume_confirmed(
            vols, cfg.volume_fast_bars, cfg.volume_slow_bars
        ):
            score = 0.0
        if "crowding" in cfg.signals and score > 0:
            crowded = funding_crowded(window.funding.get(symbol, ()), window.decision_bar, cfg)
            if crowded:
                score *= cfg.crowding_factor
        scores[symbol] = score
        windows[symbol] = closes
    weights, port_vol, scale, vol_ann = risk_weights(scores, windows, cfg.risk_budget)
    for symbol, score in scores.items():
        diagnostics[symbol] = AssetDiagnostics(
            eligible=True, strength=score, vol_annual=vol_ann.get(symbol)
        )
    full = {s: round(weights.get(s, 0.0), 10) for s in sorted(window.closes)}
    return WeightDecision(
        weights=full, assets=diagnostics, ex_ante_vol_annual_uncapped=port_vol, scale=scale,
        gross=math.fsum(abs(w) for w in full.values()),
    )


def trailing_window_nonneg(series: Sequence[float | None], n: int) -> list[float] | None:
    """Last n volumes if all present (volume may legitimately be 0)."""
    if len(series) < n:
        return None
    window = list(series[-n:])
    if any(v is None or v < 0 for v in window):
        return None
    return window  # type: ignore[return-value]
