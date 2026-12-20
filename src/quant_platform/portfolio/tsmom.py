"""Volatility-targeted, multi-lookback time-series momentum (TSMOM) weights.

THE implementation of the portfolio trend sleeve's signal. Both the research
backtester (portfolio.backtest) and the paper cycle (portfolio.paper) call
``target_weights`` - there is no second implementation whose semantics could
drift (same single-source rule as signals.rules for declarative strategies).

Model (fixed a priori, from the literature - Moskowitz/Ooi/Pedersen 2012,
Hurst/Ooi/Pedersen 2017, Liu & Tsyvinski RFS 2021 - not fitted to our data):

1. Trend strength per asset = mean over lookbacks L of sign(close_t / close_{t-L} - 1),
   so it lies in [-1, 1]; long-only sleeves clip it at 0 (spot: long or cash).
2. Risk budget per asset = strength / sigma_i, sigma_i = stdev of daily log
   returns over ``vol_window_days`` (inverse-volatility weighting).
3. The whole book is scaled so its ex-ante volatility, estimated from the
   trailing sample covariance, equals ``target_vol_annual``. Crypto assets are
   highly correlated; scaling on portfolio (not per-asset) volatility is what
   stops five "independent" bets from being one leveraged BTC bet.
4. Hard caps, applied last and only ever reducing exposure: per-asset
   |weight| <= max_weight_per_asset, then gross <= max_gross (1.0 = no leverage).

Information discipline: every input is a CLOSED daily bar, the last element
of each series is the most recent closed bar, and the function only reads
the trailing window it needs. Callers fill at the NEXT bar's open (backtest)
or at the live price after the close (paper) - never at the signal bar.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TsmomError(ValueError):
    """Inputs cannot support a weight decision. The message says why."""


@dataclass(frozen=True)
class RiskBudget:
    """Inputs of the shared risk machinery (``risk_weights``), sleeve-agnostic."""

    vol_window: int  # bars of returns used for volatility/covariance
    periods_per_year: float  # bars per year (365 daily, 2190 for 4h)
    target_vol_annual: float
    max_weight_per_asset: float
    max_gross: float


class TsmomConfig(BaseModel):
    """Parameters of one TSMOM sleeve. Frozen: a config is a trial identity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lookbacks_days: tuple[int, ...] = Field(min_length=1, max_length=6)
    vol_window_days: int = Field(default=60, ge=10, le=365)
    target_vol_annual: float = Field(default=0.20, gt=0, le=1.0)
    max_weight_per_asset: float = Field(default=0.40, gt=0, le=1.0)
    max_gross: float = Field(default=1.0, gt=0, le=1.0)
    long_only: bool = True  # False needs short-capable perps; the paper cycle refuses it
    rebalance_band: float = Field(default=0.0, ge=0, lt=0.5)
    periods_per_year: float = Field(default=365.0, gt=0)

    @field_validator("lookbacks_days")
    @classmethod
    def _lookbacks(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if any(not 2 <= lb <= 400 for lb in v):
            raise ValueError("every lookback must be in [2, 400] days")
        if list(v) != sorted(set(v)):
            raise ValueError("lookbacks must be strictly ascending and unique")
        return v

    @property
    def risk_budget(self) -> RiskBudget:
        return RiskBudget(
            vol_window=self.vol_window_days,
            periods_per_year=self.periods_per_year,
            target_vol_annual=self.target_vol_annual,
            max_weight_per_asset=self.max_weight_per_asset,
            max_gross=self.max_gross,
        )

    @property
    def history_required(self) -> int:
        """Closed bars an asset needs before it is eligible for a weight."""
        return max(max(self.lookbacks_days), self.vol_window_days) + 1


@dataclass(frozen=True)
class AssetDiagnostics:
    eligible: bool
    strength: float
    vol_annual: float | None


@dataclass(frozen=True)
class WeightDecision:
    weights: dict[str, float]
    assets: dict[str, AssetDiagnostics]
    ex_ante_vol_annual_uncapped: float  # book vol before caps (0 when flat)
    scale: float
    gross: float


def trailing_window(series: Sequence[float | None], n: int) -> list[float] | None:
    """Last n values if all present and positive, else None (not yet eligible)."""
    if len(series) < n:
        return None
    window = list(series[-n:])
    if any(v is None or not v > 0 for v in window):
        return None
    return window  # type: ignore[return-value]


def trend_strength(closes: Sequence[float], lookbacks: Sequence[int]) -> float:
    """Mean sign of trailing returns over ``lookbacks``; closes[-1] is today."""
    last = closes[-1]
    signs = []
    for lb in lookbacks:
        past = closes[-1 - lb]
        signs.append(1.0 if last > past else (-1.0 if last < past else 0.0))
    return sum(signs) / len(signs)


def _log_returns(closes: Sequence[float]) -> list[float]:
    return [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]


def _covariance(rows: Sequence[Sequence[float]]) -> list[list[float]]:
    """Sample covariance (n-1) of equal-length return series."""
    k = len(rows)
    n = len(rows[0])
    means = [math.fsum(r) / n for r in rows]
    dev = [[x - means[i] for x in rows[i]] for i in range(k)]
    cov = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i, k):
            c = math.fsum(a * b for a, b in zip(dev[i], dev[j], strict=True)) / (n - 1)
            cov[i][j] = cov[j][i] = c
    return cov


def risk_weights(
    strengths: Mapping[str, float],
    closes_window: Mapping[str, Sequence[float]],
    budget: RiskBudget,
) -> tuple[dict[str, float], float, float, dict[str, float]]:
    """Turn per-asset strengths into capped, vol-targeted weights.

    ``closes_window[s]`` must hold at least budget.vol_window + 1 closes.
    Returns (weights, ex-ante annual vol before caps, scale, per-asset annual vol).
    Exposed separately so benchmarks (e.g. always-long at the same risk
    target) use the identical risk machinery as the trend sleeve.
    """
    symbols = sorted(strengths)
    if not symbols:
        return {}, 0.0, 0.0, {}
    n = budget.vol_window
    rets = {s: _log_returns(list(closes_window[s])[-(n + 1):]) for s in symbols}
    ann = math.sqrt(budget.periods_per_year)
    vols = {}
    for s in symbols:
        r = rets[s]
        mean = math.fsum(r) / len(r)
        sd = math.sqrt(math.fsum((x - mean) ** 2 for x in r) / (len(r) - 1))
        if sd <= 0:
            raise TsmomError(f"{s}: zero realized volatility over {n} days - bad data")
        vols[s] = sd
    raw = {s: strengths[s] / vols[s] for s in symbols}
    vol_annual = {s: vols[s] * ann for s in symbols}
    active = [s for s in symbols if raw[s] != 0.0]
    if not active:
        return dict.fromkeys(symbols, 0.0), 0.0, 0.0, vol_annual
    cov = _covariance([rets[s] for s in active])
    vec = [raw[s] for s in active]
    var = math.fsum(vec[i] * cov[i][j] * vec[j] for i in range(len(vec)) for j in range(len(vec)))
    if var <= 0:
        raise TsmomError("non-positive ex-ante portfolio variance - degenerate covariance")
    port_vol_annual = math.sqrt(var) * ann
    scale = budget.target_vol_annual / port_vol_annual
    weights = {s: raw[s] * scale for s in symbols}
    cap = budget.max_weight_per_asset
    weights = {s: max(-cap, min(cap, w)) for s, w in weights.items()}
    gross = math.fsum(abs(w) for w in weights.values())
    if gross > budget.max_gross:
        shrink = budget.max_gross / gross
        weights = {s: w * shrink for s, w in weights.items()}
    return weights, port_vol_annual, scale, vol_annual


def target_weights(
    closes: Mapping[str, Sequence[float | None]], config: TsmomConfig
) -> WeightDecision:
    """Target portfolio weights as of the last closed bar of every series.

    ``closes[symbol]`` is that asset's daily closes, oldest first, aligned on
    the same calendar; None marks days before listing. Assets without
    ``config.history_required`` clean trailing closes get weight 0 (a point-
    in-time universe: nothing is traded before it has a full history).
    """
    if not closes:
        raise TsmomError("no symbols supplied")
    lengths = {len(v) for v in closes.values()}
    if len(lengths) != 1:
        raise TsmomError("all close series must be aligned to the same length")
    need = config.history_required
    strengths: dict[str, float] = {}
    windows: dict[str, list[float]] = {}
    diagnostics: dict[str, AssetDiagnostics] = {}
    for symbol, series in closes.items():
        window = trailing_window(series, need)
        if window is None:
            diagnostics[symbol] = AssetDiagnostics(eligible=False, strength=0.0, vol_annual=None)
            continue
        s = trend_strength(window, config.lookbacks_days)
        strengths[symbol] = max(0.0, s) if config.long_only else s
        windows[symbol] = window

    weights, port_vol, scale, vols = risk_weights(strengths, windows, config.risk_budget)
    for symbol in strengths:
        diagnostics[symbol] = AssetDiagnostics(
            eligible=True, strength=strengths[symbol], vol_annual=vols.get(symbol)
        )
    full = {s: round(weights.get(s, 0.0), 10) for s in sorted(closes)}
    return WeightDecision(
        weights=full,
        assets=dict(sorted(diagnostics.items())),
        ex_ante_vol_annual_uncapped=port_vol,
        scale=scale,
        gross=math.fsum(abs(w) for w in full.values()),
    )


def apply_rebalance_band(
    current: Mapping[str, float], target: Mapping[str, float], band: float
) -> dict[str, float]:
    """No-trade band to cut turnover: keep the current weight unless the target
    differs by at least ``band``. Exits (target exactly 0) always execute -
    a dead trend is never held because the leftover position is small."""
    out = {}
    for symbol in sorted(set(current) | set(target)):
        cur = current.get(symbol, 0.0)
        tgt = target.get(symbol, 0.0)
        out[symbol] = tgt if (tgt == 0.0 or abs(tgt - cur) >= band) else cur
    return out
