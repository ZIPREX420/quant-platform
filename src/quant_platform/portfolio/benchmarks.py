"""Control arms for the portfolio sleeve (research tooling).

A trend sleeve is only interesting if it beats these over the same window,
after the same costs:

- ``buy_and_hold``: 100% in one asset from its first eligible day (raw beta);
- ``always_long_vol_target``: every eligible asset held long at strength 1,
  through the IDENTICAL risk machinery (``tsmom.risk_weights``). This isolates
  what the trend signal adds beyond volatility targeting and diversification,
  which the literature shows explains much of "trend" performance on its own.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from quant_platform.portfolio.tsmom import TsmomConfig, risk_weights, trailing_window


def buy_and_hold(symbol: str):
    def weight_fn(window: Mapping[str, Sequence[float | None]]) -> dict[str, float]:
        series = window[symbol]
        held = len(series) >= 1 and series[-1] is not None
        return {s: (1.0 if s == symbol and held else 0.0) for s in window}

    return weight_fn


def always_long_vol_target(config: TsmomConfig):
    need = config.history_required

    def weight_fn(window: Mapping[str, Sequence[float | None]]) -> dict[str, float]:
        windows = {}
        for s, series in window.items():
            w = trailing_window(series, need)
            if w is not None:
                windows[s] = w
        weights, _, _, _ = risk_weights(dict.fromkeys(windows, 1.0), windows, config.risk_budget)
        return {s: weights.get(s, 0.0) for s in window}

    return weight_fn
