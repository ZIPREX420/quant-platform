"""Historical replay of the portfolio paper cycle (research tooling).

Runs the REAL ``run_portfolio_cycle`` - same candidate loader, state store,
risk overlay, paper exchange and audit - once per historical day, against a
client that serves exactly what the live venue would have served at that
moment: closed daily bars up to yesterday, plus today's just-opened forming
bar (whose close, five minutes after the open, is the open price).

Purpose: prove in minutes, not months, that the live code path makes the
decisions the research backtest says it makes. The two are compared day by
day; the residual must be explained by the paper path's extra rules
(drawdown overlay, minimum trade size, cash-limited buys), never by a
semantic difference in the signal. It is NOT new statistical evidence: the
data are the same history the study already used.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from quant_platform.data.binance_client import KlineBar
from quant_platform.portfolio.backtest import (
    MakerFirstExecution,
    Panel,
    run_tsmom_backtest,
    summarize,
)
from quant_platform.portfolio.costs import COST_PRESETS
from quant_platform.portfolio.paper import (
    PortfolioCycleReport,
    load_portfolio_candidate,
    run_portfolio_cycle,
)

DAY = timedelta(days=1)
RUN_OFFSET = timedelta(minutes=5)  # the scheduled job runs 5 minutes after 00:00 UTC


class ReplayError(ValueError):
    """The replay cannot be run as requested. The message says why."""


OhlcRow = tuple[str, float, float, float, float]  # date, open, high, low, close


class HistoricalDailyClient:
    """Serves historical daily klines as the venue would have at ``now``."""

    def __init__(self, rows_by_symbol: Mapping[str, Sequence[OhlcRow]]):
        self._bars: dict[str, list[KlineBar]] = {}
        for symbol, rows in rows_by_symbol.items():
            bars = []
            for date, open_, high, low, close in rows:
                start = datetime.fromisoformat(date).replace(tzinfo=timezone.utc)
                bars.append(KlineBar(
                    open_time=start, close_time=start + DAY - timedelta(milliseconds=1),
                    open=open_, high=high, low=low, close=close, volume=0.0,
                ))
            self._bars[symbol] = bars

    def klines(self, symbol, interval, limit=500, include_unclosed=False, now=None):
        if interval != "1d" or now is None:
            raise ReplayError("replay serves 1d klines at an explicit `now` only")
        out = []
        for bar in self._bars[symbol]:
            if bar.close_time <= now:
                out.append(bar)
            elif bar.open_time <= now:
                # forming bar minutes after the open: its close IS the open price
                out.append(bar.model_copy(update={
                    "high": bar.open, "low": bar.open, "close": bar.open,
                }))
                break
            else:
                break
        if not include_unclosed:
            out = [b for b in out if b.close_time <= now]
        return out[-limit:]


@dataclass(frozen=True)
class ReplayResult:
    reports: tuple[PortfolioCycleReport, ...]
    replay_returns: tuple[float, ...]  # day-over-day equity returns of the paper path
    backtest_returns: tuple[float, ...]  # research backtest, same days, same costs
    dates: tuple[str, ...]

    def summary(self) -> dict[str, float]:
        rep = summarize(self.replay_returns, 365.0)
        bt = summarize(self.backtest_returns, 365.0)
        diff = [a - b for a, b in zip(self.replay_returns, self.backtest_returns, strict=True)]
        mean = math.fsum(diff) / len(diff)
        te = math.sqrt(math.fsum((d - mean) ** 2 for d in diff) / (len(diff) - 1))
        return {
            "replay_total_return": rep["total_return"],
            "backtest_total_return": bt["total_return"],
            "replay_max_drawdown": rep["max_drawdown"],
            "backtest_max_drawdown": bt["max_drawdown"],
            "tracking_error_annual": te * math.sqrt(365.0),
            "correlation": _correlation(self.replay_returns, self.backtest_returns),
            "days": float(len(self.dates)),
            "orders": float(sum(r.orders for r in self.reports)),
            "frozen_days": float(sum(1 for r in self.reports if r.action == "frozen")),
        }


def _correlation(a: Sequence[float], b: Sequence[float]) -> float:
    ma, mb = math.fsum(a) / len(a), math.fsum(b) / len(b)
    cov = math.fsum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    va = math.fsum((x - ma) ** 2 for x in a)
    vb = math.fsum((y - mb) ** 2 for y in b)
    return cov / math.sqrt(va * vb) if va > 0 and vb > 0 else 0.0


def replay(
    candidate_path: Path | str,
    panel: Panel,
    rows_by_symbol: Mapping[str, Sequence[OhlcRow]],
    start: str,
    state_dir: Path | str,
    starting_cash: float = 10_000.0,
) -> ReplayResult:
    """Run the paper cycle once per day from ``start`` to the panel's end.

    ``state_dir`` must not already hold this candidate's state: a replay
    always starts from a fresh account so it is reproducible.
    """
    try:
        datetime.strptime(start, "%Y-%m-%d")
    except ValueError as exc:
        raise ReplayError(f"--start must be a real date as YYYY-MM-DD, got {start!r}") from exc
    candidate = load_portfolio_candidate(candidate_path)
    state_dir = Path(state_dir)
    state_path = state_dir / f"{candidate.id}-state.json"
    if state_path.exists():
        raise ReplayError(f"{state_path} exists - replay needs a fresh state directory")
    missing = sorted(s for s in candidate.universe if not rows_by_symbol.get(s))
    if missing:
        raise ReplayError(f"no cached history rows for {missing}")
    client = HistoricalDailyClient({s: rows_by_symbol[s] for s in candidate.universe})
    days = [d for d in panel.dates if d >= start]
    if len(days) < 3:
        raise ReplayError("fewer than 3 replay days")

    reports = []
    for day in days:
        now = datetime.fromisoformat(day).replace(tzinfo=timezone.utc) + RUN_OFFSET
        reports.append(run_portfolio_cycle(
            candidate_path, state_path, state_dir / "executions.jsonl", client,
            starting_cash=starting_cash, now=now,
        ))
    # Pre-trade equity at run k is marked at day k's open, after settling the
    # previous day's maker-first limits. pre(k+1)/pre(k) - 1 = day k's trade
    # costs plus open(k) -> open(k+1) drift: the backtest's period-k convention.
    equities = [r.equity_pre_trade for r in reports]
    replay_rets = [equities[i + 1] / equities[i] - 1.0 for i in range(len(equities) - 1)]

    sub = Panel(
        panel.dates, {s: panel.opens[s] for s in candidate.universe},
        {s: panel.closes[s] for s in candidate.universe},
        highs=({s: panel.highs[s] for s in candidate.universe} if panel.highs else None),
        lows=({s: panel.lows[s] for s in candidate.universe} if panel.lows else None),
    )
    execution = None
    if candidate.execution.mode == "maker-first":
        execution = MakerFirstExecution(
            maker=COST_PRESETS[candidate.execution.maker_costs],  # type: ignore[index]
            taker=COST_PRESETS[candidate.costs],
            trade_through=candidate.execution.trade_through_bp / 10_000.0,
        )
    bt = run_tsmom_backtest(sub, candidate.config, COST_PRESETS[candidate.costs],
                            start_date=start, execution=execution)
    bt_by_date = dict(zip(bt.dates, bt.returns, strict=True))
    period_dates = days[:-1]
    if any(d not in bt_by_date for d in period_dates):
        raise ReplayError("backtest does not cover every replay period")
    return ReplayResult(
        reports=tuple(reports),
        replay_returns=tuple(replay_rets),
        backtest_returns=tuple(bt_by_date[d] for d in period_dates),
        dates=tuple(period_dates),
    )
