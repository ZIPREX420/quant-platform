"""Daily portfolio backtester for weight-based sleeves (research tooling).

Execution model (same no-look-ahead discipline as validation.backtest):
- the weight function sees closes up to and including bar t (closed bars);
- the resulting trades fill at bar t+1's OPEN, with fee + slippage charged on
  traded notional (|delta weight| x equity);
- the book then earns open(t+1) -> open(t+2) returns; between rebalances the
  weights drift with prices (no free implicit rebalancing);
- cash earns zero (conservative; no stablecoin yield assumed).

Each period's return is attributed to its start date (the fill open). Never
imported by an execution path.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from quant_platform.portfolio.costs import COST_PRESETS, CostModel
from quant_platform.portfolio.tsmom import TsmomConfig, apply_rebalance_band, target_weights

__all__ = [
    "COST_PRESETS", "CostModel", "ExecutionStats", "MakerFirstExecution", "MarketWindow", "Panel", "PortfolioBacktest",
    "PortfolioBacktestError", "run_market_backtest", "run_tsmom_backtest",
    "run_weights_backtest", "summarize",
]

WeightFn = Callable[[Mapping[str, Sequence[float | None]]], Mapping[str, float]]


class PortfolioBacktestError(ValueError):
    """The panel or weights cannot be backtested honestly. The message says why."""


@dataclass(frozen=True)
class Panel:
    """Aligned daily OHLC panel. None = asset not yet listed on that date.

    Contract: once an asset has a value it has one on every later date
    (no gaps) - validated on construction, because a silent gap would let a
    weight sit on an asset whose fill price does not exist.
    """

    dates: tuple[str, ...]
    opens: Mapping[str, tuple[float | None, ...]]
    closes: Mapping[str, tuple[float | None, ...]]
    volumes: Mapping[str, tuple[float | None, ...]] | None = None
    highs: Mapping[str, tuple[float | None, ...]] | None = None
    lows: Mapping[str, tuple[float | None, ...]] | None = None

    def __post_init__(self) -> None:
        n = len(self.dates)
        if n < 3:
            raise PortfolioBacktestError("panel needs at least 3 dates")
        if list(self.dates) != sorted(set(self.dates)):
            raise PortfolioBacktestError("panel dates must be strictly ascending")
        if set(self.opens) != set(self.closes) or not self.closes:
            raise PortfolioBacktestError("opens and closes must cover the same symbols")
        for symbol in self.closes:
            for label, series in (("open", self.opens[symbol]), ("close", self.closes[symbol])):
                if len(series) != n:
                    raise PortfolioBacktestError(f"{symbol} {label} series length != dates")
                listed = False
                for value in series:
                    if value is None:
                        if listed:
                            raise PortfolioBacktestError(f"{symbol}: gap in {label} series")
                    elif not value > 0:
                        raise PortfolioBacktestError(f"{symbol}: non-positive {label}")
                    else:
                        listed = True

        if self.volumes is not None:
            if set(self.volumes) != set(self.closes):
                raise PortfolioBacktestError("volumes must cover the same symbols")
            for symbol, series in self.volumes.items():
                if len(series) != n:
                    raise PortfolioBacktestError(f"{symbol} volume series length != dates")
                for v, c in zip(series, self.closes[symbol], strict=True):
                    if (v is None) != (c is None) or (v is not None and v < 0):
                        raise PortfolioBacktestError(f"{symbol}: volume misaligned or negative")

        if (self.highs is None) != (self.lows is None):
            raise PortfolioBacktestError("highs and lows must be given together")
        if self.highs is not None and self.lows is not None:
            for symbol in self.closes:
                for i, (h, lo, o, c) in enumerate(zip(self.highs[symbol], self.lows[symbol],
                                                      self.opens[symbol], self.closes[symbol],
                                                      strict=True)):
                    if c is None:
                        if h is not None or lo is not None:
                            raise PortfolioBacktestError(f"{symbol}: high/low before listing")
                        continue
                    if h is None or lo is None or not lo <= min(o, c) <= max(o, c) <= h:
                        raise PortfolioBacktestError(
                            f"{symbol}: inconsistent OHLC at {self.dates[i]}"
                        )

    @property
    def symbols(self) -> list[str]:
        return sorted(self.closes)


@dataclass(frozen=True)
class PortfolioBacktest:
    dates: tuple[str, ...]  # period start (fill open) dates
    returns: tuple[float, ...]  # net per-period returns
    gross_returns: tuple[float, ...]
    turnover: tuple[float, ...]  # sum |delta w| traded at each period start
    gross_exposure: tuple[float, ...]
    cost_model: str
    periods_per_year: float

    def metrics(self) -> dict[str, float]:
        return summarize(self.returns, self.periods_per_year, self.turnover, self.gross_returns,
                         self.gross_exposure)


def summarize(
    returns: Sequence[float],
    periods_per_year: float,
    turnover: Sequence[float] | None = None,
    gross_returns: Sequence[float] | None = None,
    gross_exposure: Sequence[float] | None = None,
) -> dict[str, float]:
    n = len(returns)
    if n < 2:
        raise PortfolioBacktestError("need at least 2 returns to summarize")
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in returns:
        equity *= 1.0 + r
        peak = max(peak, equity)
        max_dd = min(max_dd, equity / peak - 1.0)
    years = n / periods_per_year
    mean = math.fsum(returns) / n
    sd = math.sqrt(math.fsum((r - mean) ** 2 for r in returns) / (n - 1))
    out = {
        "periods": float(n),
        "years": years,
        "total_return": equity - 1.0,
        "cagr": equity ** (1.0 / years) - 1.0 if equity > 0 else -1.0,
        "vol_annual": sd * math.sqrt(periods_per_year),
        "sharpe_annual": (mean / sd * math.sqrt(periods_per_year)) if sd > 0 else 0.0,
        "max_drawdown": max_dd,
    }
    out["calmar"] = out["cagr"] / abs(max_dd) if max_dd < 0 else 0.0
    if turnover is not None:
        out["turnover_annual"] = math.fsum(turnover) / years
    if gross_returns is not None:
        out["cost_drag_annual"] = (math.fsum(gross_returns) - math.fsum(returns)) / years
    if gross_exposure is not None:
        out["avg_gross_exposure"] = math.fsum(gross_exposure) / n
    return out


@dataclass(frozen=True)
class MarketWindow:
    """Everything a weight function may read at one decision: closed bars only.

    ``closes``/``volumes``: trailing bars ending at the decision bar (None =
    not yet listed). ``funding``: per symbol, the (timestamp, rate) events
    already known at the decision bar's close - an event stamped T is known
    once the bar opening at T has closed (the M10 merge_funding convention).
    ``decision_bar``: timestamp of the bar whose close triggers the decision.
    """

    decision_bar: str
    closes: Mapping[str, Sequence[float | None]]
    volumes: Mapping[str, Sequence[float | None]]
    funding: Mapping[str, Sequence[tuple[str, float]]]


MarketWeightFn = Callable[[MarketWindow], Mapping[str, float]]


@dataclass(frozen=True)
class MakerFirstExecution:
    """Pre-registered E1 rule (config/research/execution-maker-first-study-v1.json).

    Each weight change is posted as a post-only limit at the fill bar's open.
    It fills there (maker costs) iff the bar trades THROUGH the limit by
    ``trade_through``: low <= open*(1-tt) for buys, high >= open*(1+tt) for
    sells. Otherwise it is sent as a market order at the bar's close (taker
    costs) and the changed weight earns from the close, not the open - so
    missed fills pay for chasing price (adverse selection is not free).
    """

    maker: CostModel
    taker: CostModel
    trade_through: float = 0.0005


@dataclass
class ExecutionStats:
    orders: int = 0
    maker_fills: int = 0

    @property
    def fill_rate(self) -> float:
        return self.maker_fills / self.orders if self.orders else 0.0


def _simulate(
    panel: Panel,
    decide: Callable[[int], Mapping[str, float] | None],
    costs: CostModel,
    rebalance_band: float,
    periods_per_year: float,
    start_date: str | None,
    execution: MakerFirstExecution | None = None,
    stats: ExecutionStats | None = None,
) -> PortfolioBacktest:
    """The one simulation loop. ``decide(t)`` sees data up to close t and
    returns target weights, or None to hold (no trade; weights keep drifting).

    ``execution``: None = every trade fills at the fill bar's open at
    ``costs`` (the default convention); a MakerFirstExecution applies E1 and
    needs a panel with highs/lows. Per-asset value change uses the additive
    approximation w_old*(close/open-1) + w_new*(next_open/close-1) for a
    fallback fill (second-order compounding term ignored)."""
    if execution is not None and (panel.highs is None or panel.lows is None):
        raise PortfolioBacktestError("maker-first execution needs a panel with highs/lows")
    symbols = panel.symbols
    n = len(panel.dates)
    weights: dict[str, float] = dict.fromkeys(symbols, 0.0)
    out_dates: list[str] = []
    net: list[float] = []
    gross: list[float] = []
    turnover: list[float] = []
    exposure: list[float] = []
    for t in range(n - 2):  # decide at close t, fill open t+1, earn to open t+2
        fill = t + 1
        if start_date is not None and panel.dates[fill] < start_date:
            continue
        decided = decide(t)
        if decided is None:
            target = dict(weights)
        else:
            target = dict(decided)
            if set(target) - set(symbols):
                raise PortfolioBacktestError(
                    f"weights for unknown symbols {set(target) - set(symbols)}"
                )
            target = apply_rebalance_band(weights, target, rebalance_band)
        traded = 0.0
        cost = 0.0
        contrib: dict[str, float] = {}
        for s in symbols:
            w_old, w_new = weights[s], target.get(s, 0.0)
            delta = w_new - w_old
            traded += abs(delta)
            if w_new == 0.0 and w_old == 0.0:
                contrib[s] = 0.0
                continue
            o0, o1 = panel.opens[s][fill], panel.opens[s][fill + 1]
            if o0 is None or o1 is None:
                raise PortfolioBacktestError(
                    f"{s}: weight {w_new} on {panel.dates[fill]} but no fill price"
                )
            if delta == 0.0 or execution is None:
                contrib[s] = w_new * (o1 / o0 - 1.0)
                cost += abs(delta) * costs.per_side
                continue
            tt = execution.trade_through
            filled = (panel.lows[s][fill] <= o0 * (1.0 - tt) if delta > 0  # type: ignore[index]
                      else panel.highs[s][fill] >= o0 * (1.0 + tt))  # type: ignore[index]
            if stats is not None:
                stats.orders += 1
                stats.maker_fills += int(filled)
            if filled:
                contrib[s] = w_new * (o1 / o0 - 1.0)
                cost += abs(delta) * execution.maker.per_side
            else:
                c = panel.closes[s][fill]
                contrib[s] = w_old * (c / o0 - 1.0) + w_new * (o1 / c - 1.0)  # type: ignore[operator]
                cost += abs(delta) * execution.taker.per_side
        period_ret = math.fsum(contrib.values())
        growth = 1.0 + period_ret
        net.append((1.0 - cost) * growth - 1.0)
        gross.append(period_ret)
        turnover.append(traded)
        exposure.append(math.fsum(abs(target.get(s, 0.0)) for s in symbols))
        out_dates.append(panel.dates[fill])
        if growth <= 0:
            raise PortfolioBacktestError(f"book wiped out on {panel.dates[fill]}")
        # drift: weights move with each asset's period return
        weights = {
            s: (0.0 if target.get(s, 0.0) == 0.0 else (target[s] + contrib[s]) / growth)
            for s in symbols
        }
    if len(net) < 2:
        raise PortfolioBacktestError("fewer than 2 periods after start_date")
    return PortfolioBacktest(
        dates=tuple(out_dates),
        returns=tuple(net),
        gross_returns=tuple(gross),
        turnover=tuple(turnover),
        gross_exposure=tuple(exposure),
        cost_model=costs.name if execution is None else (
            f"maker-first({execution.maker.name}->{execution.taker.name})"),
        periods_per_year=periods_per_year,
    )


def run_weights_backtest(
    panel: Panel,
    weight_fn: WeightFn,
    costs: CostModel,
    history_window: int,
    rebalance_band: float = 0.0,
    periods_per_year: float = 365.0,
    start_date: str | None = None,
    execution: MakerFirstExecution | None = None,
    stats: ExecutionStats | None = None,
) -> PortfolioBacktest:
    """Backtest a closes-only weight function, deciding at every bar.

    ``history_window``: trailing closes handed to ``weight_fn`` each bar (the
    function must not need more). ``start_date``: first period start to
    record; earlier bars still serve as history (warmup), never as results.
    """
    symbols = panel.symbols

    def decide(t: int) -> Mapping[str, float]:
        lo = max(0, t + 1 - history_window)
        return weight_fn({s: panel.closes[s][lo : t + 1] for s in symbols})

    return _simulate(panel, decide, costs, rebalance_band, periods_per_year, start_date,
                     execution, stats)


def run_market_backtest(
    panel: Panel,
    weight_fn: MarketWeightFn,
    costs: CostModel,
    history_window: int,
    funding: Mapping[str, Sequence[tuple[str, float]]] | None = None,
    funding_window: int = 0,
    decide_at: Callable[[str], bool] | None = None,
    rebalance_band: float = 0.0,
    periods_per_year: float = 365.0,
    start_date: str | None = None,
) -> PortfolioBacktest:
    """Backtest a MarketWindow weight function (closes, volumes, funding).

    ``decide_at(bar_timestamp)``: decide only at bars where it is True (None =
    every bar); between decisions the book drifts untraded. ``funding_window``:
    most recent known events passed per symbol (0 = none).
    """
    import bisect

    if panel.volumes is None:
        raise PortfolioBacktestError("run_market_backtest needs a panel with volumes")
    symbols = panel.symbols
    events = {s: list((funding or {}).get(s, ())) for s in symbols}
    for s, ev in events.items():
        if [e[0] for e in ev] != sorted(e[0] for e in ev):
            raise PortfolioBacktestError(f"{s}: funding events not time-ascending")
    stamps = {s: [e[0] for e in ev] for s, ev in events.items()}

    def decide(t: int) -> Mapping[str, float] | None:
        bar = panel.dates[t]
        if decide_at is not None and not decide_at(bar):
            return None
        lo = max(0, t + 1 - history_window)
        known = {}
        for s in symbols:
            k = bisect.bisect_right(stamps[s], bar)  # events stamped <= bar open
            known[s] = tuple(events[s][max(0, k - funding_window):k]) if funding_window else ()
        return weight_fn(MarketWindow(
            decision_bar=bar,
            closes={s: panel.closes[s][lo : t + 1] for s in symbols},
            volumes={s: panel.volumes[s][lo : t + 1] for s in symbols},  # type: ignore[index]
            funding=known,
        ))

    return _simulate(panel, decide, costs, rebalance_band, periods_per_year, start_date)


def run_tsmom_backtest(
    panel: Panel,
    config: TsmomConfig,
    costs: CostModel,
    start_date: str | None = None,
    execution: MakerFirstExecution | None = None,
    stats: ExecutionStats | None = None,
) -> PortfolioBacktest:
    """Backtest the TSMOM sleeve with its own rebalance band and calendar."""
    return run_weights_backtest(
        panel,
        lambda window: target_weights(window, config).weights,
        costs,
        history_window=config.history_required,
        rebalance_band=config.rebalance_band,
        periods_per_year=config.periods_per_year,
        start_date=start_date,
        execution=execution,
        stats=stats,
    )
