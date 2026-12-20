"""Portfolio paper cycle: shared signal, idempotence, overlay, fail-closed state."""
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from quant_platform.data.binance_client import KlineBar
from quant_platform.execution.session import ExecutionAudit
from quant_platform.portfolio.paper import (
    PortfolioCycleError,
    PortfolioStateStore,
    load_portfolio_candidate,
    run_portfolio_cycle,
)
from quant_platform.portfolio.tsmom import target_weights

REPO = Path(__file__).resolve().parents[2]
D0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
DAY = timedelta(days=1)


def candidate(tmp_path, **risk):
    data = {
        "id": "paper-test",
        "version": "0.1.0",
        "description": "test sleeve",
        "sleeve": "tsmom",
        "universe": ["AAAUSDT", "BBBUSDT"],
        "config": {"lookbacks_days": [5, 10], "vol_window_days": 20, "target_vol_annual": 0.5,
                   "max_weight_per_asset": 0.6, "rebalance_band": 0.0},
        "risk": {"drawdown_derisk_pct": 15, "drawdown_halt_pct": 30,
                 "min_trade_notional": 1, **risk},
        "costs": "kraken-spot-taker",
        "tracking": {"prediction": "x" * 50, "registered_by": "pytest",
                     "registered_date": "2026-01-01"},
    }
    path = tmp_path / "cand.json"
    path.write_text(json.dumps(data))
    return path


class FakeClient:
    """Daily bars per symbol; the LAST close of each list is the forming bar."""

    def __init__(self, closes: dict[str, list[float]]):
        self.closes = closes

    def klines(self, symbol, interval, limit=500, include_unclosed=False, now=None):
        assert interval == "1d"
        series = self.closes[symbol]
        bars = []
        for i, c in enumerate(series):
            prev = series[i - 1] if i else c
            bars.append(KlineBar(
                open_time=D0 + DAY * i, close_time=D0 + DAY * (i + 1) - timedelta(milliseconds=1),
                open=prev, high=max(prev, c) * 1.01, low=min(prev, c) * 0.99, close=c, volume=1.0,
            ))
        return bars[-limit:]


def wiggle_trend(n, growth, start=100.0):
    return [start * growth**i * (1 + 0.01 * (-1) ** i) for i in range(n)]


def now_for(n):  # shortly after the close of bar n-2 (bar n-1 is forming)
    return D0 + DAY * (n - 1) + timedelta(minutes=5)


def run(tmp_path, client, n, cand=None):
    return run_portfolio_cycle(
        cand or candidate(tmp_path), tmp_path / "state.json", tmp_path / "audit.jsonl",
        client, starting_cash=10_000.0, now=now_for(n),
    )


def test_repo_candidate_loads():
    c = load_portfolio_candidate(REPO / "config/portfolio-candidates/tsmom-majors-tracker.json")
    assert c.tier == "candidate"
    assert c.config.long_only is True


def test_rejects_shorting_and_unknown_costs(tmp_path):
    path = candidate(tmp_path)
    data = json.loads(path.read_text())
    data["config"]["long_only"] = False
    path.write_text(json.dumps(data))
    with pytest.raises(PortfolioCycleError, match="long_only"):
        load_portfolio_candidate(path)
    data["config"]["long_only"] = True
    data["costs"] = "free-lunch"
    path.write_text(json.dumps(data))
    with pytest.raises(PortfolioCycleError, match="cost preset"):
        load_portfolio_candidate(path)


def test_rebalances_to_the_shared_signal_on_closed_bars(tmp_path):
    n = 40
    closes = {"AAAUSDT": wiggle_trend(n, 1.01), "BBBUSDT": wiggle_trend(n, 0.99)}
    report = run(tmp_path, FakeClient(closes), n)
    assert report.action == "rebalanced"
    # the cycle's targets equal the shared function on CLOSED bars only
    cand = load_portfolio_candidate(tmp_path / "cand.json")
    closed = {s: c[:-1] for s, c in closes.items()}
    expected = target_weights(closed, cand.config).weights
    assert report.target_weights == pytest.approx(expected, abs=1e-6)
    assert report.target_weights["BBBUSDT"] == 0.0
    assert report.weights_after["AAAUSDT"] == pytest.approx(expected["AAAUSDT"], rel=0.02)
    records = ExecutionAudit(tmp_path / "audit.jsonl").records()
    assert len(records) == 1 and records[0].tier == "candidate" and records[0].approved


def test_second_run_on_same_bar_only_marks(tmp_path):
    n = 40
    client = FakeClient({"AAAUSDT": wiggle_trend(n, 1.01), "BBBUSDT": wiggle_trend(n, 1.01)})
    run(tmp_path, client, n)
    again = run(tmp_path, client, n)
    assert again.action == "marked" and again.orders == 0
    assert len(ExecutionAudit(tmp_path / "audit.jsonl").records()) == 2  # two buys, once


def test_exit_sells_everything_when_trend_dies(tmp_path):
    n = 40
    up = wiggle_trend(n, 1.01)
    client = FakeClient({"AAAUSDT": up, "BBBUSDT": wiggle_trend(n, 0.99)})
    run(tmp_path, client, n)
    crash = up + [up[-1] * 0.97**i for i in range(1, 15)]
    client.closes = {"AAAUSDT": crash, "BBBUSDT": wiggle_trend(len(crash), 0.99)}
    report = run(tmp_path, client, len(crash))
    assert report.target_weights["AAAUSDT"] == 0.0
    state = PortfolioStateStore(tmp_path / "state.json").load()
    assert state.units == {}


def test_drawdown_halt_goes_flat_and_latches(tmp_path):
    n = 40
    up = wiggle_trend(n, 1.01)
    client = FakeClient({"AAAUSDT": up, "BBBUSDT": up})
    run(tmp_path, client, n)
    store = PortfolioStateStore(tmp_path / "state.json")
    state = store.load()
    store.save(state.model_copy(update={"peak_equity": state.peak_equity * 2}))  # -50% dd
    longer = {s: wiggle_trend(n + 1, 1.01) for s in client.closes}
    client.closes = longer
    report = run(tmp_path, client, n + 1)
    assert report.action == "halted"
    assert store.load().halted and store.load().units == {}
    client.closes = {s: wiggle_trend(n + 2, 1.01) for s in longer}
    assert run(tmp_path, client, n + 2).action == "halted"


def test_stale_feed_freezes_without_trading(tmp_path):
    n = 40
    client = FakeClient({"AAAUSDT": wiggle_trend(n, 1.01), "BBBUSDT": wiggle_trend(n - 3, 1.01)})
    report = run(tmp_path, client, n)
    assert report.action == "frozen"
    assert ExecutionAudit(tmp_path / "audit.jsonl").records() == []


def test_corrupt_state_is_refused_not_reset(tmp_path):
    (tmp_path / "state.json").write_text("{broken")
    n = 40
    client = FakeClient({"AAAUSDT": wiggle_trend(n, 1.01), "BBBUSDT": wiggle_trend(n, 1.01)})
    with pytest.raises(PortfolioCycleError, match="Refusing to reset"):
        run(tmp_path, client, n)


def test_never_leverages_or_shorts(tmp_path):
    n = 60
    closes = {"AAAUSDT": wiggle_trend(n, 1.02), "BBBUSDT": wiggle_trend(n, 1.02)}
    path = candidate(tmp_path)
    data = json.loads(path.read_text())
    data["config"]["target_vol_annual"] = 1.0
    data["config"]["max_weight_per_asset"] = 1.0
    path.write_text(json.dumps(data))
    report = run(tmp_path, FakeClient(closes), n, cand=path)
    state = PortfolioStateStore(tmp_path / "state.json").load()
    assert state.cash >= 0
    assert all(q > 0 for q in state.units.values())
    assert math.fsum(report.weights_after.values()) <= 1.0 + 1e-9


def test_replay_reproduces_backtest_when_overlay_is_inert(tmp_path):
    from quant_platform.portfolio.replay import ReplayError, replay
    from quant_platform.portfolio.research_execution import build_ohlc_panel

    n = 120
    a = [100 * 1.004**i * (1 + 0.03 * math.sin(i / 3)) for i in range(n)]
    b = [80 * 0.998**i * (1 + 0.02 * math.cos(i / 4)) for i in range(n)]
    rows = {}
    for sym, closes in (("AAAUSDT", a), ("BBBUSDT", b)):
        rows[sym] = []
        for i in range(n):
            o = closes[i - 1] if i else closes[0]
            rows[sym].append(((D0 + DAY * i).strftime("%Y-%m-%d"), o,
                              max(o, closes[i]) * 1.002, min(o, closes[i]) * 0.998, closes[i]))
    path = candidate(tmp_path, drawdown_derisk_pct=50, drawdown_halt_pct=80, min_trade_notional=0)
    start = (D0 + DAY * 40).strftime("%Y-%m-%d")
    result = replay(path, build_ohlc_panel(rows), rows, start, tmp_path / "replay")
    s = result.summary()
    assert s["orders"] > 0
    assert s["correlation"] > 0.9999
    # residual: the paper exchange slips the fill PRICE (cost N*s/(1+s)) where the
    # backtest charges N*s on notional, and weights drift between whole units
    assert s["replay_total_return"] == pytest.approx(s["backtest_total_return"], abs=5e-4)
    with pytest.raises(ReplayError, match="fresh state"):
        replay(path, build_ohlc_panel(rows), rows, start, tmp_path / "replay")


def maker_candidate(tmp_path, **risk):
    path = candidate(tmp_path, **risk)
    data = json.loads(path.read_text())
    data["execution"] = {"mode": "maker-first", "maker_costs": "kraken-spot-maker"}
    path.write_text(json.dumps(data))
    return path


def test_maker_first_posts_then_settles_at_the_limit(tmp_path):
    n = 40
    up = wiggle_trend(n + 1, 1.01)
    client = FakeClient({"AAAUSDT": up[:n], "BBBUSDT": wiggle_trend(n, 0.99)})
    path = maker_candidate(tmp_path)
    first = run(tmp_path, client, n, cand=path)
    assert first.action == "orders-posted" and first.orders == 1
    store = PortfolioStateStore(tmp_path / "state.json")
    pending = store.load().pending
    assert len(pending) == 1 and store.load().units == {}
    # rerun on the same bar: the limit is still resting, nothing settles
    assert run(tmp_path, client, n, cand=path).action == "marked"
    assert len(store.load().pending) == 1
    # next day: FakeClient bars trade 1% through every open -> maker fill at the limit
    client.closes = {"AAAUSDT": up, "BBBUSDT": wiggle_trend(n + 1, 0.99)}
    second = run(tmp_path, client, n + 1, cand=path)
    assert second.settled == 1 and second.maker_fills == 1
    fill = ExecutionAudit(tmp_path / "audit.jsonl").records()[0].fill
    assert fill["fill_price"] == pytest.approx(pending[0].limit_price * (1 + 0.0005))


def test_maker_first_missed_limit_falls_back_to_taker_at_close(tmp_path):
    n = 40
    up = wiggle_trend(n + 1, 1.01)
    client = FakeClient({"AAAUSDT": up[:n], "BBBUSDT": wiggle_trend(n, 0.99)})
    path = maker_candidate(tmp_path)
    run(tmp_path, client, n, cand=path)
    limit = PortfolioStateStore(tmp_path / "state.json").load().pending[0].limit_price

    class RunAway(FakeClient):
        def klines(self, *a, **k):
            bars = super().klines(*a, **k)
            out = []
            for b in bars:
                if b.open_time == D0 + DAY * (n - 1):  # the resting day never dips
                    b = b.model_copy(update={"low": limit * 0.9999, "high": b.close * 1.05,
                                             "close": limit * 1.03})
                out.append(b)
            return out

    runaway = RunAway({"AAAUSDT": up, "BBBUSDT": wiggle_trend(n + 1, 0.99)})
    report = run(tmp_path, runaway, n + 1, cand=path)
    assert report.settled == 1 and report.maker_fills == 0
    rec = ExecutionAudit(tmp_path / "audit.jsonl").records()[0]
    assert rec.fill["fill_price"] == pytest.approx(limit * 1.03 * (1 + 0.0005))
    assert rec.fill["fee"] == pytest.approx(rec.fill["requested_notional"] * 0.004, rel=1e-6)


def test_maker_first_halt_never_waits(tmp_path):
    n = 40
    up = wiggle_trend(n, 1.01)
    client = FakeClient({"AAAUSDT": up, "BBBUSDT": up})
    taker_path = candidate(tmp_path)
    run(tmp_path, client, n, cand=taker_path)  # build a position with immediate fills
    store = PortfolioStateStore(tmp_path / "state.json")
    state = store.load()
    store.save(state.model_copy(update={"peak_equity": state.peak_equity * 2}))
    path = maker_candidate(tmp_path)
    client.closes = {s: wiggle_trend(n + 1, 1.01) for s in client.closes}
    report = run(tmp_path, client, n + 1, cand=path)
    assert report.action == "halted"
    assert store.load().units == {} and store.load().pending == ()


def test_replay_reproduces_maker_first_backtest(tmp_path):
    from quant_platform.portfolio.replay import replay
    from quant_platform.portfolio.research_execution import build_ohlc_panel

    n = 160
    a = [100 * 1.004**i * (1 + 0.03 * math.sin(i / 3)) for i in range(n)]
    b = [80 * 0.999**i * (1 + 0.02 * math.cos(i / 4)) for i in range(n)]
    rows = {}
    for k, (sym, closes) in enumerate((("AAAUSDT", a), ("BBBUSDT", b))):
        rows[sym] = []
        for i in range(n):
            o = closes[i - 1] if i else closes[0]
            dip = 0.999 if (i + k) % 3 else 0.9999  # every third day the limit is missed
            rows[sym].append(((D0 + DAY * i).strftime("%Y-%m-%d"), o,
                              max(o, closes[i]) * 1.001, min(o * dip, closes[i]), closes[i]))
    path = maker_candidate(tmp_path, drawdown_derisk_pct=50, drawdown_halt_pct=80,
                           min_trade_notional=0)
    start = (D0 + DAY * 40).strftime("%Y-%m-%d")
    result = replay(path, build_ohlc_panel(rows), rows, start, tmp_path / "replay")
    s = result.summary()
    assert sum(r.maker_fills for r in result.reports) > 0
    assert sum(r.settled - r.maker_fills for r in result.reports) > 0
    assert s["correlation"] > 0.999
    assert s["replay_total_return"] == pytest.approx(s["backtest_total_return"], abs=2e-3)


def test_rejects_non_positive_or_non_finite_starting_cash(tmp_path):
    """Regression: --starting-cash 0 / -5 / nan used to crash with a traceback."""
    n = 40
    client = FakeClient({"AAAUSDT": wiggle_trend(n, 1.01), "BBBUSDT": wiggle_trend(n, 1.01)})
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(PortfolioCycleError, match="starting cash"):
            run_portfolio_cycle(candidate(tmp_path), tmp_path / "s.json", tmp_path / "a.jsonl",
                                client, starting_cash=bad, now=now_for(n))
    assert not (tmp_path / "s.json").exists()


def test_concurrent_run_is_refused_by_the_state_lock(tmp_path):
    """Regression: two simultaneous runs both decided and one state update was lost."""
    from quant_platform.execution.cyclelock import CycleLockBusy, cycle_lock

    n = 40
    client = FakeClient({"AAAUSDT": wiggle_trend(n, 1.01), "BBBUSDT": wiggle_trend(n, 1.01)})
    with cycle_lock(tmp_path / "state.json"), pytest.raises(CycleLockBusy):
        run(tmp_path, client, n)
    assert not (tmp_path / "state.json").exists()
    assert run(tmp_path, client, n).action in {"rebalanced", "no-trades"}  # lock released


def test_no_trades_is_reported_as_such(tmp_path):
    """Regression: an all-cash decision with zero orders was labelled 'orders-posted'."""
    n = 40
    client = FakeClient({"AAAUSDT": wiggle_trend(n, 0.99), "BBBUSDT": wiggle_trend(n, 0.99)})
    report = run(tmp_path, client, n, cand=maker_candidate(tmp_path))
    assert report.orders == 0 and report.action == "no-trades"
    assert "orders 0" in report.summary_line()


def test_replay_rejects_impossible_start_date(tmp_path):
    """Regression: --start 2025-13-45 was accepted and silently replayed."""
    from quant_platform.portfolio.replay import ReplayError, replay

    with pytest.raises(ReplayError, match="real date"):
        replay(candidate(tmp_path), None, {}, "2025-13-45", tmp_path / "r")
