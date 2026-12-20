"""Carry paper cycle: shared signal, funding accrual, P&L, freezes, halt, state safety."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from quant_platform.execution.session import ExecutionAudit
from quant_platform.portfolio.carry import NOTIONAL_FRACTION
from quant_platform.portfolio.carry_paper import (
    CarryStateStore,
    load_carry_candidate,
    run_carry_cycle,
)
from quant_platform.portfolio.paper import PortfolioCycleError

REPO = Path(__file__).resolve().parents[2]
T0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)


class FakeMarket:
    def __init__(self, hourly_rate=0.00003, spot=100.0, mark=100.0, hours=200, end=T0):
        self.rate = hourly_rate
        self.spot = {"AAAUSDT": spot, "BBBUSDT": spot}
        self.mark = {"AAAUSDT": mark, "BBBUSDT": mark}
        self.hours = hours
        self.end = end

    def funding(self, symbol):
        rate = self.rate(symbol) if callable(self.rate) else self.rate
        return [((self.end - HOUR * i).strftime("%Y-%m-%dT%H:%M"), rate)
                for i in range(self.hours, -1, -1)]

    def spot_price(self, symbol):
        return self.spot[symbol]

    def perp_mark(self, symbol):
        return self.mark[symbol]


def cand(tmp_path, **over):
    data = json.loads((REPO / "config/portfolio-candidates/carry-majors-paper.json").read_text())
    data["universe"] = ["AAAUSDT", "BBBUSDT"]
    data.update(over)
    path = tmp_path / "carry.json"
    path.write_text(json.dumps(data))
    return path


def run(tmp_path, market, now, path=None):
    return run_carry_cycle(path or cand(tmp_path), tmp_path / "state.json",
                           tmp_path / "audit.jsonl", market, starting_cash=10_000.0, now=now)


def test_repo_candidate_loads():
    c = load_carry_candidate(REPO / "config/portfolio-candidates/carry-majors-paper.json")
    assert c.sleeve == "carry" and c.entry_annual == 0.20 and c.tier == "candidate"


def test_opens_delta_neutral_pairs_above_entry(tmp_path):
    # 0.00003/h = 26.3%/yr >= 20% entry
    m = FakeMarket(hourly_rate=0.00003)
    report = run(tmp_path, m, T0 + timedelta(minutes=5))
    assert report.action == "decided" and report.opened == ["AAAUSDT", "BBBUSDT"]
    assert report.signals["AAAUSDT"] == pytest.approx(0.00003 * 8760)
    state = CarryStateStore(tmp_path / "state.json").load()
    pair = state.pairs["AAAUSDT"]
    assert pair.spot_units == pytest.approx(pair.perp_units)
    slot = 5_000.0
    assert pair.spot_units * 100 == pytest.approx(slot * NOTIONAL_FRACTION / 1.0005, rel=1e-6)
    assert len(ExecutionAudit(tmp_path / "audit.jsonl").records()) == 4


def test_stays_in_cash_below_entry(tmp_path):
    m = FakeMarket(hourly_rate=0.00001)  # 8.8%/yr
    report = run(tmp_path, m, T0 + timedelta(minutes=5))
    assert report.opened == [] and report.active == []


def test_accrues_funding_for_events_since_last_cycle(tmp_path):
    m = FakeMarket(hourly_rate=0.00003)
    run(tmp_path, m, T0 + timedelta(minutes=5))
    units = CarryStateStore(tmp_path / "state.json").load().pairs["AAAUSDT"].perp_units
    later = FakeMarket(hourly_rate=0.00003, end=T0 + 10 * HOUR)
    report = run(tmp_path, later, T0 + 10 * HOUR + timedelta(minutes=5))
    assert report.action == "marked"  # same UTC day: accrue + mark only
    assert report.funding_accrued == pytest.approx(2 * 10 * 0.00003 * units * 100, rel=1e-3)


def test_price_moves_cancel_between_legs(tmp_path):
    m = FakeMarket(hourly_rate=0.00003)
    run(tmp_path, m, T0 + timedelta(minutes=5))
    eq_open = CarryStateStore(tmp_path / "state.json").load()
    crash = FakeMarket(hourly_rate=0.00003, spot=60.0, mark=60.0)
    report = run(tmp_path, crash, T0 + timedelta(minutes=30))
    # a 40% crash moves equity only by costs/slippage, not by price
    assert report.equity == pytest.approx(eq_open.starting_cash, rel=0.01)


def test_closes_when_funding_turns_negative(tmp_path):
    run(tmp_path, FakeMarket(hourly_rate=0.00003), T0 + timedelta(minutes=5))
    next_day = T0 + timedelta(days=1)
    report = run(tmp_path, FakeMarket(hourly_rate=-0.00001, end=next_day),
                 next_day + timedelta(minutes=5))
    assert sorted(report.closed) == ["AAAUSDT", "BBBUSDT"]
    assert CarryStateStore(tmp_path / "state.json").load().pairs == {}


def test_stale_funding_and_wide_basis_freeze_openings(tmp_path):
    stale = FakeMarket(hourly_rate=0.00003, end=T0 - 5 * HOUR)
    report = run(tmp_path, stale, T0 + timedelta(minutes=5))
    assert set(report.frozen) == {"AAAUSDT", "BBBUSDT"} and report.opened == []
    wide = FakeMarket(hourly_rate=0.00003, spot=100.0, mark=103.0)
    (tmp_path / "b").mkdir()
    report = run(tmp_path / "b", wide, T0 + timedelta(minutes=5))
    assert "basis" in report.frozen["AAAUSDT"]


def test_drawdown_halt_closes_everything_and_latches(tmp_path):
    run(tmp_path, FakeMarket(hourly_rate=0.00003), T0 + timedelta(minutes=5))
    store = CarryStateStore(tmp_path / "state.json")
    store.save(store.load().model_copy(update={"peak_equity": 20_000.0}))
    report = run(tmp_path, FakeMarket(hourly_rate=0.00003), T0 + timedelta(minutes=10))
    assert report.action == "halted" and store.load().halted and store.load().pairs == {}
    next_day = T0 + timedelta(days=1)
    again = run(tmp_path, FakeMarket(hourly_rate=0.00003, end=next_day), next_day)
    assert again.action == "halted" and again.opened == []


def test_corrupt_state_is_refused(tmp_path):
    (tmp_path / "state.json").write_text("{nope")
    with pytest.raises(PortfolioCycleError, match="Refusing to reset"):
        run(tmp_path, FakeMarket(), T0)


def test_kraken_spot_ticker_parsing():
    from quant_platform.data.kraken_spot import KrakenSpotError, parse_ticker_payload

    ok = {"error": [], "result": {"XXBTZUSD": {"c": ["46564.1", "0.1"]}}}
    assert parse_ticker_payload(ok) == 46564.1
    with pytest.raises(KrakenSpotError):
        parse_ticker_payload({"error": ["EQuery:Unknown asset pair"]})
    with pytest.raises(KrakenSpotError):
        parse_ticker_payload({"error": [], "result": {"A": {}, "B": {}}})


def test_kraken_futures_tickers_parsing():
    from quant_platform.data.kraken_futures import KrakenFuturesError, parse_tickers_payload

    payload = {"result": "success", "tickers": [
        {"symbol": "PF_XBTUSD", "markPrice": 46564.05}, {"symbol": "IN_X", "last": 1}]}
    assert parse_tickers_payload(payload) == {"PF_XBTUSD": 46564.05}
    with pytest.raises(KrakenFuturesError):
        parse_tickers_payload({"result": "error"})


def test_marked_run_says_why_signals_are_absent(tmp_path):
    """Regression: the second run of the day printed an empty 'funding/yr' field."""
    run(tmp_path, FakeMarket(hourly_rate=0.00001), T0 + timedelta(minutes=5))
    again = run(tmp_path, FakeMarket(hourly_rate=0.00001), T0 + timedelta(minutes=30))
    assert again.action == "marked"
    assert "not evaluated (already decided today)" in again.summary_line()


def test_carry_rejects_bad_starting_cash_and_concurrent_runs(tmp_path):
    from quant_platform.execution.cyclelock import CycleLockBusy, cycle_lock

    with pytest.raises(PortfolioCycleError, match="starting cash"):
        run_carry_cycle(cand(tmp_path), tmp_path / "state.json", tmp_path / "a.jsonl",
                        FakeMarket(), starting_cash=0.0, now=T0)
    with cycle_lock(tmp_path / "state.json"), pytest.raises(CycleLockBusy):
        run(tmp_path, FakeMarket(), T0)
