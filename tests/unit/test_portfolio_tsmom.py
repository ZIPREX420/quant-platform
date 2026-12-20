"""TSMOM weights + portfolio backtester: semantics, caps, costs, no look-ahead."""
import math
import random

import pytest
from pydantic import ValidationError

from quant_platform.portfolio.backtest import (
    CostModel,
    Panel,
    PortfolioBacktestError,
    run_tsmom_backtest,
    run_weights_backtest,
)
from quant_platform.portfolio.benchmarks import always_long_vol_target, buy_and_hold
from quant_platform.portfolio.tsmom import (
    TsmomConfig,
    apply_rebalance_band,
    target_weights,
    trend_strength,
)

ZERO_COST = CostModel("zero", 0.0, 0.0)


def gbm(n, drift, vol, seed, start=100.0):
    rng = random.Random(seed)
    out = [start]
    for _ in range(n - 1):
        out.append(out[-1] * math.exp(rng.gauss(drift, vol)))
    return out


def dates(n):
    from datetime import date, timedelta

    d0 = date(2020, 1, 1)
    return tuple((d0 + timedelta(days=i)).isoformat() for i in range(n))


def panel_from_closes(closes_by_symbol):
    """Opens = previous close (continuous market); first open = first close."""
    n = len(next(iter(closes_by_symbol.values())))
    opens = {}
    for s, closes in closes_by_symbol.items():
        o = []
        for i, c in enumerate(closes):
            if c is None:
                o.append(None)
            elif i == 0 or closes[i - 1] is None:
                o.append(c)
            else:
                o.append(closes[i - 1])
        opens[s] = tuple(o)
    return Panel(dates(n), opens, {s: tuple(c) for s, c in closes_by_symbol.items()})


CFG = TsmomConfig(lookbacks_days=(5, 10), vol_window_days=20, target_vol_annual=0.2)


def test_trend_strength_mean_of_signs():
    closes = [10, 11, 12, 9, 13]  # last=13 vs 9 (lb1 up), vs 12 (lb2 up), vs 10 (lb4 up)
    assert trend_strength(closes, (1, 2, 4)) == 1.0
    closes = [10, 14, 12, 15, 11]  # vs 15 down, vs 12 down, vs 10 up
    assert trend_strength(closes, (1, 2, 4)) == pytest.approx(-1 / 3)


def test_config_rejects_bad_lookbacks_and_leverage():
    with pytest.raises(ValidationError):
        TsmomConfig(lookbacks_days=(60, 20))
    with pytest.raises(ValidationError):
        TsmomConfig(lookbacks_days=(20,), max_gross=1.5)
    with pytest.raises(ValidationError):
        TsmomConfig(lookbacks_days=(20,), unknown=1)


def test_uptrend_gets_weight_downtrend_is_cash_when_long_only():
    up = gbm(60, 0.01, 0.02, 1)
    down = gbm(60, -0.01, 0.02, 2)
    d = target_weights({"UP": up, "DOWN": down}, CFG)
    assert d.weights["UP"] > 0
    assert d.weights["DOWN"] == 0.0
    assert d.assets["DOWN"].strength == 0.0


def test_single_asset_weight_hits_vol_target_exactly():
    closes = gbm(60, 0.02, 0.03, 5)
    cfg = CFG.model_copy(update={"max_weight_per_asset": 1.0, "target_vol_annual": 0.1})
    d = target_weights({"A": closes}, cfg)
    vol = d.assets["A"].vol_annual
    assert d.weights["A"] == pytest.approx(0.1 / vol, rel=1e-9)


def test_caps_only_ever_reduce_exposure():
    closes = {s: gbm(60, 0.02, 0.005, i) for i, s in enumerate("ABCD")}  # low vol -> big raw
    d = target_weights(closes, CFG.model_copy(update={"max_weight_per_asset": 0.3}))
    assert all(w <= 0.3 + 1e-12 for w in d.weights.values())
    assert d.gross <= 1.0 + 1e-12


def test_asset_ineligible_until_full_history():
    young = [None] * 40 + gbm(20, 0.02, 0.02, 3)
    old = gbm(60, 0.02, 0.02, 4)
    d = target_weights({"OLD": old, "YOUNG": young}, CFG)
    assert d.assets["YOUNG"].eligible is False
    assert d.weights["YOUNG"] == 0.0


def test_rebalance_band_holds_small_changes_but_always_exits():
    out = apply_rebalance_band({"A": 0.30, "B": 0.10}, {"A": 0.32, "B": 0.0}, band=0.05)
    assert out == {"A": 0.30, "B": 0.0}
    out = apply_rebalance_band({"A": 0.30}, {"A": 0.40}, band=0.05)
    assert out == {"A": 0.40}


def test_weight_fn_only_ever_sees_closed_history():
    closes = {"A": gbm(80, 0.0, 0.02, 9)}
    panel = panel_from_closes(closes)
    seen = []

    def spy(window):
        seen.append(list(window["A"]))
        return {"A": 0.5}

    run_weights_backtest(panel, spy, ZERO_COST, history_window=30)
    for t, window in enumerate(seen):
        assert window == list(panel.closes["A"][max(0, t + 1 - 30) : t + 1])


def test_future_data_cannot_change_past_results():
    base = {"A": gbm(200, 0.003, 0.03, 21), "B": gbm(200, -0.001, 0.03, 22)}
    full = run_tsmom_backtest(panel_from_closes(base), CFG, ZERO_COST)
    shocked = {s: list(v) for s, v in base.items()}
    for s in shocked:  # rewrite the future after day 150
        shocked[s][150:] = [x * 3 for x in shocked[s][150:]]
    alt = run_tsmom_backtest(panel_from_closes(shocked), CFG, ZERO_COST)
    # periods starting at fill t+1 <= 148 only use opens/closes up to 149
    k = full.dates.index(dates(200)[148])
    assert full.returns[: k + 1] == alt.returns[: k + 1]


def test_costs_charged_exactly_on_turnover():
    closes = {"A": [100.0] * 10}
    panel = panel_from_closes(closes)
    costs = CostModel("c", 0.004, 0.001)
    bt = run_weights_backtest(panel, lambda w: {"A": 0.5}, costs, history_window=5)
    # first period trades 0.5 of equity once; flat prices -> only the cost
    assert bt.returns[0] == pytest.approx(-0.5 * 0.005)
    assert all(r == pytest.approx(0.0) for r in bt.returns[1:])
    assert bt.turnover[0] == pytest.approx(0.5)


def test_weights_drift_between_rebalances():
    # opens: A 100,100,100,200,200 ; B flat. Constant 50/50 target.
    closes = {"A": [100, 100, 200, 200, 200], "B": [100.0] * 5}
    panel = panel_from_closes(closes)
    bt = run_weights_backtest(panel, lambda w: {"A": 0.5, "B": 0.5}, ZERO_COST, 5)
    # period d2 (open 100 -> open d3 200) doubles A's half of the book
    assert bt.returns[1] == pytest.approx(0.5)
    # A drifted to 2/3 of the book: restoring 50/50 trades 1/6 + 1/6
    assert bt.turnover[2] == pytest.approx(1 / 3)


def test_buy_and_hold_matches_price_path():
    closes = {"A": [100, 110, 121, 133.1, 120]}
    bt = run_weights_backtest(panel_from_closes(closes), buy_and_hold("A"), ZERO_COST, 5)
    assert math.prod(1 + r for r in bt.returns) == pytest.approx(133.1 / 100)


def test_always_long_benchmark_uses_same_risk_machinery():
    closes = {
        s: [100 * (1.01 + k * 0.002) ** i * (1 + 0.004 * (-1) ** i) for i in range(80)]
        for k, s in enumerate("AB")
    }
    w = always_long_vol_target(CFG)(closes)
    d = target_weights(closes, CFG)
    # both assets trend up -> TSMOM strength 1 everywhere == always-long
    assert all(v.strength == 1.0 for v in d.assets.values())
    assert w == pytest.approx(d.weights)


def test_panel_rejects_gaps_and_unsorted_dates():
    with pytest.raises(PortfolioBacktestError, match="gap"):
        Panel(dates(4), {"A": (1.0, None, 1.0, 1.0)}, {"A": (1.0, None, 1.0, 1.0)})
    with pytest.raises(PortfolioBacktestError, match="ascending"):
        Panel(("2020-01-02", "2020-01-01", "2020-01-03"), {"A": (1.0,) * 3}, {"A": (1.0,) * 3})


def _ohlc_panel(rows):
    """rows: symbol -> list of (open, high, low, close)."""
    n = len(next(iter(rows.values())))
    return Panel(
        dates(n),
        {s: tuple(r[0] for r in v) for s, v in rows.items()},
        {s: tuple(r[3] for r in v) for s, v in rows.items()},
        highs={s: tuple(r[1] for r in v) for s, v in rows.items()},
        lows={s: tuple(r[2] for r in v) for s, v in rows.items()},
    )


MAKER = CostModel("maker", 0.0025, 0.0005)
TAKER = CostModel("taker", 0.0040, 0.0005)


def test_maker_fill_when_price_trades_through_the_limit():
    from quant_platform.portfolio.backtest import ExecutionStats, MakerFirstExecution

    rows = {"A": [(100, 101, 99, 100), (100, 101, 99.9, 100), (100, 100, 100, 100),
                  (100, 100, 100, 100)]}
    stats = ExecutionStats()
    bt = run_weights_backtest(_ohlc_panel(rows), lambda w: {"A": 0.5}, TAKER, 5,
                              execution=MakerFirstExecution(MAKER, TAKER), stats=stats)
    # day 1 low 99.9 <= 100*(1-0.0005)=99.95 -> maker fill at the open
    assert stats.orders == 1 and stats.maker_fills == 1
    assert bt.returns[0] == pytest.approx(-0.5 * MAKER.per_side)


def test_missed_fill_chases_at_close_with_taker_costs():
    from quant_platform.portfolio.backtest import ExecutionStats, MakerFirstExecution

    # day 1 runs away from the bid: never trades below 99.95, closes at 110
    rows = {"A": [(100, 101, 99, 100), (100, 111, 99.96, 110), (110, 110, 110, 110),
                  (110, 110, 110, 110)]}
    stats = ExecutionStats()
    bt = run_weights_backtest(_ohlc_panel(rows), lambda w: {"A": 0.5}, TAKER, 5,
                              execution=MakerFirstExecution(MAKER, TAKER), stats=stats)
    assert stats.maker_fills == 0
    # the buy misses the 100 -> 110 move entirely (earns close -> next open = 0)
    assert bt.returns[0] == pytest.approx(-0.5 * TAKER.per_side)
    taker_bt = run_weights_backtest(_ohlc_panel(rows), lambda w: {"A": 0.5}, TAKER, 5)
    assert taker_bt.returns[0] == pytest.approx((1 - 0.5 * TAKER.per_side) * 1.05 - 1)


def test_execution_requires_highs_and_lows():
    from quant_platform.portfolio.backtest import MakerFirstExecution

    panel = panel_from_closes({"A": [100.0] * 5})
    with pytest.raises(PortfolioBacktestError, match="highs/lows"):
        run_weights_backtest(panel, lambda w: {"A": 0.5}, TAKER, 3,
                             execution=MakerFirstExecution(MAKER, TAKER))


def test_panel_rejects_inconsistent_ohlc():
    with pytest.raises(PortfolioBacktestError, match="OHLC"):
        _ohlc_panel({"A": [(100, 99, 98, 100), (100, 101, 99, 100), (100, 101, 99, 100)]})


def test_execution_study_runner_end_to_end():
    import json
    from pathlib import Path

    from quant_platform.portfolio.research_execution import (
        ExecutionStudy,
        build_ohlc_panel,
        render_execution_report,
        run_execution_study,
    )

    repo = Path(__file__).resolve().parents[2]
    spec = json.loads((repo / "config/research/execution-maker-first-study-v1.json").read_text())
    for sleeve in spec["sleeves"].values():
        sleeve["universe"] = ["BTCUSDT", "ETHUSDT"]
        sleeve["lookbacks_days"] = [5, 10]
        sleeve["vol_window_days"] = 20
    spec["periods"]["results_start"] = "2024-06-01"  # the frozen recent window is 2025+
    study = ExecutionStudy.model_validate(spec)
    rng = random.Random(2)
    rows = {}
    for sym in ("BTCUSDT", "ETHUSDT"):
        price, out = 100.0, []
        cal = dates(1950)
        for i in range(1950):
            o = price
            price *= math.exp(rng.gauss(0.001, 0.03))
            hi, lo = max(o, price) * 1.01, min(o, price) * 0.99
            out.append((cal[i], o, hi, lo, price))
        rows[sym] = out
    result = run_execution_study(study, build_ohlc_panel(rows))
    assert len(result.arms) == 2 and len(result.gates) == 4
    assert 0.0 < result.arms[0].fill_rate <= 1.0
    assert "maker-first" in render_execution_report(result)
