"""H8 multi-signal sleeve + funding archive: transcribed definitions, no look-ahead."""
import io
import math
import zipfile
from datetime import datetime, timedelta

import httpx
import pytest
from pydantic import ValidationError

from quant_platform.data.binance_archive import (
    ArchiveError,
    fetch_funding_history,
    parse_funding_csv,
)
from quant_platform.portfolio.backtest import (
    CostModel,
    MarketWindow,
    Panel,
    PortfolioBacktestError,
    run_market_backtest,
    run_tsmom_backtest,
)
from quant_platform.portfolio.multisignal import (
    MultiSignalConfig,
    breakout_score,
    funding_crowded,
    multisignal_weights,
    volume_confirmed,
)
from quant_platform.portfolio.tsmom import TsmomConfig

T0 = datetime(2021, 1, 1)
ZERO = CostModel("zero", 0.0, 0.0)
SMALL = {"trend_lookbacks_bars": (5, 10), "breakout_channel_bars": 8, "volume_fast_bars": 3,
         "volume_slow_bars": 12, "vol_window_bars": 20, "rebalance_band": 0.0,
         "max_weight_per_asset": 1.0}


def stamps(n, hours=4):
    return tuple((T0 + timedelta(hours=hours * i)).strftime("%Y-%m-%dT%H:%M") for i in range(n))


def test_config_requires_trend_first_and_long_only():
    with pytest.raises(ValidationError):
        MultiSignalConfig(signals=("breakout", "trend"))
    with pytest.raises(ValidationError):
        MultiSignalConfig(signals=("trend", "magic"))
    with pytest.raises(ValidationError):
        MultiSignalConfig(signals=("trend",), long_only=False)
    cfg = MultiSignalConfig(signals=("trend", "breakout", "volume"))
    assert cfg.history_required == 361  # max(336, 360 vol window, 120-1, 360-1) + 1


def test_breakout_and_volume_definitions():
    assert breakout_score([1, 2, 3, 4, 5], 5) == 1.0
    assert breakout_score([5, 4, 3, 2, 1], 5) == -1.0
    assert breakout_score([1, 5, 3], 3) == pytest.approx(0.0)
    assert breakout_score([2, 2, 2], 3) == 0.0
    assert volume_confirmed([1] * 9 + [5] * 3, fast=3, slow=12) is True
    assert volume_confirmed([5] * 9 + [1] * 3, fast=3, slow=12) is False


def _events(days, rate_fn, hours=8):
    return [((T0 + timedelta(hours=hours * i)).strftime("%Y-%m-%dT%H:%M"), rate_fn(i))
            for i in range(int(days * 24 / hours))]


def test_crowding_inactive_without_a_full_year():
    cfg = MultiSignalConfig(signals=("trend", "crowding"))
    ev = _events(200, lambda i: 0.0001)
    assert funding_crowded(ev, ev[-1][0], cfg) is None


def test_crowding_triggers_only_in_top_decile():
    cfg = MultiSignalConfig(signals=("trend", "crowding"))
    calm = _events(400, lambda i: 0.0001 * (1 + math.sin(i / 7)))
    assert funding_crowded(calm, calm[-1][0], cfg) is False
    spike = calm[:-9] + [(t, 0.01) for t, _ in calm[-9:]]
    assert funding_crowded(spike, spike[-1][0], cfg) is True


def _panel(closes, volumes):
    n = len(next(iter(closes.values())))
    opens = {s: tuple([c[0]] + list(c[:-1])) for s, c in closes.items()}
    return Panel(stamps(n), opens, {s: tuple(c) for s, c in closes.items()},
                 {s: tuple(v) for s, v in volumes.items()})


def test_volume_gate_zeroes_unconfirmed_trends():
    closes = [100 * 1.01**i * (1 + 0.003 * (-1) ** i) for i in range(40)]
    fading = [10.0] * 30 + [1.0] * 10
    w = MarketWindow(stamps(40)[-1], {"A": closes}, {"A": fading}, {})
    trend_only = multisignal_weights(w, MultiSignalConfig(signals=("trend",), **SMALL))
    gated = multisignal_weights(w, MultiSignalConfig(signals=("trend", "breakout", "volume"),
                                                     **SMALL))
    assert trend_only.weights["A"] > 0
    assert gated.weights["A"] == 0.0


def test_trend_only_matches_h7_sleeve_exactly():
    """With signals=('trend',) the H8 engine must reproduce the H7 engine."""
    import random

    rng = random.Random(4)
    closes = {s: [100.0] for s in "AB"}
    for s in closes:
        for _ in range(299):
            closes[s].append(closes[s][-1] * math.exp(rng.gauss(0.001, 0.03)))
    vols = {s: [1.0] * 300 for s in closes}
    panel = _panel(closes, vols)
    h8 = MultiSignalConfig(signals=("trend",), **SMALL)
    h7 = TsmomConfig(lookbacks_days=(5, 10), vol_window_days=20, target_vol_annual=0.2,
                     max_weight_per_asset=1.0, rebalance_band=0.0, periods_per_year=2190)
    a = run_market_backtest(panel, lambda w: multisignal_weights(w, h8).weights, ZERO,
                            h8.history_required, periods_per_year=2190)
    b = run_tsmom_backtest(panel, h7, ZERO)
    assert a.returns == pytest.approx(b.returns, abs=1e-12)


def test_daily_decisions_only_trade_at_midnight_close():
    closes = {"A": [100 * 1.01**i * (1 + 0.003 * (-1) ** i) for i in range(120)]}
    panel = _panel(closes, {"A": [1.0] * 120})
    cfg = MultiSignalConfig(signals=("trend",), **SMALL)
    bt = run_market_backtest(panel, lambda w: multisignal_weights(w, cfg).weights, ZERO,
                             cfg.history_required, decide_at=lambda bar: bar.endswith("T20:00"),
                             periods_per_year=2190)
    for date, traded in zip(bt.dates, bt.turnover, strict=True):
        if traded > 0:
            assert date.endswith("T00:00")


def test_funding_known_only_after_its_bar_opens():
    closes = {"A": [100.0 + i for i in range(30)]}
    panel = _panel(closes, {"A": [1.0] * 30})
    funding = {"A": [(panel.dates[10], 0.1), (panel.dates[20], 0.2)]}
    seen = {}

    def spy(window):
        seen[window.decision_bar] = tuple(window.funding["A"])
        return {"A": 0.0}

    run_market_backtest(panel, spy, ZERO, 5, funding=funding, funding_window=10)
    assert seen[panel.dates[9]] == ()
    assert seen[panel.dates[10]] == ((panel.dates[10], 0.1),)
    assert seen[panel.dates[25]][-1] == (panel.dates[20], 0.2)


def test_market_backtest_requires_volumes():
    p = Panel(stamps(5), {"A": (1.0,) * 5}, {"A": (1.0,) * 5})
    with pytest.raises(PortfolioBacktestError, match="volumes"):
        run_market_backtest(p, lambda w: {}, ZERO, 2)


def _zip(csv_text):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("x.csv", csv_text)
    return buf.getvalue()


def test_parse_funding_csv_and_interval_guard():
    ok = "calc_time,funding_interval_hours,last_funding_rate\n1704067200000,8,0.0001\n"
    assert parse_funding_csv(ok) == [("2024-01-01T00:00", 0.0001)]
    with pytest.raises(ArchiveError, match="interval"):
        parse_funding_csv(ok.replace(",8,", ",0.5,"))
    with pytest.raises(ArchiveError, match="columns"):
        parse_funding_csv("a,b\n1,2\n")


def test_fetch_funding_skips_pre_listing_and_refuses_gaps():
    body = "calc_time,funding_interval_hours,last_funding_rate\n{ts},8,0.0001\n"
    files = {
        "2020-02": _zip(body.format(ts=1580515200000)),
        "2020-03": _zip(body.format(ts=1583020800000)),
    }

    def handler(request):
        month = request.url.path.rsplit("-", 2)[-2] + "-" + request.url.path.rsplit("-", 1)[-1][:2]
        return httpx.Response(200, content=files[month]) if month in files else httpx.Response(404)

    client = httpx.Client(base_url="https://x", transport=httpx.MockTransport(handler))
    events = fetch_funding_history("BTCUSDT", "2020-01", "2020-03", client=client)
    assert [t for t, _ in events] == ["2020-02-01T00:00", "2020-03-01T00:00"]
    files.pop("2020-02")
    files["2020-01"] = _zip(body.format(ts=1577836800000))
    with pytest.raises(ArchiveError, match="gap"):
        fetch_funding_history("BTCUSDT", "2020-01", "2020-03", client=client)


def test_bar_panel_fills_downtime_flat_and_reports_it():
    from quant_platform.portfolio.research_multisignal import build_bar_panel

    ts = stamps(5)
    rows = {"A": [(ts[0], 1.0, 2.0, 5.0), (ts[1], 2.0, 3.0, 5.0), (ts[3], 3.5, 4.0, 5.0),
                  (ts[4], 4.0, 4.5, 5.0)],
            "B": [(ts[2], 9.0, 9.5, 1.0), (ts[3], 9.5, 9.0, 1.0), (ts[4], 9.0, 9.2, 1.0)]}
    build = build_bar_panel(rows, ts[4])
    assert build.filled_bars == {"A": 1, "B": 0}
    assert build.panel.closes["A"][2] == 3.0 and build.panel.volumes["A"][2] == 0.0
    assert build.panel.closes["B"][:2] == (None, None)


def test_multisignal_study_runner_end_to_end(tmp_path):
    """Smoke test of the full runner on synthetic data with shrunken windows."""
    import json
    import random
    from pathlib import Path

    from quant_platform.portfolio.research import build_panel
    from quant_platform.portfolio.research_multisignal import (
        MultiSignalStudy,
        build_bar_panel,
        render_multisignal_report,
        run_multisignal_study,
    )
    from quant_platform.validation.trial_ledger import TrialLedger

    repo = Path(__file__).resolve().parents[2]
    spec = json.loads((repo / "config/research/tsmom-multisignal-study-v1.json").read_text())
    spec["signals"]["trend"]["lookbacks_bars"] = [6, 12]
    spec["signals"]["breakout"]["channel_bars"] = 6
    spec["signals"]["volume"].update(fast_bars=3, slow_bars=12)
    spec["signals"]["crowding"].update(mean_hours=24, history_days=20)
    spec["fixed"]["vol_window_bars"] = 24
    spec["periods"]["results_start"] = "2020-10-01"
    spec["grid"]["universes"] = {"core": ["BTCUSDT", "ETHUSDT"],
                                 "majors": ["BTCUSDT", "ETHUSDT", "SOLUSDT"]}
    spec["gates"]["pbo_blocks"] = 4
    spec["gates"]["cpcv"].update(n_groups=4, test_groups=1, embargo_days=1)
    study = MultiSignalStudy.model_validate(spec)

    rng = random.Random(9)
    n_days = 700
    bars, daily, funding = {}, {}, {}
    for k, sym in enumerate(["BTCUSDT", "ETHUSDT", "SOLUSDT"]):
        price = 100.0 + 50 * k
        rows4, rowsd = [], []
        for i in range(n_days * 6):
            o = price
            price *= math.exp(rng.gauss(0.0002, 0.01))
            ts = (datetime(2020, 1, 1) + timedelta(hours=4 * i)).strftime("%Y-%m-%dT%H:%M")
            rows4.append((ts, o, price, rng.uniform(1, 3)))
            if ts.endswith("T00:00"):
                day_open = o
            if ts.endswith("T20:00"):
                rowsd.append((ts[:10], day_open, price))
        bars[sym], daily[sym] = rows4, rowsd
        funding[sym] = [((datetime(2020, 1, 1) + timedelta(hours=8 * i)).strftime(
            "%Y-%m-%dT%H:%M"), rng.gauss(0.0001, 0.0001)) for i in range(n_days * 3)]
    last_open = bars["BTCUSDT"][-1][0]
    ledger = TrialLedger(tmp_path / "ledger.jsonl")
    ledger.record("tsmom-portfolio-v1", {"h7": 1}, "fp", 0.03, 1000, 365.0)
    result = run_multisignal_study(study, build_bar_panel(bars, last_open), build_panel(daily),
                                   funding, ledger)
    assert len(result.trials) == 16
    assert result.n_trials == 17  # 16 H8 trials + the pooled H7 trial
    assert set(result.gates) == {"deflated_sharpe", "pbo", "cpcv_beats_always-long-vol-target",
                                 "cpcv_beats_h7-champion"}
    report = render_multisignal_report(result)
    assert "Parsimony walk" in report and result.champion.label in report


def test_crowding_handles_denser_funding_schedules():
    cfg = MultiSignalConfig(signals=("trend", "crowding"))
    base = _events(400, lambda i: 0.0001 * (1 + 0.5 * math.sin(i / 21)), hours=2)
    assert len(base) < cfg.funding_events_required
    low = base[:-36] + [(t, 0.00002) for t, _ in base[-36:]]  # last 72h at 2h spacing
    high = base[:-36] + [(t, 0.01) for t, _ in base[-36:]]
    assert funding_crowded(low, low[-1][0], cfg) is False
    assert funding_crowded(high, high[-1][0], cfg) is True
