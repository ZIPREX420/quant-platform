"""H9 carry simulator + Kraken funding parser: frozen-rule semantics."""
from datetime import date, datetime, timedelta

import pytest

from quant_platform.data.kraken_futures import KrakenFuturesError, parse_funding_payload
from quant_platform.portfolio.carry import (
    NOTIONAL_FRACTION,
    CarryError,
    annualized_funding,
    run_carry_backtest,
)
from quant_platform.portfolio.costs import CostModel

FREE = CostModel("free", 0.0, 0.0)
SPOT = CostModel("spot", 0.004, 0.0005)
PERP = CostModel("perp", 0.0005, 0.0005)


def days(n, start=date(2024, 1, 1)):
    return [(start + timedelta(days=i)).isoformat() for i in range(n)]


def events(n_days, rate, start=date(2023, 12, 20)):
    """8-hourly funding events from ``start``; ``rate`` is a constant or f(index)."""
    base = datetime(start.year, start.month, start.day)
    return [((base + timedelta(hours=8 * i)).strftime("%Y-%m-%dT%H:%M"),
             rate(i) if callable(rate) else rate) for i in range(n_days * 3)]


def flat_opens(n, price=100.0):
    return dict.fromkeys(days(n), price)


def test_annualized_funding_uses_only_past_events():
    ev = events(10, 0.0001)
    stamps, rates = [t for t, _ in ev], [r for _, r in ev]
    x = annualized_funding(stamps, rates, "2023-12-25T00:00")
    assert x == pytest.approx(0.0001 * 3 * 365)
    future = rates.copy()
    k = stamps.index("2023-12-25T00:00")
    future[k:] = [9.9] * len(future[k:])  # the 00:00 event itself is not yet known
    assert annualized_funding(stamps, future, "2023-12-25T00:00") == pytest.approx(x)


def test_enters_above_threshold_exits_below_zero_and_earns_funding():
    n = 12
    # 0.0002/8h = 21.9%/yr for the first 6 days, then negative
    ev = events(n + 15, lambda i: 0.0002 if i < 3 * 18 else -0.0001)
    bt = run_carry_backtest({"A": flat_opens(n)}, {"A": flat_opens(n)}, {"A": ev}, ["A"],
                            entry_annual=0.10, spot_costs=FREE, perp_costs=FREE,
                            start="2024-01-01", end=days(n)[-2])
    assert bt.active_slots[0] == 1
    # one active day collects 3 events stamped in (d 00:00, d+1 00:00]
    assert bt.funding_income[0] == pytest.approx(NOTIONAL_FRACTION * 3 * 0.0002)
    assert 0 in bt.active_slots  # exited once trailing funding turned negative


def test_costs_charged_on_entry_and_exit_only():
    n = 6
    ev = events(n + 15, 0.0002)
    bt = run_carry_backtest({"A": flat_opens(n)}, {"A": flat_opens(n)}, {"A": ev}, ["A"], 0.10,
                            SPOT, PERP, "2024-01-01", days(n)[-2])
    pair = NOTIONAL_FRACTION * (SPOT.per_side + PERP.per_side)
    assert bt.costs[0] == pytest.approx(pair)
    assert all(c == 0 for c in bt.costs[1:])


def test_basis_pnl_is_spot_minus_perp():
    n = 5
    spot = dict(zip(days(n), [100, 101, 102, 103, 104], strict=True))
    perp = dict(zip(days(n), [100, 100.5, 101, 101.5, 102], strict=True))
    ev = events(n + 15, 0.0003)
    bt = run_carry_backtest({"A": spot}, {"A": perp}, {"A": ev}, ["A"], 0.10, FREE, FREE,
                            "2024-01-01", days(n)[-2])
    assert bt.basis_pnl[0] == pytest.approx(NOTIONAL_FRACTION * (0.01 - 0.005))


def test_missing_perp_means_inactive_slot():
    n = 5
    ev = events(n + 15, 0.0005)
    bt = run_carry_backtest({"A": flat_opens(n), "B": flat_opens(n)},
                            {"A": flat_opens(n), "B": {}}, {"A": ev, "B": ev}, ["A", "B"],
                            0.10, FREE, FREE, "2024-01-01", days(n)[-2])
    assert max(bt.active_slots) == 1
    assert bt.funding_income[0] == pytest.approx(NOTIONAL_FRACTION * 3 * 0.0005 / 2)


def test_rejects_bad_inputs():
    with pytest.raises(CarryError):
        run_carry_backtest({}, {}, {}, [], 0.1, FREE, FREE, "2024-01-01", "2024-01-05")
    with pytest.raises(CarryError):
        run_carry_backtest({"A": {}}, {"A": {}}, {}, ["A"], 0.0, FREE, FREE,
                           "2024-01-01", "2024-01-05")


def test_kraken_funding_payload_parsing():
    payload = {"rates": [
        {"timestamp": "2026-01-01T01:00:00Z", "fundingRate": 1.0, "relativeFundingRate": 2e-6},
        {"timestamp": "2026-01-01T00:00:00Z", "fundingRate": 1.0, "relativeFundingRate": 1e-6},
    ]}
    assert parse_funding_payload(payload) == [("2026-01-01T00:00", 1e-6),
                                              ("2026-01-01T01:00", 2e-6)]
    with pytest.raises(KrakenFuturesError):
        parse_funding_payload({"error": "x"})
    with pytest.raises(KrakenFuturesError):
        parse_funding_payload({"rates": [{"timestamp": "bad"}]})


def test_carry_study_runner_end_to_end(tmp_path):
    import json
    from pathlib import Path

    from quant_platform.portfolio.research_carry import (
        CarryStudy,
        render_carry_report,
        run_carry_study,
    )
    from quant_platform.validation.trial_ledger import LedgerError, TrialLedger

    repo = Path(__file__).resolve().parents[2]
    spec = json.loads((repo / "config/research/carry-basis-study-v1.json").read_text())
    spec["grid"]["universes"] = {"core": ["BTCUSDT"], "majors": ["BTCUSDT", "ETHUSDT"]}
    spec["periods"].update(results_start="2024-01-01", regime_start="2024-06-01")
    spec["gates"]["pbo_blocks"] = 4
    study = CarryStudy.model_validate(spec)
    n = 400
    spot = {s: dict(zip(days(n), [100 + 0.1 * i for i in range(n)], strict=True))
            for s in ("BTCUSDT", "ETHUSDT")}
    perp = {s: dict(zip(days(n), [100.05 + 0.1 * i for i in range(n)], strict=True))
            for s in ("BTCUSDT", "ETHUSDT")}
    funding = {"BTCUSDT": events(n, lambda i: 0.0002 if (i // 90) % 2 == 0 else -0.00005),
               "ETHUSDT": events(n, lambda i: 0.00015 if (i // 60) % 2 == 0 else -0.00005)}
    kraken = {"BTCUSDT": [(t, r / 8) for t, r in funding["BTCUSDT"][-300:]], "ETHUSDT": []}
    ledger = TrialLedger(tmp_path / "ledger.jsonl")
    with pytest.raises(LedgerError, match="no trials for"):
        run_carry_study(study, spot, perp, funding, kraken, ledger)  # pooled families absent
    ledger.record("tsmom-portfolio-v1", {"h7": 1}, "fp", 0.03, 1000, 365.0)
    ledger.record("tsmom-multisignal-v1", {"h8": 1}, "fp", 0.04, 1000, 365.0)
    result = run_carry_study(study, spot, perp, funding, kraken, ledger)
    assert len(result.trials) == 4
    assert result.n_trials == 6  # 4 carry trials + one seeded trial per pooled family
    assert set(result.gates) == {"deflated_sharpe", "pbo", "regime_2025_plus"}
    b, k, _ = result.venue_check["BTCUSDT"]
    assert k == pytest.approx(b / 8, rel=0.05)
    assert "Venue check" in render_carry_report(result)
