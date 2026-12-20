"""Runner for the pre-registered H9 cash-and-carry study (research tooling).

Executes config/research/carry-basis-study-v1.json exactly: four trials
logged to the ledger, DSR pooled across every family the file names, PBO
over the grid, and the regime gate on the champion. Kraken's own funding is
compared with Binance's over their overlap and reported (not gated).
Never imported by an execution path.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import product
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from quant_platform.portfolio.backtest import summarize
from quant_platform.portfolio.carry import CarryBacktest, run_carry_backtest
from quant_platform.portfolio.costs import COST_PRESETS
from quant_platform.portfolio.research import StudyError, format_pct
from quant_platform.validation.overfitting import (
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
    return_moments,
)
from quant_platform.validation.trial_ledger import TrialLedger, data_fingerprint


class CarryStudy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")

    kind: str = Field(pattern="^carry-v1$")
    study_id: str
    family: str
    deflation_families: list[str]
    registered_by: str
    registered_date: str
    hypothesis: str
    prediction: str
    periods: dict
    rule: dict
    grid: dict
    gates: dict
    caveats: list[str] = Field(default_factory=list)

    def all_symbols(self) -> list[str]:
        return sorted({s for u in self.grid["universes"].values() for s in u})


def load_carry_study(path: Path | str) -> CarryStudy:
    study = CarryStudy.model_validate_json(Path(path).read_text(encoding="utf-8"))
    if study.family not in study.deflation_families:
        raise StudyError("the study's own family must be part of its deflation pool")
    return study


@dataclass
class CarryTrial:
    universe: str
    entry: float
    bt: CarryBacktest
    dsr: float = 0.0

    @property
    def label(self) -> str:
        return f"{self.universe} entry>={self.entry:.0%}"


@dataclass
class CarryResult:
    study: CarryStudy
    end: str
    trials: list[CarryTrial]
    champion: CarryTrial
    n_trials: int
    dsr: object
    pbo: object
    regime_return: float
    venue_check: dict[str, tuple[float, float, str]]
    gates: dict[str, tuple[bool, str]] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(ok for ok, _ in self.gates.values())


def results_end(funding: Mapping[str, Sequence[tuple[str, float]]]) -> str:
    """Last day d whose (d 00:00, d+1 00:00] funding window is fully archived
    for every symbol: the day before the earliest final archived event day."""
    last_days = [ev[-1][0][:10] for ev in funding.values() if ev]
    if not last_days:
        raise StudyError("no funding data")
    return (datetime.fromisoformat(min(last_days)) - timedelta(days=1)).strftime("%Y-%m-%d")


def annualized_mean(events: Sequence[tuple[str, float]], start: str, end: str) -> float:
    """Funding earned by a constant short over [start, end), as an annual rate."""
    total = math.fsum(r for t, r in events if start <= t < end)
    years = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).days / 365.0
    return total / years


def run_carry_study(
    study: CarryStudy,
    spot: Mapping[str, Mapping[str, float]],
    perp: Mapping[str, Mapping[str, float]],
    funding: Mapping[str, Sequence[tuple[str, float]]],
    kraken_funding: Mapping[str, Sequence[tuple[str, float]]],
    ledger: TrialLedger,
) -> CarryResult:
    ledger.require_families([f for f in study.deflation_families if f != study.family])
    start = study.periods["results_start"]
    end = results_end({s: funding.get(s, ()) for s in study.all_symbols()})
    spot_costs = COST_PRESETS["kraken-spot-taker"]
    perp_costs = COST_PRESETS["kraken-futures-taker"]

    trials: list[CarryTrial] = []
    for universe, entry in product(sorted(study.grid["universes"]), study.grid["entry_annual"]):
        symbols = study.grid["universes"][universe]
        bt = run_carry_backtest(spot, perp, funding, symbols, entry, spot_costs, perp_costs,
                                start, end)
        trials.append(CarryTrial(universe, entry, bt))
        fp = data_fingerprint(
            (d, s, spot[s].get(d), perp[s].get(d)) for d in bt.dates for s in symbols
        )
        ledger.record(
            study.family,
            {"universe": symbols, "entry_annual": entry, "rule": study.rule,
             "results_start": start, "results_end": end},
            fp, return_moments(bt.returns).sharpe, len(bt.returns), 365.0, note=study.study_id,
        )
    n_trials, sr_var = ledger.deflation_inputs(study.deflation_families)
    for t in trials:
        t.dsr = deflated_sharpe_ratio(t.bt.returns, n_trials, sr_var).deflated_sharpe_ratio
    champion = max(trials, key=lambda t: (t.dsr, -trials.index(t)))
    dsr = deflated_sharpe_ratio(champion.bt.returns, n_trials, sr_var)
    g = study.gates
    pbo = probability_of_backtest_overfitting([t.bt.returns for t in trials],
                                              n_blocks=g["pbo_blocks"])
    regime = [r for d, r in zip(champion.bt.dates, champion.bt.returns, strict=True)
              if d >= study.periods["regime_start"]]
    regime_return = math.prod(1.0 + r for r in regime) - 1.0

    venue = {}
    for s in study.all_symbols():
        kr = kraken_funding.get(s, ())
        if not kr:
            venue[s] = (math.nan, math.nan, "no Kraken perpetual history")
            continue
        lo, hi = kr[0][0], f"{end}T23:59"
        if lo >= hi:
            venue[s] = (math.nan, math.nan, "no overlap")
            continue
        venue[s] = (annualized_mean(funding.get(s, ()), lo, hi), annualized_mean(kr, lo, hi),
                    f"{lo[:10]} .. {end}")

    result = CarryResult(study=study, end=end, trials=trials, champion=champion,
                         n_trials=n_trials, dsr=dsr, pbo=pbo, regime_return=regime_return,
                         venue_check=venue)
    result.gates["deflated_sharpe"] = (
        dsr.deflated_sharpe_ratio >= g["min_deflated_sharpe"],
        f"DSR {dsr.deflated_sharpe_ratio:.3f} vs >= {g['min_deflated_sharpe']} "
        f"({n_trials} trials pooled)")
    result.gates["pbo"] = (pbo.pbo <= g["max_pbo"], f"PBO {pbo.pbo:.3f} vs <= {g['max_pbo']}")
    result.gates["regime_2025_plus"] = (
        regime_return > g["min_regime_return"],
        f"champion {format_pct(regime_return)} from {study.periods['regime_start']} to {end}")
    return result


def _attribution(bt: CarryBacktest) -> dict[str, float]:
    years = len(bt.returns) / 365.0
    m = summarize(bt.returns, 365.0)
    m["funding_annual"] = math.fsum(bt.funding_income) / years
    m["basis_annual"] = math.fsum(bt.basis_pnl) / years
    m["costs_annual"] = math.fsum(bt.costs) / years
    m["days_active_pct"] = sum(1 for a in bt.active_slots if a) / len(bt.active_slots)
    return m


def _pct_or_na(value: float) -> str:
    return "n/a" if math.isnan(value) else format_pct(value)


def render_carry_report(r: CarryResult) -> str:
    s = r.study
    lines = [
        f"# {s.study_id} - result: {'PASS' if r.passed else 'FAIL'}", "",
        f"Family `{s.family}`, registered {s.registered_date} by {s.registered_by}; "
        f"results {s.periods['results_start']} to {r.end}. Costs: Kraken spot taker + "
        f"Kraken futures taker on both legs, entry and exit.", "",
        "**Not a profitability claim.** Liquidations, margin calls and venue failure are "
        "not simulated.", "",
        "## Gates", "", "| Gate | Result | Detail |", "|---|---|---|",
    ]
    lines += [f"| {k} | {'pass' if ok else 'FAIL'} | {d} |" for k, (ok, d) in r.gates.items()]
    lines += ["", f"## Champion: `{r.champion.label}`", "",
              f"- Deflated Sharpe {r.dsr.deflated_sharpe_ratio:.3f} ({r.n_trials} pooled "
              f"trials); PBO {r.pbo.pbo:.3f} over {r.pbo.n_splits} splits", "",
              "## All trials", "",
              "| Trial | CAGR | Vol | Sharpe | Max DD | Funding/yr | Basis/yr | Costs/yr "
              "| Days active | DSR |", "|---|---|---|---|---|---|---|---|---|---|"]
    for t in sorted(r.trials, key=lambda t: -t.dsr):
        m = _attribution(t.bt)
        lines.append(
            f"| {t.label} | {format_pct(m['cagr'])} | {m['vol_annual'] * 100:.1f}% "
            f"| {m['sharpe_annual']:.2f} | {format_pct(m['max_drawdown'])} "
            f"| {format_pct(m['funding_annual'])} | {format_pct(m['basis_annual'])} "
            f"| {format_pct(-m['costs_annual'])} | {m['days_active_pct'] * 100:.0f}% "
            f"| {t.dsr:.3f} |")
    years: dict[str, dict[str, float]] = {}
    for t in r.trials:
        for d, x in zip(t.bt.dates, t.bt.returns, strict=True):
            row = years.setdefault(d[:4], {})
            row[t.label] = (1.0 + row.get(t.label, 0.0)) * (1.0 + x) - 1.0
    labels = [t.label for t in r.trials]
    lines += ["", "## Calendar-year returns", "", "| Year | " + " | ".join(labels) + " |",
              "|---" * (len(labels) + 1) + "|"]
    lines += [f"| {y} | " + " | ".join(format_pct(years[y].get(lb, 0.0)) for lb in labels)
              + " |" for y in sorted(years)]
    lines += ["", "## Venue check: annualized funding a constant short would earn "
              "(reported, not gated)", "", "| Symbol | Binance | Kraken | Window |",
              "|---|---|---|---|"]
    for sym, (b, k, w) in r.venue_check.items():
        lines.append(f"| {sym} | {_pct_or_na(b)} | {_pct_or_na(k)} | {w} |")
    lines += ["", "## Pre-registered prediction", "", s.prediction, "", "## Caveats", ""]
    lines += [f"- {c}" for c in s.caveats]
    lines.append("")
    return "\n".join(lines)
