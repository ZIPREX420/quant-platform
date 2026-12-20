"""Pre-registered portfolio-sleeve study runner (research tooling).

Runs a study definition (config/research/*.json) end to end:

1. every grid configuration is backtested IN-SAMPLE and written to the trial
   ledger BEFORE anything is compared (the ledger is the deflation charge);
2. the champion is the configuration with the best in-sample Sharpe under the
   decision-grade cost model;
3. the champion's Sharpe is deflated against the ledger's full trial count
   (DSR), the whole grid is checked for selection overfitting (PBO / CSCV),
   and the champion is compared with the pre-declared control arms;
4. only the champion is evaluated on the sealed holdout, once.

Gates are read from the study file; this module never chooses thresholds.
Never imported by an execution path.
"""
from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import product
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from quant_platform.portfolio.backtest import (
    COST_PRESETS,
    Panel,
    PortfolioBacktest,
    run_tsmom_backtest,
    run_weights_backtest,
)
from quant_platform.portfolio.benchmarks import always_long_vol_target, buy_and_hold
from quant_platform.portfolio.tsmom import TsmomConfig
from quant_platform.validation.overfitting import (
    deflated_sharpe_ratio,
    min_track_record_length,
    probability_of_backtest_overfitting,
    return_moments,
)
from quant_platform.validation.trial_ledger import TrialLedger, data_fingerprint

DAY_MS = 86_400_000


class StudyError(ValueError):
    """The study cannot be run as registered. The message says why."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class StudyPeriods(_Frozen):
    results_start: str
    in_sample_end: str
    holdout_start: str


class StudyGrid(_Frozen):
    universes: dict[str, list[str]] = Field(min_length=1)
    lookback_sets: list[list[int]] = Field(min_length=1)
    rebalance_bands: list[float] = Field(min_length=1)


class StudyGates(_Frozen):
    min_deflated_sharpe: float
    max_pbo: float
    pbo_blocks: int
    must_beat_controls_in_sample: list[str]
    min_holdout_sharpe: float


class StudyCosts(_Frozen):
    decision: str
    sensitivity: list[str] = Field(default_factory=list)


class StudyData(_Frozen):
    source: str
    interval: str
    history_start: str


class StudyDefinition(_Frozen):
    study_id: str
    family: str
    registered_by: str
    registered_date: str
    hypothesis: str
    prediction: str
    data: StudyData
    periods: StudyPeriods
    grid: StudyGrid
    fixed: dict
    costs: StudyCosts
    gates: StudyGates
    caveats: list[str] = Field(default_factory=list)

    def all_symbols(self) -> list[str]:
        return sorted({s for u in self.grid.universes.values() for s in u})

    def trial_configs(self) -> list[tuple[str, TsmomConfig]]:
        out = []
        for (name, _), lookbacks, band in product(
            sorted(self.grid.universes.items()), self.grid.lookback_sets,
            self.grid.rebalance_bands,
        ):
            cfg = TsmomConfig(
                lookbacks_days=tuple(lookbacks), rebalance_band=band, **self.fixed
            )
            out.append((name, cfg))
        return out


def load_study(path: Path | str) -> StudyDefinition:
    study = StudyDefinition.model_validate_json(Path(path).read_text(encoding="utf-8"))
    for name in [study.costs.decision, *study.costs.sensitivity]:
        if name not in COST_PRESETS:
            raise StudyError(f"unknown cost preset {name!r}")
    p = study.periods
    if not p.results_start <= p.in_sample_end < p.holdout_start:
        raise StudyError("periods must satisfy results_start <= in_sample_end < holdout_start")
    unknown = set(study.gates.must_beat_controls_in_sample) - {"always-long-vol-target",
                                                                "btc-buy-and-hold"}
    if unknown:
        raise StudyError(f"unknown control arms {sorted(unknown)}")
    return study


# --------------------------------------------------------------------------- data

INTERVAL_MS = {"1d": DAY_MS, "4h": DAY_MS // 6}


def fetch_history(client, symbol: str, interval: str, start: str, now: datetime) -> list:
    """All closed klines for ``symbol`` at ``interval`` from ``start`` (YYYY-MM-DD)."""
    step = INTERVAL_MS[interval]
    cursor = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    bars: list = []
    while True:
        page = client.klines(symbol, interval, limit=1000, start_time_ms=cursor, now=now)
        if not page:
            break
        bars.extend(page)
        nxt = int(page[-1].open_time.timestamp() * 1000) + step
        if len(page) < 1000 or nxt <= cursor:
            break
        cursor = nxt
    return bars


def fetch_daily_history(client, symbol: str, start: str, now: datetime) -> list:
    """All closed daily klines for ``symbol`` from ``start`` (YYYY-MM-DD)."""
    return fetch_history(client, symbol, "1d", start, now)


def write_daily_csv(path: Path, bars: Sequence) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "open", "high", "low", "close", "volume"])
        for b in bars:
            writer.writerow([b.open_time.strftime("%Y-%m-%d"), repr(b.open), repr(b.high),
                             repr(b.low), repr(b.close), repr(b.volume)])
    tmp.replace(path)


def read_daily_csv(path: Path) -> list[tuple[str, float, float]]:
    """(date, open, close) rows, date-ascending."""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [(r["date"], float(r["open"]), float(r["close"])) for r in csv.DictReader(fh)]
    if [r[0] for r in rows] != sorted({r[0] for r in rows}):
        raise StudyError(f"{path.name}: dates not strictly ascending")
    return rows


def build_panel(rows_by_symbol: Mapping[str, Sequence[tuple[str, float, float]]]) -> Panel:
    """Align per-symbol (date, open, close) rows on one continuous daily calendar."""
    all_dates = sorted({r[0] for rows in rows_by_symbol.values() for r in rows})
    if not all_dates:
        raise StudyError("no data")
    d0 = datetime.fromisoformat(all_dates[0])
    calendar = [
        (d0 + timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range((datetime.fromisoformat(all_dates[-1]) - d0).days + 1)
    ]
    if calendar != all_dates:
        missing = sorted(set(calendar) - set(all_dates))[:5]
        raise StudyError(f"calendar gaps across all symbols, e.g. {missing}")
    opens, closes = {}, {}
    for symbol, rows in rows_by_symbol.items():
        by_date = {r[0]: r for r in rows}
        opens[symbol] = tuple(by_date[d][1] if d in by_date else None for d in calendar)
        closes[symbol] = tuple(by_date[d][2] if d in by_date else None for d in calendar)
    return Panel(tuple(calendar), opens, closes)


def sub_panel(panel: Panel, symbols: Sequence[str], end_date: str | None = None) -> Panel:
    n = len(panel.dates) if end_date is None else sum(1 for d in panel.dates if d <= end_date)
    return Panel(
        panel.dates[:n],
        {s: panel.opens[s][:n] for s in symbols},
        {s: panel.closes[s][:n] for s in symbols},
    )


# --------------------------------------------------------------------------- study

@dataclass(frozen=True)
class TrialResult:
    universe: str
    config: TsmomConfig
    in_sample: PortfolioBacktest

    @property
    def label(self) -> str:
        lb = "/".join(str(x) for x in self.config.lookbacks_days)
        return f"{self.universe} L={lb} band={self.config.rebalance_band:.2f}"

    @property
    def sharpe_per_period(self) -> float:
        m = return_moments(self.in_sample.returns)
        return m.sharpe if m.stdev > 0 else 0.0


@dataclass
class StudyResult:
    study: StudyDefinition
    data_end: str
    trials: list[TrialResult]
    champion: TrialResult
    dsr: object
    pbo: object
    min_trl_years: float
    controls_in_sample: dict[str, dict[str, float]]
    champion_in_sample: dict[str, float]
    cost_sensitivity: dict[str, dict[str, float]]
    holdout: dict[str, dict[str, float]]
    yearly: dict[str, dict[str, float]]
    gates: dict[str, tuple[bool, str]] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(ok for ok, _ in self.gates.values())


def slice_backtest(bt: PortfolioBacktest, start: str, end: str | None) -> PortfolioBacktest:
    idx = [i for i, d in enumerate(bt.dates) if d >= start and (end is None or d <= end)]
    if len(idx) < 2:
        raise StudyError(f"fewer than 2 periods in [{start}, {end}]")
    lo, hi = idx[0], idx[-1] + 1
    return PortfolioBacktest(
        dates=bt.dates[lo:hi], returns=bt.returns[lo:hi], gross_returns=bt.gross_returns[lo:hi],
        turnover=bt.turnover[lo:hi], gross_exposure=bt.gross_exposure[lo:hi],
        cost_model=bt.cost_model, periods_per_year=bt.periods_per_year,
    )


def yearly_returns(bt: PortfolioBacktest) -> dict[str, float]:
    out: dict[str, float] = {}
    for d, r in zip(bt.dates, bt.returns, strict=True):
        out[d[:4]] = (1.0 + out.get(d[:4], 0.0)) * (1.0 + r) - 1.0
    return out


def run_study(study: StudyDefinition, panel: Panel, ledger: TrialLedger) -> StudyResult:
    p = study.periods
    decision = COST_PRESETS[study.costs.decision]
    if panel.dates[-1] < p.holdout_start:
        raise StudyError("panel ends before the holdout starts")

    # 1. every trial, in-sample only, logged before any comparison
    trials: list[TrialResult] = []
    full_runs: dict[int, PortfolioBacktest] = {}
    for universe, cfg in study.trial_configs():
        symbols = study.grid.universes[universe]
        full = run_tsmom_backtest(sub_panel(panel, symbols), cfg, decision, p.results_start)
        is_bt = slice_backtest(full, p.results_start, p.in_sample_end)
        trial = TrialResult(universe, cfg, is_bt)
        is_panel = sub_panel(panel, symbols, p.in_sample_end)
        fp = data_fingerprint(
            (d, s, is_panel.closes[s][i]) for i, d in enumerate(is_panel.dates) for s in symbols
        )
        ledger.record(
            study.family,
            {"universe": symbols, **cfg.model_dump(mode="json"),
             "costs": decision.name, "results_start": p.results_start,
             "in_sample_end": p.in_sample_end},
            fp, trial.sharpe_per_period, len(is_bt.returns), cfg.periods_per_year,
            note=study.study_id,
        )
        full_runs[len(trials)] = full
        trials.append(trial)

    # 2. champion by in-sample Sharpe (ties -> first registered)
    champ_idx = max(range(len(trials)), key=lambda i: (trials[i].sharpe_per_period, -i))
    champion = trials[champ_idx]

    # 3. deflation, selection overfitting, controls
    n_trials, sr_var = ledger.deflation_inputs(study.family)
    dsr = deflated_sharpe_ratio(champion.in_sample.returns, n_trials, sr_var)
    pbo = probability_of_backtest_overfitting(
        [t.in_sample.returns for t in trials], n_blocks=study.gates.pbo_blocks
    )
    m = return_moments(champion.in_sample.returns)
    trl = min_track_record_length(m.sharpe, m.skewness, m.kurtosis)
    min_trl_years = trl / champion.config.periods_per_year

    champ_symbols = study.grid.universes[champion.universe]
    champ_panel = sub_panel(panel, champ_symbols)
    controls_full = {
        "always-long-vol-target": run_weights_backtest(
            champ_panel, always_long_vol_target(champion.config), decision,
            history_window=champion.config.history_required,
            rebalance_band=champion.config.rebalance_band, start_date=p.results_start,
        ),
        "btc-buy-and-hold": run_weights_backtest(
            sub_panel(panel, ["BTCUSDT"]), buy_and_hold("BTCUSDT"), decision,
            history_window=2, start_date=p.results_start,
        ),
    }
    controls_is = {k: slice_backtest(v, p.results_start, p.in_sample_end) for k, v in controls_full.items()}

    sensitivity = {}
    for name in [study.costs.decision, *study.costs.sensitivity]:
        bt = run_tsmom_backtest(champ_panel, champion.config, COST_PRESETS[name], p.results_start)
        sensitivity[name] = slice_backtest(bt, p.results_start, p.in_sample_end).metrics()

    # 4. sealed holdout: champion and controls only, evaluated once
    holdout = {"champion": slice_backtest(full_runs[champ_idx], p.holdout_start, None).metrics()}
    for k, v in controls_full.items():
        holdout[k] = slice_backtest(v, p.holdout_start, None).metrics()

    yearly = {"champion": yearly_returns(full_runs[champ_idx])}
    for k, v in controls_full.items():
        yearly[k] = yearly_returns(v)

    result = StudyResult(
        study=study, data_end=panel.dates[-1], trials=trials, champion=champion, dsr=dsr,
        pbo=pbo, min_trl_years=min_trl_years,
        controls_in_sample={k: v.metrics() for k, v in controls_is.items()},
        champion_in_sample=champion.in_sample.metrics(), cost_sensitivity=sensitivity,
        holdout=holdout, yearly=yearly,
    )
    g = study.gates
    result.gates["deflated_sharpe"] = (
        dsr.deflated_sharpe_ratio >= g.min_deflated_sharpe,
        f"DSR {dsr.deflated_sharpe_ratio:.3f} vs >= {g.min_deflated_sharpe} "
        f"({n_trials} trials in ledger)",
    )
    result.gates["pbo"] = (pbo.pbo <= g.max_pbo, f"PBO {pbo.pbo:.3f} vs <= {g.max_pbo}")
    for control in g.must_beat_controls_in_sample:
        c_sr = result.controls_in_sample[control]["sharpe_annual"]
        ch_sr = result.champion_in_sample["sharpe_annual"]
        result.gates[f"beats_{control}"] = (
            ch_sr > c_sr, f"IS Sharpe {ch_sr:.2f} vs control {c_sr:.2f}"
        )
    h_sr = holdout["champion"]["sharpe_annual"]
    result.gates["holdout"] = (
        h_sr > g.min_holdout_sharpe, f"holdout Sharpe {h_sr:.2f} vs > {g.min_holdout_sharpe}"
    )
    return result


# --------------------------------------------------------------------------- report

def format_pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def metrics_table_row(name: str, m: Mapping[str, float]) -> str:
    return (
        f"| {name} | {format_pct(m['cagr'])} | {m['vol_annual'] * 100:.1f}% | {m['sharpe_annual']:.2f} "
        f"| {format_pct(m['max_drawdown'])} | {m.get('turnover_annual', 0):.1f}x "
        f"| {m.get('cost_drag_annual', 0) * 100:.1f}% | {m.get('avg_gross_exposure', 1):.2f} |"
    )


def render_report(r: StudyResult) -> str:
    s = r.study
    head = "| Arm | CAGR | Vol | Sharpe | Max DD | Turnover/yr | Cost drag/yr | Avg gross |"
    sep = "|---|---|---|---|---|---|---|---|"
    lines = [
        f"# {s.study_id} - result: {'PASS' if r.passed else 'FAIL'}",
        "",
        f"Family `{s.family}`, registered {s.registered_date} by {s.registered_by}. "
        f"Data through {r.data_end}. Decision costs: `{s.costs.decision}`.",
        "",
        "**Not a profitability claim.** Backtests are hypotheses; see caveats.",
        "",
        "## Gates",
        "",
        "| Gate | Result | Detail |",
        "|---|---|---|",
    ]
    lines += [f"| {k} | {'pass' if ok else 'FAIL'} | {d} |" for k, (ok, d) in r.gates.items()]
    lines += [
        "",
        f"## Champion (in-sample {s.periods.results_start} to {s.periods.in_sample_end})",
        "",
        f"`{r.champion.label}` - selected by in-sample Sharpe among {len(r.trials)} "
        f"registered configurations.",
        "",
        head, sep,
        metrics_table_row("champion", r.champion_in_sample),
    ]
    lines += [metrics_table_row(k, v) for k, v in r.controls_in_sample.items()]
    lines += [
        "",
        f"- Deflated Sharpe: {r.dsr.deflated_sharpe_ratio:.3f} (expected max Sharpe of "
        f"{r.dsr.n_trials} null trials = {r.dsr.benchmark_sharpe * math.sqrt(365):.2f} annualized)",
        f"- PBO: {r.pbo.pbo:.3f} over {r.pbo.n_splits} CSCV splits; performance-degradation "
        f"slope {r.pbo.performance_degradation_slope:+.2f}",
        f"- Minimum track record for 95% significance vs zero: {r.min_trl_years:.1f} years",
        "",
        "## Cost sensitivity (champion, in-sample)",
        "",
        head, sep,
    ]
    lines += [metrics_table_row(k, v) for k, v in r.cost_sensitivity.items()]
    lines += [
        "",
        f"## Sealed holdout ({s.periods.holdout_start} to {r.data_end}) - evaluated once",
        "",
        head, sep,
    ]
    lines += [metrics_table_row(k, v) for k, v in r.holdout.items()]
    years = sorted({y for v in r.yearly.values() for y in v})
    arms = list(r.yearly)
    lines += ["", "## Calendar-year returns", "", "| Year | " + " | ".join(arms) + " |",
              "|---" * (len(arms) + 1) + "|"]
    for y in years:
        lines.append(f"| {y} | " + " | ".join(
            format_pct(r.yearly[a][y]) if y in r.yearly[a] else "-" for a in arms) + " |")
    lines += ["", "## All registered trials (in-sample, decision costs)", "",
              "| Trial | Sharpe | CAGR | Max DD | Turnover/yr |", "|---|---|---|---|---|"]
    for t in sorted(r.trials, key=lambda t: -t.sharpe_per_period):
        m = t.in_sample.metrics()
        lines.append(f"| {t.label} | {m['sharpe_annual']:.2f} | {format_pct(m['cagr'])} "
                     f"| {format_pct(m['max_drawdown'])} | {m['turnover_annual']:.1f}x |")
    lines += ["", "## Pre-registered prediction", "", s.prediction, "", "## Caveats", ""]
    lines += [f"- {c}" for c in s.caveats]
    lines += [
        "- None of these statistics detect look-ahead leakage; that is prevented "
        "structurally (closed-bar weight function, next-open fills, regression tests).",
        "- Passing gates is necessary, not sufficient: the next step is forward paper "
        "evidence, then a capped live canary - never direct deployment.",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "StudyDefinition",
    "StudyError",
    "StudyResult",
    "build_panel",
    "fetch_daily_history",
    "fetch_history",
    "format_pct",
    "load_study",
    "metrics_table_row",
    "read_daily_csv",
    "render_report",
    "run_study",
    "slice_backtest",
    "sub_panel",
    "write_daily_csv",
    "yearly_returns",
]
