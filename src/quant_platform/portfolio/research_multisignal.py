"""Runner for the pre-registered H8 multi-signal study (research tooling).

Reads config/research/tsmom-multisignal-study-v1.json and executes it exactly:
every grid trial is backtested on 4h bars, compounded to UTC days, logged to
the trial ledger, then judged by the frozen rules - parsimony walk, DSR pooled
with the H7 family, PBO over the H8 grid, and combinatorial purged CV of the
selection procedure against two control arms. Gates come from the file.
Never imported by an execution path.
"""
from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import product
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from quant_platform.portfolio.backtest import (
    COST_PRESETS,
    Panel,
    PortfolioBacktest,
    run_market_backtest,
    run_tsmom_backtest,
    run_weights_backtest,
    summarize,
)
from quant_platform.portfolio.benchmarks import always_long_vol_target
from quant_platform.portfolio.multisignal import MultiSignalConfig, multisignal_weights
from quant_platform.portfolio.research import StudyError, format_pct, sub_panel
from quant_platform.portfolio.tsmom import TsmomConfig
from quant_platform.validation.overfitting import (
    cpcv_selection,
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
    return_moments,
)
from quant_platform.validation.trial_ledger import TrialLedger, data_fingerprint

BAR = timedelta(hours=4)
H7_CHAMPION = TsmomConfig(lookbacks_days=(60, 120, 250), vol_window_days=60,
                          target_vol_annual=0.20, max_weight_per_asset=0.5, max_gross=1.0,
                          long_only=True, rebalance_band=0.10, periods_per_year=365)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")


class MultiSignalStudy(_Frozen):
    kind: str = Field(pattern="^multisignal-v1$")
    study_id: str
    family: str
    deflation_families: list[str]
    registered_by: str
    registered_date: str
    hypothesis: str
    prediction: str
    periods: dict
    signals: dict
    grid: dict
    fixed: dict
    costs: dict
    evaluation: dict
    gates: dict
    caveats: list[str] = Field(default_factory=list)

    def all_symbols(self) -> list[str]:
        return sorted({s for u in self.grid["universes"].values() for s in u})

    def base_config(self, signals: Sequence[str]) -> MultiSignalConfig:
        sig = self.signals
        f = self.fixed
        return MultiSignalConfig(
            signals=tuple(signals),
            trend_lookbacks_bars=tuple(sig["trend"]["lookbacks_bars"]),
            breakout_channel_bars=sig["breakout"]["channel_bars"],
            volume_fast_bars=sig["volume"]["fast_bars"],
            volume_slow_bars=sig["volume"]["slow_bars"],
            crowding_mean_hours=sig["crowding"]["mean_hours"],
            crowding_history_days=sig["crowding"]["history_days"],
            crowding_quantile=sig["crowding"]["quantile"],
            crowding_factor=sig["crowding"]["factor"],
            vol_window_bars=f["vol_window_bars"],
            target_vol_annual=f["target_vol_annual"],
            max_weight_per_asset=f["max_weight_per_asset"],
            max_gross=f["max_gross"],
            long_only=f["long_only"],
            rebalance_band=f["rebalance_band"],
            periods_per_year=f["periods_per_year"],
        )

    def trials(self) -> list[tuple[str, str, MultiSignalConfig]]:
        """(universe, rebalance, config) in grid order (signal sets innermost)."""
        out = []
        for universe, rebalance, signals in product(
            sorted(self.grid["universes"]), self.grid["rebalance"], self.grid["signal_sets"]
        ):
            out.append((universe, rebalance, self.base_config(signals)))
        return out


def load_multisignal_study(path: Path | str) -> MultiSignalStudy:
    study = MultiSignalStudy.model_validate_json(Path(path).read_text(encoding="utf-8"))
    for name in [study.costs["decision"], *study.costs.get("sensitivity", [])]:
        if name not in COST_PRESETS:
            raise StudyError(f"unknown cost preset {name!r}")
    if set(study.grid["rebalance"]) - {"4h", "1d"}:
        raise StudyError("rebalance must be drawn from 4h, 1d")
    if study.family not in study.deflation_families:
        raise StudyError("the study's own family must be part of its deflation pool")
    return study


# --------------------------------------------------------------------------- data

def write_bar_csv(path: Path, bars: Sequence) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ts", "open", "close", "volume"])
        for b in bars:
            w.writerow([b.open_time.strftime("%Y-%m-%dT%H:%M"), repr(b.open), repr(b.close),
                        repr(b.volume)])
    tmp.replace(path)


def read_bar_csv(path: Path) -> list[tuple[str, float, float, float]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [(r["ts"], float(r["open"]), float(r["close"]), float(r["volume"]))
                for r in csv.DictReader(fh)]
    if [r[0] for r in rows] != sorted({r[0] for r in rows}):
        raise StudyError(f"{path.name}: timestamps not strictly ascending")
    return rows


def write_funding_csv(path: Path, events: Sequence[tuple[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ts", "rate"])
        w.writerows((t, repr(r)) for t, r in events)
    tmp.replace(path)


def read_funding_csv(path: Path) -> list[tuple[str, float]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [(r["ts"], float(r["rate"])) for r in csv.DictReader(fh)]


@dataclass(frozen=True)
class BarPanelBuild:
    panel: Panel
    filled_bars: dict[str, int]  # per symbol: missing bars filled flat after listing


def build_bar_panel(
    rows_by_symbol: Mapping[str, Sequence[tuple[str, float, float, float]]], last_open: str
) -> BarPanelBuild:
    """Continuous 4h calendar through ``last_open``. A bar missing AFTER a
    symbol's listing (exchange downtime) is filled flat at the previous close
    with zero volume - no trading happened, and nothing from the future is
    used. Fill counts are reported."""
    first = min(rows[0][0] for rows in rows_by_symbol.values())
    t = datetime.fromisoformat(first)
    end = datetime.fromisoformat(last_open)
    calendar = []
    while t <= end:
        calendar.append(t.strftime("%Y-%m-%dT%H:%M"))
        t += BAR
    opens, closes, vols, filled = {}, {}, {}, {}
    for symbol, rows in rows_by_symbol.items():
        by_ts = {r[0]: r for r in rows}
        o, c, v = [], [], []
        last_close = None
        n_fill = 0
        for ts in calendar:
            row = by_ts.get(ts)
            if row is not None:
                o.append(row[1])
                c.append(row[2])
                v.append(row[3])
                last_close = row[2]
            elif last_close is None:
                o.append(None)
                c.append(None)
                v.append(None)
            else:
                o.append(last_close)
                c.append(last_close)
                v.append(0.0)
                n_fill += 1
        opens[symbol], closes[symbol], vols[symbol] = tuple(o), tuple(c), tuple(v)
        filled[symbol] = n_fill
    return BarPanelBuild(Panel(tuple(calendar), opens, closes, vols), filled)


# --------------------------------------------------------------------------- study

def to_daily(bt: PortfolioBacktest) -> tuple[list[str], list[float]]:
    """Compound period returns into UTC days keyed by fill date."""
    days: dict[str, float] = {}
    for d, r in zip(bt.dates, bt.returns, strict=True):
        days[d[:10]] = (1.0 + days.get(d[:10], 0.0)) * (1.0 + r) - 1.0
    keys = sorted(days)
    return keys, [days[k] for k in keys]


@dataclass
class H8Trial:
    universe: str
    rebalance: str
    config: MultiSignalConfig
    backtest: PortfolioBacktest
    days: list[str]
    daily: list[float]
    dsr: float = 0.0

    @property
    def label(self) -> str:
        return f"{self.universe} {self.rebalance} {'+'.join(self.config.signals)}"


@dataclass
class H8Result:
    study: MultiSignalStudy
    data_end: str
    trials: list[H8Trial]
    cell_picks: dict[str, H8Trial]
    champion: H8Trial
    n_trials: int
    dsr: object
    pbo: object
    cpcv: object
    controls: dict[str, dict[str, float]]
    champion_metrics: dict[str, float]
    sensitivity: dict[str, dict[str, float]]
    yearly: dict[str, dict[str, float]]
    filled_bars: dict[str, int]
    funding_coverage: dict[str, str]
    gates: dict[str, tuple[bool, str]] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(ok for ok, _ in self.gates.values())


def _run_trial(panel: Panel, funding, universe_symbols, rebalance, cfg, costs, start):
    sub = Panel(panel.dates, {s: panel.opens[s] for s in universe_symbols},
                {s: panel.closes[s] for s in universe_symbols},
                {s: panel.volumes[s] for s in universe_symbols})  # type: ignore[index]
    return run_market_backtest(
        sub, lambda w: multisignal_weights(w, cfg).weights, costs,
        history_window=cfg.history_required,
        funding={s: funding.get(s, []) for s in universe_symbols},
        funding_window=cfg.funding_events_required,
        decide_at=(lambda bar: bar.endswith("T20:00")) if rebalance == "1d" else None,
        rebalance_band=cfg.rebalance_band, periods_per_year=cfg.periods_per_year,
        start_date=start,
    )


def _daily_metrics(
    daily: Sequence[float], bt: PortfolioBacktest | None = None, days: Sequence[str] = ()
) -> dict:
    """Daily-return metrics; turnover and cost drag from ``bt``'s periods whose
    fill date is in ``days`` (all periods when ``days`` is empty)."""
    m = summarize(daily, 365.0)
    if bt is not None:
        keep = set(days)
        rows = [(tv, g, r) for d, tv, g, r in zip(bt.dates, bt.turnover, bt.gross_returns,
                                                    bt.returns, strict=True)
                if not keep or d[:10] in keep]
        years = len(daily) / 365.0
        m["turnover_annual"] = math.fsum(x[0] for x in rows) / years
        m["cost_drag_annual"] = (math.fsum(x[1] for x in rows)
                                 - math.fsum(x[2] for x in rows)) / years
    return m


def _yearly(days: Sequence[str], rets: Sequence[float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for d, r in zip(days, rets, strict=True):
        out[d[:4]] = (1.0 + out.get(d[:4], 0.0)) * (1.0 + r) - 1.0
    return out


def run_multisignal_study(
    study: MultiSignalStudy,
    bar_build: BarPanelBuild,
    daily_panel: Panel,
    funding: Mapping[str, Sequence[tuple[str, float]]],
    ledger: TrialLedger,
) -> H8Result:
    ledger.require_families([f for f in study.deflation_families if f != study.family])
    panel = bar_build.panel
    start = study.periods["results_start"]
    decision = COST_PRESETS[study.costs["decision"]]

    # controls on the daily panel (H7 machinery), aligned to the common days
    majors = study.grid["universes"]["majors"]
    dmaj = sub_panel(daily_panel, majors)
    al_cfg = H7_CHAMPION  # same risk settings; always-long ignores the lookbacks
    control_bt = {
        "always-long-vol-target": run_weights_backtest(
            dmaj, always_long_vol_target(al_cfg), decision, al_cfg.history_required,
            rebalance_band=al_cfg.rebalance_band, start_date=start),
        "h7-champion": run_tsmom_backtest(dmaj, H7_CHAMPION, decision, start),
    }
    control_daily = {k: dict(zip(v.dates, v.returns, strict=True)) for k, v in control_bt.items()}

    # 1. every trial, logged before anything is compared
    trials: list[H8Trial] = []
    for universe, rebalance, cfg in study.trials():
        symbols = study.grid["universes"][universe]
        bt = _run_trial(panel, funding, symbols, rebalance, cfg, decision, start)
        days, daily = to_daily(bt)
        trials.append(H8Trial(universe, rebalance, cfg, bt, days, daily))
    common = sorted(set.intersection(*(set(t.days) for t in trials),
                                     *(set(v) for v in control_daily.values())))
    if len(common) < 365:
        raise StudyError("fewer than 365 common days across trials and controls")
    for t in trials:
        lookup = dict(zip(t.days, t.daily, strict=True))
        t.days, t.daily = common, [lookup[d] for d in common]
        symbols = study.grid["universes"][t.universe]
        fp = data_fingerprint(
            (ts, s, panel.closes[s][i], panel.volumes[s][i])  # type: ignore[index]
            for i, ts in enumerate(panel.dates) if ts[:10] <= common[-1] for s in symbols
        )
        ledger.record(
            study.family,
            {"universe": symbols, "rebalance": t.rebalance, **t.config.model_dump(mode="json"),
             "costs": decision.name, "results_start": start, "results_end": common[-1],
             "resolution": "daily-compounded"},
            fp, return_moments(t.daily).sharpe, len(t.daily), 365.0, note=study.study_id,
        )
    controls_daily = {k: [v[d] for d in common] for k, v in control_daily.items()}

    # 2. deflation pooled with H7; parsimony walk per cell
    n_trials, sr_var = ledger.deflation_inputs(study.deflation_families)
    for t in trials:
        t.dsr = deflated_sharpe_ratio(t.daily, n_trials, sr_var).deflated_sharpe_ratio
    cell_picks: dict[str, H8Trial] = {}
    for universe, rebalance in product(sorted(study.grid["universes"]), study.grid["rebalance"]):
        cell = [t for t in trials if t.universe == universe and t.rebalance == rebalance]
        pick = cell[0]
        for nxt in cell[1:]:
            if nxt.dsr > pick.dsr:
                pick = nxt
            else:
                break
        cell_picks[f"{universe} {rebalance}"] = pick
    champion = max(cell_picks.values(), key=lambda t: (t.dsr, -trials.index(t)))
    dsr = deflated_sharpe_ratio(champion.daily, n_trials, sr_var)

    # 3. selection overfitting and CPCV against controls
    g = study.gates
    pbo = probability_of_backtest_overfitting([t.daily for t in trials], n_blocks=g["pbo_blocks"])
    cv = g["cpcv"]
    cpcv = cpcv_selection([t.daily for t in trials],
                          {c: controls_daily[c] for c in cv["controls"]},
                          n_groups=cv["n_groups"], test_groups=cv["test_groups"],
                          embargo=cv["embargo_days"])

    sensitivity = {}
    symbols = study.grid["universes"][champion.universe]
    for name in [study.costs["decision"], *study.costs.get("sensitivity", [])]:
        bt = _run_trial(panel, funding, symbols, champion.rebalance, champion.config,
                        COST_PRESETS[name], start)
        days, daily = to_daily(bt)
        lookup = dict(zip(days, daily, strict=True))
        sensitivity[name] = _daily_metrics([lookup[d] for d in common], bt, common)

    coverage = {s: (f"{ev[0][0]} .. {ev[-1][0]}" if ev else "none")
                for s, ev in sorted(funding.items())}
    result = H8Result(
        study=study, data_end=common[-1], trials=trials, cell_picks=cell_picks,
        champion=champion, n_trials=n_trials, dsr=dsr, pbo=pbo, cpcv=cpcv,
        controls={k: _daily_metrics(v, control_bt[k], common)
                  for k, v in controls_daily.items()},
        champion_metrics=_daily_metrics(champion.daily, champion.backtest, common),
        sensitivity=sensitivity,
        yearly={"champion": _yearly(common, champion.daily),
                **{k: _yearly(common, v) for k, v in controls_daily.items()}},
        filled_bars=bar_build.filled_bars, funding_coverage=coverage,
    )
    result.gates["deflated_sharpe"] = (
        dsr.deflated_sharpe_ratio >= g["min_deflated_sharpe"],
        f"DSR {dsr.deflated_sharpe_ratio:.3f} vs >= {g['min_deflated_sharpe']} "
        f"({n_trials} trials pooled across {', '.join(study.deflation_families)})",
    )
    result.gates["pbo"] = (pbo.pbo <= g["max_pbo"], f"PBO {pbo.pbo:.3f} vs <= {g['max_pbo']}")
    for c in cv["controls"]:
        edge = cpcv.median_edge(c)
        result.gates[f"cpcv_beats_{c}"] = (
            edge > 0,
            f"median test-Sharpe edge {edge * math.sqrt(365):+.2f} (annualized), selection "
            f"won {cpcv.win_rate(c) * 100:.0f}% of {cpcv.n_splits} splits",
        )
    return result


# --------------------------------------------------------------------------- report

def _row(name: str, m: Mapping[str, float]) -> str:
    return (f"| {name} | {format_pct(m['cagr'])} | {m['vol_annual'] * 100:.1f}% "
            f"| {m['sharpe_annual']:.2f} | {format_pct(m['max_drawdown'])} "
            f"| {m.get('turnover_annual', 0):.1f}x | {m.get('cost_drag_annual', 0) * 100:.1f}% |")


def render_multisignal_report(r: H8Result) -> str:
    s = r.study
    head = "| Arm | CAGR | Vol | Sharpe | Max DD | Turnover/yr | Cost drag/yr |"
    sep = "|---|---|---|---|---|---|---|"
    lines = [
        f"# {s.study_id} - result: {'PASS' if r.passed else 'FAIL'}", "",
        f"Family `{s.family}`, registered {s.registered_date} by {s.registered_by}; "
        f"results {s.periods['results_start']} to {r.data_end} (UTC days). "
        f"Decision costs `{s.costs['decision']}`.", "",
        "**Not a profitability claim.** No unseen history remained for this study "
        "(see caveats).", "",
        "## Gates", "", "| Gate | Result | Detail |", "|---|---|---|",
    ]
    lines += [f"| {k} | {'pass' if ok else 'FAIL'} | {d} |" for k, (ok, d) in r.gates.items()]
    lines += ["", f"## Champion: `{r.champion.label}`", "",
              "Chosen by the frozen parsimony walk (a richer signal set replaces a simpler "
              "one only if its DSR is strictly higher), then highest DSR across cells.", "",
              head, sep, _row("champion", r.champion_metrics)]
    lines += [_row(k, v) for k, v in r.controls.items()]
    lines += ["", f"- Deflated Sharpe {r.dsr.deflated_sharpe_ratio:.3f}; expected max Sharpe "
              f"of {r.n_trials} null trials {r.dsr.benchmark_sharpe * math.sqrt(365):.2f} "
              f"annualized", f"- PBO {r.pbo.pbo:.3f} over {r.pbo.n_splits} CSCV splits "
              f"(degradation slope {r.pbo.performance_degradation_slope:+.2f})",
              f"- CPCV: {r.cpcv.n_splits} splits ({r.cpcv.n_groups} groups, "
              f"{r.cpcv.test_groups} test, {r.cpcv.embargo}-day embargo)", "",
              "## Parsimony walk (DSR per cell)", "",
              "| Cell | trend | +breakout | +volume | +crowding | Pick |",
              "|---|---|---|---|---|---|"]
    for cell, pick in r.cell_picks.items():
        u, reb = cell.split()
        row = [t for t in r.trials if t.universe == u and t.rebalance == reb]
        lines.append(f"| {cell} | " + " | ".join(f"{t.dsr:.3f}" for t in row)
                     + f" | {'+'.join(pick.config.signals)} |")
    lines += ["", "## Cost sensitivity (champion)", "", head, sep]
    lines += [_row(k, v) for k, v in r.sensitivity.items()]
    arms = list(r.yearly)
    years = sorted({y for v in r.yearly.values() for y in v})
    lines += ["", "## Calendar-year returns", "", "| Year | " + " | ".join(arms) + " |",
              "|---" * (len(arms) + 1) + "|"]
    lines += [f"| {y} | " + " | ".join(format_pct(r.yearly[a].get(y, 0.0)) for a in arms) + " |"
              for y in years]
    lines += ["", "## All 16 registered trials (daily-compounded, decision costs)", "",
              "| Trial | Sharpe | CAGR | Max DD | Turnover/yr | DSR |", "|---|---|---|---|---|---|"]
    for t in sorted(r.trials, key=lambda t: -t.dsr):
        m = _daily_metrics(t.daily, t.backtest, t.days)
        lines.append(f"| {t.label} | {m['sharpe_annual']:.2f} | {format_pct(m['cagr'])} "
                     f"| {format_pct(m['max_drawdown'])} | {m['turnover_annual']:.1f}x "
                     f"| {t.dsr:.3f} |")
    lines += ["", "## Data notes", ""]
    lines += [f"- {sym}: {n} missing 4h bars filled flat (exchange downtime)"
              for sym, n in sorted(r.filled_bars.items()) if n]
    lines += [f"- funding {sym}: {cov}" for sym, cov in r.funding_coverage.items()]
    lines += ["- The funding archive publishes finished months only: crowding decisions in "
              "the final partial month use the last archived events (stale, never future).",
              "", "## Pre-registered prediction", "", s.prediction, "", "## Caveats", ""]
    lines += [f"- {c}" for c in s.caveats]
    lines.append("")
    return "\n".join(lines)
