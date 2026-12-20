"""Runner for the pre-registered E1 execution study (research tooling).

Compares always-taker execution with the maker-first rule frozen in
config/research/execution-maker-first-study-v1.json on the daily sleeves it
names. No parameter is varied, so nothing is charged to the trial ledger;
the gate is the file's adopt rule. Never imported by an execution path.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field, replace
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from quant_platform.portfolio.backtest import (
    COST_PRESETS,
    ExecutionStats,
    MakerFirstExecution,
    Panel,
    PortfolioBacktest,
    run_tsmom_backtest,
)
from quant_platform.portfolio.research import (
    StudyError,
    build_panel,
    format_pct,
    slice_backtest,
    sub_panel,
)
from quant_platform.portfolio.tsmom import TsmomConfig


class ExecutionStudy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")

    kind: str = Field(pattern="^execution-v1$")
    study_id: str
    registered_by: str
    registered_date: str
    hypothesis: str
    prediction: str
    sleeves: dict
    execution_rule: dict
    periods: dict
    gates: dict

    def sleeve_configs(self) -> dict[str, tuple[list[str], TsmomConfig]]:
        out = {}
        for name, spec in self.sleeves.items():
            cfg = TsmomConfig(
                lookbacks_days=tuple(spec["lookbacks_days"]),
                vol_window_days=spec["vol_window_days"],
                target_vol_annual=spec["target_vol_annual"],
                max_weight_per_asset=spec["max_weight_per_asset"],
                max_gross=spec["max_gross"],
                rebalance_band=spec["rebalance_band"],
            )
            out[name] = (list(spec["universe"]), cfg)
        return out

    @property
    def trade_through(self) -> float:
        return self.execution_rule["trade_through_bp"] / 10_000.0


def load_execution_study(path: Path | str) -> ExecutionStudy:
    return ExecutionStudy.model_validate_json(Path(path).read_text(encoding="utf-8"))


def read_daily_ohlc_csv(path: Path) -> list[tuple[str, float, float, float, float]]:
    """(date, open, high, low, close) rows, date-ascending."""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [(r["date"], float(r["open"]), float(r["high"]), float(r["low"]),
                 float(r["close"])) for r in csv.DictReader(fh)]
    if [r[0] for r in rows] != sorted({r[0] for r in rows}):
        raise StudyError(f"{path.name}: dates not strictly ascending")
    return rows


def build_ohlc_panel(rows_by_symbol) -> Panel:
    base = build_panel({s: [(d, o, c) for d, o, _h, _lo, c in rows]
                        for s, rows in rows_by_symbol.items()})
    highs, lows = {}, {}
    for s, rows in rows_by_symbol.items():
        by_date = {r[0]: r for r in rows}
        highs[s] = tuple(by_date[d][2] if d in by_date else None for d in base.dates)
        lows[s] = tuple(by_date[d][3] if d in by_date else None for d in base.dates)
    return replace(base, highs=highs, lows=lows)


@dataclass
class ArmResult:
    sleeve: str
    taker_full: dict
    maker_full: dict
    taker_recent: dict
    maker_recent: dict
    fill_rate: float
    orders: int


@dataclass
class ExecutionResult:
    study: ExecutionStudy
    data_end: str
    arms: list[ArmResult]
    gates: dict[str, tuple[bool, str]] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(ok for ok, _ in self.gates.values())


def run_execution_study(study: ExecutionStudy, panel: Panel) -> ExecutionResult:
    start = study.periods["results_start"]
    recent = "2025-01-01"
    taker = COST_PRESETS["kraken-spot-taker"]
    maker = COST_PRESETS["kraken-spot-maker"]
    rule = MakerFirstExecution(maker=maker, taker=taker, trade_through=study.trade_through)
    arms = []
    for name, (universe, cfg) in study.sleeve_configs().items():
        sub = sub_panel(panel, universe)
        sub = replace(sub, highs={s: panel.highs[s] for s in universe},  # type: ignore[index]
                      lows={s: panel.lows[s] for s in universe})  # type: ignore[index]
        base: PortfolioBacktest = run_tsmom_backtest(sub, cfg, taker, start)
        stats = ExecutionStats()
        mf = run_tsmom_backtest(sub, cfg, taker, start, execution=rule, stats=stats)
        arms.append(ArmResult(
            sleeve=name,
            taker_full=base.metrics(), maker_full=mf.metrics(),
            taker_recent=slice_backtest(base, recent, None).metrics(),
            maker_recent=slice_backtest(mf, recent, None).metrics(),
            fill_rate=stats.fill_rate, orders=stats.orders,
        ))
    result = ExecutionResult(study=study, data_end=panel.dates[-1], arms=arms)
    for arm in arms:
        for label, t, m in (("full", arm.taker_full, arm.maker_full),
                            ("2025+", arm.taker_recent, arm.maker_recent)):
            result.gates[f"{arm.sleeve} {label}"] = (
                m["sharpe_annual"] > t["sharpe_annual"],
                f"Sharpe {t['sharpe_annual']:.2f} taker -> {m['sharpe_annual']:.2f} maker-first",
            )
    return result


def render_execution_report(r: ExecutionResult) -> str:
    s = r.study
    lines = [
        f"# {s.study_id} - result: {'PASS (adopt maker-first)' if r.passed else 'FAIL'}", "",
        f"Registered {s.registered_date} by {s.registered_by}. Data through {r.data_end}. "
        f"Rule: post-only limit at the fill bar's open, maker fill iff traded through by "
        f"{s.execution_rule['trade_through_bp']} bp, else taker at the close.", "",
        "## Gates", "", "| Arm / window | Result | Detail |", "|---|---|---|",
    ]
    lines += [f"| {k} | {'pass' if ok else 'FAIL'} | {d} |" for k, (ok, d) in r.gates.items()]
    lines += ["", "## Detail", "",
              "| Sleeve | Window | Execution | CAGR | Sharpe | Max DD | Cost drag/yr |",
              "|---|---|---|---|---|---|---|"]
    for a in r.arms:
        for window, t, m in (("full", a.taker_full, a.maker_full),
                             ("2025+", a.taker_recent, a.maker_recent)):
            for label, x in (("taker", t), ("maker-first", m)):
                lines.append(f"| {a.sleeve} | {window} | {label} | {format_pct(x['cagr'])} "
                             f"| {x['sharpe_annual']:.2f} | {format_pct(x['max_drawdown'])} "
                             f"| {x['cost_drag_annual'] * 100:.2f}% |")
    lines += ["", "| Sleeve | Orders | Maker fill rate |", "|---|---|---|"]
    lines += [f"| {a.sleeve} | {a.orders} | {a.fill_rate * 100:.0f}% |" for a in r.arms]
    lines += ["", "## Pre-registered prediction", "", s.prediction, "",
              "## Caveats", "",
              "- Daily OHLC cannot show whether the low came before or after a queue "
              "position would have filled; trade-through by 5 bp is the standard "
              "conservative proxy for queue priority.",
              "- Binance OHLC proxies Kraken's order book.", ""]
    return "\n".join(lines)
