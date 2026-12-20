"""Cash-and-carry paper cycle on Kraken's own live data (paper only).

Runs the H9 rule that passed config/research/carry-basis-study-v1.json
(docs/research/carry-basis-study-v1.md) forward on paper, using the decision
venue's public data: Kraken spot last prices, Kraken Futures mark prices and
Kraken's hourly funding history. One cycle:

1. accrue funding on open pairs for every hourly funding event since the last
   cycle (a short receives positive funding);
2. once per UTC day, decide per symbol with the SAME signal function as the
   study (``carry.annualized_funding``): open when trailing-72h funding is at
   or above the entry threshold, close when it turns negative;
3. sanity freezes per symbol: stale funding feed (> 3h), spot/perp basis
   beyond the limit (no new pair opens); a drawdown halt closes every pair
   and latches;
4. fills are simulated with ``PaperExchange`` at the Kraken spot and futures
   cost presets; every leg is audited before state is saved atomically.

No credentials, no order routing: ExecutionMode has one member.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from quant_platform.execution.cyclelock import cycle_lock
from quant_platform.execution.paper import ExecutionMode, PaperExchange
from quant_platform.execution.session import AuditRecord, ExecutionAudit
from quant_platform.portfolio.carry import NOTIONAL_FRACTION, annualized_funding
from quant_platform.portfolio.costs import COST_PRESETS
from quant_platform.portfolio.paper import (
    PortfolioCycleError,
    PortfolioTracking,
    validate_starting_cash,
)
from quant_platform.risk.engine import OrderRequest, Side

CARRY_STATE_VERSION = 1
FUNDING_STALE_AFTER = timedelta(hours=3)


class CarryMarket(Protocol):
    """Live (or replayed) venue data the cycle reads."""

    def funding(self, symbol: str) -> list[tuple[str, float]]: ...
    def spot_price(self, symbol: str) -> float: ...
    def perp_mark(self, symbol: str) -> float: ...


class CarryRisk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    drawdown_halt_pct: float = Field(gt=0, le=50)
    max_basis_pct: float = Field(gt=0, le=10)


class CarryCandidate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    description: str = Field(max_length=2000)
    sleeve: str = Field(pattern="^carry$")
    universe: tuple[str, ...] = Field(min_length=1, max_length=20)
    entry_annual: float = Field(gt=0, le=5)
    window_hours: float = Field(default=72.0, gt=0)
    spot_costs: str
    perp_costs: str
    risk: CarryRisk
    tracking: PortfolioTracking
    tier: str = Field(default="candidate", pattern="^candidate$")

    @field_validator("spot_costs", "perp_costs")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in COST_PRESETS:
            raise ValueError(f"unknown cost preset {v!r}")
        return v


def load_carry_candidate(path: Path | str) -> CarryCandidate:
    path = Path(path)
    try:
        return CarryCandidate.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise PortfolioCycleError(f"{path.name}: refused: {exc}") from exc


class CarryPair(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    spot_units: float = Field(gt=0)
    perp_units: float = Field(gt=0)  # size of the SHORT
    perp_entry: float = Field(gt=0)
    opened_at: str


class CarryState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = CARRY_STATE_VERSION
    candidate_id: str
    updated_at: datetime
    starting_cash: float = Field(gt=0)
    cash: float
    pairs: dict[str, CarryPair] = Field(default_factory=dict)
    peak_equity: float = Field(gt=0)
    last_cycle_at: str | None = None
    last_decision_day: str | None = None
    funding_received: float = 0.0
    cycle_count: int = Field(default=0, ge=0)
    halted: bool = False


class CarryStateStore:
    """Atomic JSON state. Missing = first run; corrupt = refuse, never reset."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def load(self) -> CarryState | None:
        if not self.path.exists():
            return None
        try:
            state = CarryState.model_validate_json(self.path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError) as exc:
            raise PortfolioCycleError(
                f"carry state {self.path} is invalid: {exc}. Refusing to reset; inspect it "
                f"against the audit trail and repair or archive it."
            ) from exc
        if state.version != CARRY_STATE_VERSION:
            raise PortfolioCycleError(f"carry state version {state.version} unsupported")
        return state

    def save(self, state: CarryState) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.path)


class CarryCycleReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidate_id: str
    ran_at: str
    action: str  # decided | marked | halted
    equity: float
    drawdown_pct: float
    funding_accrued: float
    signals: dict[str, float | None]
    active: list[str]
    opened: list[str]
    closed: list[str]
    frozen: dict[str, str]

    def summary_line(self) -> str:
        sig = ", ".join(f"{s}:{'n/a' if v is None else f'{v:.0%}'}" for s, v in self.signals.items())
        if not sig:
            sig = ("not evaluated (already decided today)" if self.action == "marked"
                   else "not evaluated (halted)")
        moves = ""
        if self.opened or self.closed:
            moves = f" | opened {self.opened or '-'} closed {self.closed or '-'}"
        frozen = f" | frozen {self.frozen}" if self.frozen else ""
        return (f"{self.candidate_id} | {self.action} | equity {self.equity:.2f} | dd "
                f"{self.drawdown_pct:.2f}% | funding +{self.funding_accrued:.2f} | active "
                f"{self.active or 'none'}{moves}{frozen} | funding/yr {sig}")


def _equity(cash: float, pairs: dict[str, CarryPair], spot: dict, mark: dict) -> float:
    return cash + math.fsum(
        p.spot_units * spot[s] + p.perp_units * (p.perp_entry - mark[s]) for s, p in pairs.items()
    )


def run_carry_cycle(
    candidate_path: Path | str,
    state_path: Path | str,
    audit_path: Path | str,
    market: CarryMarket,
    starting_cash: float = 10_000.0,
    now: datetime | None = None,
) -> CarryCycleReport:
    """One cycle under an exclusive per-state lock (execution.cyclelock)."""
    validate_starting_cash(starting_cash)
    with cycle_lock(state_path):
        return _run_carry_cycle(candidate_path, state_path, audit_path, market,
                                starting_cash, now)


def _run_carry_cycle(
    candidate_path: Path | str,
    state_path: Path | str,
    audit_path: Path | str,
    market: CarryMarket,
    starting_cash: float,
    now: datetime | None,
) -> CarryCycleReport:
    now = now or datetime.now(timezone.utc)
    stamp_now = now.strftime("%Y-%m-%dT%H:%M")
    today = now.strftime("%Y-%m-%d")
    cand = load_carry_candidate(candidate_path)
    store = CarryStateStore(state_path)
    state = store.load() or CarryState(
        candidate_id=cand.id, updated_at=now, starting_cash=starting_cash, cash=starting_cash,
        peak_equity=starting_cash)
    if state.candidate_id != cand.id:
        raise PortfolioCycleError(f"state belongs to {state.candidate_id!r}, not {cand.id!r}")
    if set(state.pairs) - set(cand.universe):
        raise PortfolioCycleError("state holds pairs outside the candidate universe")

    spot = {s: market.spot_price(s) for s in cand.universe}
    mark = {s: market.perp_mark(s) for s in cand.universe}
    funding = {s: market.funding(s) for s in cand.universe}
    cash = state.cash
    pairs = dict(state.pairs)

    # 1. accrue funding for events since the last cycle (short receives positive)
    accrued = 0.0
    since = state.last_cycle_at or stamp_now
    for s, pair in pairs.items():
        got = math.fsum(r for t, r in funding[s] if since < t <= stamp_now)
        accrued += got * pair.perp_units * mark[s]
    cash += accrued

    equity = _equity(cash, pairs, spot, mark)
    peak = max(state.peak_equity, equity)
    drawdown_pct = (equity / peak - 1.0) * 100.0
    audit = ExecutionAudit(audit_path)
    spot_c, perp_c = COST_PRESETS[cand.spot_costs], COST_PRESETS[cand.perp_costs]
    spot_x = PaperExchange(fee_rate=spot_c.fee_rate, slippage_rate=spot_c.slippage_rate)
    perp_x = PaperExchange(fee_rate=perp_c.fee_rate, slippage_rate=perp_c.slippage_rate)

    def record(symbol: str, side: Side, fill, detail: str) -> None:
        audit.append(AuditRecord(
            mode=ExecutionMode.PAPER, tier=cand.tier, strategy_id=cand.id, symbol=symbol,
            side=side, requested_notional=round(fill.requested_notional, 8), approved=True,
            approved_notional=round(fill.requested_notional, 8),
            checks=[{"name": "carry_rule", "passed": True, "detail": detail}],
            fill=fill.model_dump(mode="json"), equity_after=None))

    def close(s: str, why: str) -> None:
        nonlocal cash
        p = pairs.pop(s)
        sell = spot_x.execute(OrderRequest(strategy_id=cand.id, symbol=s, side=Side.SELL,
                                           notional=p.spot_units * spot[s]), spot[s],
                              quantity=p.spot_units)
        cover = perp_x.execute(OrderRequest(strategy_id=cand.id, symbol=f"{s}:PERP",
                                            side=Side.BUY, notional=p.perp_units * mark[s]),
                               mark[s], quantity=p.perp_units)
        cash += sell.quantity * sell.fill_price - sell.fee
        cash += p.perp_units * (p.perp_entry - cover.fill_price) - cover.fee
        record(s, Side.SELL, sell, f"close: {why}")
        record(f"{s}:PERP", Side.BUY, cover, f"close short: {why}")

    signals: dict[str, float | None] = {}
    opened: list[str] = []
    closed_now: list[str] = []
    frozen: dict[str, str] = {}
    halted = state.halted
    action = "marked"

    if not halted and drawdown_pct <= -cand.risk.drawdown_halt_pct:
        for s in sorted(pairs):
            close(s, f"drawdown {drawdown_pct:.2f}% breached halt")
            closed_now.append(s)
        halted = True
        action = "halted"
    elif halted:
        action = "halted"
    elif state.last_decision_day != today:
        action = "decided"
        slot = equity / len(cand.universe)
        for s in cand.universe:
            stamps = [t for t, _ in funding[s]]
            rates = [r for _, r in funding[s]]
            x = annualized_funding(stamps, rates, stamp_now, cand.window_hours)
            signals[s] = x
            if not stamps or now - datetime.fromisoformat(stamps[-1]).replace(
                    tzinfo=timezone.utc) > FUNDING_STALE_AFTER:
                frozen[s] = "funding feed stale"
                continue
            if s in pairs:
                if x is None or x < 0:
                    close(s, f"funding {x if x is None else round(x, 4)} < 0")
                    closed_now.append(s)
                continue
            basis = abs(mark[s] / spot[s] - 1.0) * 100.0
            if x is None or x < cand.entry_annual:
                continue
            if basis > cand.risk.max_basis_pct:
                frozen[s] = f"basis {basis:.2f}% > {cand.risk.max_basis_pct}%"
                continue
            notional = slot * NOTIONAL_FRACTION
            margin = slot - notional
            if cash - notional * (1 + spot_c.per_side + perp_c.per_side) < margin:
                frozen[s] = "insufficient cash for spot leg plus margin"
                continue
            buy = spot_x.execute(OrderRequest(strategy_id=cand.id, symbol=s, side=Side.BUY,
                                              notional=notional), spot[s])
            short = perp_x.execute(OrderRequest(strategy_id=cand.id, symbol=f"{s}:PERP",
                                                side=Side.SELL,
                                                notional=buy.quantity * mark[s]),
                                   mark[s], quantity=buy.quantity)
            cash -= buy.requested_notional + buy.fee + short.fee
            pairs[s] = CarryPair(spot_units=buy.quantity, perp_units=short.quantity,
                                 perp_entry=short.fill_price, opened_at=stamp_now)
            record(s, Side.BUY, buy, f"open: funding {x:.1%}/yr >= {cand.entry_annual:.0%}")
            record(f"{s}:PERP", Side.SELL, short, "open short leg (delta-neutral)")
            opened.append(s)

    if cash < -1e-6:
        raise PortfolioCycleError("invariant violated: negative cash")
    eq = _equity(cash, pairs, spot, mark)
    report = CarryCycleReport(
        candidate_id=cand.id, ran_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"), action=action,
        equity=round(eq, 2), drawdown_pct=round((eq / max(peak, eq) - 1.0) * 100.0, 3),
        funding_accrued=round(accrued, 4), signals=signals, active=sorted(pairs),
        opened=opened, closed=closed_now, frozen=frozen)
    sidecar = Path(audit_path).parent
    sidecar.mkdir(parents=True, exist_ok=True)
    with (sidecar / f"{cand.id}-decisions.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(report.model_dump()) + "\n")
    store.save(CarryState(
        candidate_id=cand.id, updated_at=now, starting_cash=state.starting_cash,
        cash=round(cash, 8), pairs=pairs, peak_equity=round(max(peak, eq), 8),
        last_cycle_at=stamp_now,
        last_decision_day=today if action == "decided" else state.last_decision_day,
        funding_received=round(state.funding_received + accrued, 8),
        cycle_count=state.cycle_count + 1, halted=halted))
    return report
