"""Portfolio paper cycle: live daily data -> TSMOM weights -> risk overlay -> paper fills.

One cycle, run shortly after the UTC daily close:

1. load the portfolio candidate (ADR-0006 candidate tier: unvalidated,
   pre-registered prediction, PAPER ONLY) and its persisted state;
2. fetch public daily klines; the forming bar's close is the live price,
   every signal input is a CLOSED bar;
3. compute target weights with the single shared implementation
   (``tsmom.target_weights``) - identical to the research backtest;
4. apply the deterministic, non-bypassable risk overlay: data-sanity freeze,
   drawdown de-risking, drawdown halt, per-asset/gross caps (from the
   config), no leverage, cash-limited buys, minimum trade size;
5. execute each rebalance trade through ``PaperExchange``:
   - ``execution: "taker"``: immediately at the live price, taker costs;
   - ``execution: "maker-first"`` (pre-registered E1 rule, adopted after
     docs/research/execution-maker-first-study-v1.md passed): post a limit at
     the live price (= the day's open) and settle it on the NEXT cycle from
     that day's closed bar - maker fill at the limit iff the bar traded
     through it by ``trade_through_bp``, else a taker fill at the bar's
     close. Risk-overlay halts never wait: they always execute as taker;
6. append one audit record per fill, then save state atomically (audit
   before state, same crash-detectability rule as M9).

Idempotent per closed bar: a second run on the same daily bar only marks to
market. A halted sleeve stays flat until a human archives the state file.
No API keys, no order routing to any venue: ExecutionMode has one member.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from quant_platform.execution.cyclelock import cycle_lock
from quant_platform.execution.paper import ExecutionMode, PaperAccount, PaperExchange
from quant_platform.execution.session import AuditRecord, ExecutionAudit
from quant_platform.portfolio.costs import COST_PRESETS
from quant_platform.portfolio.tsmom import TsmomConfig, apply_rebalance_band, target_weights
from quant_platform.risk.engine import OrderRequest, Side

STATE_VERSION = 2
MAX_DAILY_JUMP_PCT = 40.0  # a daily close-to-close move beyond this freezes the cycle
DAY = timedelta(days=1)


class PortfolioCycleError(Exception):
    """The cycle refused to run. The message states why; nothing was changed."""


class PortfolioRisk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    drawdown_derisk_pct: float = Field(gt=0, le=50, description="halve exposure beyond this")
    drawdown_halt_pct: float = Field(gt=0, le=80, description="go flat and stay flat")
    min_trade_notional: float = Field(default=10.0, ge=0)


class PortfolioTracking(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    prediction: str = Field(min_length=40, max_length=2000)
    registered_by: str = Field(min_length=1)
    registered_date: str
    hypothesis: str | None = None
    journal_ref: str | None = None


class PortfolioExecution(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: str = Field(default="taker", pattern="^(taker|maker-first)$")
    maker_costs: str | None = None
    trade_through_bp: float = Field(default=5.0, ge=0, le=100)

    @model_validator(mode="after")
    def _maker_costs(self) -> PortfolioExecution:
        if self.mode == "maker-first" and self.maker_costs not in COST_PRESETS:
            raise ValueError("maker-first execution needs a known maker_costs preset")
        return self


class PortfolioCandidate(BaseModel):
    """A weight-based sleeve under forward test on paper (candidate tier only)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    description: str = Field(max_length=2000)
    sleeve: str = Field(pattern="^tsmom$")
    universe: tuple[str, ...] = Field(min_length=1, max_length=20)
    config: TsmomConfig
    risk: PortfolioRisk
    costs: str  # taker preset: immediate fills, maker-first fallbacks, halts
    execution: PortfolioExecution = Field(default_factory=PortfolioExecution)
    tracking: PortfolioTracking
    tier: str = Field(default="candidate", pattern="^candidate$")

    @field_validator("costs")
    @classmethod
    def _known_costs(cls, v: str) -> str:
        if v not in COST_PRESETS:
            raise ValueError(f"unknown cost preset {v!r}")
        return v

    @field_validator("config")
    @classmethod
    def _spot_only(cls, v: TsmomConfig) -> TsmomConfig:
        if not v.long_only:
            raise ValueError("paper portfolio sleeves are spot long/cash only (long_only=true)")
        return v

    @field_validator("universe")
    @classmethod
    def _symbols(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(v)) != len(v) or any(not s.isalnum() or not s.isupper() for s in v):
            raise ValueError("universe must be unique upper-case alphanumeric symbols")
        return v


def load_portfolio_candidate(path: Path | str) -> PortfolioCandidate:
    path = Path(path)
    try:
        return PortfolioCandidate.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise PortfolioCycleError(f"{path.name}: refused: {exc}") from exc


class PendingOrder(BaseModel):
    """A maker-first limit resting through ``fill_day`` (settled next cycle)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    side: Side
    limit_price: float = Field(gt=0)
    quantity: float | None = Field(default=None, gt=0)  # sells: exact units
    notional: float | None = Field(default=None, gt=0)  # buys: quote amount
    fill_day: str  # UTC date of the bar the limit rests in
    reason: str = ""

    @model_validator(mode="after")
    def _shape(self) -> PendingOrder:
        if (self.side is Side.SELL) != (self.quantity is not None) or (
            (self.side is Side.BUY) != (self.notional is not None)
        ):
            raise ValueError("sells carry quantity, buys carry notional")
        return self


class PortfolioState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = STATE_VERSION
    candidate_id: str
    candidate_version: str
    updated_at: datetime
    starting_cash: float = Field(gt=0)
    cash: float
    units: dict[str, float] = Field(default_factory=dict)
    peak_equity: float = Field(gt=0)
    last_decision_bar: str | None = None
    cycle_count: int = Field(default=0, ge=0)
    halted: bool = False
    pending: tuple[PendingOrder, ...] = ()


class PortfolioStateStore:
    """Atomic JSON state. Missing = first run; corrupt = refuse, never reset."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def load(self) -> PortfolioState | None:
        if not self.path.exists():
            return None
        try:
            state = PortfolioState.model_validate_json(self.path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError) as exc:
            raise PortfolioCycleError(
                f"portfolio state {self.path} is invalid: {exc}. Refusing to reset; "
                f"inspect it against the audit trail and repair or archive it."
            ) from exc
        if state.version != STATE_VERSION:
            raise PortfolioCycleError(f"state version {state.version} != {STATE_VERSION}")
        return state

    def save(self, state: PortfolioState) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.path)


class PortfolioCycleReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidate_id: str
    ran_at: str
    decision_bar: str
    action: str  # rebalanced | marked | frozen | halted
    reason: str
    equity: float  # after this cycle's trades
    equity_pre_trade: float  # marked at the live price before any trade
    drawdown_pct: float
    target_weights: dict[str, float]
    weights_after: dict[str, float]
    orders: int
    settled: int = 0  # maker-first limits from the previous cycle settled now
    maker_fills: int = 0
    trend_strength: dict[str, float] = Field(default_factory=dict)  # signal diagnostics
    ex_ante_vol_annual: float | None = None

    def summary_line(self) -> str:
        w = ", ".join(f"{s}:{v:.2f}" for s, v in self.weights_after.items() if v)
        settled = f" | settled {self.settled} ({self.maker_fills} maker)" if self.settled else ""
        return (
            f"{self.candidate_id} bar {self.decision_bar} | {self.action} ({self.reason}) "
            f"| orders {self.orders}{settled} | equity {self.equity:.2f} "
            f"| dd {self.drawdown_pct:.1f}% | {w or 'all cash'}"
        )


def _aligned_closes(
    closed: dict[str, list], decision_bar: str, n: int
) -> dict[str, list[float | None]]:
    """Closes on the n calendar days ending at decision_bar; None where absent."""
    end = datetime.fromisoformat(decision_bar)
    calendar = [(end - DAY * (n - 1 - i)).strftime("%Y-%m-%d") for i in range(n)]
    out = {}
    for symbol, bars in closed.items():
        by_date = {b.open_time.strftime("%Y-%m-%d"): b.close for b in bars}
        series: list[float | None] = [by_date.get(d) for d in calendar]
        first = next((i for i, v in enumerate(series) if v is not None), None)
        if first is not None and any(v is None for v in series[first:]):
            raise PortfolioCycleError(f"{symbol}: gap in daily closes inside the window")
        out[symbol] = series
    return out


def _sanity(closed: dict[str, list], now: datetime) -> tuple[str | None, list[dict]]:
    """Common closed decision bar + freshness + jump checks (fail-closed freeze)."""
    checks = []
    last_dates = {s: bars[-1].open_time.strftime("%Y-%m-%d") for s, bars in closed.items()}
    decision_bar = max(last_dates.values())
    stale = sorted(s for s, d in last_dates.items() if d != decision_bar)
    checks.append({"name": "common_decision_bar", "passed": not stale,
                   "detail": f"last closed bar {decision_bar}; lagging: {stale or 'none'}"})
    age_h = (now - datetime.fromisoformat(decision_bar).replace(tzinfo=timezone.utc)
             ).total_seconds() / 3600
    checks.append({"name": "bar_freshness", "passed": age_h <= 72,
                   "detail": f"decision bar opened {age_h:.0f}h ago (limit 72h)"})
    for symbol, bars in sorted(closed.items()):
        if len(bars) >= 2:
            move = abs(bars[-1].close / bars[-2].close - 1.0) * 100
            checks.append({"name": f"price_jump:{symbol}", "passed": move <= MAX_DAILY_JUMP_PCT,
                           "detail": f"{move:.1f}% (limit {MAX_DAILY_JUMP_PCT}%)"})
    return decision_bar, checks


def _audit_fill(audit: ExecutionAudit, candidate: PortfolioCandidate, symbol: str, side: Side,
                requested: float, fill, check: dict, equity_after: float) -> None:
    audit.append(AuditRecord(
        mode=ExecutionMode.PAPER, tier=candidate.tier, strategy_id=candidate.id,
        symbol=symbol, side=side, requested_notional=round(requested, 8), approved=True,
        approved_notional=round(fill.requested_notional, 8), checks=[check],
        fill=fill.model_dump(mode="json"), equity_after=round(equity_after, 8)))


def _settle_pending(
    pending: tuple[PendingOrder, ...],
    closed: dict[str, list],
    account: PaperAccount,
    candidate: PortfolioCandidate,
    audit: ExecutionAudit,
    price: dict[str, float],
) -> tuple[list[PendingOrder], int, int]:
    """Settle limits whose resting day has closed: (still pending, settled, maker fills).

    Sells settle before buys so freed cash funds the buys; a buy is capped by
    the cash available at settlement (no leverage, ever)."""
    taker = COST_PRESETS[candidate.costs]
    maker = COST_PRESETS[candidate.execution.maker_costs or candidate.costs]
    tt = candidate.execution.trade_through_bp / 10_000.0
    keep: list[PendingOrder] = []
    settled = maker_fills = 0
    for order in sorted(pending, key=lambda o: o.side is Side.BUY):
        bar = next((b for b in closed[order.symbol]
                    if b.open_time.strftime("%Y-%m-%d") == order.fill_day), None)
        if bar is None:
            keep.append(order)
            continue
        if order.side is Side.BUY:
            through = bar.low <= order.limit_price * (1.0 - tt)
        else:
            through = bar.high >= order.limit_price * (1.0 + tt)
        px = order.limit_price if through else bar.close
        model = maker if through else taker
        exchange = PaperExchange(fee_rate=model.fee_rate, slippage_rate=model.slippage_rate)
        check = {"name": "maker_first", "passed": True,
                 "detail": (f"limit {order.limit_price:g} {'traded through' if through else 'missed'}"
                            f" on {order.fill_day}; {'maker at limit' if through else 'taker at close'}"
                            f"; {order.reason}")}
        if order.side is Side.SELL:
            qty = min(order.quantity or 0.0, account.positions.get(order.symbol, 0.0))
            if qty <= 0:
                continue
            fill = exchange.execute(OrderRequest(strategy_id=candidate.id, symbol=order.symbol,
                                                 side=Side.SELL, notional=qty * px), px,
                                    quantity=qty)
            requested = qty * px
        else:
            budget = account.cash / (1.0 + model.per_side)
            notional = min(order.notional or 0.0, budget)
            if notional < max(candidate.risk.min_trade_notional, 1e-9):
                continue
            fill = exchange.execute(OrderRequest(strategy_id=candidate.id, symbol=order.symbol,
                                                 side=Side.BUY, notional=notional), px)
            requested = order.notional or 0.0
        account.apply(fill)
        settled += 1
        maker_fills += int(through)
        _audit_fill(audit, candidate, order.symbol, order.side, requested, fill, check,
                    account.equity(price))
    return keep, settled, maker_fills


def validate_starting_cash(starting_cash: float) -> None:
    if not (math.isfinite(starting_cash) and starting_cash > 0):
        raise PortfolioCycleError(
            f"starting cash must be a positive finite amount, got {starting_cash!r}"
        )


def run_portfolio_cycle(
    candidate_path: Path | str,
    state_path: Path | str,
    audit_path: Path | str,
    client,
    starting_cash: float = 10_000.0,
    now: datetime | None = None,
) -> PortfolioCycleReport:
    """One cycle under an exclusive per-state lock (execution.cyclelock): a
    concurrent run on the same state refuses with CycleLockBusy instead of
    racing the read-modify-write of state."""
    validate_starting_cash(starting_cash)
    with cycle_lock(state_path):
        return _run_portfolio_cycle(candidate_path, state_path, audit_path, client,
                                    starting_cash, now)


def _run_portfolio_cycle(
    candidate_path: Path | str,
    state_path: Path | str,
    audit_path: Path | str,
    client,
    starting_cash: float,
    now: datetime | None,
) -> PortfolioCycleReport:
    now = now or datetime.now(timezone.utc)
    candidate = load_portfolio_candidate(candidate_path)
    store = PortfolioStateStore(state_path)
    state = store.load()
    if state is None:
        state = PortfolioState(
            candidate_id=candidate.id, candidate_version=candidate.version, updated_at=now,
            starting_cash=starting_cash, cash=starting_cash, peak_equity=starting_cash,
        )
    if state.candidate_id != candidate.id:
        raise PortfolioCycleError(
            f"state belongs to {state.candidate_id!r}, not {candidate.id!r} - refusing"
        )
    unknown = sorted(({*state.units} | {o.symbol for o in state.pending})
                     - set(candidate.universe))
    if unknown:
        raise PortfolioCycleError(
            f"state holds {unknown} outside the candidate universe - close them explicitly"
        )

    # 1. data: closed bars for signals, forming bar close as the live price
    need = candidate.config.history_required
    closed: dict[str, list] = {}
    price: dict[str, float] = {}
    for symbol in candidate.universe:
        bars = client.klines(symbol, "1d", limit=min(1000, need + 10),
                             include_unclosed=True, now=now)
        done = [b for b in bars if b.close_time <= now]
        if len(done) < 2:
            raise PortfolioCycleError(f"{symbol}: need at least 2 closed daily bars")
        closed[symbol] = done
        # forming bar's close = live price; if the venue returned no forming bar
        # (halted market) the freshness check below freezes the cycle anyway
        price[symbol] = bars[-1].close

    account = PaperAccount(state.starting_cash)
    account.cash = state.cash
    account.positions = dict(state.units)
    audit = ExecutionAudit(audit_path)

    # 2. settle yesterday's maker-first limits from yesterday's closed bar
    pending, settled, maker_fills = _settle_pending(
        state.pending, closed, account, candidate, audit, price)

    equity = account.equity(price)
    peak = max(state.peak_equity, equity)
    drawdown_pct = (equity / peak - 1.0) * 100.0
    current_w = {s: account.notional(s, price[s]) / equity for s in candidate.universe}

    decision_bar, checks = _sanity(closed, now)

    diagnostics: dict = {"settled": settled, "maker_fills": maker_fills}
    new_pending: list[PendingOrder] = list(pending)

    def finish(action: str, reason: str, target: dict[str, float], orders: int,
               decided: bool, halted: bool) -> PortfolioCycleReport:
        eq = account.equity(price)
        new_state = PortfolioState(
            candidate_id=candidate.id, candidate_version=candidate.version, updated_at=now,
            starting_cash=state.starting_cash, cash=round(account.cash, 8),
            units={s: round(q, 12) for s, q in account.positions.items()},
            peak_equity=round(max(peak, eq), 8),
            last_decision_bar=decision_bar if decided else state.last_decision_bar,
            cycle_count=state.cycle_count + 1, halted=halted, pending=tuple(new_pending),
        )
        report = PortfolioCycleReport(
            candidate_id=candidate.id, ran_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            decision_bar=decision_bar, action=action, reason=reason, equity=round(eq, 2),
            equity_pre_trade=round(equity, 8),
            drawdown_pct=round((eq / max(peak, eq) - 1.0) * 100.0, 2),
            target_weights={s: round(w, 6) for s, w in target.items()},
            weights_after={s: round(account.notional(s, price[s]) / eq, 6)
                           for s in candidate.universe},
            orders=orders,
            **diagnostics,
        )
        sidecar = Path(audit_path).parent
        sidecar.mkdir(parents=True, exist_ok=True)
        with (sidecar / f"{candidate.id}-decisions.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({**report.model_dump(), "checks": checks}) + "\n")
        store.save(new_state)  # after every audit append (crash => audit ahead of state)
        return report

    if state.halted:
        return finish("halted", "drawdown halt latched; archive state to restart",
                      dict.fromkeys(candidate.universe, 0.0), 0, False, True)
    if state.last_decision_bar == decision_bar:
        return finish("marked", "already decided on this bar", current_w, 0, False, False)
    if not all(c["passed"] for c in checks):
        failed = "; ".join(c["detail"] for c in checks if not c["passed"])
        return finish("frozen", f"data sanity: {failed}", current_w, 0, False, False)
    if pending:
        return finish("frozen", f"{len(pending)} limit order(s) could not be settled: their "
                      f"day has no closed bar", current_w, 0, False, False)

    # 3. signal: the shared implementation, on closed bars only
    window = _aligned_closes(closed, decision_bar, need + 5)
    decision = target_weights(window, candidate.config)
    target = dict(decision.weights)
    diagnostics["trend_strength"] = {s: round(a.strength, 4) for s, a in decision.assets.items()}
    diagnostics["ex_ante_vol_annual"] = round(decision.ex_ante_vol_annual_uncapped, 4)

    # 4. deterministic risk overlay (only ever reduces exposure)
    halted = drawdown_pct <= -candidate.risk.drawdown_halt_pct
    reason = "rebalance"
    if halted:
        target = dict.fromkeys(target, 0.0)
        reason = f"drawdown {drawdown_pct:.1f}% breached halt -{candidate.risk.drawdown_halt_pct}%"
    elif drawdown_pct <= -candidate.risk.drawdown_derisk_pct:
        target = {s: w * 0.5 for s, w in target.items()}
        reason = f"drawdown {drawdown_pct:.1f}% beyond -{candidate.risk.drawdown_derisk_pct}%: half risk"
    target = apply_rebalance_band(current_w, target, candidate.config.rebalance_band)

    # 5. orders: sells first (frees cash), buys capped by available cash.
    #    maker-first posts limits for next-cycle settlement; halts never wait.
    immediate = halted or candidate.execution.mode == "taker"
    costs = COST_PRESETS[candidate.costs]
    exchange = PaperExchange(fee_rate=costs.fee_rate, slippage_rate=costs.slippage_rate)
    today = now.strftime("%Y-%m-%d")
    deltas = {s: (target.get(s, 0.0) - current_w[s]) * equity for s in candidate.universe}
    cash_after_sells = account.cash
    orders = 0
    for symbol in sorted(deltas, key=lambda s: deltas[s]):  # most negative (sells) first
        delta = deltas[symbol]
        if abs(delta) < candidate.risk.min_trade_notional and target.get(symbol, 0.0) != 0.0:
            continue
        side = Side.BUY if delta > 0 else Side.SELL
        held = account.positions.get(symbol, 0.0)
        check = {"name": "portfolio_overlay", "passed": True, "detail": reason}
        if side is Side.SELL:
            qty = held if target.get(symbol, 0.0) == 0.0 else min(held, -delta / price[symbol])
            if qty <= 0:
                continue
            if not immediate:
                new_pending.append(PendingOrder(symbol=symbol, side=side,
                                                limit_price=price[symbol], quantity=qty,
                                                fill_day=today, reason=reason))
                cash_after_sells += qty * price[symbol] * (1.0 - costs.per_side)
                orders += 1
                continue
            fill = exchange.execute(
                OrderRequest(strategy_id=candidate.id, symbol=symbol, side=side,
                             notional=qty * price[symbol]), price[symbol], quantity=qty)
        else:
            available = account.cash if immediate else cash_after_sells
            budget = available / (1.0 + costs.per_side)
            notional = min(delta, budget)
            if notional < max(candidate.risk.min_trade_notional, 1e-9):
                if delta >= candidate.risk.min_trade_notional:
                    audit.append(AuditRecord(
                        mode=ExecutionMode.PAPER, tier=candidate.tier, strategy_id=candidate.id,
                        symbol=symbol, side=side, requested_notional=round(delta, 8),
                        approved=False, approved_notional=0.0,
                        checks=[{"name": "cash_available", "passed": False,
                                 "detail": f"needed {delta:.2f}, cash budget {budget:.2f}"}]))
                continue
            if not immediate:
                new_pending.append(PendingOrder(symbol=symbol, side=side,
                                                limit_price=price[symbol], notional=notional,
                                                fill_day=today, reason=reason))
                cash_after_sells -= notional * (1.0 + costs.per_side)
                orders += 1
                continue
            fill = exchange.execute(
                OrderRequest(strategy_id=candidate.id, symbol=symbol, side=side,
                             notional=notional), price[symbol])
        account.apply(fill)
        orders += 1
        _audit_fill(audit, candidate, symbol, side, abs(delta), fill, check,
                    account.equity(price))
    if account.cash < -1e-6 or any(q < -1e-12 for q in account.positions.values()):
        raise PortfolioCycleError("invariant violated: negative cash or short spot position")
    if not math.isfinite(account.equity(price)):
        raise PortfolioCycleError("invariant violated: non-finite equity")
    if halted:
        action = "halted"
    elif orders == 0:
        action = "no-trades"
    else:
        action = "rebalanced" if immediate else "orders-posted"
    return finish(action, reason, target, orders, True, halted)
