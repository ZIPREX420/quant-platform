"""Cash-and-carry (long spot / short perpetual) simulator for H9.

Transcribes the rule frozen in config/research/carry-basis-study-v1.json:

- decision at 00:00 UTC of day d from funding events stamped strictly
  before it; x = mean of events in the trailing 72h, annualized at the
  symbol's current funding interval (spacing of its last two events);
- open the pair when x >= entry, close it when x < 0;
- one equal capital slot per universe symbol; an active slot holds spot =
  perp-short notional = slot / 1.5 (one third is perp margin, earning 0);
- per active slot and day: f * (spot open-to-open return - perp open-to-open
  return + funding of events stamped in (d 00:00, d+1 00:00]), f = 1/1.5;
  notional reset daily at no cost (stated simplification);
- entry and exit each pay the spot and perp per-side costs on the pair notional.

Research only: never imported by an execution path.
"""
from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from quant_platform.portfolio.costs import CostModel

HOURS_PER_YEAR = 8760.0
NOTIONAL_FRACTION = 1.0 / 1.5


class CarryError(ValueError):
    """The inputs cannot support an honest carry simulation."""


@dataclass(frozen=True)
class CarryBacktest:
    dates: tuple[str, ...]
    returns: tuple[float, ...]  # net daily return on total capital
    funding_income: tuple[float, ...]  # funding component (on capital)
    basis_pnl: tuple[float, ...]  # spot minus perp price component (on capital)
    costs: tuple[float, ...]
    active_slots: tuple[int, ...]


def annualized_funding(
    stamps: Sequence[str], rates: Sequence[float], decision: str, window_hours: float = 72.0
) -> float | None:
    """Mean of events stamped in [decision - 72h, decision), annualized; None if
    fewer than two known events (interval unknown) or none in the window."""
    k = bisect.bisect_left(stamps, decision)  # events strictly before the decision
    if k < 2:
        return None
    lo_stamp = (datetime.fromisoformat(decision) - timedelta(hours=window_hours)).strftime(
        "%Y-%m-%dT%H:%M")
    j = bisect.bisect_left(stamps, lo_stamp, 0, k)
    window = rates[j:k]
    if not window:
        return None
    interval_h = (datetime.fromisoformat(stamps[k - 1])
                  - datetime.fromisoformat(stamps[k - 2])).total_seconds() / 3600.0
    if interval_h <= 0:
        raise CarryError("non-increasing funding timestamps")
    return math.fsum(window) / len(window) * (HOURS_PER_YEAR / interval_h)


def run_carry_backtest(
    spot_opens: Mapping[str, Mapping[str, float]],
    perp_opens: Mapping[str, Mapping[str, float]],
    funding: Mapping[str, Sequence[tuple[str, float]]],
    universe: Sequence[str],
    entry_annual: float,
    spot_costs: CostModel,
    perp_costs: CostModel,
    start: str,
    end: str,
) -> CarryBacktest:
    """Daily carry book over [start, end] (dates of period starts).

    ``spot_opens[s][date]`` / ``perp_opens[s][date]``: daily open prices.
    A symbol can only be active on day d if both legs have opens on d and
    d+1 and its funding history is known.
    """
    if entry_annual <= 0:
        raise CarryError("entry threshold must be positive")
    n_slots = len(universe)
    if n_slots == 0:
        raise CarryError("empty universe")
    stamps = {s: [t for t, _ in funding.get(s, ())] for s in universe}
    rates = {s: [r for _, r in funding.get(s, ())] for s in universe}
    for s in universe:
        if stamps[s] != sorted(stamps[s]):
            raise CarryError(f"{s}: funding not time-ascending")
    day = datetime.fromisoformat(start)
    last = datetime.fromisoformat(end)
    active = dict.fromkeys(universe, False)
    pair_cost = NOTIONAL_FRACTION * (spot_costs.per_side + perp_costs.per_side)
    out = ([], [], [], [], [], [])
    while day <= last:
        d = day.strftime("%Y-%m-%d")
        nxt = (day + timedelta(days=1)).strftime("%Y-%m-%d")
        d_ts, nxt_ts = f"{d}T00:00", f"{nxt}T00:00"
        funding_part = basis_part = cost_part = 0.0
        n_active = 0
        for s in universe:
            tradable = all(x in spot_opens[s] and x in perp_opens[s] for x in (d, nxt))
            x = annualized_funding(stamps[s], rates[s], d_ts) if tradable else None
            was = active[s]
            if not tradable or x is None:
                now_active = False
            elif was:
                now_active = x >= 0.0
            else:
                now_active = x >= entry_annual
            # entering or leaving (incl. a vanished leg forcing an exit) pays both legs
            slot_cost = pair_cost if now_active != was else 0.0
            active[s] = now_active
            if now_active:
                n_active += 1
                spot_ret = spot_opens[s][nxt] / spot_opens[s][d] - 1.0
                perp_ret = perp_opens[s][nxt] / perp_opens[s][d] - 1.0
                lo = bisect.bisect_right(stamps[s], d_ts)
                hi = bisect.bisect_right(stamps[s], nxt_ts)
                fund = math.fsum(rates[s][lo:hi])
                funding_part += NOTIONAL_FRACTION * fund / n_slots
                basis_part += NOTIONAL_FRACTION * (spot_ret - perp_ret) / n_slots
            cost_part += slot_cost / n_slots
        net = funding_part + basis_part - cost_part
        for lst, v in zip(out, (d, net, funding_part, basis_part, cost_part, n_active),
                          strict=True):
            lst.append(v)
        day += timedelta(days=1)
    if len(out[0]) < 2:
        raise CarryError("fewer than 2 days simulated")
    return CarryBacktest(*(tuple(x) for x in out))
