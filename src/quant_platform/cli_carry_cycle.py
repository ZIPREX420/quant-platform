"""quant-carry-cycle: run one paper cycle of a cash-and-carry candidate on Kraken data.

    quant-carry-cycle --candidate config/portfolio-candidates/carry-majors-paper.json

Reads only Kraken's public endpoints (spot ticker, futures marks, funding
history). Schedule it daily shortly after 00:00 UTC; extra runs only accrue
funding and mark to market. Paper only. Exit codes: 0 ok, 2 refused.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

from quant_platform.data.kraken_futures import (
    FUTURES_BASE_URL,
    KRAKEN_PERPS,
    KrakenFuturesError,
    fetch_kraken_funding,
    fetch_mark_prices,
)
from quant_platform.data.kraken_spot import (
    KRAKEN_SPOT_PAIRS,
    SPOT_BASE_URL,
    KrakenSpotError,
    fetch_last_price,
)
from quant_platform.execution.cyclelock import CycleLockBusy
from quant_platform.portfolio.carry_paper import load_carry_candidate, run_carry_cycle
from quant_platform.portfolio.paper import PortfolioCycleError


class KrakenCarryMarket:
    """CarryMarket over Kraken's public spot and futures endpoints."""

    def __init__(self, spot_client: httpx.Client, futures_client: httpx.Client) -> None:
        self._spot = spot_client
        self._futures = futures_client
        self._marks: dict[str, float] | None = None

    def funding(self, symbol: str) -> list[tuple[str, float]]:
        return fetch_kraken_funding(KRAKEN_PERPS[symbol], client=self._futures)

    def spot_price(self, symbol: str) -> float:
        return fetch_last_price(KRAKEN_SPOT_PAIRS[symbol], client=self._spot)

    def perp_mark(self, symbol: str) -> float:
        if self._marks is None:
            self._marks = fetch_mark_prices(client=self._futures)
        perp = KRAKEN_PERPS[symbol]
        if perp not in self._marks:
            raise KrakenFuturesError(f"no mark price for {perp}")
        return self._marks[perp]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--state-dir", type=Path, default=Path("reports/research/portfolio"))
    parser.add_argument("--starting-cash", type=float, default=10_000.0)
    args = parser.parse_args(argv)
    try:
        cand = load_carry_candidate(args.candidate)
        missing = [s for s in cand.universe if s not in KRAKEN_PERPS or s not in KRAKEN_SPOT_PAIRS]
        if missing:
            raise PortfolioCycleError(f"no Kraken mapping for {missing}")
        with httpx.Client(base_url=SPOT_BASE_URL, timeout=30.0) as spot, \
                httpx.Client(base_url=FUTURES_BASE_URL, timeout=30.0) as fut:
            report = run_carry_cycle(
                args.candidate, args.state_dir / f"{cand.id}-state.json",
                args.state_dir / "carry-executions.jsonl", KrakenCarryMarket(spot, fut),
                starting_cash=args.starting_cash)
    except (PortfolioCycleError, KrakenFuturesError, KrakenSpotError, CycleLockBusy) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(report.summary_line())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
