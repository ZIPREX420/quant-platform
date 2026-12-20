"""quant-portfolio-cycle: run one daily paper cycle for a portfolio candidate.

    quant-portfolio-cycle --candidate config/portfolio-candidates/tsmom-majors-tracker.json

Schedule it once a day shortly after 00:00 UTC (re-runs on the same closed
bar only mark to market). Paper only; public market data only; no keys.
Exit codes: 0 ok, 2 refused (nothing changed).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from quant_platform.data.binance_client import SPOT_BASE_URL, BinanceClient, BinanceClientError
from quant_platform.execution.cyclelock import CycleLockBusy
from quant_platform.portfolio.paper import (
    PortfolioCycleError,
    load_portfolio_candidate,
    run_portfolio_cycle,
)
from quant_platform.portfolio.tsmom import TsmomError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--state-dir", type=Path, default=Path("reports/research/portfolio"))
    parser.add_argument("--starting-cash", type=float, default=10_000.0)
    parser.add_argument("--spot-base-url", default=SPOT_BASE_URL,
                        help="public market-data host (e.g. https://data-api.binance.vision)")
    args = parser.parse_args(argv)
    try:
        candidate = load_portfolio_candidate(args.candidate)
        with BinanceClient(spot_base_url=args.spot_base_url) as client:
            report = run_portfolio_cycle(
                args.candidate,
                args.state_dir / f"{candidate.id}-state.json",
                args.state_dir / "executions.jsonl",
                client,
                starting_cash=args.starting_cash,
            )
    except (PortfolioCycleError, TsmomError, BinanceClientError, CycleLockBusy) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(report.summary_line())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
