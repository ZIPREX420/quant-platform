"""quant-portfolio-replay: run the real paper cycle over history, day by day.

    quant-portfolio-replay --candidate config/portfolio-candidates/tsmom-majors-tracker.json \
        --start 2025-01-01

Uses the daily history cached by quant-portfolio-research (--cache-dir) and a
fresh state directory. Prints how closely the live code path tracks the
research backtest. Exit codes: 0 ok, 2 refused.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from quant_platform.portfolio.paper import PortfolioCycleError, load_portfolio_candidate
from quant_platform.portfolio.replay import ReplayError, replay
from quant_platform.portfolio.research import StudyError
from quant_platform.portfolio.research_execution import build_ohlc_panel, read_daily_ohlc_csv
from quant_platform.portfolio.tsmom import TsmomError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--start", required=True, help="first replay day, YYYY-MM-DD")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/research/daily"))
    parser.add_argument("--state-dir", type=Path, default=None,
                        help="fresh directory for replay state/audit (default: temporary)")
    args = parser.parse_args(argv)
    try:
        candidate = load_portfolio_candidate(args.candidate)
        rows = {}
        for symbol in candidate.universe:
            path = args.cache_dir / f"{symbol}-1d.csv"
            if not path.exists():
                raise ReplayError(f"{path} missing - run quant-portfolio-research first")
            rows[symbol] = read_daily_ohlc_csv(path)
            if not rows[symbol]:
                raise ReplayError(f"{path} has no data rows - re-run quant-portfolio-research "
                                  f"with --refresh")
        panel = build_ohlc_panel(rows)
        state_dir = args.state_dir or Path(tempfile.mkdtemp(prefix="portfolio-replay-"))
        result = replay(args.candidate, panel, rows, args.start, state_dir)
    except (ReplayError, StudyError, PortfolioCycleError, TsmomError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    s = result.summary()
    print(f"replayed {int(s['days'])} days of {candidate.id} from {args.start} "
          f"({int(s['orders'])} paper orders, {int(s['frozen_days'])} frozen days)")
    print(f"  paper path : total {s['replay_total_return'] * 100:+.2f}%  "
          f"max DD {s['replay_max_drawdown'] * 100:.2f}%")
    print(f"  backtest   : total {s['backtest_total_return'] * 100:+.2f}%  "
          f"max DD {s['backtest_max_drawdown'] * 100:.2f}%")
    print(f"  daily correlation {s['correlation']:.4f}, "
          f"tracking error {s['tracking_error_annual'] * 100:.2f}%/yr")
    print(f"  state + audit: {state_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
