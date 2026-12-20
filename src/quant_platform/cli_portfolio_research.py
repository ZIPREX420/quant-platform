"""quant-portfolio-research: run a pre-registered portfolio-sleeve study.

    quant-portfolio-research --study config/research/tsmom-portfolio-study-v1.json

Fetches (or reuses cached) daily closes, logs every trial to the ledger,
writes a markdown report, and exits 0 on PASS, 3 on FAIL (a failed study is
a valid research outcome, not an error), 2 on refusal.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from quant_platform.data.binance_client import SPOT_BASE_URL, BinanceClient, BinanceClientError
from quant_platform.portfolio.research import (
    StudyError,
    build_panel,
    fetch_daily_history,
    load_study,
    read_daily_csv,
    render_report,
    run_study,
    write_daily_csv,
)
from quant_platform.validation.trial_ledger import LedgerError, TrialLedger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--ledger", type=Path, default=Path("reports/research/trial-ledger.jsonl"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/research/daily"))
    parser.add_argument("--out", type=Path, default=None, help="report path (.md)")
    parser.add_argument("--refresh", action="store_true", help="re-download cached history")
    parser.add_argument("--spot-base-url", default=SPOT_BASE_URL,
                        help="public market-data host (e.g. https://data-api.binance.vision)")
    args = parser.parse_args(argv)

    try:
        study = load_study(args.study)
        now = datetime.now(timezone.utc)
        rows = {}
        with BinanceClient(spot_base_url=args.spot_base_url) as client:
            for symbol in study.all_symbols():
                path = args.cache_dir / f"{symbol}-1d.csv"
                if args.refresh or not path.exists():
                    bars = fetch_daily_history(client, symbol, study.data.history_start, now)
                    if not bars:
                        raise StudyError(f"{symbol}: no history returned")
                    write_daily_csv(path, bars)
                rows[symbol] = read_daily_csv(path)
        result = run_study(study, build_panel(rows), TrialLedger(args.ledger))
    except (StudyError, LedgerError, BinanceClientError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    out = args.out or Path("reports/research") / f"{study.study_id}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(result), encoding="utf-8")
    for name, (ok, detail) in result.gates.items():
        print(f"{'pass' if ok else 'FAIL':4}  {name}: {detail}")
    print(f"{'PASS' if result.passed else 'FAIL'} - report: {out}")
    return 0 if result.passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
