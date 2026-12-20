"""quant-portfolio-research: run a pre-registered portfolio-sleeve study.

    quant-portfolio-research --study config/research/tsmom-portfolio-study-v1.json

Fetches (or reuses cached) daily closes, logs every trial to the ledger,
writes a markdown report, and exits 0 on PASS, 3 on FAIL (a failed study is
a valid research outcome, not an error), 2 on refusal.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from quant_platform.data.binance_archive import (
    ArchiveError,
    fetch_funding_history,
    fetch_perp_daily_klines,
)
from quant_platform.data.binance_client import SPOT_BASE_URL, BinanceClient, BinanceClientError
from quant_platform.data.kraken_futures import (
    KRAKEN_PERPS,
    KrakenFuturesError,
    fetch_kraken_funding,
)
from quant_platform.portfolio.research import (
    StudyError,
    build_panel,
    fetch_daily_history,
    fetch_history,
    load_study,
    read_daily_csv,
    render_report,
    run_study,
    write_daily_csv,
)
from quant_platform.portfolio.research_carry import (
    load_carry_study,
    render_carry_report,
    run_carry_study,
)
from quant_platform.portfolio.research_execution import (
    build_ohlc_panel,
    load_execution_study,
    read_daily_ohlc_csv,
    render_execution_report,
    run_execution_study,
)
from quant_platform.portfolio.research_multisignal import (
    build_bar_panel,
    load_multisignal_study,
    read_bar_csv,
    read_funding_csv,
    render_multisignal_report,
    run_multisignal_study,
    write_bar_csv,
    write_funding_csv,
)
from quant_platform.validation.trial_ledger import DEFAULT_LEDGER_PATH, LedgerError, TrialLedger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH,
                        help="trial ledger (default: the repository's tracked ledger)")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/research/daily"))
    parser.add_argument("--out", type=Path, default=None, help="report path (.md)")
    parser.add_argument("--refresh", action="store_true", help="re-download cached history")
    parser.add_argument("--spot-base-url", default=SPOT_BASE_URL,
                        help="public market-data host (e.g. https://data-api.binance.vision)")
    args = parser.parse_args(argv)

    try:
        kind = json.loads(args.study.read_text(encoding="utf-8")).get("kind", "tsmom-v1")
    except (OSError, ValueError) as exc:
        print(f"REFUSED: study unreadable: {exc}", file=sys.stderr)
        return 2
    if kind == "multisignal-v1":
        return _run_multisignal(args)
    if kind == "execution-v1":
        return _run_execution(args)
    if kind == "carry-v1":
        return _run_carry(args)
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


def _previous_month(now: datetime) -> str:
    y, m = now.year, now.month - 1
    return f"{y - 1:04d}-12" if m == 0 else f"{y:04d}-{m:02d}"


def _run_multisignal(args) -> int:
    try:
        study = load_multisignal_study(args.study)
        now = datetime.now(timezone.utc)
        last_open = now.strftime("%Y-%m-%dT00:00")  # end of the last complete UTC day
        bars, daily, funding = {}, {}, {}
        with BinanceClient(spot_base_url=args.spot_base_url) as client:
            for symbol in study.all_symbols():
                p4 = args.cache_dir.parent / "4h" / f"{symbol}-4h.csv"
                if args.refresh or not p4.exists():
                    write_bar_csv(p4, fetch_history(client, symbol, "4h", "2017-08-17", now))
                bars[symbol] = [r for r in read_bar_csv(p4) if r[0] <= last_open]
                pd = args.cache_dir / f"{symbol}-1d.csv"
                if args.refresh or not pd.exists():
                    write_daily_csv(pd, fetch_daily_history(client, symbol, "2017-08-17", now))
                daily[symbol] = read_daily_csv(pd)
                pf = args.cache_dir.parent / "funding" / f"{symbol}-funding.csv"
                if args.refresh or not pf.exists():
                    write_funding_csv(pf, fetch_funding_history(symbol, "2020-01",
                                                                _previous_month(now)))
                funding[symbol] = read_funding_csv(pf)
        result = run_multisignal_study(
            study, build_bar_panel(bars, last_open), build_panel(daily), funding,
            TrialLedger(args.ledger),
        )
    except (StudyError, LedgerError, BinanceClientError, ArchiveError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    out = args.out or Path("reports/research") / f"{study.study_id}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_multisignal_report(result), encoding="utf-8")
    for name, (ok, detail) in result.gates.items():
        print(f"{'pass' if ok else 'FAIL':4}  {name}: {detail}")
    print(f"{'PASS' if result.passed else 'FAIL'} - report: {out}")
    return 0 if result.passed else 3


def _run_execution(args) -> int:
    try:
        study = load_execution_study(args.study)
        now = datetime.now(timezone.utc)
        symbols = sorted({s for spec in study.sleeves.values() for s in spec["universe"]})
        rows = {}
        with BinanceClient(spot_base_url=args.spot_base_url) as client:
            for symbol in symbols:
                path = args.cache_dir / f"{symbol}-1d.csv"
                if args.refresh or not path.exists():
                    write_daily_csv(path, fetch_daily_history(client, symbol, "2017-08-17", now))
                rows[symbol] = read_daily_ohlc_csv(path)
        result = run_execution_study(study, build_ohlc_panel(rows))
    except (StudyError, BinanceClientError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    out = args.out or Path("reports/research") / f"{study.study_id}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_execution_report(result), encoding="utf-8")
    for name, (ok, detail) in result.gates.items():
        print(f"{'pass' if ok else 'FAIL':4}  {name}: {detail}")
    print(f"{'PASS' if result.passed else 'FAIL'} - report: {out}")
    return 0 if result.passed else 3


def _run_carry(args) -> int:
    try:
        study = load_carry_study(args.study)
        now = datetime.now(timezone.utc)
        prev_month = _previous_month(now)
        spot, perp, funding, kraken = {}, {}, {}, {}
        root = args.cache_dir.parent
        with BinanceClient(spot_base_url=args.spot_base_url) as client:
            for symbol in study.all_symbols():
                pd = args.cache_dir / f"{symbol}-1d.csv"
                if args.refresh or not pd.exists():
                    write_daily_csv(pd, fetch_daily_history(client, symbol, "2017-08-17", now))
                spot[symbol] = {d: o for d, o, _c in read_daily_csv(pd)}
                pp = root / "perp" / f"{symbol}-perp-1d.csv"
                if args.refresh or not pp.exists():
                    rows = fetch_perp_daily_klines(symbol, "2019-09", prev_month)
                    pp.parent.mkdir(parents=True, exist_ok=True)
                    pp.write_text("date,open,close\n" + "".join(
                        f"{d},{o!r},{c!r}\n" for d, o, c in rows), encoding="utf-8")
                perp[symbol] = {d: o for d, o, _c in read_daily_csv(pp)}
                pf = root / "funding" / f"{symbol}-funding.csv"
                if args.refresh or not pf.exists():
                    write_funding_csv(pf, fetch_funding_history(symbol, "2020-01", prev_month))
                funding[symbol] = read_funding_csv(pf)
                pk = root / "kraken-funding" / f"{symbol}-kraken-funding.csv"
                if args.refresh or not pk.exists():
                    write_funding_csv(pk, fetch_kraken_funding(KRAKEN_PERPS[symbol]))
                kraken[symbol] = read_funding_csv(pk)
        result = run_carry_study(study, spot, perp, funding, kraken, TrialLedger(args.ledger))
    except (StudyError, LedgerError, BinanceClientError, ArchiveError, KrakenFuturesError,
            ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    out = args.out or Path("reports/research") / f"{study.study_id}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_carry_report(result), encoding="utf-8")
    for name, (ok, detail) in result.gates.items():
        print(f"{'pass' if ok else 'FAIL':4}  {name}: {detail}")
    print(f"{'PASS' if result.passed else 'FAIL'} - report: {out}")
    return 0 if result.passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
