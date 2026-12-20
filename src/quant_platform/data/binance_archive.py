"""Binance public data archive (data.binance.vision): perp funding history.

Research ingestion only - static monthly CSV archives, no API keys, no
order capability. The live API (fapi.binance.com) refuses some regions and
retains limited history; the archive is complete from 2020-01 onward and is
published per finished month (the running month is not available).

File format (per month, zipped): calc_time,funding_interval_hours,last_funding_rate
"""
from __future__ import annotations

import csv
import io
import zipfile
from datetime import datetime, timezone

import httpx

ARCHIVE_BASE_URL = "https://data.binance.vision"
MIN_INTERVAL_HOURS = 1  # the H8 crowding signal's event budget assumes >= 1h spacing


class ArchiveError(RuntimeError):
    """Transport failure, unexpected status, or malformed archive."""


def _months(start: str, end: str) -> list[str]:
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    out = []
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def parse_funding_csv(text: str) -> list[tuple[str, float]]:
    """(UTC 'YYYY-MM-DDTHH:MM', rate) rows; validates schema and spacing."""
    reader = csv.DictReader(io.StringIO(text))
    required = {"calc_time", "funding_interval_hours", "last_funding_rate"}
    if not reader.fieldnames or not required <= set(reader.fieldnames):
        raise ArchiveError(f"unexpected funding columns {reader.fieldnames}")
    rows = []
    for row in reader:
        try:
            interval = float(row["funding_interval_hours"])
            ts = datetime.fromtimestamp(int(row["calc_time"]) / 1000, tz=timezone.utc)
            rate = float(row["last_funding_rate"])
        except (TypeError, ValueError) as exc:
            raise ArchiveError(f"malformed funding row {row!r}: {exc}") from exc
        if interval < MIN_INTERVAL_HOURS:
            raise ArchiveError(
                f"funding interval {interval}h < {MIN_INTERVAL_HOURS}h exceeds the crowding "
                f"signal's event budget"
            )
        rows.append((ts.strftime("%Y-%m-%dT%H:%M"), rate))
    return rows


def fetch_funding_history(
    symbol: str,
    start_month: str,
    end_month: str,
    client: httpx.Client | None = None,
) -> list[tuple[str, float]]:
    """All archived funding events for ``symbol`` between two months inclusive.

    Months before the contract existed return 404 and are skipped; a 404 AFTER
    data has started is a gap and raises (silently missing months would bias
    the crowding statistic).
    """
    owns = client is None
    client = client or httpx.Client(base_url=ARCHIVE_BASE_URL, timeout=60.0)
    events: list[tuple[str, float]] = []
    try:
        for month in _months(start_month, end_month):
            path = (f"/data/futures/um/monthly/fundingRate/{symbol}/"
                    f"{symbol}-fundingRate-{month}.zip")
            try:
                resp = client.get(path)
            except httpx.HTTPError as exc:
                raise ArchiveError(f"{path}: transport failure: {exc}") from exc
            if resp.status_code == 404:
                if events:
                    raise ArchiveError(f"{symbol}: archive gap at {month}")
                continue
            if resp.status_code != 200:
                raise ArchiveError(f"{path}: HTTP {resp.status_code}")
            try:
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    names = zf.namelist()
                    if len(names) != 1:
                        raise ArchiveError(f"{path}: expected one CSV, got {names}")
                    events.extend(parse_funding_csv(zf.read(names[0]).decode("utf-8")))
            except zipfile.BadZipFile as exc:
                raise ArchiveError(f"{path}: corrupt zip") from exc
    finally:
        if owns:
            client.close()
    events.sort()
    if len({t for t, _ in events}) != len(events):
        raise ArchiveError(f"{symbol}: duplicate funding timestamps")
    return events
