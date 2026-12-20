"""Kraken Futures public market data: historical funding rates (read-only).

Public endpoint, no credentials, no order capability. Used for the venue
check of carry research: Kraken is the decision venue for a Belgian
resident, while long funding histories come from Binance's archive.
Kraken's ``relativeFundingRate`` is the per-hour funding as a fraction of
notional; it covers roughly the last 12 months.
"""
from __future__ import annotations

from datetime import datetime

import httpx

FUTURES_BASE_URL = "https://futures.kraken.com"

# Binance spot symbol -> Kraken multi-collateral perpetual
KRAKEN_PERPS = {
    "BTCUSDT": "PF_XBTUSD",
    "ETHUSDT": "PF_ETHUSD",
    "XRPUSDT": "PF_XRPUSD",
    "LTCUSDT": "PF_LTCUSD",
    "ADAUSDT": "PF_ADAUSD",
    "LINKUSDT": "PF_LINKUSD",
    "SOLUSDT": "PF_SOLUSD",
}


class KrakenFuturesError(RuntimeError):
    """Transport failure, unexpected status, or malformed payload."""


def parse_funding_payload(payload: dict) -> list[tuple[str, float]]:
    """(UTC 'YYYY-MM-DDTHH:MM', hourly relative rate), time-ascending."""
    rates = payload.get("rates")
    if not isinstance(rates, list):
        raise KrakenFuturesError(f"unexpected payload keys {sorted(payload)}")
    out = []
    for row in rates:
        try:
            ts = datetime.fromisoformat(str(row["timestamp"]).replace("Z", "+00:00"))
            rate = float(row["relativeFundingRate"])
        except (KeyError, TypeError, ValueError) as exc:
            raise KrakenFuturesError(f"malformed funding row {row!r}") from exc
        out.append((ts.strftime("%Y-%m-%dT%H:%M"), rate))
    out.sort()
    return out


def fetch_kraken_funding(symbol: str, client: httpx.Client | None = None) -> list[tuple[str, float]]:
    """All funding history Kraken serves for a perpetual (e.g. PF_XBTUSD)."""
    owns = client is None
    client = client or httpx.Client(base_url=FUTURES_BASE_URL, timeout=30.0)
    try:
        resp = client.get("/derivatives/api/v4/historicalfundingrates", params={"symbol": symbol})
    except httpx.HTTPError as exc:
        raise KrakenFuturesError(f"{symbol}: transport failure: {exc}") from exc
    finally:
        if owns:
            client.close()
    if resp.status_code != 200:
        raise KrakenFuturesError(f"{symbol}: HTTP {resp.status_code}")
    try:
        payload = resp.json()
    except ValueError as exc:
        raise KrakenFuturesError(f"{symbol}: non-JSON response") from exc
    return parse_funding_payload(payload)
