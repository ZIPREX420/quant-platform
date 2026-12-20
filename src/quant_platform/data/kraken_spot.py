"""Kraken spot public market data: last trade prices (read-only).

Public endpoint, no credentials, no order capability. Kraken answers with
its own internal pair names (XBTUSD -> XXBTZUSD), so one pair is requested
per call and the single result is taken.
"""
from __future__ import annotations

import httpx

SPOT_BASE_URL = "https://api.kraken.com"

# Binance-style symbol -> Kraken spot USD pair (same quote as the USD perps)
KRAKEN_SPOT_PAIRS = {
    "BTCUSDT": "XBTUSD",
    "ETHUSDT": "ETHUSD",
    "XRPUSDT": "XRPUSD",
    "LTCUSDT": "LTCUSD",
    "ADAUSDT": "ADAUSD",
    "LINKUSDT": "LINKUSD",
    "SOLUSDT": "SOLUSD",
}


class KrakenSpotError(RuntimeError):
    """Transport failure, API error, or malformed payload."""


def parse_ticker_payload(payload: dict) -> float:
    """Last trade price from a single-pair Ticker response."""
    if payload.get("error"):
        raise KrakenSpotError(f"Kraken error: {payload['error']}")
    result = payload.get("result")
    if not isinstance(result, dict) or len(result) != 1:
        raise KrakenSpotError("expected exactly one pair in the Ticker result")
    (ticker,) = result.values()
    try:
        price = float(ticker["c"][0])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise KrakenSpotError(f"malformed ticker {ticker!r}") from exc
    if not price > 0:
        raise KrakenSpotError(f"non-positive price {price}")
    return price


def fetch_last_price(pair: str, client: httpx.Client | None = None) -> float:
    owns = client is None
    client = client or httpx.Client(base_url=SPOT_BASE_URL, timeout=30.0)
    try:
        resp = client.get("/0/public/Ticker", params={"pair": pair})
    except httpx.HTTPError as exc:
        raise KrakenSpotError(f"{pair}: transport failure: {exc}") from exc
    finally:
        if owns:
            client.close()
    if resp.status_code != 200:
        raise KrakenSpotError(f"{pair}: HTTP {resp.status_code}")
    try:
        return parse_ticker_payload(resp.json())
    except ValueError as exc:
        raise KrakenSpotError(f"{pair}: non-JSON response") from exc
