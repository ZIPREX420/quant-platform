"""Venue cost models for weight-based sleeves (shared by research and paper).

Per-side costs as fractions of traded notional. Entry-tier fees; a sleeve's
candidate file names the preset it is judged under, and the paper cycle fills
with exactly that preset so paper is never more optimistic than research.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    """Per-side costs as fractions of traded notional."""

    name: str
    fee_rate: float
    slippage_rate: float

    @property
    def per_side(self) -> float:
        return self.fee_rate + self.slippage_rate


# Venue presets (entry tiers). Kraken is the decision-grade venue for a Belgian
# resident (MiCA-authorized); taker is the pessimistic case for daily
# rebalancing with marketable orders. Binance-equivalent = protocol v1 floor.
COST_PRESETS: dict[str, CostModel] = {
    "protocol-v1-floor": CostModel("protocol-v1-floor", 0.0010, 0.0005),
    "kraken-spot-maker": CostModel("kraken-spot-maker", 0.0025, 0.0005),
    "kraken-spot-taker": CostModel("kraken-spot-taker", 0.0040, 0.0005),
    # Kraken Futures entry tier (0.02% maker / 0.05% taker) + slippage; perp legs only
    "kraken-futures-taker": CostModel("kraken-futures-taker", 0.0005, 0.0005),
}
