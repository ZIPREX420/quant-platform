"""quant_platform.portfolio - weight-based, multi-asset sleeves.

``tsmom.target_weights`` is the single implementation of the trend sleeve's
signal, shared by research (``backtest``) and the paper cycle (``paper``).
"""

from quant_platform.portfolio.tsmom import (
    TsmomConfig,
    TsmomError,
    WeightDecision,
    apply_rebalance_band,
    target_weights,
)

__all__ = ["TsmomConfig", "TsmomError", "WeightDecision", "apply_rebalance_band", "target_weights"]
