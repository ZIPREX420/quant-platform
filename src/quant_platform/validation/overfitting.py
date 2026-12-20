"""Backtest-overfitting statistics (protocol v3 gates).

Pure stdlib, deterministic. These statistics answer a different question from
``analysis.trade_metrics``: not "how good does this backtest look?" but "how
likely is it that this backtest looks good by luck, given everything that was
tried?". They only mean something when fed the complete trial history - see
``trial_ledger`` - because a search that hides its failed trials makes every
survivor look significant.

References (formulas implemented verbatim, tests pin known values):
- Probabilistic Sharpe Ratio and Minimum Track Record Length: Bailey &
  Lopez de Prado, "The Sharpe Ratio Efficient Frontier", Journal of Risk 15(2),
  2012.
- Deflated Sharpe Ratio and the expected maximum Sharpe of N trials: Bailey &
  Lopez de Prado, "The Deflated Sharpe Ratio", Journal of Portfolio
  Management 40(5), 2014.
- Probability of Backtest Overfitting via Combinatorially Symmetric
  Cross-Validation: Bailey, Borwein, Lopez de Prado & Zhu, "The Probability of
  Backtest Overfitting", Journal of Computational Finance 20(4), 2017.
- Combinatorial purged cross-validation with embargo: Lopez de Prado,
  "Advances in Financial Machine Learning", Wiley 2018, ch. 7 and 12.

Conventions: every Sharpe ratio here is PER PERIOD (not annualized) unless a
name says otherwise; kurtosis is the raw fourth standardized moment (a normal
distribution has kurtosis 3, not 0).

Known limit, stated in the report this feeds: none of these statistics can
detect look-ahead leakage. A leaky backtest passes all of them. Leakage is
prevented structurally (closed-bar-only signal functions, next-bar fills,
look-ahead regression tests), never statistically.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from statistics import NormalDist

EULER_MASCHERONI = 0.5772156649015329
_STD_NORMAL = NormalDist()


class OverfittingStatError(ValueError):
    """Inputs cannot support the requested statistic. The message says why."""


@dataclass(frozen=True)
class ReturnMoments:
    """Sample moments of a per-period return series."""

    n: int
    mean: float
    stdev: float  # population standard deviation
    skewness: float
    kurtosis: float  # raw (normal = 3)

    @property
    def sharpe(self) -> float:
        """Per-period Sharpe ratio (risk-free rate taken as zero)."""
        if self.stdev == 0:
            raise OverfittingStatError("Sharpe undefined: zero return variance")
        return self.mean / self.stdev


def return_moments(returns: Sequence[float]) -> ReturnMoments:
    n = len(returns)
    if n < 3:
        raise OverfittingStatError(f"need at least 3 observations, got {n}")
    mean = math.fsum(returns) / n
    dev = [r - mean for r in returns]
    m2 = math.fsum(d * d for d in dev) / n
    if m2 == 0:
        raise OverfittingStatError("zero return variance")
    m3 = math.fsum(d**3 for d in dev) / n
    m4 = math.fsum(d**4 for d in dev) / n
    return ReturnMoments(
        n=n,
        mean=mean,
        stdev=math.sqrt(m2),
        skewness=m3 / m2**1.5,
        kurtosis=m4 / m2**2,
    )


def _sharpe_se_factor(sharpe: float, skewness: float, kurtosis: float) -> float:
    """sqrt(1 - skew*SR + (kurt-1)/4 * SR^2): the non-normal SR standard-error term."""
    value = 1.0 - skewness * sharpe + (kurtosis - 1.0) / 4.0 * sharpe**2
    if value <= 0:
        raise OverfittingStatError(
            f"non-positive Sharpe variance term ({value:.4g}) - moments are inconsistent"
        )
    return math.sqrt(value)


def probabilistic_sharpe_ratio(
    sharpe: float, n: int, skewness: float, kurtosis: float, benchmark_sharpe: float = 0.0
) -> float:
    """P(true per-period Sharpe > benchmark_sharpe | observed sharpe, n, moments)."""
    if n < 2:
        raise OverfittingStatError(f"need n >= 2, got {n}")
    z = (sharpe - benchmark_sharpe) * math.sqrt(n - 1) / _sharpe_se_factor(
        sharpe, skewness, kurtosis
    )
    return _STD_NORMAL.cdf(z)


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum per-period Sharpe among ``n_trials`` independent trials
    whose true Sharpe is zero, given the cross-trial variance of their Sharpes."""
    if n_trials < 1:
        raise OverfittingStatError(f"n_trials must be >= 1, got {n_trials}")
    if sharpe_variance < 0:
        raise OverfittingStatError("sharpe_variance must be non-negative")
    if n_trials == 1:
        return 0.0
    g = EULER_MASCHERONI
    return math.sqrt(sharpe_variance) * (
        (1.0 - g) * _STD_NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
        + g * _STD_NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    )


@dataclass(frozen=True)
class DeflatedSharpe:
    sharpe: float  # observed per-period Sharpe of the selected trial
    benchmark_sharpe: float  # expected max Sharpe under the null, given n_trials
    n_trials: int
    sharpe_variance: float
    deflated_sharpe_ratio: float  # probability; protocol gate compares against 0.95


def deflated_sharpe_ratio(
    returns: Sequence[float], n_trials: int, sharpe_variance: float
) -> DeflatedSharpe:
    """DSR of the selected trial's per-period returns.

    ``n_trials`` and ``sharpe_variance`` must describe the FULL search that
    produced this selection (every configuration tried on this data), which is
    why they come from the trial ledger rather than from the caller's memory.
    """
    moments = return_moments(returns)
    sr0 = expected_max_sharpe(n_trials, sharpe_variance)
    dsr = probabilistic_sharpe_ratio(
        moments.sharpe, moments.n, moments.skewness, moments.kurtosis, benchmark_sharpe=sr0
    )
    return DeflatedSharpe(
        sharpe=moments.sharpe,
        benchmark_sharpe=sr0,
        n_trials=n_trials,
        sharpe_variance=sharpe_variance,
        deflated_sharpe_ratio=dsr,
    )


def min_track_record_length(
    sharpe: float,
    skewness: float,
    kurtosis: float,
    benchmark_sharpe: float = 0.0,
    confidence: float = 0.95,
) -> float:
    """Observations needed before an observed per-period Sharpe is significantly
    above ``benchmark_sharpe`` at ``confidence``. Infinite when sharpe <= benchmark."""
    if not 0.5 < confidence < 1.0:
        raise OverfittingStatError("confidence must be in (0.5, 1)")
    if sharpe <= benchmark_sharpe:
        return math.inf
    z = _STD_NORMAL.inv_cdf(confidence)
    factor = _sharpe_se_factor(sharpe, skewness, kurtosis) ** 2
    return 1.0 + factor * (z / (sharpe - benchmark_sharpe)) ** 2


@dataclass(frozen=True)
class PboResult:
    pbo: float  # fraction of splits whose IS-best config ranks at/below the OOS median
    n_splits: int
    n_configs: int
    n_blocks: int
    logits: tuple[float, ...]
    performance_degradation_slope: float  # OLS slope of OOS Sharpe on IS Sharpe of the IS-best


def _sharpe_from_sums(total: float, total_sq: float, count: int) -> float:
    mean = total / count
    var = max(0.0, total_sq / count - mean * mean)
    # A flat config (e.g. always in cash over the slice) has no risk-adjusted
    # performance; rank it at zero rather than dividing by zero.
    return mean / math.sqrt(var) if var > 1e-18 else 0.0


def probability_of_backtest_overfitting(
    returns_by_config: Sequence[Sequence[float]], n_blocks: int = 16
) -> PboResult:
    """PBO via CSCV over a set of configurations evaluated on the same periods.

    ``returns_by_config[k][t]`` is config k's per-period return at period t
    (every config must cover the same periods). The T periods are cut into
    ``n_blocks`` contiguous, equal blocks (any remainder rows at the end are
    dropped and reported via n_blocks only); every half/half block split is
    evaluated, picking the in-sample Sharpe winner and recording its relative
    out-of-sample rank.
    """
    n_configs = len(returns_by_config)
    if n_configs < 2:
        raise OverfittingStatError("PBO needs at least 2 configurations")
    if n_blocks < 2 or n_blocks % 2:
        raise OverfittingStatError("n_blocks must be an even number >= 2")
    length = len(returns_by_config[0])
    if any(len(col) != length for col in returns_by_config):
        raise OverfittingStatError("all configurations must cover the same periods")
    block_size = length // n_blocks
    if block_size < 2:
        raise OverfittingStatError(
            f"{length} periods cannot form {n_blocks} blocks of >= 2 observations"
        )
    # Per-(config, block) sums make every split O(configs x blocks) instead of
    # O(configs x periods); Sharpe uses the population variance either way.
    sums = [
        [math.fsum(col[b * block_size : (b + 1) * block_size]) for b in range(n_blocks)]
        for col in returns_by_config
    ]
    sq_sums = [
        [math.fsum(x * x for x in col[b * block_size : (b + 1) * block_size])
         for b in range(n_blocks)]
        for col in returns_by_config
    ]
    half = n_blocks // 2
    count = half * block_size

    def split_sharpes(block_ids: Sequence[int]) -> list[float]:
        return [
            _sharpe_from_sums(
                math.fsum(sums[k][b] for b in block_ids),
                math.fsum(sq_sums[k][b] for b in block_ids),
                count,
            )
            for k in range(n_configs)
        ]

    logits: list[float] = []
    is_best: list[float] = []
    oos_of_best: list[float] = []
    for is_ids in combinations(range(n_blocks), half):
        is_set = set(is_ids)
        is_sr = split_sharpes(is_ids)
        oos_sr = split_sharpes([b for b in range(n_blocks) if b not in is_set])
        best = max(range(n_configs), key=lambda k: (is_sr[k], -k))  # ties -> lowest index
        # relative rank in (0, 1): 1 = best OOS. Average rank for ties.
        below = sum(1 for v in oos_sr if v < oos_sr[best])
        equal = sum(1 for v in oos_sr if v == oos_sr[best])
        rank = below + (equal + 1) / 2.0
        omega = rank / (n_configs + 1)
        logits.append(math.log(omega / (1.0 - omega)))
        is_best.append(is_sr[best])
        oos_of_best.append(oos_sr[best])

    pbo = sum(1 for lam in logits if lam <= 0) / len(logits)
    mean_x = math.fsum(is_best) / len(is_best)
    mean_y = math.fsum(oos_of_best) / len(oos_of_best)
    sxx = math.fsum((x - mean_x) ** 2 for x in is_best)
    sxy = math.fsum((x - mean_x) * (y - mean_y) for x, y in zip(is_best, oos_of_best, strict=True))
    slope = sxy / sxx if sxx > 0 else 0.0
    return PboResult(
        pbo=pbo,
        n_splits=len(logits),
        n_configs=n_configs,
        n_blocks=n_blocks,
        logits=tuple(logits),
        performance_degradation_slope=slope,
    )


@dataclass(frozen=True)
class CpcvResult:
    n_splits: int
    n_groups: int
    test_groups: int
    embargo: int
    selected: tuple[int, ...]  # config index chosen on each split's train set
    selected_test_sharpe: tuple[float, ...]
    control_test_sharpe: dict[str, tuple[float, ...]]

    def median_edge(self, control: str) -> float:
        """Median over splits of (selected test Sharpe - control test Sharpe)."""
        diffs = sorted(
            a - b for a, b in zip(self.selected_test_sharpe, self.control_test_sharpe[control],
                                  strict=True)
        )
        mid = len(diffs) // 2
        return diffs[mid] if len(diffs) % 2 else (diffs[mid - 1] + diffs[mid]) / 2.0

    def win_rate(self, control: str) -> float:
        pairs = zip(self.selected_test_sharpe, self.control_test_sharpe[control], strict=True)
        return sum(1 for a, b in pairs if a > b) / self.n_splits


def _pooled_sharpe(col: Sequence[float], rows: Sequence[int]) -> float:
    total = math.fsum(col[i] for i in rows)
    total_sq = math.fsum(col[i] * col[i] for i in rows)
    return _sharpe_from_sums(total, total_sq, len(rows))


def cpcv_selection(
    returns_by_config: Sequence[Sequence[float]],
    control_returns: dict[str, Sequence[float]],
    n_groups: int,
    test_groups: int,
    embargo: int,
) -> CpcvResult:
    """Combinatorial purged CV of a SELECTION procedure (pick the best train Sharpe).

    Periods are cut into ``n_groups`` contiguous groups (remainder rows join
    the last group). For every choice of ``test_groups`` groups, the
    configuration with the best Sharpe on the remaining (train) periods is
    selected - with ``embargo`` periods on both sides of every test group
    removed from train, so serially correlated returns cannot leak across
    the boundary - and its test-period Sharpe is compared with each control's
    Sharpe on the same test periods. Strategies here have fixed parameters,
    so selection is the only fitting step being cross-validated.
    """
    n_configs = len(returns_by_config)
    if n_configs < 1:
        raise OverfittingStatError("need at least one configuration")
    length = len(returns_by_config[0])
    series = [*returns_by_config, *control_returns.values()]
    if any(len(col) != length for col in series):
        raise OverfittingStatError("configs and controls must cover the same periods")
    if not 1 <= test_groups < n_groups:
        raise OverfittingStatError("need 1 <= test_groups < n_groups")
    if embargo < 0:
        raise OverfittingStatError("embargo must be non-negative")
    size = length // n_groups
    if size < 2 * embargo + 2:
        raise OverfittingStatError(f"groups of {size} periods are too small for the embargo")
    bounds = [(g * size, (g + 1) * size if g < n_groups - 1 else length) for g in range(n_groups)]

    selected: list[int] = []
    sel_sr: list[float] = []
    ctrl_sr: dict[str, list[float]] = {k: [] for k in control_returns}
    for test_ids in combinations(range(n_groups), test_groups):
        test_rows = [i for g in test_ids for i in range(*bounds[g])]
        banned = set(test_rows)
        for g in test_ids:
            lo, hi = bounds[g]
            banned.update(range(max(0, lo - embargo), lo))
            banned.update(range(hi, min(length, hi + embargo)))
        train_rows = [i for i in range(length) if i not in banned]
        train_sr = [_pooled_sharpe(col, train_rows) for col in returns_by_config]
        best = max(range(n_configs), key=lambda k: (train_sr[k], -k))
        selected.append(best)
        sel_sr.append(_pooled_sharpe(returns_by_config[best], test_rows))
        for name, col in control_returns.items():
            ctrl_sr[name].append(_pooled_sharpe(col, test_rows))
    return CpcvResult(
        n_splits=len(selected), n_groups=n_groups, test_groups=test_groups, embargo=embargo,
        selected=tuple(selected), selected_test_sharpe=tuple(sel_sr),
        control_test_sharpe={k: tuple(v) for k, v in ctrl_sr.items()},
    )
