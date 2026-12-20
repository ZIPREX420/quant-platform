"""Overfitting statistics: pinned to published reference values + invariants."""
import math
import random

import pytest

from quant_platform.validation.overfitting import (
    OverfittingStatError,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
    return_moments,
)


def test_dsr_matches_bailey_lopez_de_prado_2014_worked_example():
    # Paper's example: annualized SR 2.5 over 1250 daily obs, skew -3, kurt 10,
    # 100 trials with annualized-SR variance 0.5 -> DSR ~= 0.9004.
    sr = 2.5 / math.sqrt(250)
    var = 0.5 / 250
    sr0 = expected_max_sharpe(100, var)
    assert sr0 * math.sqrt(250) == pytest.approx(1.7894, abs=1e-3)
    assert probabilistic_sharpe_ratio(sr, 1250, -3, 10, sr0) == pytest.approx(0.9004, abs=1e-3)


def test_psr_is_one_half_when_observed_equals_benchmark():
    assert probabilistic_sharpe_ratio(0.1, 500, 0.0, 3.0, benchmark_sharpe=0.1) == pytest.approx(0.5)


def test_psr_penalizes_negative_skew_and_fat_tails():
    normal = probabilistic_sharpe_ratio(0.05, 500, 0.0, 3.0)
    ugly = probabilistic_sharpe_ratio(0.05, 500, -2.0, 12.0)
    assert ugly < normal


def test_min_track_record_length_inverts_psr():
    sr = 1.0 / math.sqrt(365)  # annual SR 1.0 on daily crypto returns
    trl = min_track_record_length(sr, 0.0, 3.0, confidence=0.95)
    assert trl / 365 == pytest.approx(2.71, abs=0.01)
    assert probabilistic_sharpe_ratio(sr, trl, 0.0, 3.0) == pytest.approx(0.95, abs=1e-6)


def test_min_track_record_length_infinite_without_edge():
    assert min_track_record_length(-0.01, 0.0, 3.0) == math.inf


def test_expected_max_sharpe_grows_with_trials_and_is_zero_for_one():
    assert expected_max_sharpe(1, 0.01) == 0.0
    values = [expected_max_sharpe(n, 0.01) for n in (2, 10, 100, 1000)]
    assert values == sorted(values)


def test_deflated_sharpe_falls_as_trials_grow():
    rng = random.Random(7)
    rets = [rng.gauss(0.001, 0.02) for _ in range(1000)]
    one = deflated_sharpe_ratio(rets, n_trials=1, sharpe_variance=0.001)
    many = deflated_sharpe_ratio(rets, n_trials=200, sharpe_variance=0.001)
    assert many.deflated_sharpe_ratio < one.deflated_sharpe_ratio
    m = return_moments(rets)
    assert one.deflated_sharpe_ratio == pytest.approx(
        probabilistic_sharpe_ratio(m.sharpe, m.n, m.skewness, m.kurtosis)
    )


def test_moments_reject_degenerate_series():
    with pytest.raises(OverfittingStatError):
        return_moments([0.01, 0.01, 0.01])
    with pytest.raises(OverfittingStatError):
        return_moments([0.01, 0.02])


def test_pbo_high_for_pure_noise_configs():
    # Selecting the IS winner among pure noise is a coin flip OOS: a single
    # dataset's PBO is noisy (splits overlap), but its average is ~0.5.
    pbos = []
    for seed in range(20):
        rng = random.Random(seed)
        configs = [[rng.gauss(0, 0.01) for _ in range(320)] for _ in range(10)]
        result = probability_of_backtest_overfitting(configs, n_blocks=8)
        assert result.n_splits == math.comb(8, 4)
        pbos.append(result.pbo)
    assert 0.35 <= sum(pbos) / len(pbos) <= 0.65


def test_pbo_low_when_one_config_is_genuinely_better():
    rng = random.Random(3)
    configs = [[rng.gauss(0, 0.01) for _ in range(640)] for _ in range(9)]
    configs.append([rng.gauss(0.004, 0.01) for _ in range(640)])
    result = probability_of_backtest_overfitting(configs, n_blocks=8)
    assert result.pbo < 0.05


def test_pbo_input_validation():
    with pytest.raises(OverfittingStatError):
        probability_of_backtest_overfitting([[0.0] * 100], n_blocks=4)
    with pytest.raises(OverfittingStatError):
        probability_of_backtest_overfitting([[0.0] * 100, [0.0] * 99], n_blocks=4)
    with pytest.raises(OverfittingStatError):
        probability_of_backtest_overfitting([[0.0] * 100, [0.0] * 100], n_blocks=5)


def test_cpcv_selection_finds_a_real_edge_and_respects_embargo():
    from quant_platform.validation.overfitting import cpcv_selection

    rng = random.Random(5)
    noise = [[rng.gauss(0, 0.01) for _ in range(500)] for _ in range(5)]
    good = [rng.gauss(0.003, 0.01) for _ in range(500)]
    control = [rng.gauss(0.0, 0.01) for _ in range(500)]
    result = cpcv_selection([*noise, good], {"ctrl": control}, n_groups=10, test_groups=2,
                            embargo=5)
    assert result.n_splits == math.comb(10, 2)
    assert all(k == 5 for k in result.selected)
    assert result.median_edge("ctrl") > 0
    assert result.win_rate("ctrl") > 0.9


def test_cpcv_selection_shows_no_edge_on_noise():
    from quant_platform.validation.overfitting import cpcv_selection

    edges = []
    for seed in range(10):
        rng = random.Random(100 + seed)
        configs = [[rng.gauss(0, 0.01) for _ in range(400)] for _ in range(8)]
        control = [rng.gauss(0, 0.01) for _ in range(400)]
        edges.append(cpcv_selection(configs, {"c": control}, 8, 2, 2).median_edge("c"))
    assert abs(sum(edges) / len(edges)) < 0.05


def test_cpcv_input_validation():
    from quant_platform.validation.overfitting import cpcv_selection

    with pytest.raises(OverfittingStatError):
        cpcv_selection([[0.0] * 100], {"c": [0.0] * 99}, 5, 1, 1)
    with pytest.raises(OverfittingStatError):
        cpcv_selection([[0.0] * 100], {}, 5, 5, 1)
    with pytest.raises(OverfittingStatError):
        cpcv_selection([[0.0] * 30], {}, 10, 2, 5)
