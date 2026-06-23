"""
test_signals_and_backtest.py
-----------------------------
Unit tests covering the statistical and backtest logic. Run with:
    python -m pytest tests/ -v

These tests are deliberately designed around KNOWN synthetic relationships
(e.g. a manufactured cointegrated pair, a manufactured lag) so that we are
testing whether the code recovers a ground-truth relationship correctly --
not just that it runs without crashing.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
import pytest

from signals import (
    cointegration_test, zscore_spread, lead_lag_correlation,
    lead_lag_signal, spread_reversion_signal
)
from backtest import (
    backtest_spread_strategy, backtest_lead_lag_strategy,
    compute_performance_metrics, daily_sharpe
)
from walk_forward import walk_forward_spread_strategy


# ---------- fixtures: small, deterministic synthetic series ----------

@pytest.fixture
def cointegrated_pair():
    """Two series that are cointegrated by construction: b = 2*a + noise(stationary)."""
    rng = np.random.default_rng(0)
    n = 2000
    a = np.cumsum(rng.normal(0, 1, n)) + 100  # random walk
    stationary_noise = rng.normal(0, 0.5, n)
    b = 2 * a + stationary_noise
    idx = pd.date_range("2024-01-01", periods=n, freq="1min")
    return pd.Series(a, index=idx), pd.Series(b, index=idx)


@pytest.fixture
def independent_pair():
    """Two independent random walks: should NOT be cointegrated."""
    rng = np.random.default_rng(1)
    n = 2000
    a = np.cumsum(rng.normal(0, 1, n)) + 100
    b = np.cumsum(rng.normal(0, 1, n)) + 100
    idx = pd.date_range("2024-01-01", periods=n, freq="1min")
    return pd.Series(a, index=idx), pd.Series(b, index=idx)


@pytest.fixture
def lagged_returns():
    """Laggard's return at t equals leader's return at t-3 exactly (noiseless)."""
    rng = np.random.default_rng(2)
    n = 1000
    leader_ret = rng.normal(0, 0.001, n)
    idx = pd.date_range("2024-01-01", periods=n, freq="1min")
    leader = pd.Series(leader_ret, index=idx)
    laggard = leader.shift(3).fillna(0)
    return leader, laggard


# ---------- signals.py tests ----------

def test_cointegration_detects_true_relationship(cointegrated_pair):
    a, b = cointegrated_pair
    result = cointegration_test(a, b)
    assert result["is_cointegrated"], "Should detect cointegration in a manufactured cointegrated pair"
    assert result["coint_pvalue"] < 0.05
    # Fixture builds b = 2*a + stationary_noise, so regressing a on b (which is
    # what cointegration_test(a, b) does internally) gives a ~ 0.5*b, i.e. beta ~ 0.5.
    assert abs(result["beta"] - 0.5) < 0.05, f"Expected beta near 0.5, got {result['beta']}"


def test_cointegration_rejects_independent_series(independent_pair):
    a, b = independent_pair
    result = cointegration_test(a, b)
    # Independent random walks should usually NOT be flagged as cointegrated.
    # Not a 100% guarantee statistically, but with this seed/length it should hold.
    assert not result["is_cointegrated"], "Independent random walks should not be cointegrated"


def test_zscore_spread_has_zero_mean_approx(cointegrated_pair):
    a, b = cointegrated_pair
    res = cointegration_test(a, b)
    z = zscore_spread(a, b, res["beta"], res["alpha"], lookback=200)
    z_valid = z.dropna()
    assert abs(z_valid.mean()) < 0.5, "Z-scored spread should oscillate around ~0"
    assert 0.5 < z_valid.std() < 2.0, "Z-scored spread std should be near 1 by construction"


def test_lead_lag_correlation_finds_true_lag(lagged_returns):
    leader, laggard = lagged_returns
    corr = lead_lag_correlation(leader, laggard, max_lag=6)
    best_lag = corr.idxmax()
    assert best_lag == 3, f"Expected peak correlation at lag=3, got lag={best_lag}"
    assert corr[3] > 0.99, "Correlation at the true lag should be ~1.0 (noiseless construction)"


def test_lead_lag_signal_rejects_zero_lag():
    s = pd.Series(np.random.normal(0, 1, 100))
    with pytest.raises(ValueError):
        lead_lag_signal(s, lag=0)


def test_lead_lag_signal_directionally_correct(lagged_returns):
    leader, laggard = lagged_returns
    sig = lead_lag_signal(leader, lag=3, threshold_std=1.0)
    aligned = pd.DataFrame({"sig": sig, "laggard_ret": laggard}).dropna()
    nonzero = aligned[aligned["sig"] != 0]
    # When signal says +1, laggard's same-bar return should be positive (it's a noiseless 3-lag copy)
    assert (nonzero.loc[nonzero["sig"] == 1, "laggard_ret"] > 0).all()
    assert (nonzero.loc[nonzero["sig"] == -1, "laggard_ret"] < 0).all()


def test_spread_reversion_signal_state_machine():
    # Construct a z-score series that goes: flat -> spikes above entry -> reverts -> spikes below
    z = pd.Series([0, 0.5, 2.5, 2.2, 0.3, 0.1, -2.5, -2.1, -0.2])
    pos = spread_reversion_signal(z, entry_z=2.0, exit_z=0.5)
    # Traced by hand against entry_z=2.0, exit_z=0.5:
    #   idx0 z=0.0  -> flat (0)
    #   idx1 z=0.5  -> flat (0.5 not > 2.0 entry threshold)
    #   idx2 z=2.5  -> enters SHORT (-1), since 2.5 > entry_z
    #   idx3 z=2.2  -> holds SHORT (-1), |2.2| not < exit_z
    #   idx4 z=0.3  -> EXITS to flat (0), since |0.3| < exit_z=0.5
    #   idx5 z=0.1  -> stays flat (0)
    #   idx6 z=-2.5 -> enters LONG (1), since -2.5 < -entry_z
    #   idx7 z=-2.1 -> holds LONG (1)
    #   idx8 z=-0.2 -> EXITS to flat (0), since |-0.2| < exit_z=0.5
    expected = [0, 0, -1, -1, 0, 0, 1, 1, 0]
    assert list(pos) == expected, f"State machine trace mismatch: got {list(pos)}"


def test_spread_reversion_no_lookahead():
    """Position at time t must only depend on z[0..t], never on future z values."""
    rng = np.random.default_rng(3)
    z_full = pd.Series(rng.normal(0, 2, 500))
    pos_full = spread_reversion_signal(z_full, entry_z=2.0, exit_z=0.5)

    # Truncate the input at t=250 and recompute -- positions up to 250 must be identical
    z_truncated = z_full.iloc[:250]
    pos_truncated = spread_reversion_signal(z_truncated, entry_z=2.0, exit_z=0.5)

    pd.testing.assert_series_equal(pos_full.iloc[:250], pos_truncated, check_names=False)


# ---------- backtest.py tests ----------

def test_backtest_spread_lags_position_by_one_bar():
    """Verify the 1-bar execution lag is actually applied (no lookahead)."""
    idx = pd.date_range("2024-01-01", periods=10, freq="1min")
    price_a = pd.Series([100, 101, 102, 103, 104, 105, 106, 107, 108, 109], index=idx, dtype=float)
    price_b = pd.Series([50, 50, 50, 50, 50, 50, 50, 50, 50, 50], index=idx, dtype=float)
    # Position flips to 1 exactly at t=5 -- the resulting trade should only
    # affect returns starting t=6, not t=5.
    position = pd.Series([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], index=idx, dtype=float)

    result = backtest_spread_strategy(price_a, price_b, position, beta=0.0, transaction_cost_bps=0)
    assert result["position"].iloc[5] == 0, "Position should still be flat at the bar where signal first flips (lag applied)"
    assert result["position"].iloc[6] == 1, "Position should become active one bar after the signal flip"


def test_backtest_costs_reduce_net_vs_gross():
    idx = pd.date_range("2024-01-01", periods=200, freq="1min")
    rng = np.random.default_rng(4)
    price_a = pd.Series(100 + np.cumsum(rng.normal(0, 0.1, 200)), index=idx)
    price_b = pd.Series(50 + np.cumsum(rng.normal(0, 0.1, 200)), index=idx)
    position = pd.Series(rng.choice([-1, 0, 1], size=200), index=idx, dtype=float)

    result = backtest_spread_strategy(price_a, price_b, position, beta=1.0, transaction_cost_bps=5.0)
    assert result["cum_net"].iloc[-1] <= result["cum_gross"].iloc[-1] + 1e-9, \
        "Net cumulative return should never exceed gross (costs only subtract)"


def test_lead_lag_backtest_no_double_shift():
    """
    Regression test for a real bug found during development: backtest_lead_lag_strategy
    used to apply an EXTRA .shift(1) on top of the lag already baked into the signal
    by lead_lag_signal, silently destroying genuine predictive edge. This test locks
    in the fix using a noiseless, perfectly predictable relationship.
    """
    rng = np.random.default_rng(5)
    n = 500
    leader_ret = pd.Series(rng.normal(0, 0.001, n))
    laggard_ret = leader_ret.shift(2).fillna(0)  # laggard exactly copies leader, 2 bars later

    sig = lead_lag_signal(leader_ret, lag=2, threshold_std=0.5)
    result = backtest_lead_lag_strategy(laggard_ret, sig, transaction_cost_bps=0.0)

    # With a noiseless, perfectly aligned relationship and zero cost, gross pnl must be
    # strictly non-negative overall (every directional bet should be correct).
    assert result["gross_return"].sum() > 0, \
        "A noiseless, correctly-lagged signal should produce positive gross pnl, not negative"


def test_daily_sharpe_handles_short_series():
    """daily_sharpe should return NaN gracefully rather than error on <2 days of data."""
    idx = pd.date_range("2024-01-01", periods=10, freq="1min")
    returns = pd.Series(np.random.normal(0, 0.001, 10), index=idx)
    result = daily_sharpe(returns)
    assert np.isnan(result)


def test_compute_performance_metrics_zero_vol_returns_nan():
    returns = pd.Series([0.0] * 100)
    metrics = compute_performance_metrics(returns)
    assert np.isnan(metrics["sharpe"])


def test_compute_performance_metrics_max_drawdown_sign():
    """Max drawdown should always be <= 0 (it's a decline from a peak)."""
    idx = pd.date_range("2024-01-01", periods=300, freq="1min")
    rng = np.random.default_rng(6)
    returns = pd.Series(rng.normal(-0.0001, 0.001, 300), index=idx)  # negative drift
    metrics = compute_performance_metrics(returns)
    assert metrics["max_drawdown"] <= 0


def test_compute_performance_metrics_handles_loss_exceeding_100pct():
    """
    Regression test: backtest_spread_strategy's per-bar return
    (position * (ret_a - beta*ret_b)) is a leveraged spread P&L, not a
    bounded simple return -- a single noisy bar can itself be below -100%
    (verified to occur in practice during walk-forward validation on
    synthetic data, where individual bars reached -666%). When the
    cumulative product crosses zero into negative territory, the CAGR
    formula ((1+total_return)**x) hits a negative base with a fractional
    exponent, silently producing a discarded complex number. This used to
    surface only as a RuntimeWarning rather than a clear NaN.
    """
    idx = pd.date_range("2024-01-01", periods=10, freq="1min")
    # One large loss bar (-150%) is enough to push cumprod negative,
    # mirroring the leveraged-return blowups seen in real backtest output.
    returns = pd.Series([0.01, 0.01, -1.5, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0], index=idx)
    metrics = compute_performance_metrics(returns)
    assert metrics["total_return"] <= -1, "Test setup should actually produce total_return <= -1"
    assert np.isnan(metrics["annualized_return"]), \
        "annualized_return should be NaN (not a discarded complex number) when total_return <= -1"


# ---------- walk_forward.py tests ----------

@pytest.fixture
def long_cointegrated_pair():
    """A longer cointegrated pair (enough bars for multiple walk-forward folds)."""
    rng = np.random.default_rng(10)
    n = 6000
    a = np.cumsum(rng.normal(0, 1, n)) + 100
    stationary_noise = rng.normal(0, 0.5, n)
    b = 1.5 * a + stationary_noise
    idx = pd.date_range("2024-01-01", periods=n, freq="1min")
    return pd.Series(a, index=idx), pd.Series(b, index=idx)


def test_walk_forward_produces_expected_fold_count(long_cointegrated_pair):
    a, b = long_cointegrated_pair
    # n=6000, train=2000, test=1000 -> folds slide forward by test_bars each time
    # while start + train + test <= n: start in {0, 1000, 2000, 3000} -> 4 folds
    result = walk_forward_spread_strategy(a, b, train_bars=2000, test_bars=1000, zscore_lookback=200)
    assert len(result["fold_results"]) == 4


def test_walk_forward_test_windows_are_non_overlapping_and_sequential(long_cointegrated_pair):
    a, b = long_cointegrated_pair
    result = walk_forward_spread_strategy(a, b, train_bars=2000, test_bars=1000, zscore_lookback=200)
    folds = result["fold_results"]
    # Each fold's test_start should come strictly after the previous fold's test_start
    test_starts = folds["test_start"].tolist()
    assert test_starts == sorted(test_starts), "Test windows should be in chronological order"
    assert len(set(test_starts)) == len(test_starts), "Test windows should not repeat"


def test_walk_forward_train_only_uses_past_data(long_cointegrated_pair):
    """The train window for fold k must end before (or at) that fold's test window starts."""
    a, b = long_cointegrated_pair
    result = walk_forward_spread_strategy(a, b, train_bars=2000, test_bars=1000, zscore_lookback=200)
    folds = result["fold_results"]
    assert (folds["train_end"] < folds["test_start"]).all(), \
        "Training data must never include or follow the test window (lookahead bias check)"


def test_walk_forward_raises_on_insufficient_data():
    idx = pd.date_range("2024-01-01", periods=100, freq="1min")
    a = pd.Series(np.random.normal(100, 1, 100), index=idx)
    b = pd.Series(np.random.normal(100, 1, 100), index=idx)
    with pytest.raises(ValueError):
        walk_forward_spread_strategy(a, b, train_bars=2000, test_bars=1000)


def test_walk_forward_oos_returns_concatenation_has_no_duplicate_timestamps(long_cointegrated_pair):
    a, b = long_cointegrated_pair
    result = walk_forward_spread_strategy(a, b, train_bars=2000, test_bars=1000, zscore_lookback=200)
    oos_returns = result["oos_returns"]
    assert not oos_returns.index.duplicated().any()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
