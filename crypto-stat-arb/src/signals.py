"""
signal.py
---------
Constructs trading signals from aligned cross-exchange price data.

Two complementary signal families are implemented:

1. Cointegration-based mean-reversion spread signal
   Tests whether two venues' prices are cointegrated (Engle-Granger), and if
   so, builds a z-scored spread that should mean-revert. This is the classic
   stat-arb approach: trade the spread, not the level.

2. Lead-lag cross-correlation signal
   Detects whether one venue's returns predict another's at a short lag
   (price discovery effect -- the more liquid venue often moves first).
   If detected, a lagging venue's future return can be partially forecast
   from the leader's recent return.

Both are research tools: they answer "is there a tradeable relationship
here?" before any backtest is run. Keeping signal construction separate
from backtesting (backtest.py) means we can unit test each signal's
statistical properties in isolation.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint, adfuller
import statsmodels.api as sm


def cointegration_test(price_a: pd.Series, price_b: pd.Series) -> dict:
    """
    Engle-Granger cointegration test between two price series.

    Returns the test statistic, p-value, and the hedge ratio (beta) from
    regressing price_a on price_b -- this beta defines the spread:
        spread = price_a - beta * price_b
    """
    score, pvalue, _ = coint(price_a, price_b)

    # Hedge ratio via OLS: price_a = alpha + beta * price_b
    X = sm.add_constant(price_b.values)
    model = sm.OLS(price_a.values, X).fit()
    beta = model.params[1]
    alpha = model.params[0]

    spread = price_a - (alpha + beta * price_b)
    adf_stat, adf_pvalue, *_ = adfuller(spread)

    return {
        "coint_stat": score,
        "coint_pvalue": pvalue,
        "beta": beta,
        "alpha": alpha,
        "spread_adf_stat": adf_stat,
        "spread_adf_pvalue": adf_pvalue,
        "is_cointegrated": pvalue < 0.05,
    }


def zscore_spread(price_a: pd.Series, price_b: pd.Series, beta: float, alpha: float,
                   lookback: int = 720) -> pd.Series:
    """
    Build a rolling z-scored spread between two cointegrated series.

    lookback default of 720 (= 12 hours of 1-min bars) sets the window over
    which we estimate the spread's mean/std -- short enough to adapt to
    regime changes, long enough to be statistically stable.
    """
    spread = price_a - (alpha + beta * price_b)
    rolling_mean = spread.rolling(lookback).mean()
    rolling_std = spread.rolling(lookback).std()
    z = (spread - rolling_mean) / rolling_std
    return z


def lead_lag_correlation(returns_leader: pd.Series, returns_laggard: pd.Series,
                          max_lag: int = 10) -> pd.Series:
    """
    Cross-correlation of laggard returns against leader returns at lags 0..max_lag.
    A peak at lag=k > 0 indicates the leader's return at time t predicts the
    laggard's return at time t+k.
    """
    results = {}
    for lag in range(0, max_lag + 1):
        results[lag] = returns_laggard.corr(returns_leader.shift(lag))
    return pd.Series(results, name="cross_correlation")


def lead_lag_signal(returns_leader: pd.Series, lag: int, threshold_std: float = 1.0) -> pd.Series:
    """
    Simple lead-lag trading signal: when the leader's lagged return exceeds
    `threshold_std` standard deviations, predict the laggard moves the same
    direction. Returns +1 (long laggard), -1 (short laggard), 0 (flat).

    signal[t] is built from returns_leader[t - lag], i.e. information that
    was already known `lag` bars ago -- this lag IS the execution-realistic
    delay. lag must be >= 1, or the signal would use the leader's
    contemporaneous (same-bar) return, which is not tradeable information
    and would constitute lookahead bias.
    """
    if lag < 1:
        raise ValueError(f"lag must be >= 1 to avoid lookahead bias, got lag={lag}")

    leader_signal = returns_leader.shift(lag)
    std = leader_signal.std()
    signal = pd.Series(0, index=leader_signal.index)
    signal[leader_signal > threshold_std * std] = 1
    signal[leader_signal < -threshold_std * std] = -1
    return signal


def spread_reversion_signal(zscore: pd.Series, entry_z: float = 2.0, exit_z: float = 0.5) -> pd.Series:
    """
    Mean-reversion signal from a z-scored spread.

    Position logic (state machine, not just a threshold snapshot -- this
    matters because real positions persist between entry and exit, they
    don't reset every bar):
      - Enter LONG the spread (+1) when z < -entry_z (spread unusually low)
      - Enter SHORT the spread (-1) when z > +entry_z (spread unusually high)
      - Exit to flat (0) when |z| < exit_z (spread has reverted)
      - Otherwise hold previous position
    """
    position = np.zeros(len(zscore))
    current = 0
    z_vals = zscore.values

    for i in range(len(z_vals)):
        z = z_vals[i]
        if np.isnan(z):
            position[i] = current
            continue
        if current == 0:
            if z < -entry_z:
                current = 1
            elif z > entry_z:
                current = -1
        else:
            if abs(z) < exit_z:
                current = 0
        position[i] = current

    return pd.Series(position, index=zscore.index, name="position")
