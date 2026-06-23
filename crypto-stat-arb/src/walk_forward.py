"""
walk_forward.py
----------------
Out-of-sample / walk-forward validation for the strategies in signals.py
and backtest.py.

Why this matters: every result reported in run_research.py so far is, to
some degree, in-sample. The cointegration beta for the spread strategy is
estimated on the same data the strategy is then "backtested" on, and the
entry/exit z-score thresholds were picked once on the full dataset rather
than chosen on one period and validated on a held-out later period. That's
a standard and well-known way backtests overstate real-world performance:
the strategy gets to "see" the data it's being judged on.

This module fixes that by walking forward through time in non-overlapping
windows:
  1. Fit (estimate cointegration beta / hedge ratio) on an IN-SAMPLE window.
  2. Trade that fitted relationship on the immediately following OUT-OF-
     SAMPLE window, with zero re-fitting.
  3. Slide both windows forward and repeat.
  4. Report performance on out-of-sample periods ONLY -- the in-sample
     fit is never itself counted as a "result".

This is intentionally simple (fixed train/test window sizes, no parameter
search) -- the point is methodological correctness, not sophistication.
"""

import numpy as np
import pandas as pd

from signals import cointegration_test, zscore_spread, spread_reversion_signal
from backtest import backtest_spread_strategy, compute_performance_metrics


def walk_forward_spread_strategy(
    price_a: pd.Series,
    price_b: pd.Series,
    train_bars: int = 5760,    # 4 days of 1-min bars
    test_bars: int = 1440,     # 1 day of 1-min bars
    zscore_lookback: int = 720,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    transaction_cost_bps: float = 5.0,
) -> dict:
    """
    Walk-forward validation of the cointegration spread strategy.

    For each fold: estimate beta/alpha via cointegration_test on the train
    window, then trade with that FIXED beta/alpha on the following test
    window only (zscore is still computed with a rolling lookback inside
    the test window, since that's a model input available in real time,
    not a re-fit of the relationship itself).

    Returns a dict with the per-fold results and the concatenated
    out-of-sample return series (the only series that should be trusted
    as a genuine performance estimate).
    """
    n = len(price_a)
    folds = []
    oos_returns = []

    start = 0
    fold_idx = 0
    while start + train_bars + test_bars <= n:
        train_slice = slice(start, start + train_bars)
        # Test window includes `zscore_lookback` extra bars of history immediately
        # before it so the rolling z-score has a warm-up period -- those warm-up
        # bars are computed but their resulting trades are NOT counted in OOS
        # performance (sliced off below), only used to seed the rolling stats.
        warmup_start = max(0, start + train_bars - zscore_lookback)
        test_slice = slice(warmup_start, start + train_bars + test_bars)
        true_test_start = start + train_bars

        train_a, train_b = price_a.iloc[train_slice], price_b.iloc[train_slice]
        test_a, test_b = price_a.iloc[test_slice], price_b.iloc[test_slice]

        coint_result = cointegration_test(train_a, train_b)

        z = zscore_spread(test_a, test_b, coint_result["beta"], coint_result["alpha"],
                           lookback=zscore_lookback)
        position = spread_reversion_signal(z, entry_z=entry_z, exit_z=exit_z)

        bt = backtest_spread_strategy(test_a, test_b, position, beta=coint_result["beta"],
                                       transaction_cost_bps=transaction_cost_bps)

        # Trim off the warm-up region -- only count returns from true_test_start onward.
        oos_bt = bt.loc[bt.index >= price_a.index[true_test_start]]
        metrics = compute_performance_metrics(oos_bt["net_return"])

        folds.append({
            "fold": fold_idx,
            "train_start": price_a.index[start],
            "train_end": price_a.index[start + train_bars - 1],
            "test_start": price_a.index[true_test_start],
            "test_end": price_a.index[min(start + train_bars + test_bars, n) - 1],
            "train_beta": coint_result["beta"],
            "train_is_cointegrated": coint_result["is_cointegrated"],
            "train_coint_pvalue": coint_result["coint_pvalue"],
            "oos_total_return": metrics["total_return"],
            "oos_sharpe": metrics["sharpe"],
            "oos_daily_sharpe": metrics["daily_sharpe"],
            "oos_max_drawdown": metrics["max_drawdown"],
            "oos_n_trades": int((oos_bt["position"].diff() != 0).sum()),
        })
        oos_returns.append(oos_bt["net_return"])

        start += test_bars
        fold_idx += 1

    if not folds:
        raise ValueError(
            f"No folds produced -- data length ({n}) is too short for "
            f"train_bars={train_bars} + test_bars={test_bars}."
        )

    fold_df = pd.DataFrame(folds)
    concat_oos_returns = pd.concat(oos_returns).sort_index()
    concat_oos_returns = concat_oos_returns[~concat_oos_returns.index.duplicated(keep="first")]
    overall_metrics = compute_performance_metrics(concat_oos_returns)

    return {
        "fold_results": fold_df,
        "oos_returns": concat_oos_returns,
        "overall_oos_metrics": overall_metrics,
    }


def summarize_walk_forward(result: dict) -> str:
    """Human-readable summary of a walk_forward_spread_strategy() result."""
    folds = result["fold_results"]
    overall = result["overall_oos_metrics"]

    lines = [
        f"Walk-forward validation: {len(folds)} folds",
        f"  Folds where train data was cointegrated (p<0.05): "
        f"{folds['train_is_cointegrated'].sum()}/{len(folds)}",
        f"  Mean OOS total return per fold: {folds['oos_total_return'].mean():.4f}",
        f"  Fraction of folds with positive OOS return: "
        f"{(folds['oos_total_return'] > 0).mean():.2%}",
        f"  Concatenated out-of-sample performance (the number that matters):",
        f"    Total return: {overall['total_return']:.4f}",
        f"    Daily Sharpe: {overall['daily_sharpe']:.2f}",
        f"    Max drawdown: {overall['max_drawdown']:.4f}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from synthetic_data import generate_synthetic_multi_exchange

    df = generate_synthetic_multi_exchange(
        ["binance", "kraken", "coinbase"], n_periods=20000, leader="binance",
        lead_lag_periods=2, seed=7,
    )

    result = walk_forward_spread_strategy(df["kraken"], df["coinbase"])
    print(result["fold_results"][["fold", "test_start", "train_beta", "train_is_cointegrated",
                                    "oos_total_return", "oos_daily_sharpe", "oos_n_trades"]])
    print()
    print(summarize_walk_forward(result))
