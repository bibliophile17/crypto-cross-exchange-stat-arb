"""
run_research.py
----------------
End-to-end research pipeline: loads data (live via ccxt if reachable, else
synthetic), runs cointegration + lead-lag analysis, backtests both strategy
families across a range of transaction costs, and saves results + plots to
results/.

This is the script a reviewer would run to reproduce every number in
RESULTS.md from scratch.

Usage:
    python src/run_research.py                  # uses synthetic data
    python src/run_research.py --live            # attempts live ccxt data
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic_data import generate_synthetic_multi_exchange
from signals import (
    cointegration_test, zscore_spread, lead_lag_correlation,
    lead_lag_signal, spread_reversion_signal
)
from backtest import (
    backtest_spread_strategy, backtest_lead_lag_strategy,
    compute_performance_metrics, cost_sensitivity_table
)
from walk_forward import walk_forward_spread_strategy, summarize_walk_forward

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

EXCHANGES = ["binance", "kraken", "coinbase"]
SYMBOL = "BTC/USDT"
COST_LEVELS = (0, 1, 2, 5, 10, 20)


def load_data(use_live: bool) -> pd.DataFrame:
    if use_live:
        try:
            from data_loader import load_multi_exchange
            print("Attempting live data fetch via ccxt...")
            df = load_multi_exchange(EXCHANGES, SYMBOL, timeframe="1m", max_candles=20000)
            print(f"Live data loaded: {df.shape}")
            return df
        except Exception as e:
            print(f"Live fetch failed ({e}), falling back to synthetic data.")

    print("Generating synthetic cross-exchange data (realistic lead-lag + cointegration structure)...")
    df = generate_synthetic_multi_exchange(EXCHANGES, n_periods=20000, leader="binance",
                                            lead_lag_periods=2, seed=7)
    return df


def run_cointegration_analysis(df: pd.DataFrame) -> dict:
    print("\n=== Cointegration analysis ===")
    available = list(df.columns)
    # Generate all pairs from whatever exchanges loaded successfully
    pairs = [(available[i], available[j])
             for i in range(len(available))
             for j in range(i+1, len(available))]
    results = {}
    for a, b in pairs:
        res = cointegration_test(df[a], df[b])
        results[f"{a}_{b}"] = res
        print(f"{a} vs {b}: p-value={res['coint_pvalue']:.4g}, beta={res['beta']:.4f}, "
              f"cointegrated={res['is_cointegrated']}")
    return results


def run_spread_strategy(df: pd.DataFrame, pair: tuple, coint_result: dict) -> dict:
    a, b = pair
    z = zscore_spread(df[a], df[b], coint_result["beta"], coint_result["alpha"], lookback=720)
    position = spread_reversion_signal(z, entry_z=2.0, exit_z=0.5)

    table = cost_sensitivity_table(
        backtest_spread_strategy,
        cost_levels_bps=COST_LEVELS,
        price_a=df[a], price_b=df[b], position=position, beta=coint_result["beta"],
    )
    n_trades = int((position.diff() != 0).sum())
    return {"table": table, "z": z, "position": position, "n_trades": n_trades}


def run_lead_lag_strategy(df: pd.DataFrame, leader: str, laggard: str, max_lag: int = 6) -> dict:
    rets = df.pct_change().dropna()
    corr = lead_lag_correlation(rets[leader], rets[laggard], max_lag=max_lag)
    best_lag = int(corr.idxmax())

    if best_lag == 0:
        # No exploitable lag found -- still report the (flat) correlation profile,
        # but skip building a signal that would violate the lag>=1 lookahead guard.
        return {"corr": corr, "best_lag": best_lag, "table": None}

    sig = lead_lag_signal(rets[leader], lag=best_lag, threshold_std=1.0)
    table = cost_sensitivity_table(
        backtest_lead_lag_strategy,
        cost_levels_bps=COST_LEVELS,
        returns_laggard=rets[laggard], signal=sig,
    )
    return {"corr": corr, "best_lag": best_lag, "table": table, "signal": sig}


def plot_price_series(df: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    for col in df.columns:
        ax.plot(df.index, df[col], label=col, linewidth=0.8)
    ax.set_title(f"{SYMBOL} close price across exchanges")
    ax.set_ylabel("Price (USDT)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_spread_zscore(z: pd.Series, position: pd.Series, path: Path, pair_label: str):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(z.index, z.values, linewidth=0.7, color="steelblue")
    ax1.axhline(2.0, color="red", linestyle="--", linewidth=0.8, label="entry threshold")
    ax1.axhline(-2.0, color="red", linestyle="--", linewidth=0.8)
    ax1.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, label="exit threshold")
    ax1.axhline(-0.5, color="gray", linestyle=":", linewidth=0.8)
    ax1.set_title(f"Z-scored spread: {pair_label}")
    ax1.legend(fontsize=8)

    ax2.plot(position.index, position.values, linewidth=0.8, color="darkorange")
    ax2.set_title("Position")
    ax2.set_ylim(-1.5, 1.5)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_cost_sensitivity(table: pd.DataFrame, path: Path, title: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(table.index, table["total_return"], marker="o")
    axes[0].axhline(0, color="black", linewidth=0.6)
    axes[0].set_xlabel("Cost (bps per trade)")
    axes[0].set_ylabel("Total return")
    axes[0].set_title("Total return vs. transaction cost")

    axes[1].plot(table.index, table["daily_sharpe"], marker="o", color="darkgreen")
    axes[1].axhline(0, color="black", linewidth=0.6)
    axes[1].set_xlabel("Cost (bps per trade)")
    axes[1].set_ylabel("Daily-resampled Sharpe")
    axes[1].set_title("Sharpe vs. transaction cost")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Attempt to fetch live data via ccxt")
    args = parser.parse_args()

    df = load_data(args.live)
    available = list(df.columns)
    print(f"Available exchanges: {available}")
    plot_price_series(df, RESULTS_DIR / "price_series.png")

    coint_results = run_cointegration_analysis(df)

    # Use first available pair for spread strategy
    pair = (available[0], available[1])
    pair_key = f"{pair[0]}_{pair[1]}"
    print(f"\n=== Spread reversion strategy: {pair[0]} vs {pair[1]} ===")
    spread_res = run_spread_strategy(df, pair, coint_results[pair_key])
    print(f"Number of trades: {spread_res['n_trades']}")
    print(spread_res["table"][["total_return", "sharpe", "daily_sharpe", "max_drawdown", "hit_rate"]])
    spread_res["table"].to_csv(RESULTS_DIR / "spread_strategy_cost_sensitivity.csv")
    plot_spread_zscore(spread_res["z"], spread_res["position"],
                        RESULTS_DIR / "spread_zscore.png", f"{pair[0]} vs {pair[1]}")
    plot_cost_sensitivity(spread_res["table"], RESULTS_DIR / "spread_cost_sensitivity.png",
                           f"Spread reversion ({pair[0]}-{pair[1]}): cost sensitivity")

    # Lead-lag: first exchange leads second
    print(f"\n=== Lead-lag strategy: {available[0]} leads {available[1]} ===")
    ll_res = run_lead_lag_strategy(df, available[0], available[1])
    print(f"Best lag: {ll_res['best_lag']} bars, correlation: {ll_res['corr'][ll_res['best_lag']]:.4f}")
    if ll_res["table"] is not None:
        print(ll_res["table"][["total_return", "sharpe", "daily_sharpe", "max_drawdown", "hit_rate"]])
        ll_res["table"].to_csv(RESULTS_DIR / "leadlag_strategy_cost_sensitivity.csv")
        plot_cost_sensitivity(ll_res["table"], RESULTS_DIR / "leadlag_cost_sensitivity.png",
                               f"Lead-lag ({available[0]}->{available[1]}): cost sensitivity")

    # Walk-forward on the same pair
    print(f"\n=== Walk-forward (out-of-sample) validation: spread strategy ===")
    print("Estimates beta on a 4-day train window, trades it FIXED on the next 1-day test "
          "window, slides forward, and reports performance on out-of-sample periods only.")
    wf_result = walk_forward_spread_strategy(df[pair[0]], df[pair[1]])
    print(summarize_walk_forward(wf_result))
    wf_result["fold_results"].to_csv(RESULTS_DIR / "walk_forward_folds.csv", index=False)

    print(f"\nAll results saved to {RESULTS_DIR}/")

if __name__ == "__main__":
    main()
