"""
synthetic_data.py
------------------
Generates synthetic but realistic cross-exchange price data for testing and
demonstration purposes, used ONLY when live exchange APIs are unreachable
(e.g. sandboxed environments, CI, offline development).

In production / normal local use, data_loader.py pulls real data via ccxt
and this module is never imported.

The synthetic process is deliberately built to mimic real cross-exchange
microstructure rather than just being random noise:
  - A single shared "fair value" Brownian process drives all venues (since
    they're trading the same underlying asset).
  - Each venue adds idiosyncratic microstructure noise (its own order flow,
    liquidity, latency to the broader market).
  - One venue (by default, the largest by volume) leads the others by a
    short lag, mimicking real price discovery dynamics where the most
    liquid venue tends to move first.
  - Small persistent venue-specific spreads are added to mimic fee/funding
    differences and liquidity premia.
"""

import numpy as np
import pandas as pd


def generate_synthetic_multi_exchange(
    exchange_ids: list[str],
    n_periods: int = 20000,
    freq: str = "1min",
    start_price: float = 60000.0,
    fair_value_vol: float = 0.0006,
    idiosyncratic_vol: float = 0.00025,
    lead_lag_periods: int = 2,
    leader: str = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Returns a wide DataFrame of close prices, columns = exchange_ids,
    indexed by timestamp, mimicking real cross-exchange BTC/USDT-style data.
    """
    rng = np.random.default_rng(seed)
    leader = leader or exchange_ids[0]

    timestamps = pd.date_range(end=pd.Timestamp.now("UTC").floor(freq), periods=n_periods, freq=freq)

    # Shared fair-value log-price process (geometric Brownian motion, no drift)
    fair_value_returns = rng.normal(0, fair_value_vol, n_periods)
    log_fair_value = np.log(start_price) + np.cumsum(fair_value_returns)

    data = {}
    for ex_id in exchange_ids:
        # Persistent venue-specific premium (mimics fee/funding/liquidity differences), in bps
        venue_premium_bps = rng.normal(0, 1.5)

        # Idiosyncratic noise: small, mean-reverting deviations from fair value
        # (kept deliberately small relative to fair_value moves, since in reality
        # cross-exchange prices for the same asset are highly correlated --
        # that's precisely what makes dislocations rare, small, and worth modeling)
        noise = rng.normal(0, idiosyncratic_vol, n_periods)
        idiosyncratic_log = pd.Series(noise).rolling(5, min_periods=1).mean().values

        if ex_id == leader:
            log_price = log_fair_value.copy()
        else:
            # Lagging venue: price discovery arrives `lead_lag_periods` steps late.
            # We shift forward and backfill the start with the first available value.
            log_price = np.empty(n_periods)
            log_price[lead_lag_periods:] = log_fair_value[:-lead_lag_periods]
            log_price[:lead_lag_periods] = log_fair_value[0]

        log_price = log_price + idiosyncratic_log + venue_premium_bps / 10000.0
        data[ex_id] = np.exp(log_price)

    df = pd.DataFrame(data, index=timestamps)
    return df


if __name__ == "__main__":
    df = generate_synthetic_multi_exchange(["binance", "kraken", "coinbase"], leader="binance", lead_lag_periods=2)
    print(df.tail())
    print(f"\nShape: {df.shape}")

    rets = df.pct_change().dropna()
    print(f"\nContemporaneous (lag-0) return correlation:\n{rets.corr()}")

    # The real diagnostic: laggards should correlate with the leader at lag = lead_lag_periods,
    # NOT at lag 0. This is the lead-lag relationship a real cross-exchange signal would exploit.
    print("\nCross-correlation of kraken returns with lagged binance returns:")
    for lag in range(0, 5):
        c = rets["kraken"].corr(rets["binance"].shift(lag))
        print(f"  lag={lag}: {c:.4f}")

