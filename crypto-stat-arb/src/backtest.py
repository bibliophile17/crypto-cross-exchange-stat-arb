"""
backtest.py
-----------
Cost-aware backtesting engine for the signals in signals.py.

Design principles (these are the things that separate a credible backtest
from an overfit one, and are deliberately made explicit / hard to skip):

1. Positions are lagged by one bar relative to the signal -- you can't
   trade on a price you've just observed in the same instant. This alone
   eliminates a huge class of lookahead-bias bugs.
2. Transaction costs are charged on every position CHANGE, not every bar,
   and are configurable in basis points to reflect real exchange fees
   (typically 2-10 bps per side for crypto spot/perp).
3. Returns are computed on capital actually at risk (position-weighted),
   not on a fixed notional, so leverage/sizing decisions are explicit.
4. The engine reports the standard institutional metrics (Sharpe, Sortino,
   max drawdown, hit rate, turnover) plus a cost-sensitivity table, since
   "is this strategy robust to costs" is usually the first question asked
   in review -- not just "what's the Sharpe at zero cost".
"""

import numpy as np
import pandas as pd


def backtest_spread_strategy(
    price_a: pd.Series,
    price_b: pd.Series,
    position: pd.Series,
    beta: float,
    transaction_cost_bps: float = 5.0,
    periods_per_year: int = 525_600,  # 1-minute bars
) -> pd.DataFrame:
    """
    Backtest a spread position (long/short price_a vs beta * price_b).

    A position of +1 means: long 1 unit of price_a, short `beta` units of
    price_b. Position is lagged by 1 bar to avoid lookahead bias -- the
    signal computed using bar t's close can only be acted on starting bar t+1.

    Returns a DataFrame with per-bar pnl, cumulative pnl, and net positions,
    suitable for feeding into `compute_performance_metrics`.
    """
    position = position.shift(1).fillna(0)  # lag to prevent lookahead

    ret_a = price_a.pct_change()
    ret_b = price_b.pct_change()

    # Spread return: long leg return minus beta-weighted short leg return.
    # Using simple returns scaled by relative notional (beta) is standard
    # for a dollar-neutral-ish spread trade.
    gross_return = position * (ret_a - beta * ret_b)

    # Transaction costs: charged on the change in (absolute) position size,
    # applied to BOTH legs since each leg is a separate trade on a separate venue.
    position_change = position.diff().abs().fillna(0)
    cost = position_change * (transaction_cost_bps / 10_000) * (1 + abs(beta))

    net_return = gross_return - cost

    df = pd.DataFrame({
        "position": position,
        "gross_return": gross_return,
        "cost": cost,
        "net_return": net_return,
        "cum_gross": (1 + gross_return.fillna(0)).cumprod() - 1,
        "cum_net": (1 + net_return.fillna(0)).cumprod() - 1,
    })
    return df


def backtest_lead_lag_strategy(
    returns_laggard: pd.Series,
    signal: pd.Series,
    transaction_cost_bps: float = 5.0,
) -> pd.DataFrame:
    """
    Backtest a directional lead-lag signal: signal in {-1, 0, 1} predicts
    the laggard's return at the SAME timestamp index (signals.lead_lag_signal
    builds this by shifting the leader's return forward by `lag` bars before
    thresholding, so signal[t] is already only a function of information
    available at or before t - lag).

    IMPORTANT: no additional shift is applied here. The forecast lag built
    into `signal` (>= 1 bar, by construction in lead_lag_signal) already
    is the execution delay -- adding another .shift(1) would push the
    trade a bar too late and silently destroy genuine edge. If you pass in
    a hand-built signal that is NOT already lagged (e.g. zero-lag), you
    must shift it yourself before calling this function.
    """
    position = signal.fillna(0)
    gross_return = position * returns_laggard

    position_change = position.diff().abs().fillna(0)
    cost = position_change * (transaction_cost_bps / 10_000)

    net_return = gross_return - cost

    df = pd.DataFrame({
        "position": position,
        "gross_return": gross_return,
        "cost": cost,
        "net_return": net_return,
        "cum_gross": (1 + gross_return.fillna(0)).cumprod() - 1,
        "cum_net": (1 + net_return.fillna(0)).cumprod() - 1,
    })
    return df


def compute_performance_metrics(returns: pd.Series, periods_per_year: int = 525_600) -> dict:
    """
    Standard performance metrics from a per-bar net return series.

    periods_per_year default assumes 1-minute bars trading 24/7 (crypto
    never closes): 60 * 24 * 365 = 525,600. Pass a different value for
    other bar sizes (e.g. 105,120 for 5-min bars).

    NOTE ON ANNUALIZED SHARPE AT HIGH FREQUENCY: annualizing directly from
    1-minute returns multiplies by sqrt(525,600) (~725x). For a thin,
    noisy per-bar edge this amplifies estimation noise into Sharpe values
    that look implausibly large or small (e.g. -100+). This is a known
    pitfall, not a strategy property -- the raw-bar Sharpe below should
    always be read alongside `daily_sharpe` (computed from returns
    resampled to daily P&L), which is far less prone to this distortion
    and is the more honest number to quote.
    """
    returns = returns.dropna()
    if len(returns) == 0 or returns.std() == 0:
        return {k: np.nan for k in [
            "annualized_return", "annualized_vol", "sharpe", "daily_sharpe", "sortino",
            "max_drawdown", "calmar", "hit_rate", "avg_trade_return",
            "total_return", "n_periods"
        ]}

    cum = (1 + returns).cumprod()
    total_return = cum.iloc[-1] - 1

    if total_return <= -1:
        # A spread/pairs position is not bounded at -100% the way a simple
        # long-only position is (it's effectively leveraged), so a loss
        # exceeding -100% is possible and meaningful in its own right --
        # it signals the strategy blew up, not just "lost money". The
        # standard CAGR formula ((1+r)^(1/years)) is undefined for r<=-1
        # (negative base, fractional exponent), so annualized_return is
        # reported as NaN in this case rather than silently producing a
        # discarded complex number.
        annualized_return = np.nan
    else:
        annualized_return = (1 + total_return) ** (periods_per_year / len(returns)) - 1
    annualized_vol = returns.std() * np.sqrt(periods_per_year)
    sharpe = (returns.mean() / returns.std()) * np.sqrt(periods_per_year) if returns.std() > 0 else np.nan

    downside = returns[returns < 0]
    sortino = (returns.mean() / downside.std()) * np.sqrt(periods_per_year) if len(downside) > 0 and downside.std() > 0 else np.nan

    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    max_drawdown = drawdown.min()

    calmar = annualized_return / abs(max_drawdown) if max_drawdown != 0 else np.nan

    nonzero_returns = returns[returns != 0]
    hit_rate = (nonzero_returns > 0).mean() if len(nonzero_returns) > 0 else np.nan

    return {
        "annualized_return": annualized_return,
        "annualized_vol": annualized_vol,
        "sharpe": sharpe,
        "daily_sharpe": daily_sharpe(returns),
        "sortino": sortino,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
        "hit_rate": hit_rate,
        "total_return": total_return,
        "n_periods": len(returns),
    }


def daily_sharpe(returns: pd.Series, bars_per_day: int = 1440) -> float:
    """
    Sharpe computed from returns resampled to daily P&L (sum of per-bar
    returns within each day, treated as simple daily returns), then
    annualized by sqrt(365). This is the more robust companion to the
    raw-bar Sharpe -- see note in compute_performance_metrics.

    Falls back to NaN if there's less than ~2 days of data.
    """
    if not isinstance(returns.index, pd.DatetimeIndex):
        # No timestamp index available (e.g. plain integer index in a unit
        # test) -- fall back to a fixed-bar-count grouping instead.
        n_days = len(returns) // bars_per_day
        if n_days < 2:
            return np.nan
        grouped = returns.iloc[:n_days * bars_per_day].groupby(
            np.arange(n_days * bars_per_day) // bars_per_day
        ).sum()
    else:
        grouped = returns.resample("1D").sum()

    grouped = grouped.dropna()
    if len(grouped) < 2 or grouped.std() == 0:
        return np.nan
    return (grouped.mean() / grouped.std()) * np.sqrt(365)


def cost_sensitivity_table(backtest_fn, cost_levels_bps=(0, 1, 2, 5, 10, 20), **kwargs) -> pd.DataFrame:
    """
    Re-run a backtest across a range of transaction cost assumptions and
    report Sharpe / total return at each level. This is the single most
    important robustness check for any signal: a strategy that only works
    at zero cost is not a strategy, it's noise mining.
    """
    rows = []
    for bps in cost_levels_bps:
        result = backtest_fn(transaction_cost_bps=bps, **kwargs)
        metrics = compute_performance_metrics(result["net_return"])
        rows.append({"cost_bps": bps, **metrics})
    return pd.DataFrame(rows).set_index("cost_bps")
