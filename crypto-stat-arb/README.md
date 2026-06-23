# Cross-Exchange Crypto Statistical Arbitrage: Signal Research & Cost-Aware Backtesting

A research project testing whether short-term price relationships between
cryptocurrency exchanges (cointegration-based mean reversion, and lead-lag
price discovery effects) survive realistic transaction costs.

**The headline finding is a negative result, reported honestly**: a
naive spread mean-reversion strategy is profitable gross of costs but loses
money at any realistic transaction cost (breakeven around 1bp, deeply
negative by 5bps) — and this holds up under walk-forward out-of-sample
validation (9/9 folds negative, consistent magnitude), not just on the
full in-sample backtest. A lead-lag strategy holds up much better, with a
breakeven around 5bps — but on synthetic data with a deliberately strong,
near-deterministic lag, so that result should be read as an upper bound on
what the *method* can achieve, not a real expected return. The project's
value is the methodology used to reach and stress-test those conclusions,
not a claim of a profitable live strategy.

## Why this project

This was built to demonstrate the specific research workflow used at
quant trading firms: form a hypothesis about market structure, test it
statistically, build a signal, backtest it with realistic frictions, and
be honest about whether the edge survives those frictions. Most student
projects stop at "the backtest shows positive Sharpe" — the harder and
more valuable skill is knowing *when a result doesn't hold up* and why.

## What's actually here

```
src/
  data_loader.py      # Live data via ccxt (Binance, Kraken, Coinbase, ...)
  synthetic_data.py    # Realistic synthetic fallback (see note below)
  signals.py           # Cointegration test, z-scored spread, lead-lag detection
  backtest.py           # Cost-aware backtest engine + performance metrics
  walk_forward.py        # Out-of-sample validation (rolling train/test windows)
  run_research.py       # End-to-end pipeline: data -> signals -> backtest -> plots
tests/
  test_signals_and_backtest.py   # 20 unit tests, incl. 3 regression tests for real bugs found during dev
results/                # Generated plots + CSVs (see below)
```

### A note on data

`data_loader.py` pulls real 1-minute OHLCV data from Binance, Kraken, and
Coinbase via [ccxt](https://github.com/ccxt/ccxt) — this is the intended
data source and requires no code changes to run live. The sandboxed
environment this was developed in cannot reach exchange APIs, so
`synthetic_data.py` generates a stand-in dataset for development and
demonstration: a shared fair-value random walk observed by three venues,
each with a small amount of independent microstructure noise and one
configurable, deliberate lag (one venue leads the others by 2 bars). This
construction is documented in the module docstring, validated with a
negative control (see Results), and is never silently substituted — the
pipeline tells you explicitly which data source it used.

## Methodology

**1. Cointegration testing** (Engle-Granger) on cross-exchange price pairs
to confirm a statistically valid basis for a mean-reversion trade exists
before building anything on top of it.

**2. Two independent signal families:**
- *Spread mean-reversion*: z-score the cointegrating spread, enter when
  it's more than 2 standard deviations from its rolling mean, exit when it
  reverts inside 0.5.
- *Lead-lag*: cross-correlate returns across venues at multiple lags to
  detect price-discovery effects (the more liquid venue tends to move
  first), then trade the laggard's predicted move.

**3. Cost-aware backtesting** with a 1-bar execution lag (no lookahead),
transaction costs charged per position change in basis points, and a
full cost-sensitivity sweep (0–20bps) rather than a single cost
assumption — because "is this robust to costs" is the first question
any real review asks.

**4. Negative control**: testing the lead-lag method on a pair of venues
that should *not* have an exploitable lag between them (both lag the same
leader equally), to confirm the method isn't just finding spurious
patterns. It correctly finds the correlation peak at lag=0, not at a
positive lag — see Results.

## Results

### Cointegration
All three exchange pairs are strongly cointegrated (p ≈ 0), with hedge
ratios (beta) close to 1.0, as expected for the same asset traded on
different venues.

| Pair | p-value | beta |
|---|---|---|
| kraken vs coinbase | 2.4e-30 (spread ADF) | 0.9998 |
| binance vs kraken | ~0 | 0.9983 |
| binance vs coinbase | ~0 | 0.9982 |

### Spread mean-reversion: cost sensitivity (kraken vs coinbase, 853 trades)

| Cost (bps) | Total return | Daily Sharpe | Max drawdown |
|---|---|---|---|
| 0 | +15.5% | 56.6 | -0.07% |
| 1 | -2.6% | -49.6 | -2.6% |
| 2 | -17.9% | -58.1 | -17.9% |
| 5 | -50.8% | -57.9 | -50.8% |

**Reading**: gross of costs the spread genuinely mean-reverts (positive
Sharpe, small drawdown). The strategy trades too often relative to the
size of each reversion — average edge per trade is roughly an order of
magnitude smaller than a single round-trip's transaction cost — so it
breaks even around 1bp and is unviable at realistic crypto spot fees
(typically 2-10bps round trip). Widening the entry threshold (tested at
1.5–3.5 std) reduces trade count and shrinks losses monotonically but
never crosses into profitability on this dataset, confirming costs (not
a flawed signal) are the binding constraint.

### Lead-lag: cost sensitivity (binance leads kraken by 2 bars, corr=0.986)

| Cost (bps) | Total return | Daily Sharpe |
|---|---|---|
| 0 | +307.8x | 73.0 |
| 1 | +104.5x | 72.6 |
| 2 | +35.1x | 71.9 |
| 5 | +0.44x | 35.8 |
| 10 | -99.3% | -74.3 |

**Reading**: breakeven sits around 5bps — far more robust than the
spread strategy. *Caveat, stated plainly*: the synthetic data has a
near-deterministic lag built in deliberately to validate the detection
method, so these magnitudes are an upper bound on what's achievable, not
a realistic forecast. The qualitative conclusion that matters is the
shape of the curve and the comparison to the negative control below, not
the absolute return figures.

### Negative control
Testing lead-lag detection between kraken and coinbase (two venues that
lag the same leader equally, so neither should lead the other) correctly
shows the correlation peak at **lag = 0** (0.986), not at any positive
lag — confirming the method detects genuine lead-lag structure rather
than spurious correlation at arbitrary lags.

### Walk-forward (out-of-sample) validation

Every result above estimates the cointegration beta on the same data the
strategy is then evaluated on — a classic source of overstated backtest
performance. `walk_forward.py` fixes this: it estimates beta on a 4-day
train window, trades that **fixed** beta on the following 1-day test
window with zero re-fitting, then slides forward and repeats, reporting
performance on out-of-sample periods only.

| Metric | Value |
|---|---|
| Folds | 9 |
| Folds cointegrated in-sample (p<0.05) | 9/9 |
| Folds with positive OOS return | 0/9 |
| Concatenated OOS total return | -36.6% |
| Concatenated OOS daily Sharpe | -55.4 |

**Reading**: the relationship is consistently detected as cointegrated
in every training window (the statistical pattern itself is real and
stable), but the strategy is negative out-of-sample in every single
fold, with a similar magnitude each time. This is good evidence that
the original full-sample result wasn't an artifact of in-sample
overfitting — the cost problem is structural, not a fitted-threshold
illusion. This is the more trustworthy version of the spread-strategy
conclusion above, and the two agree.

## Engineering notes (for technical reviewers)

A few real issues surfaced and fixed during development, kept visible
rather than silently cleaned up, because the debugging process is part
of what this project demonstrates:

- **Module naming collision**: an early version of `signals.py` was named
  `signal.py`, shadowing Python's stdlib `signal` module and breaking
  `statsmodels`'/`pyarrow`'s internal imports with a confusing circular-import
  error. Fixed by renaming.
- **Lookahead-bias guard**: `lead_lag_signal()` raises `ValueError` if
  called with `lag < 1`, since a zero-lag signal would use the leader's
  contemporaneous (untradeable) return.
- **Double-shift bug** (caught by a unit test, not manual inspection):
  the lead-lag backtest originally applied an extra `.shift(1)` on top of
  the lag already encoded in the signal, silently destroying real
  predictive edge — a noiseless, perfectly-correlated synthetic signal
  was producing *negative* gross PnL, which is a logical impossibility.
  Root-caused by checking the signal's directional accuracy independently
  of the backtest, found 100% correct, which isolated the bug to the
  backtest's lag handling. Fixed and locked in with a regression test
  (`test_lead_lag_backtest_no_double_shift`).
- **High-frequency Sharpe distortion**: annualizing directly from 1-minute
  returns (×√525,600) amplifies estimation noise into implausible Sharpe
  values for thin per-bar edges. `compute_performance_metrics` now reports
  both the raw-bar Sharpe and a `daily_sharpe` (computed from resampled
  daily P&L), with the difference documented in the docstring — the daily
  figure is the one that should be trusted.
- **Negative-base CAGR bug**: the spread strategy's per-bar return
  (`position * (ret_a - beta*ret_b)`) is a leveraged spread P&L, not a
  bounded simple return — a single noisy bar can itself be below -100%
  (observed in practice during walk-forward validation: individual bars
  reached -666%). When cumulative return crosses below -100%, the
  standard CAGR formula `(1+r)^(1/years)` hits a negative base with a
  fractional exponent, which NumPy silently evaluates to a complex number
  and discards (visible only as a `RuntimeWarning`, not a clear failure).
  `compute_performance_metrics` now explicitly checks for this and
  reports `annualized_return` as `NaN` with the reason documented inline,
  caught by a regression test
  (`test_compute_performance_metrics_handles_loss_exceeding_100pct`).
- **Live data hardening, not yet exercised**: `data_loader.py` was
  developed in a sandboxed environment with no access to exchange APIs
  (confirmed: requests to `api.binance.com` etc. are blocked at the
  network layer here, not by the exchange). It's written defensively —
  symbol validation against each exchange's actual market list, retries
  with backoff on transient `ccxt` network/rate-limit errors, clear
  per-exchange error messages instead of a generic traceback — but has
  **not been run against live endpoints**. Run `python src/data_loader.py`
  on a machine with normal internet access before trusting it, and
  double check `BTC/USDT` is actually the right symbol on every exchange
  you use (some venues quote in USD, not USDT).

## Running it

```bash
pip install -r requirements.txt
python -m pytest tests/ -v          # 20 tests, all passing
python src/run_research.py          # synthetic data (default, runs anywhere)
python src/run_research.py --live   # real exchange data via ccxt
```

## Honest limitations

- 1-minute OHLCV close prices, not full order-book/tick data — real
  microstructure (queue position, partial fills, latency) is not modeled.
- Transaction costs are a flat bps assumption; real costs vary by venue,
  order type (maker/taker), and size.
- Walk-forward validation uses fixed window sizes and a single set of
  entry/exit thresholds chosen once, not re-optimized per fold or swept
  for sensitivity within the walk-forward loop itself — a natural next
  step would be nesting a threshold sweep inside each training window.
- Synthetic data is a stand-in for live data in this environment; live
  results would need to be re-run and re-validated before any of the
  above conclusions could be trusted on real markets. `data_loader.py`
  has not been exercised against live exchange APIs (see Engineering
  notes) and should be smoke-tested first.
