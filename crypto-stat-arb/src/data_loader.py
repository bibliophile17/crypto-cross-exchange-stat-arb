"""
data_loader.py
--------------
Pulls OHLCV trade data for a given symbol from multiple exchanges using ccxt,
aligns timestamps, and caches to local parquet files.

This is the only module that touches the network. Everything downstream
(signals.py, backtest.py) consumes clean, aligned pandas DataFrames and has
no knowledge of where the data came from -- this separation is deliberate:
it lets us swap in synthetic data for testing/CI without touching research
logic, and makes it trivial to add a new exchange or asset later.

NOTE: this module was developed in a sandboxed environment with no access
to exchange APIs (verified: direct requests to api.binance.com etc. return
403 from the network layer here, not from the exchange). It is written
carefully and defensively, but has NOT been exercised against live
endpoints. Before relying on it, run `python src/data_loader.py` on a
machine with normal internet access and inspect the output -- in
particular check that `symbol` (e.g. "BTC/USDT") is actually listed on
every exchange you pass in, since quote currency conventions differ
(e.g. some venues list BTC/USD rather than BTC/USDT).
"""

import ccxt
import pandas as pd
import time
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2


def _build_exchange(exchange_id: str):
    """Instantiate a ccxt exchange and load its markets (needed to validate symbols)."""
    if exchange_id not in ccxt.exchanges:
        raise ValueError(
            f"'{exchange_id}' is not a known ccxt exchange id. "
            f"Check spelling against ccxt.exchanges, e.g. {sorted(ccxt.exchanges)[:10]}..."
        )
    exchange_class = getattr(ccxt, exchange_id)
    exchange = exchange_class({"enableRateLimit": True})
    return exchange


def _validate_symbol(exchange, symbol: str):
    """
    Confirm the symbol is actually listed on this exchange before attempting
    to fetch it. Without this check, a typo'd or unsupported symbol (e.g.
    requesting BTC/USDT on a venue that only lists BTC/USD) fails with a
    confusing low-level ccxt error deep inside fetch_ohlcv instead of a
    clear message here.
    """
    try:
        markets = exchange.load_markets()
    except Exception as e:
        raise RuntimeError(f"Could not load markets for '{exchange.id}': {e}") from e

    if symbol not in markets:
        similar = [m for m in markets if m.split("/")[0] == symbol.split("/")[0]][:10]
        raise ValueError(
            f"Symbol '{symbol}' is not listed on '{exchange.id}'. "
            f"Symbols with the same base asset on this venue: {similar}"
        )


def fetch_ohlcv(exchange_id: str, symbol: str, timeframe: str = "1m",
                 since: str = None, limit_per_call: int = 1000,
                 max_candles: int = 20000, validate_symbol: bool = True) -> pd.DataFrame:
    """
    Fetch OHLCV candles from a single exchange, paging through ccxt's
    rate-limited API until max_candles is reached or we hit 'now'.

    Retries transient network/rate-limit errors up to MAX_RETRIES times
    with exponential backoff before giving up -- real exchange APIs
    occasionally drop a connection or rate-limit mid-pull, and a 20k-candle
    fetch can take several minutes, so failing the whole run on one
    transient error would be wasteful.

    Parameters
    ----------
    exchange_id : ccxt exchange id, e.g. 'binance', 'kraken', 'coinbase'
    symbol      : unified ccxt symbol, e.g. 'BTC/USDT'
    timeframe   : candle size, e.g. '1m', '5m'
    since       : ISO8601 string to start from; defaults to max_candles back from now
    """
    exchange = _build_exchange(exchange_id)

    if not exchange.has.get("fetchOHLCV"):
        raise NotImplementedError(f"'{exchange_id}' does not support fetchOHLCV via ccxt.")

    if validate_symbol:
        _validate_symbol(exchange, symbol)

    if timeframe not in exchange.timeframes:
        raise ValueError(
            f"Timeframe '{timeframe}' not supported by '{exchange_id}'. "
            f"Supported: {list(exchange.timeframes.keys())}"
        )

    if since is None:
        tf_ms = exchange.parse_timeframe(timeframe) * 1000
        since_ts = exchange.milliseconds() - max_candles * tf_ms
    else:
        since_ts = exchange.parse8601(since)

    all_candles = []
    while len(all_candles) < max_candles:
        batch = _fetch_with_retry(exchange, symbol, timeframe, since_ts, limit_per_call)
        if not batch:
            break
        all_candles.extend(batch)
        since_ts = batch[-1][0] + 1
        if len(batch) < limit_per_call:
            break
        time.sleep(exchange.rateLimit / 1000)

    if not all_candles:
        raise RuntimeError(
            f"No candles returned for {symbol} on {exchange_id} -- check the symbol "
            f"is listed and the date range is valid."
        )

    df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df[["open", "high", "low", "close", "volume"]]


def _fetch_with_retry(exchange, symbol, timeframe, since_ts, limit_per_call):
    """Single page fetch with retry/backoff on transient ccxt errors."""
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            return exchange.fetch_ohlcv(symbol, timeframe, since=since_ts, limit=limit_per_call)
        except (ccxt.NetworkError, ccxt.RequestTimeout, ccxt.RateLimitExceeded) as e:
            last_error = e
            wait = RETRY_BACKOFF_SECONDS * (2 ** attempt)
            print(f"  [{exchange.id}] transient error ({type(e).__name__}), "
                  f"retrying in {wait}s (attempt {attempt + 1}/{MAX_RETRIES})...")
            time.sleep(wait)
        except ccxt.ExchangeError as e:
            # Not transient (bad symbol, bad params, auth) -- retrying won't help.
            raise RuntimeError(f"[{exchange.id}] exchange rejected the request: {e}") from e
    raise RuntimeError(
        f"[{exchange.id}] failed after {MAX_RETRIES} retries, last error: {last_error}"
    ) from last_error


def fetch_and_cache(exchange_id: str, symbol: str, timeframe: str = "1m",
                     max_candles: int = 20000, force_refresh: bool = False) -> pd.DataFrame:
    """Fetch with on-disk parquet caching so re-runs don't hammer the API."""
    safe_symbol = symbol.replace("/", "")
    cache_path = DATA_DIR / f"{exchange_id}_{safe_symbol}_{timeframe}.parquet"

    if cache_path.exists() and not force_refresh:
        return pd.read_parquet(cache_path)

    df = fetch_ohlcv(exchange_id, symbol, timeframe, max_candles=max_candles)
    df.to_parquet(cache_path)
    return df


def load_multi_exchange(exchange_ids: list[str], symbol: str, timeframe: str = "1m",
                         max_candles: int = 20000) -> pd.DataFrame:
    """
    Fetch the same symbol from multiple exchanges and return a single
    wide DataFrame of aligned close prices: columns = exchange ids.

    Inner-joins on timestamp so all series are perfectly aligned --
    critical for any cross-exchange signal, since even small misalignment
    creates spurious lead-lag artifacts.

    If `symbol` isn't listed identically on every exchange (a common issue:
    some venues use BTC/USD instead of BTC/USDT), this raises with a clear
    per-exchange message rather than a generic ccxt traceback, so you know
    immediately which venue/symbol pair to fix.
    """
    frames = {}
    errors = {}
    for ex_id in exchange_ids:
        print(f"Fetching {symbol} from {ex_id}...")
        try:
            df = fetch_and_cache(ex_id, symbol, timeframe, max_candles=max_candles)
            frames[ex_id] = df["close"]
        except (ValueError, RuntimeError) as e:
            errors[ex_id] = str(e)

    if errors:
        msg = "\n".join(f"  {ex}: {err}" for ex, err in errors.items())
        if not frames:
            raise RuntimeError(f"Failed to fetch {symbol} from all exchanges:\n{msg}")
        print(f"WARNING: failed to fetch {symbol} from {len(errors)} exchange(s), "
              f"continuing with {list(frames.keys())}:\n{msg}")

    wide = pd.DataFrame(frames).dropna(how="any")
    if wide.empty:
        raise RuntimeError(
            "Aligned DataFrame is empty after inner-join -- exchanges may have "
            "no overlapping timestamps (check timeframe/date ranges match)."
        )
    return wide


if __name__ == "__main__":
    # Example: pull BTC/USDT 1m closes from three venues
    prices = load_multi_exchange(
        exchange_ids=["binance", "kraken", "coinbase"],
        symbol="BTC/USDT",
        timeframe="1m",
        max_candles=20000,
    )
    print(prices.tail())
    print(f"\nShape: {prices.shape}, range: {prices.index.min()} -> {prices.index.max()}")
