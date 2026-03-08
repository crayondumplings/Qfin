"""
indicators/market_indicators.py — Market structure indicator computation.

Fetches price data from yfinance, computes four market structure indicators,
normalizes each to a 0-100 risk score, and combines them into a weighted
composite using config.MARKET_WEIGHTS.

Indicators (blueprint Section 3.2):
    price_vs_200w_ma  — BTC price / 200-week SMA. Below MA = risk-off (high score).
    volatility_180d   — 180-day annualized realized volatility. High = risk-off.
    spx_gold_ratio    — SPX / Gold. High ratio = risk-on (score inverted).
    btc_vs_spx        — BTC/SPX price ratio. Elevated ratio = late-cycle speculation.

Tickers used:
    BTC-USD   (yfinance)  — Bitcoin / USD
    ^GSPC     (yfinance)  — S&P 500
    GC=F      (yfinance)  — Gold futures (front month)

All price data is cached to /cache as parquet. Cache is considered fresh for
1 calendar day (price data is daily; macro data uses a 3-day threshold).

Normalization uses the same rolling percentile rank method as macro_indicators.
Import normalize_series from macro_indicators to keep the method consistent.

Usage (module):
    from indicators.market_indicators import compute_market_scores, compute_market_composite
    price_data = fetch_price_data()
    scores = compute_market_scores(price_data)
    composite = compute_market_composite(price_data)

Usage (CLI):
    python -m indicators.market_indicators --start 2015-01-01
    python -m indicators.market_indicators --start 2015-01-01 --refresh
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config
from indicators.macro_indicators import normalize_series

# ---------------------------------------------------------------------------
# Ticker registry
# ---------------------------------------------------------------------------

TICKERS: dict[str, str] = {
    "BTC":  "BTC-USD",   # Bitcoin, daily OHLCV via yfinance
    "SPX":  "^GSPC",     # S&P 500 index
    "GOLD": "GC=F",      # Gold futures (front month)
}

# ---------------------------------------------------------------------------
# Inversion flags for market indicators
# True  → high raw value = risk-on → score inverted so high raw → low composite
# False → high raw value = risk-off → score not inverted
# Keys must match config.MARKET_WEIGHTS.
# ---------------------------------------------------------------------------

MARKET_INVERSION: dict[str, bool] = {
    "price_vs_200w_ma": True,   # Price well above 200W MA = late-cycle risk-on → low score
    "volatility_180d":  False,  # High realized vol = elevated risk → high score
    "spx_gold_ratio":   True,   # Stocks outperforming gold = risk-on → low score
    "btc_vs_spx":       False,  # BTC strongly outperforming SPX = speculation peak → high score
}


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _cache_path(key: str) -> Path:
    """Return the absolute parquet path for a given price ticker key (e.g. 'BTC').

    Parameters
    ----------
    key : str
        Ticker key from TICKERS (e.g. 'BTC', 'SPX', 'GOLD').

    Returns
    -------
    Path
        Absolute path to the parquet cache file.
    """
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return config.CACHE_DIR / f"market_{key}.parquet"


def _cache_is_fresh(path: Path, max_age_days: int = 1) -> bool:
    """Return True if the cache file exists and is younger than max_age_days.

    Price data is fetched daily so the threshold is 1 day (vs. 3 days for
    macro data which changes weekly or monthly).

    Parameters
    ----------
    path : Path
        Path to the cache file.
    max_age_days : int
        Maximum acceptable age in calendar days.

    Returns
    -------
    bool
        True if the file exists and its mtime is within max_age_days.
    """
    if not path.exists():
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    return (datetime.now() - mtime).days < max_age_days


# ---------------------------------------------------------------------------
# Price data fetching
# ---------------------------------------------------------------------------

def fetch_price_data(
    start_date: str = "2010-01-01",
    force_refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch daily OHLCV price data for BTC, SPX, and Gold from yfinance.

    Each ticker is cached individually as a parquet file in ``config.CACHE_DIR``.
    Cache is considered fresh for 1 calendar day. The returned DataFrames have a
    DatetimeIndex and at minimum a 'Close' column (auto-adjusted).

    Parameters
    ----------
    start_date : str
        ISO date string for the earliest bar to fetch (default: '2010-01-01').
        Note: BTC-USD data on yfinance begins around 2014-09-17.
    force_refresh : bool
        If True, bypass cache and re-download from yfinance.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys: 'BTC', 'SPX', 'GOLD'. Values: daily OHLCV DataFrames.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "yfinance is not installed. Run: pip install yfinance"
        ) from exc

    price_data: dict[str, pd.DataFrame] = {}

    for key, ticker in TICKERS.items():
        cache_file = _cache_path(key)

        if not force_refresh and _cache_is_fresh(cache_file):
            df = pd.read_parquet(cache_file)
            df.index = pd.to_datetime(df.index)
            price_data[key] = df
            continue

        df = yf.download(
            ticker,
            start=start_date,
            auto_adjust=True,
            progress=False,
            multi_level_index=False,
        )

        if df.empty:
            raise ValueError(
                f"yfinance returned no data for ticker '{ticker}'. "
                "Check ticker symbol and internet connection."
            )

        df.index = pd.to_datetime(df.index)
        df.to_parquet(cache_file)
        price_data[key] = df

    return price_data


# ---------------------------------------------------------------------------
# Raw indicator computation
# ---------------------------------------------------------------------------

def compute_price_vs_200w_ma(btc_daily_close: pd.Series) -> pd.Series:
    """Compute the ratio of BTC weekly close price to its 200-week simple moving average.

    Signal logic:
        - Price well above 200W MA (ratio > 1) indicates a mature bull market.
        - Ratio at a historical extreme high → late-cycle risk-on → score inverted
          so that high ratio maps to a LOW composite score.
        - Ratio below 1 (below 200W MA) → historically strong accumulation zone
          → low ratio → high score (risk-off / accumulation signal).

    Parameters
    ----------
    btc_daily_close : pd.Series
        Daily BTC-USD closing prices with DatetimeIndex.

    Returns
    -------
    pd.Series
        Weekly (W-FRI) ratio of BTC close to 200-week SMA. Named 'price_vs_200w_ma'.
        NaN for the first 200 weeks while the MA warms up.
    """
    weekly_close = btc_daily_close.resample("W-FRI").last()
    ma_200w = weekly_close.rolling(window=200, min_periods=100).mean()
    ratio = weekly_close / ma_200w
    ratio.name = "price_vs_200w_ma"
    return ratio


def compute_volatility_180d(btc_daily_close: pd.Series) -> pd.Series:
    """Compute 180-day annualized realized volatility of BTC daily returns.

    Signal logic:
        - High realized volatility indicates elevated market risk.
        - High vol → high composite score (risk-off / caution signal).
        - Not inverted: high raw value maps directly to a high score.

    Annualization: ``std(daily_log_returns) * sqrt(252) * 100`` (expressed as %).

    Parameters
    ----------
    btc_daily_close : pd.Series
        Daily BTC-USD closing prices with DatetimeIndex.

    Returns
    -------
    pd.Series
        Weekly (W-FRI) annualized volatility in percent. Named 'volatility_180d'.
        NaN for the first 180 days while the rolling window warms up.
    """
    log_returns = np.log(btc_daily_close / btc_daily_close.shift(1))
    vol_daily = log_returns.rolling(window=180, min_periods=90).std()
    vol_annualized = vol_daily * np.sqrt(252) * 100  # percent
    vol_weekly = vol_annualized.resample("W-FRI").last()
    vol_weekly.name = "volatility_180d"
    return vol_weekly


def compute_spx_gold_ratio(
    spx_daily_close: pd.Series,
    gold_daily_close: pd.Series,
) -> pd.Series:
    """Compute the ratio of S&P 500 price to Gold price (risk-on / risk-off barometer).

    Signal logic:
        - A high SPX/Gold ratio means equities are outperforming gold — risk-on.
        - Score is inverted: high ratio → low composite score.
        - A low ratio (gold outperforming) → risk-off conditions → high score.

    Parameters
    ----------
    spx_daily_close : pd.Series
        Daily S&P 500 closing prices with DatetimeIndex.
    gold_daily_close : pd.Series
        Daily Gold futures closing prices with DatetimeIndex.

    Returns
    -------
    pd.Series
        Weekly (W-FRI) SPX/Gold price ratio. Named 'spx_gold_ratio'.
    """
    # Align on common dates before dividing
    spx_w = spx_daily_close.resample("W-FRI").last()
    gold_w = gold_daily_close.resample("W-FRI").last()
    ratio = (spx_w / gold_w).dropna()
    ratio.name = "spx_gold_ratio"
    return ratio


def compute_btc_vs_spx(
    btc_daily_close: pd.Series,
    spx_daily_close: pd.Series,
) -> pd.Series:
    """Compute the BTC/SPX price ratio as a measure of relative speculative positioning.

    Signal logic:
        - When BTC dramatically outperforms SPX (high ratio at a historical extreme),
          this indicates late-cycle speculative excess → elevated risk.
        - Not inverted: high ratio → high composite score (risk-off signal).
        - A low ratio (BTC underperforming or consolidating relative to SPX) suggests
          earlier-cycle conditions → low score.

    The ratio is computed on a weekly basis. The percentile normalization in
    ``compute_market_scores`` compares the current ratio against its 5-year history,
    capturing relative cycle positioning rather than absolute price level.

    Parameters
    ----------
    btc_daily_close : pd.Series
        Daily BTC-USD closing prices with DatetimeIndex.
    spx_daily_close : pd.Series
        Daily S&P 500 closing prices with DatetimeIndex.

    Returns
    -------
    pd.Series
        Weekly (W-FRI) BTC/SPX price ratio. Named 'btc_vs_spx'.
    """
    btc_w = btc_daily_close.resample("W-FRI").last()
    spx_w = spx_daily_close.resample("W-FRI").last()
    ratio = (btc_w / spx_w).dropna()
    ratio.name = "btc_vs_spx"
    return ratio


# ---------------------------------------------------------------------------
# Score aggregation
# ---------------------------------------------------------------------------

def compute_market_scores(
    price_data: dict[str, pd.DataFrame],
    window_years: int | None = None,
) -> dict[str, pd.Series]:
    """Compute and normalize all four market structure indicators to 0-100 scores.

    Derives raw indicator series from the price DataFrames, then applies
    ``normalize_series`` (from ``macro_indicators``) with the appropriate
    inversion flag from ``MARKET_INVERSION``.

    Parameters
    ----------
    price_data : dict[str, pd.DataFrame]
        Output of ``fetch_price_data()``. Expected keys: 'BTC', 'SPX', 'GOLD'.
    window_years : int, optional
        Rolling normalization window in years. Defaults to
        ``config.NORMALIZATION_WINDOW_YEARS``.

    Returns
    -------
    dict[str, pd.Series]
        Normalized 0-100 weekly scores. Keys match ``config.MARKET_WEIGHTS``:
        'price_vs_200w_ma', 'volatility_180d', 'spx_gold_ratio', 'btc_vs_spx'.
    """
    btc_close  = price_data["BTC"]["Close"]
    spx_close  = price_data["SPX"]["Close"]
    gold_close = price_data["GOLD"]["Close"]

    raw_indicators: dict[str, pd.Series] = {
        "price_vs_200w_ma": compute_price_vs_200w_ma(btc_close),
        "volatility_180d":  compute_volatility_180d(btc_close),
        "spx_gold_ratio":   compute_spx_gold_ratio(spx_close, gold_close),
        "btc_vs_spx":       compute_btc_vs_spx(btc_close, spx_close),
    }

    scores: dict[str, pd.Series] = {}
    for key, raw in raw_indicators.items():
        is_inv = MARKET_INVERSION.get(key, False)
        s = normalize_series(raw, window_years=window_years, is_inverted=is_inv)
        s.name = key
        scores[key] = s

    return scores


def compute_market_composite(
    price_data: dict[str, pd.DataFrame],
    window_years: int | None = None,
) -> pd.Series:
    """Compute the weighted market structure composite risk score.

    Uses ``config.MARKET_WEIGHTS`` to combine the four normalized indicator
    scores. Where an indicator has NaN at a given date, its weight is
    redistributed proportionally among available indicators.

    Note: ``config.MARKET_WEIGHTS`` includes 'btc_vs_spx' (weight 0.25), which
    is only meaningful for BTC scoring. When computing an equities-only composite,
    use ``compute_market_scores`` directly and apply custom weights in the Phase 3
    composite scoring engine.

    Parameters
    ----------
    price_data : dict[str, pd.DataFrame]
        Output of ``fetch_price_data()``.
    window_years : int, optional
        Rolling normalization window in years.

    Returns
    -------
    pd.Series
        Weekly composite market risk score in [0, 100]. Higher = more risk-off.
        Named 'market_composite'.
    """
    scores = compute_market_scores(price_data, window_years=window_years)

    if not scores:
        raise ValueError("No market scores could be computed — check price_data.")

    df = pd.DataFrame(scores)
    weights = pd.Series(
        {k: v for k, v in config.MARKET_WEIGHTS.items() if k in df.columns}
    )

    weighted_sum = df.mul(weights).sum(axis=1, min_count=1)
    weight_total = df.notna().mul(weights).sum(axis=1)
    composite = (weighted_sum / weight_total).rename("market_composite")

    return composite


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _print_score_summary(scores: dict[str, pd.Series], composite: pd.Series) -> None:
    """Print a formatted summary of the latest normalized market scores."""
    col_w = [22, 8, 12, 12, 10, 10]
    header = (
        f"{'Indicator':<{col_w[0]}}"
        f"{'Obs':>{col_w[1]}}"
        f"{'Start':>{col_w[2]}}"
        f"{'End':>{col_w[3]}}"
        f"{'Latest':>{col_w[4]}}"
        f"{'Inverted':>{col_w[5]}}"
    )
    sep = "-" * sum(col_w)
    print("\n" + sep)
    print(header)
    print(sep)
    for key, s in scores.items():
        valid = s.dropna()
        if valid.empty:
            print(f"{key:<{col_w[0]}}{'(no data)':>{col_w[1]}}")
            continue
        obs   = len(valid)
        start = valid.index.min().strftime("%Y-%m-%d")
        end   = valid.index.max().strftime("%Y-%m-%d")
        latest = f"{valid.iloc[-1]:.1f}"
        inv = "Yes" if MARKET_INVERSION.get(key, False) else "No"
        print(
            f"{key:<{col_w[0]}}"
            f"{obs:>{col_w[1]}}"
            f"{start:>{col_w[2]}}"
            f"{end:>{col_w[3]}}"
            f"{latest:>{col_w[4]}}"
            f"{inv:>{col_w[5]}}"
        )
    print(sep)
    valid_comp = composite.dropna()
    if not valid_comp.empty:
        print(
            f"\nMarket composite (latest):  {valid_comp.iloc[-1]:.1f} / 100"
            f"  [{valid_comp.index.max().strftime('%Y-%m-%d')}]"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute normalized market structure scores from yfinance price data."
    )
    parser.add_argument(
        "--start",
        default="2015-01-01",
        metavar="YYYY-MM-DD",
        help="Earliest bar date to fetch (default: 2015-01-01). BTC data begins ~2014-09.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-download from yfinance, bypassing the local cache.",
    )
    args = parser.parse_args()

    print(f"Fetching price data from {args.start} ...")
    price_data = fetch_price_data(start_date=args.start, force_refresh=args.refresh)

    print("Computing and normalizing market structure scores ...")
    scores = compute_market_scores(price_data)
    composite = compute_market_composite(price_data)

    _print_score_summary(scores, composite)
