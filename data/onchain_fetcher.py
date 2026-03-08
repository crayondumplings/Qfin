"""
data/onchain_fetcher.py — On-chain data fetcher.

Sources:
    CoinMetrics Community API v4 — all indicators (no API key required)
        https://docs.coinmetrics.io/api/v4/

    MVRV Z-score:
        Fetches raw CapMVRVCur (Market Cap / Realized Cap ratio), then computes
        a Z-score using a 4-year (1461-day) rolling mean and standard deviation.

    Puell Multiple:
        Fetches IssTotUSD (total daily BTC issuance in USD — block subsidy + fees)
        directly from CoinMetrics, then divides by its 365-day rolling mean.
        Formula: puell = IssTotUSD / rolling_365d_mean(IssTotUSD)

        CryptoQuant was previously used for this metric but has been replaced by
        the CoinMetrics Community API so no API key is required.

Indicators returned by fetch_all_onchain():
    mvrv_z_score   — rolling Z-score of CapMVRVCur (CoinMetrics)
    puell_multiple — miner issuance revenue multiple (CoinMetrics)

RHODL Ratio was removed: it was Glassnode-only with no free-tier alternative.
Its weight (35%) has been redistributed proportionally in config.ONCHAIN_WEIGHTS.

Cache freshness: 7 days (on-chain metrics change slowly; weekly re-fetch is
sufficient for weekly regime scoring).

Usage (module):
    from data.onchain_fetcher import fetch_all_onchain
    data = fetch_all_onchain(start_date="2015-01-01")

Usage (CLI):
    python -m data.onchain_fetcher --start 2015-01-01
    python -m data.onchain_fetcher --start 2015-01-01 --refresh
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config

# ---------------------------------------------------------------------------
# Series registry
# ---------------------------------------------------------------------------

ONCHAIN_SERIES: dict[str, dict] = {
    "mvrv_z_score": {
        "source":       "coinmetrics",
        "raw_metrics":  ["CapMVRVCur"],
        "source_url":   "https://docs.coinmetrics.io/api/v4/",
        "description":  (
            "MVRV Z-score: rolling Z-score of the Market Cap / Realized Cap ratio "
            "(CapMVRVCur) using a 4-year (1461-day) rolling window. Measures how far "
            "current MVRV deviates from its historical mean in units of standard deviation."
        ),
        "signal_logic": (
            "High Z-score = market significantly overvalued vs. realized cost basis "
            "= late-cycle speculative peak → high composite score. Not inverted."
        ),
        "is_inverted":      False,
        "frequency":        "daily",
        "api_key_required": False,
    },
    "puell_multiple": {
        "source":       "coinmetrics",
        "raw_metrics":  ["IssTotUSD"],
        "source_url":   "https://docs.coinmetrics.io/api/v4/",
        "description":  (
            "Puell Multiple: total daily BTC issuance in USD (IssTotUSD — block "
            "subsidy + fees) divided by its 365-day rolling mean. Measures miner "
            "revenue relative to the historical norm. Sourced entirely from the "
            "CoinMetrics Community API (no API key required)."
        ),
        "signal_logic": (
            "High multiple = miners earning far above the historical average "
            "= likely distribution phase = increased sell pressure "
            "→ high composite score. Not inverted."
        ),
        "is_inverted":      False,
        "frequency":        "daily",
        "api_key_required": False,
    },
}

_COINMETRICS_BASE  = "https://community-api.coinmetrics.io/v4"
_MVRV_Z_WINDOW     = 1461   # 4-year rolling window for Z-score (days)
_PUELL_MA_WINDOW   = 365    # 1-year rolling mean for Puell Multiple denominator


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _cache_path(key: str) -> Path:
    """Return the absolute parquet cache path for an on-chain indicator.

    Parameters
    ----------
    key : str
        Indicator key, e.g. 'mvrv_z_score'.

    Returns
    -------
    Path
        config.CACHE_DIR / onchain_{key}.parquet
    """
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return config.CACHE_DIR / f"onchain_{key}.parquet"


def _cache_is_fresh(path: Path, max_age_days: int = 7) -> bool:
    """Return True if the cache file exists and is younger than max_age_days.

    On-chain data is updated daily but changes slowly; a 7-day re-fetch cadence
    is sufficient for weekly regime scoring.

    Parameters
    ----------
    path : Path
        Path to the parquet cache file.
    max_age_days : int
        Maximum acceptable age in calendar days (default 7).

    Returns
    -------
    bool
    """
    if not path.exists():
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    return (datetime.now() - mtime).days < max_age_days


# ---------------------------------------------------------------------------
# CoinMetrics fetch helper (shared by all indicators)
# ---------------------------------------------------------------------------

def _fetch_coinmetrics_paginated(
    metric: str,
    start_time: str = "2010-01-01",
    frequency: str = "1d",
) -> pd.Series:
    """Fetch a full historical series from the CoinMetrics Community API v4.

    No API key is required. The API returns results newest-first per page
    and paginates backward via ``next_page_url``. All pages are collected,
    combined, deduplicated, and sorted ascending before returning.

    API details:
        Base URL : https://community-api.coinmetrics.io/v4
        Endpoint : /timeseries/asset-metrics
        Params   : assets, metrics, frequency, start_time, page_size
        Note     : use ``page_size``, not ``limit`` (limit returns 400).

    Parameters
    ----------
    metric : str
        CoinMetrics metric name, e.g. 'CapMVRVCur'.
    start_time : str
        ISO date string for the start of the requested range.
    frequency : str
        Data frequency: '1d' (daily), '1h' (hourly), etc.

    Returns
    -------
    pd.Series
        Timezone-naive DatetimeIndex (UTC) → float, sorted ascending.
        Named by ``metric``.

    Raises
    ------
    requests.HTTPError
        On non-200 HTTP responses not otherwise handled.
    ValueError
        If the API returns an error payload.
    """
    url = f"{_COINMETRICS_BASE}/timeseries/asset-metrics"
    params: dict = {
        "assets":     "btc",
        "metrics":    metric,
        "frequency":  frequency,
        "start_time": start_time,
        "page_size":  10000,
    }

    all_rows: list[dict] = []

    while True:
        resp = requests.get(url, params=params, timeout=30)

        if resp.status_code != 200:
            body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            err  = body.get("error", {})
            raise ValueError(
                f"CoinMetrics API error {resp.status_code} for metric '{metric}': "
                f"{err.get('message', resp.text[:200])}"
            )

        body = resp.json()
        rows = body.get("data", [])
        all_rows.extend(rows)

        next_url = body.get("next_page_url")
        if not next_url:
            break
        # next_page_url already contains all query params + page token
        url    = next_url
        params = {}

    if not all_rows:
        return pd.Series(name=metric, dtype=float)

    df     = pd.DataFrame(all_rows)
    index  = pd.to_datetime(df["time"], utc=True).dt.tz_convert(None)
    values = pd.to_numeric(df[metric], errors="coerce")
    series = pd.Series(values.values, index=index, name=metric)
    return series.sort_index().dropna()


# ---------------------------------------------------------------------------
# MVRV Z-score computation
# ---------------------------------------------------------------------------

def compute_mvrv_z_score(mvrv_raw: pd.Series, z_window_days: int = _MVRV_Z_WINDOW) -> pd.Series:
    """Compute MVRV Z-score from the raw CapMVRVCur ratio series.

    Formula:
        Z-score(t) = (MVRV(t) - rolling_mean(MVRV, window)) / rolling_std(MVRV, window)

    A 4-year (1461-day) rolling window is used to capture full BTC market cycles
    while remaining sensitive to regime changes. This approximates the published
    MVRV Z-score (which uses the full historical std of market cap minus realized cap),
    and produces equivalent signal because normalize_series applies a percentile rank
    on top regardless of the exact scale.

    Parameters
    ----------
    mvrv_raw : pd.Series
        Daily CapMVRVCur series (Market Cap / Realized Cap ratio).
    z_window_days : int
        Rolling window length in calendar days (default 1461 = 4 years).

    Returns
    -------
    pd.Series
        Daily MVRV Z-score, named 'mvrv_z_score'. Leading NaNs while the
        rolling window warms up (first ~4 years of data).
    """
    rolling = mvrv_raw.rolling(window=z_window_days, min_periods=z_window_days // 2)
    z = (mvrv_raw - rolling.mean()) / rolling.std()
    z.name = "mvrv_z_score"
    return z.dropna()


# ---------------------------------------------------------------------------
# Puell Multiple computation
# ---------------------------------------------------------------------------

def compute_puell_multiple(
    issuance_usd: pd.Series,
    ma_window_days: int = _PUELL_MA_WINDOW,
) -> pd.Series:
    """Compute the Puell Multiple from a daily BTC issuance-in-USD series.

    Formula:
        puell(t) = IssTotUSD(t) / rolling_mean(IssTotUSD, 365d)

    The 365-day rolling mean uses min_periods = 182 (6 months) so the series
    starts with a partial window rather than requiring a full year of warmup.

    Parameters
    ----------
    issuance_usd : pd.Series
        Daily total BTC issuance in USD (IssTotUSD = block subsidy + fees),
        DatetimeIndex, sourced from CoinMetrics Community API.
    ma_window_days : int
        Rolling window for the moving-average denominator (default 365).

    Returns
    -------
    pd.Series
        Daily Puell Multiple, named 'puell_multiple'. Leading NaNs while the
        rolling mean denominator accumulates min_periods of data.

    Caveats
    -------
    No lookahead bias: rolling mean uses only past observations.
    IssTotUSD includes transaction fees in addition to the block subsidy.
    Post-halving, fees represent a growing fraction of miner revenue, which
    adds useful signal during high-congestion (typically late-cycle) periods.
    """
    rolling_mean = issuance_usd.rolling(window=ma_window_days, min_periods=ma_window_days // 2)
    puell = issuance_usd / rolling_mean.mean()
    puell.name = "puell_multiple"
    return puell.dropna()


# ---------------------------------------------------------------------------
# Per-indicator public fetch functions
# ---------------------------------------------------------------------------

def fetch_mvrv_z_score(
    start_date: str = "2015-01-01",
    force_refresh: bool = False,
) -> pd.Series:
    """Fetch BTC MVRV Z-score via CoinMetrics Community API (no key required).

    Fetches raw CapMVRVCur (Market Cap / Realized Cap) from the CoinMetrics
    community endpoint, applies a 4-year rolling Z-score transformation, caches
    the result as parquet, and returns the series trimmed to start_date.

    The raw CapMVRVCur series is fetched from 2010-01-01 regardless of
    start_date so the rolling Z-score window has sufficient warmup history.

    Source     : https://community-api.coinmetrics.io/v4/timeseries/asset-metrics
    Metrics    : CapMVRVCur
    Signal     : High Z-score = market overvalued vs. realized cap = late-cycle.
    Inversion  : None — high value maps to high composite score.
    API key    : Not required.

    Parameters
    ----------
    start_date : str
        ISO date string for the earliest row to return (after Z-score warmup).
    force_refresh : bool
        If True, bypass cache and re-fetch from CoinMetrics.

    Returns
    -------
    pd.Series
        Daily MVRV Z-score with DatetimeIndex, named 'mvrv_z_score'.
    """
    key        = "mvrv_z_score"
    cache_file = _cache_path(key)

    if not force_refresh and _cache_is_fresh(cache_file):
        s = pd.read_parquet(cache_file).squeeze()
        s.index = pd.to_datetime(s.index)
        return s[s.index >= pd.Timestamp(start_date)]

    # Always fetch from 2010 so rolling window warms up correctly
    raw = _fetch_coinmetrics_paginated("CapMVRVCur", start_time="2010-01-01")
    z   = compute_mvrv_z_score(raw)
    z.name = key
    z.to_frame().to_parquet(cache_file)
    return z[z.index >= pd.Timestamp(start_date)]


def fetch_puell_multiple(
    start_date: str = "2015-01-01",
    force_refresh: bool = False,
) -> pd.Series:
    """Fetch BTC Puell Multiple via CoinMetrics Community API (no key required).

    Fetches IssContNtv (daily BTC issuance in native units) and PriceUSD,
    then computes:
        puell = (IssContNtv * PriceUSD) / rolling_365d_mean(IssContNtv * PriceUSD)

    Both raw series are fetched from 2010-01-01 regardless of start_date so
    the 365-day rolling mean has sufficient warmup history.

    Previously sourced from CryptoQuant (API key required). Migrated to
    CoinMetrics Community API so no API key is needed.

    Source     : https://community-api.coinmetrics.io/v4/timeseries/asset-metrics
    Metrics    : IssTotUSD (total daily BTC issuance in USD)
    Signal     : High multiple = miners over-earning = distribution phase.
    Inversion  : None — high value maps to high composite score.
    API key    : Not required.

    Parameters
    ----------
    start_date : str
        ISO date string for the earliest row to return.
    force_refresh : bool
        If True, bypass cache and re-fetch from CoinMetrics.

    Returns
    -------
    pd.Series
        Daily Puell Multiple with DatetimeIndex, named 'puell_multiple'.
    """
    key        = "puell_multiple"
    cache_file = _cache_path(key)

    if not force_refresh and _cache_is_fresh(cache_file):
        s = pd.read_parquet(cache_file).squeeze()
        s.index = pd.to_datetime(s.index)
        return s[s.index >= pd.Timestamp(start_date)]

    # Fetch from 2010 so the 365-day rolling mean warms up correctly
    issuance_usd = _fetch_coinmetrics_paginated("IssTotUSD", start_time="2010-01-01")

    puell = compute_puell_multiple(issuance_usd)
    puell.name = key
    puell.to_frame().to_parquet(cache_file)
    return puell[puell.index >= pd.Timestamp(start_date)]


# ---------------------------------------------------------------------------
# Aggregate fetcher
# ---------------------------------------------------------------------------

def fetch_all_onchain(
    start_date: str = "2015-01-01",
    force_refresh: bool = False,
) -> dict[str, pd.Series]:
    """Fetch all on-chain indicators and return them keyed by ONCHAIN_WEIGHTS keys.

    Both indicators are sourced from the CoinMetrics Community API (no API key
    required). Each fetch is isolated: if one fails, it is omitted from the
    returned dict with a warning; the remaining indicator is still returned and
    will be used by the scoring layer with its weight renormalized to 100%.

    Parameters
    ----------
    start_date : str
        ISO date string for the earliest observation to return.
    force_refresh : bool
        If True, bypass all caches and re-fetch from the CoinMetrics API.

    Returns
    -------
    dict[str, pd.Series]
        Subset of {'mvrv_z_score', 'puell_multiple'} depending on availability.
    """
    fetchers = {
        "mvrv_z_score":   fetch_mvrv_z_score,
        "puell_multiple": fetch_puell_multiple,
    }
    result: dict[str, pd.Series] = {}
    for key, fn in fetchers.items():
        try:
            s = fn(start_date=start_date, force_refresh=force_refresh)
            if not s.empty:
                result[key] = s
            else:
                print(f"[onchain_fetcher] WARNING: '{key}' returned empty series — skipping.")
        except Exception as exc:
            print(f"[onchain_fetcher] WARNING: could not fetch '{key}': {exc}")
    return result


def get_metadata() -> dict[str, dict]:
    """Return a copy of the ONCHAIN_SERIES registry for dashboard/doc use.

    Returns
    -------
    dict[str, dict]
        Deep copy of ONCHAIN_SERIES.
    """
    import copy
    return copy.deepcopy(ONCHAIN_SERIES)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _print_summary(series_dict: dict[str, pd.Series]) -> None:
    """Print a formatted summary table of fetched on-chain series."""
    col_w = [20, 8, 12, 12, 14]
    header = (
        f"{'Indicator':<{col_w[0]}}"
        f"{'Obs':>{col_w[1]}}"
        f"{'Start':>{col_w[2]}}"
        f"{'End':>{col_w[3]}}"
        f"{'Latest':>{col_w[4]}}"
    )
    sep = "-" * sum(col_w)
    print("\n" + sep)
    print(header)
    print(sep)
    for key in ["mvrv_z_score", "puell_multiple"]:
        if key not in series_dict:
            print(f"{key:<{col_w[0]}}{'(failed)':>{col_w[1]}}")
            continue
        s = series_dict[key]
        if s.empty:
            print(f"{key:<{col_w[0]}}{'(empty)':>{col_w[1]}}")
            continue
        print(
            f"{key:<{col_w[0]}}"
            f"{len(s):>{col_w[1]}}"
            f"{s.index.min().strftime('%Y-%m-%d'):>{col_w[2]}}"
            f"{s.index.max().strftime('%Y-%m-%d'):>{col_w[3]}}"
            f"{s.iloc[-1]:>{col_w[4]}.4f}"
        )
    print(sep)
    print(f"\nCache directory  : {config.CACHE_DIR}")
    print("API key required : No -- both indicators use CoinMetrics Community API")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Fetch on-chain indicators: MVRV Z-score and Puell Multiple. "
            "Both sourced from the CoinMetrics Community API (no API key required)."
        )
    )
    parser.add_argument(
        "--start",
        default="2015-01-01",
        metavar="YYYY-MM-DD",
        help="Earliest observation date to return (default: 2015-01-01).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-fetch, bypassing the local cache.",
    )
    args = parser.parse_args()

    print(f"Fetching on-chain indicators from {args.start} ...")
    print("  Both indicators: CoinMetrics Community API (no key required)")
    print()
    data = fetch_all_onchain(start_date=args.start, force_refresh=args.refresh)
    _print_summary(data)
