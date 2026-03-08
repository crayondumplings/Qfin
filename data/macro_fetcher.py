"""
data/macro_fetcher.py — FRED macro data fetcher.

Fetches 7 macro series from the FRED API, caches each as a parquet file,
and returns clean pandas Series objects ready for the indicator layer.

Observation dates are returned as-is from FRED; publication lags are NOT
applied here. The backtesting layer in backtest/regime_backtest.py applies
config.FRED_RELEASE_LAGS to avoid lookahead bias.

Usage (module):
    from data.macro_fetcher import fetch_all_macro
    series_dict = fetch_all_macro(start_date="2000-01-01")

Usage (CLI):
    python -m data.macro_fetcher --start 2000-01-01
    python -m data.macro_fetcher --start 2000-01-01 --refresh

Dependencies:
    pip install fredapi pandas pyarrow
"""

import argparse
import copy
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# Ensure project root is on the path when run as __main__
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config

# ---------------------------------------------------------------------------
# Series registry
# ---------------------------------------------------------------------------

FRED_SERIES: dict[str, dict] = {
    "fed_balance_sheet": {
        "series_id":    "WALCL",
        "source_url":   "https://fred.stlouisfed.org/series/WALCL",
        "description":  "Federal Reserve total assets (balance sheet), weekly, millions of USD.",
        "signal_logic": (
            "Expanding balance sheet (QE) injects liquidity → risk-on environment. "
            "High value → low composite score. Inverted before percentile-ranking."
        ),
        "is_inverted":  True,
        "frequency":    "weekly",
    },
    "m2_levels": {
        # Raw M2 levels are fetched; YoY is computed by compute_m2_yoy().
        # The output key returned by fetch_all_macro() is 'm2_yoy'.
        "series_id":    "M2SL",
        "source_url":   "https://fred.stlouisfed.org/series/M2SL",
        "description":  "M2 money supply, monthly, billions of USD (raw levels).",
        "signal_logic": (
            "Rising M2 YoY signals monetary expansion → risk-on. "
            "High YoY → low composite score. Inverted before percentile-ranking."
        ),
        "is_inverted":  True,
        "frequency":    "monthly",
    },
    "real_yield_10y": {
        "series_id":    "DFII10",
        "source_url":   "https://fred.stlouisfed.org/series/DFII10",
        "description":  "10-year Treasury Inflation-Indexed Security yield (real yield), daily, percent.",
        "signal_logic": (
            "Higher real yields tighten financial conditions, compress equity multiples, "
            "and pressure BTC. High value → high composite score. Not inverted."
        ),
        "is_inverted":  False,
        "frequency":    "daily",
    },
    "unemployment_rate": {
        "series_id":    "UNRATE",
        "source_url":   "https://fred.stlouisfed.org/series/UNRATE",
        "description":  "US civilian unemployment rate, monthly, percent.",
        "signal_logic": (
            "Rising unemployment signals late-cycle deterioration. "
            "High value → high composite score. Not inverted."
        ),
        "is_inverted":  False,
        "frequency":    "monthly",
    },
    "jobless_claims": {
        "series_id":    "ICSA",
        "source_url":   "https://fred.stlouisfed.org/series/ICSA",
        "description":  "Initial jobless claims, weekly, thousands of persons.",
        "signal_logic": (
            "Spiking claims are an early recession indicator. "
            "High value → high composite score. Not inverted."
        ),
        "is_inverted":  False,
        "frequency":    "weekly",
    },
    "yield_curve_10y2y": {
        "series_id":    "T10Y2Y",
        "source_url":   "https://fred.stlouisfed.org/series/T10Y2Y",
        "description":  "10-year minus 2-year Treasury yield spread, daily, percent.",
        "signal_logic": (
            "An inverted curve (negative spread) historically precedes recessions. "
            "Low/negative spread → high composite score. Inverted before percentile-ranking.\n"
            "Note: percentile-rank captures the inversion phase correctly but understates "
            "re-steepening risk (rising from inversion toward zero also historically precedes "
            "recessions). Enhancement deferred to a future scoring iteration."
        ),
        "is_inverted":  True,
        "frequency":    "daily",
    },
    "financial_conditions": {
        "series_id":    "NFCI",
        "source_url":   "https://fred.stlouisfed.org/series/NFCI",
        "description":  "Chicago Fed National Financial Conditions Index, weekly.",
        "signal_logic": (
            "Positive NFCI indicates tighter-than-average financial conditions. "
            "High (positive) value → high composite score. Not inverted."
        ),
        "is_inverted":  False,
        "frequency":    "weekly",
    },
}

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _cache_path(key: str) -> Path:
    """Return the absolute parquet path for a given series key."""
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return config.CACHE_DIR / f"macro_{key}.parquet"


def _cache_is_fresh(path: Path, max_age_days: int = 3) -> bool:
    """Return True if the cache file exists and is younger than max_age_days."""
    if not path.exists():
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    return (datetime.now() - mtime).days < max_age_days


def _validate_api_key() -> None:
    """Raise ValueError if the FRED API key is still the placeholder."""
    if config.FRED_API_KEY == "YOUR_FRED_API_KEY":
        raise ValueError(
            "FRED_API_KEY is not set. Edit config.py and replace "
            "'YOUR_FRED_API_KEY' with your key from "
            "https://fred.stlouisfed.org/docs/api/api_key.html"
        )


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def fetch_series(
    key: str,
    start_date: str = "2000-01-01",
    force_refresh: bool = False,
) -> pd.Series:
    """Fetch a single FRED series by its registry key.

    Observation dates are returned exactly as FRED provides them. Publication
    lags (config.FRED_RELEASE_LAGS) are applied by the backtesting layer only.

    Parameters
    ----------
    key : str
        Registry key from FRED_SERIES (e.g. "fed_balance_sheet").
    start_date : str
        ISO date string; FRED observations before this date are excluded.
    force_refresh : bool
        If True, bypass the cache and re-fetch from FRED.

    Returns
    -------
    pd.Series
        DatetimeIndex → float, named by the FRED series ID.
    """
    if key not in FRED_SERIES:
        raise KeyError(f"Unknown series key '{key}'. Valid keys: {list(FRED_SERIES)}")

    meta = FRED_SERIES[key]
    series_id = meta["series_id"]
    cache_file = _cache_path(key)

    if not force_refresh and _cache_is_fresh(cache_file):
        series = pd.read_parquet(cache_file).squeeze()
        # Still honour start_date filter after reading from cache
        series = series[series.index >= pd.Timestamp(start_date)]
        return series

    _validate_api_key()

    try:
        from fredapi import Fred
    except ImportError as exc:
        raise ImportError(
            "fredapi is not installed. Run: pip install fredapi"
        ) from exc

    fred = Fred(api_key=config.FRED_API_KEY)
    raw = fred.get_series(series_id, observation_start=start_date)

    # FRED occasionally appends future-dated rows with NaN (scheduled releases).
    # Drop trailing NaNs to avoid contaminating rolling calculations.
    raw = raw.dropna()
    raw.index = pd.to_datetime(raw.index)
    raw.name = series_id

    # Write raw (from start_date onward) to cache before trimming
    raw.to_frame().to_parquet(cache_file)

    return raw


def compute_m2_yoy(m2_levels: pd.Series) -> pd.Series:
    """Compute M2 year-over-year percentage change from monthly level data.

    Signal logic: Rising M2 YoY indicates monetary expansion (risk-on).
    The indicator is inverted before percentile-ranking in the scoring layer
    so that high M2 YoY growth maps to a low composite score.

    Parameters
    ----------
    m2_levels : pd.Series
        Monthly M2 level series (as fetched from FRED series M2SL).

    Returns
    -------
    pd.Series
        Monthly YoY % change, named 'm2_yoy'. First 12 observations will be NaN
        and are dropped before returning.
    """
    if len(m2_levels) < 13:
        raise ValueError(
            f"compute_m2_yoy requires at least 13 observations; got {len(m2_levels)}."
        )

    yoy = m2_levels.pct_change(periods=12) * 100
    yoy.name = "m2_yoy"
    return yoy.dropna()


def fetch_all_macro(
    start_date: str = "2000-01-01",
    force_refresh: bool = False,
) -> dict[str, pd.Series]:
    """Fetch all 7 macro series and return them keyed by config.MACRO_WEIGHTS keys.

    For M2, raw monthly levels are fetched from 13 months before start_date to
    ensure a full year of history is available for the YoY calculation. The
    returned 'm2_yoy' series is then trimmed to start_date.

    Publication lags are NOT applied here; the backtest layer handles them via
    config.FRED_RELEASE_LAGS.

    Parameters
    ----------
    start_date : str
        ISO date string for the earliest observation to return.
    force_refresh : bool
        If True, bypass all caches and re-fetch from FRED.

    Returns
    -------
    dict[str, pd.Series]
        Keys match config.MACRO_WEIGHTS:
        fed_balance_sheet, m2_yoy, real_yield_10y, unemployment_rate,
        jobless_claims, yield_curve_10y2y, financial_conditions
    """
    start_dt = pd.Timestamp(start_date)

    # Extend M2 start back ~13 months so YoY has a full year of prior data.
    m2_start_dt = start_dt - timedelta(days=400)
    m2_start_str = m2_start_dt.strftime("%Y-%m-%d")

    result: dict[str, pd.Series] = {}

    # Six direct series
    direct_keys = [
        "fed_balance_sheet",
        "real_yield_10y",
        "unemployment_rate",
        "jobless_claims",
        "yield_curve_10y2y",
        "financial_conditions",
    ]
    for key in direct_keys:
        result[key] = fetch_series(key, start_date=start_date, force_refresh=force_refresh)

    # M2: fetch extended window, compute YoY, trim to start_date
    m2_levels = fetch_series("m2_levels", start_date=m2_start_str, force_refresh=force_refresh)
    m2_yoy = compute_m2_yoy(m2_levels)
    result["m2_yoy"] = m2_yoy[m2_yoy.index >= start_dt]

    return result


def get_metadata() -> dict[str, dict]:
    """Return a deep copy of the FRED_SERIES registry for dashboard/doc use."""
    return copy.deepcopy(FRED_SERIES)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _print_summary(series_dict: dict[str, pd.Series]) -> None:
    """Print a formatted summary table of fetched series."""
    col_w = [24, 8, 12, 12, 14]
    header = (
        f"{'Series Key':<{col_w[0]}}"
        f"{'Obs':>{col_w[1]}}"
        f"{'Start':>{col_w[2]}}"
        f"{'End':>{col_w[3]}}"
        f"{'Latest Value':>{col_w[4]}}"
    )
    separator = "-" * sum(col_w)
    print("\n" + separator)
    print(header)
    print(separator)
    for key, series in series_dict.items():
        if series.empty:
            print(f"{key:<{col_w[0]}}{'(empty)':>{col_w[1]}}")
            continue
        obs   = len(series)
        start = series.index.min().strftime("%Y-%m-%d")
        end   = series.index.max().strftime("%Y-%m-%d")
        latest = f"{series.iloc[-1]:.4f}"
        print(
            f"{key:<{col_w[0]}}"
            f"{obs:>{col_w[1]}}"
            f"{start:>{col_w[2]}}"
            f"{end:>{col_w[3]}}"
            f"{latest:>{col_w[4]}}"
        )
    print(separator)
    print(f"\nCache directory: {config.CACHE_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fetch FRED macro series and populate the local cache."
    )
    parser.add_argument(
        "--start",
        default="2000-01-01",
        metavar="YYYY-MM-DD",
        help="Earliest observation date to return (default: 2000-01-01).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-fetch from FRED, bypassing the local cache.",
    )
    args = parser.parse_args()

    print(f"Fetching macro series from {args.start} ...")
    series_dict = fetch_all_macro(start_date=args.start, force_refresh=args.refresh)
    _print_summary(series_dict)
