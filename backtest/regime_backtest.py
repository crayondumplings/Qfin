"""
backtest/regime_backtest.py — Lookahead-safe historical regime backtest.

Reconstructs the weekly composite risk score for every week in the historical
dataset and validates it against subsequent 3-month (13-week) forward returns
and maximum drawdowns for BTC and SPX.

Lookahead bias prevention (blueprint Section 8.1 rule 2):
    FRED data is released with a lag after the observation date.  For example,
    UNRATE for January is published ~35 days later, in early February.  In a
    naive backtest, using the January UNRATE value on January 1st would mean
    acting on data that wasn't publicly available yet.

    This module applies config.FRED_RELEASE_LAGS to each macro series before
    normalization:

        publication_date = observation_date + release_lag_days

    The composite score at date T only uses macro values whose publication date
    is <= T.  Market (price) data has no lag — prices are known immediately.

Validation logic (blueprint Section 4.3):
    A valid model should show:
    - HIGH scores (> threshold) preceding LARGER forward drawdowns.
    - LOW scores (<= threshold) preceding LARGER forward recoveries.

    The backtest computes average forward return and average forward max
    drawdown grouped by score quartile and by a user-defined threshold.

Usage (module):
    from backtest.regime_backtest import run_backtest, summarize_backtest
    bt = run_backtest(asset="BTC", start_date="2015-01-01")
    summary = summarize_backtest(bt, threshold=65)

Usage (CLI):
    python -m backtest.regime_backtest --asset BTC --start 2015-01-01
    python -m backtest.regime_backtest --asset BTC --start 2015-01-01 --threshold 60
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config

# ---------------------------------------------------------------------------
# Mapping from fetch_all_macro() keys → FRED series IDs (for lag lookup)
# ---------------------------------------------------------------------------

MACRO_KEY_TO_SERIES_ID: dict[str, str] = {
    "fed_balance_sheet": "WALCL",
    "m2_yoy":            "M2SL",
    "real_yield_10y":    "DFII10",
    "unemployment_rate": "UNRATE",
    "jobless_claims":    "ICSA",
    "yield_curve_10y2y": "T10Y2Y",
    "financial_conditions": "NFCI",
}


# ---------------------------------------------------------------------------
# Release lag helpers
# ---------------------------------------------------------------------------

def apply_release_lag(series: pd.Series, lag_days: int) -> pd.Series:
    """Shift a FRED series forward in time by its publication lag.

    Converts observation dates to publication (knowledge) dates:
        publication_date = observation_date + lag_days

    After this shift, each value only appears on or after the date it was
    publicly available, preventing lookahead bias in the backtest.

    Parameters
    ----------
    series : pd.Series
        Raw FRED series indexed by observation date.
    lag_days : int
        Typical calendar days between observation date and public release.
        Source: config.FRED_RELEASE_LAGS.

    Returns
    -------
    pd.Series
        Same values, index shifted forward by lag_days calendar days.
    """
    lagged = series.copy()
    lagged.index = series.index + pd.Timedelta(days=lag_days)
    return lagged


def apply_all_release_lags(macro_series_dict: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Apply per-series publication lags to all macro FRED series.

    Looks up each series key in MACRO_KEY_TO_SERIES_ID, then finds the lag in
    config.FRED_RELEASE_LAGS.  Series whose FRED ID has no defined lag receive
    lag=0 (no shift).

    Parameters
    ----------
    macro_series_dict : dict[str, pd.Series]
        Raw FRED series from data.macro_fetcher.fetch_all_macro().

    Returns
    -------
    dict[str, pd.Series]
        Same keys; each series indexed by publication date rather than
        observation date.
    """
    lagged: dict[str, pd.Series] = {}
    for key, series in macro_series_dict.items():
        series_id = MACRO_KEY_TO_SERIES_ID.get(key)
        lag = config.FRED_RELEASE_LAGS.get(series_id, 0) if series_id else 0
        lagged[key] = apply_release_lag(series, lag)
    return lagged


# ---------------------------------------------------------------------------
# Forward metric computation
# ---------------------------------------------------------------------------

def compute_forward_return(
    price_weekly: pd.Series,
    horizon_weeks: int = 13,
) -> pd.Series:
    """Compute the percentage return from each week to horizon_weeks later.

    forward_return[t] = (price[t + horizon] / price[t] - 1) * 100

    Parameters
    ----------
    price_weekly : pd.Series
        Weekly closing prices with DatetimeIndex.
    horizon_weeks : int
        Number of weeks ahead. Default 13 ≈ 3 months.

    Returns
    -------
    pd.Series
        Forward return in percent. NaN for the last horizon_weeks rows where
        the future window is incomplete.
    """
    future_price = price_weekly.shift(-horizon_weeks)
    fwd = (future_price / price_weekly - 1) * 100
    fwd.name = f"fwd_return_{horizon_weeks}w"
    return fwd


def compute_forward_max_drawdown(
    price_weekly: pd.Series,
    horizon_weeks: int = 13,
) -> pd.Series:
    """Compute the maximum percentage drawdown within horizon_weeks weeks.

    For each week t:
        fwd_maxdd[t] = (min(price[t+1 .. t+horizon]) / price[t] - 1) * 100

    A negative value means the price fell; e.g. -20 means a 20% peak-to-trough
    drop occurred within the forward window.

    Uses a vectorized rolling approach: the price series is shifted by 1 (to
    look strictly forward), reversed, passed through rolling().min(), then
    reversed back to recover the future minimum at each original date.

    Parameters
    ----------
    price_weekly : pd.Series
        Weekly closing prices with DatetimeIndex.
    horizon_weeks : int
        Number of weeks in the forward window. Default 13 ≈ 3 months.

    Returns
    -------
    pd.Series
        Max drawdown in percent (negative = decline). NaN where the forward
        window is incomplete (last horizon_weeks rows).
    """
    # Shift by 1 so window starts strictly after each date
    shifted = price_weekly.shift(-1)
    # Reverse, rolling min over horizon, reverse back — gives future-window min
    future_min = (
        shifted.iloc[::-1]
        .rolling(window=horizon_weeks, min_periods=horizon_weeks)
        .min()
        .iloc[::-1]
    )
    maxdd = (future_min / price_weekly - 1) * 100
    maxdd.name = f"fwd_maxdd_{horizon_weeks}w"
    return maxdd


# ---------------------------------------------------------------------------
# Main backtest
# ---------------------------------------------------------------------------

def run_backtest(
    asset: str = "BTC",
    start_date: str = "2015-01-01",
    force_refresh: bool = False,
    horizon_weeks: int = 13,
) -> pd.DataFrame:
    """Reconstruct the full historical composite score without lookahead bias.

    Pipeline:
        1. Fetch macro data from an extended start date (6 years before
           start_date) to allow the 5-year normalization window to warm up.
        2. Apply FRED release lags to each macro series so that each value
           only becomes available on the date it was publicly released.
        3. Normalize the lagged macro series to 0-100 scores.
        4. Fetch price data (no lag required for market prices).
        5. Compute market structure scores from price data.
        6. Blend macro + market composites using layer weights.
        7. Trim to start_date and append forward return / max drawdown metrics
           for BTC and SPX.

    Parameters
    ----------
    asset : str
        'BTC' or 'EQUITIES'.
    start_date : str
        ISO date for the first week to include in the output.
    force_refresh : bool
        If True, re-fetch all data from external APIs.
    horizon_weeks : int
        Forward window for return and drawdown metrics (default 13 ≈ 3 months).

    Returns
    -------
    pd.DataFrame
        One row per week with columns:
        macro_composite, market_composite, score, regime, posture,
        btc_fwd_return_Nw, btc_fwd_maxdd_Nw, spx_fwd_return_Nw, spx_fwd_maxdd_Nw.
        Rows with NaN composite score (normalization warmup) are included so
        that the caller can inspect the full history; filter with dropna().
    """
    from data.macro_fetcher import fetch_all_macro
    from indicators.macro_indicators import compute_macro_scores
    from indicators.market_indicators import fetch_price_data, compute_market_scores
    from scoring.composite_score import (
        aggregate_scores,
        compute_btc_score,
        compute_equities_score,
        label_regimes,
    )

    start_dt = pd.Timestamp(start_date)
    # Extend start back 6 years to warm up the 5-year normalization window
    extended_start = (start_dt - pd.DateOffset(years=6)).strftime("%Y-%m-%d")

    # ---- Layer 1: Macro with release lags ----
    raw_macro = fetch_all_macro(start_date=extended_start, force_refresh=force_refresh)
    lagged_macro = apply_all_release_lags(raw_macro)

    # Normalize lagged series — rolling percentile now anchored to publication dates
    macro_scores_lagged = compute_macro_scores(lagged_macro)
    macro_comp = aggregate_scores(macro_scores_lagged, config.MACRO_WEIGHTS)
    macro_comp.name = "macro_composite"

    # ---- Layer 2: Market (prices are known immediately — no lag) ----
    price_data = fetch_price_data(start_date=extended_start, force_refresh=force_refresh)
    market_scores = compute_market_scores(price_data)
    market_comp = aggregate_scores(market_scores, config.MARKET_WEIGHTS)
    market_comp.name = "market_composite"

    # ---- Blend layers ----
    asset_upper = asset.upper()
    if asset_upper == "BTC":
        composite = compute_btc_score(macro_comp, market_comp, onchain_composite=None)
    elif asset_upper in ("EQUITIES", "SPX"):
        composite = compute_equities_score(macro_comp, market_comp)
    else:
        raise ValueError(f"Unknown asset '{asset}'. Use 'BTC' or 'EQUITIES'.")

    # ---- Trim to requested start_date ----
    composite = composite[composite.index >= start_dt]

    # ---- Label regimes ----
    result = label_regimes(composite)
    result.insert(0, "macro_composite",  macro_comp.reindex(composite.index))
    result.insert(1, "market_composite", market_comp.reindex(composite.index))

    # ---- Forward metrics ----
    btc_weekly  = price_data["BTC"]["Close"].resample("W-FRI").last()
    spx_weekly  = price_data["SPX"]["Close"].resample("W-FRI").last()

    col_ret = f"btc_fwd_return_{horizon_weeks}w"
    col_mdd = f"btc_fwd_maxdd_{horizon_weeks}w"
    col_spx_ret = f"spx_fwd_return_{horizon_weeks}w"
    col_spx_mdd = f"spx_fwd_maxdd_{horizon_weeks}w"

    btc_fwd_ret  = compute_forward_return(btc_weekly,  horizon_weeks).reindex(composite.index)
    btc_fwd_mdd  = compute_forward_max_drawdown(btc_weekly,  horizon_weeks).reindex(composite.index)
    spx_fwd_ret  = compute_forward_return(spx_weekly,  horizon_weeks).reindex(composite.index)
    spx_fwd_mdd  = compute_forward_max_drawdown(spx_weekly,  horizon_weeks).reindex(composite.index)

    result[col_ret]     = btc_fwd_ret
    result[col_mdd]     = btc_fwd_mdd
    result[col_spx_ret] = spx_fwd_ret
    result[col_spx_mdd] = spx_fwd_mdd

    return result


# ---------------------------------------------------------------------------
# Validation summary
# ---------------------------------------------------------------------------

def summarize_backtest(
    backtest_df: pd.DataFrame,
    threshold: int = 65,
    horizon_weeks: int = 13,
) -> dict:
    """Compute validation statistics for the backtest DataFrame.

    Groups weeks by score above/below threshold and by score quartile.
    Computes average forward return and average maximum drawdown for each group.

    A well-calibrated model should show:
    - HIGH score weeks → lower average forward return, larger average drawdown.
    - LOW score weeks  → higher average forward return, smaller average drawdown.

    Parameters
    ----------
    backtest_df : pd.DataFrame
        Output of run_backtest(). Must contain 'score', btc_fwd_return_Nw,
        btc_fwd_maxdd_Nw, spx_fwd_return_Nw, spx_fwd_maxdd_Nw columns.
    threshold : int
        Score cutoff dividing 'high risk' from 'low risk' weeks. Default 65.
    horizon_weeks : int
        Forward window used when calling run_backtest (needed to match col names).

    Returns
    -------
    dict
        Keys: 'threshold', 'total_weeks', 'high_score', 'low_score',
        'by_quartile', 'by_regime'.  Nested dicts with avg metrics per group.
    """
    col_btc_ret = f"btc_fwd_return_{horizon_weeks}w"
    col_btc_mdd = f"btc_fwd_maxdd_{horizon_weeks}w"
    col_spx_ret = f"spx_fwd_return_{horizon_weeks}w"
    col_spx_mdd = f"spx_fwd_maxdd_{horizon_weeks}w"

    required = ["score", col_btc_ret, col_btc_mdd]
    df = backtest_df.dropna(subset=required).copy()

    if df.empty:
        raise ValueError("No rows with complete forward metrics found in backtest_df.")

    def _group_stats(sub: pd.DataFrame) -> dict:
        return {
            "weeks":              len(sub),
            "pct_of_time":        round(len(sub) / len(df) * 100, 1),
            "avg_btc_fwd_return": round(sub[col_btc_ret].mean(), 2),
            "avg_btc_fwd_maxdd":  round(sub[col_btc_mdd].mean(), 2),
            "avg_spx_fwd_return": round(sub[col_spx_ret].mean(), 2) if col_spx_ret in sub else None,
            "avg_spx_fwd_maxdd":  round(sub[col_spx_mdd].mean(), 2) if col_spx_mdd in sub else None,
        }

    high = df[df["score"] >  threshold]
    low  = df[df["score"] <= threshold]

    # Quartile breakdown aligned to REGIME_THRESHOLDS bands
    bins   = [0, 25, 50, 75, 100]
    labels = ["Q1: Accumulation (0-25)", "Q2: Neutral (26-50)",
              "Q3: Caution (51-75)",     "Q4: Risk-Off (76-100)"]
    df["_quartile"] = pd.cut(df["score"], bins=bins, labels=labels, include_lowest=True)
    quartile_stats = {
        str(q): _group_stats(grp)
        for q, grp in df.groupby("_quartile", observed=True)
        if not grp.empty
    }

    # Regime-label breakdown
    regime_stats = {
        str(r): _group_stats(grp)
        for r, grp in df.groupby("regime", observed=True)
        if not grp.empty
    }

    return {
        "threshold":    threshold,
        "horizon_weeks": horizon_weeks,
        "total_weeks":  len(df),
        "date_range":   f"{df.index.min().date()} to {df.index.max().date()}",
        "high_score":   _group_stats(high),
        "low_score":    _group_stats(low),
        "by_quartile":  quartile_stats,
        "by_regime":    regime_stats,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _print_summary(summary: dict, asset: str) -> None:
    """Print the backtest validation summary in a readable format."""
    h  = summary["horizon_weeks"]
    th = summary["threshold"]

    print(f"\n{'=' * 68}")
    print(f"  BACKTEST VALIDATION -- {asset.upper()}")
    print(f"  {summary['date_range']}  |  {summary['total_weeks']} weeks  "
          f"|  {h}-week forward window")
    print(f"{'=' * 68}")

    def _row(label: str, stats: dict) -> None:
        ret = f"{stats['avg_btc_fwd_return']:+.1f}%" if stats['avg_btc_fwd_return'] is not None else "  N/A"
        mdd = f"{stats['avg_btc_fwd_maxdd']:+.1f}%"  if stats['avg_btc_fwd_maxdd']  is not None else "  N/A"
        spx_ret = f"{stats['avg_spx_fwd_return']:+.1f}%" if stats.get('avg_spx_fwd_return') is not None else "  N/A"
        spx_mdd = f"{stats['avg_spx_fwd_maxdd']:+.1f}%"  if stats.get('avg_spx_fwd_maxdd')  is not None else "  N/A"
        n   = stats['weeks']
        pct = stats['pct_of_time']
        print(f"  {label:<28}  n={n:>4} ({pct:>5.1f}%)  "
              f"BTC ret={ret:>7}  maxdd={mdd:>7}  "
              f"SPX ret={spx_ret:>7}")

    print(f"\n  Threshold split (score {'>'} {th} = high risk)\n")
    _row(f"HIGH score (> {th})",  summary["high_score"])
    _row(f"LOW  score (<= {th})", summary["low_score"])

    print(f"\n  By score quartile\n")
    for band, stats in summary["by_quartile"].items():
        _row(band, stats)

    print(f"\n  By regime label\n")
    for regime, stats in summary["by_regime"].items():
        _row(regime, stats)
    print(f"{'=' * 68}")
    print(
        f"\n  Model check: high-score weeks should show lower BTC avg return\n"
        f"  and larger average drawdown than low-score weeks.\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Lookahead-safe regime backtest with FRED release lag correction."
    )
    parser.add_argument("--asset",     default="BTC",        choices=["BTC", "EQUITIES"])
    parser.add_argument("--start",     default="2015-01-01", metavar="YYYY-MM-DD")
    parser.add_argument("--threshold", default=65,           type=int)
    parser.add_argument("--horizon",   default=13,           type=int,
                        help="Forward window in weeks (default 13 ~ 3 months).")
    parser.add_argument("--refresh",   action="store_true",
                        help="Force re-fetch from APIs.")
    args = parser.parse_args()

    print(f"Running {args.asset} backtest from {args.start} "
          f"(horizon={args.horizon}w, threshold={args.threshold}) ...")
    bt = run_backtest(
        asset=args.asset,
        start_date=args.start,
        force_refresh=args.refresh,
        horizon_weeks=args.horizon,
    )

    valid = bt.dropna(subset=["score"])
    print(f"Computed {len(valid)} weeks of valid scores.")

    summary = summarize_backtest(bt, threshold=args.threshold, horizon_weeks=args.horizon)
    _print_summary(summary, asset=args.asset)
