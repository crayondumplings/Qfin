"""
indicators/macro_indicators.py — Macro indicator normalization.

Takes raw FRED series (output of data.macro_fetcher.fetch_all_macro) and
normalizes each to a 0-100 risk score using a rolling percentile rank over a
configurable window (default: config.NORMALIZATION_WINDOW_YEARS).

Score interpretation: higher score = more risk-off conditions.

Normalization method (blueprint Section 4.1):
    score = percentile_rank(current_value, trailing_window) * 100
    inverted_score = 100 - score   (for risk-on indicators)

All series are resampled to weekly (Friday close) before ranking so that
indicators with different native frequencies (daily, weekly, monthly) share a
common time axis. Rolling window = 52 * window_years periods.

Weights are read from config.MACRO_WEIGHTS. Inversion flags are defined in
MACRO_INVERSION at module level — never hardcode them in calling code.

Usage (module):
    from indicators.macro_indicators import compute_macro_scores, compute_macro_composite
    from data.macro_fetcher import fetch_all_macro
    series_dict = fetch_all_macro()
    scores = compute_macro_scores(series_dict)
    composite = compute_macro_composite(series_dict)

Usage (CLI):
    python -m indicators.macro_indicators --start 2000-01-01
    python -m indicators.macro_indicators --start 2000-01-01 --refresh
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
from data.macro_fetcher import fetch_all_macro

# ---------------------------------------------------------------------------
# Inversion flags
# True  → high raw value = risk-on → score inverted (100 - pct_rank)
# False → high raw value = risk-off → score not inverted
# Keys must match config.MACRO_WEIGHTS.
# ---------------------------------------------------------------------------

MACRO_INVERSION: dict[str, bool] = {
    "fed_balance_sheet": True,   # Expanding balance sheet = risk-on = low score
    "m2_yoy":            True,   # Rising M2 YoY = monetary expansion = risk-on = low score
    "real_yield_10y":    False,  # Higher real yield = tighter conditions = high score
    "unemployment_rate": False,  # Rising unemployment = late-cycle warning = high score
    "jobless_claims":    False,  # Spiking claims = recession risk = high score
    "yield_curve_10y2y": True,   # Low/inverted spread = risk-off, but inversion applied to
                                 # the raw spread so that a MORE inverted curve → higher score.
                                 # See macro_fetcher.py docstring for re-steepening caveat.
    "financial_conditions": False,  # Positive NFCI = tight conditions = high score
}


# ---------------------------------------------------------------------------
# Core normalization
# ---------------------------------------------------------------------------

def normalize_series(
    series: pd.Series,
    window_years: int | None = None,
    is_inverted: bool = False,
) -> pd.Series:
    """Normalize a raw indicator series to a 0-100 risk score via rolling percentile rank.

    The raw series is first resampled to weekly frequency (Friday close,
    forward-filled) so that indicators with different native frequencies share a
    common time axis. A rolling percentile rank is then computed over a trailing
    window of ``52 * window_years`` weeks.

    Percentile rank definition:
        rank(t) = fraction of values in the trailing window that are strictly
                  below the current value × 100

    For inverted indicators (risk-on drivers), the score is flipped:
        score = 100 - rank(t)

    Parameters
    ----------
    series : pd.Series
        Raw indicator values with a DatetimeIndex. May be daily, weekly, or
        monthly frequency; resampling is handled internally.
    window_years : int, optional
        Rolling window length in years. Defaults to
        ``config.NORMALIZATION_WINDOW_YEARS`` (currently 5).
    is_inverted : bool
        If True, a high raw value signals risk-on and the score is inverted so
        that high raw → low composite score.

    Returns
    -------
    pd.Series
        Weekly (W-FRI) normalized scores in [0, 100]. Leading NaNs are present
        until ``window_years / 2`` years of data have accumulated
        (``min_periods = max(window // 2, 26)``).
    """
    if window_years is None:
        window_years = config.NORMALIZATION_WINDOW_YEARS

    # Resample to weekly (Friday), forward-filling gaps (e.g. monthly → weekly)
    weekly = series.resample("W-FRI").last().ffill()

    window = 52 * window_years
    min_periods = max(window // 2, 26)  # require at least half the window, never < 26w

    def _pct_rank(x: np.ndarray) -> float:
        """Return the percentile rank of x[-1] within the prior values in x."""
        history = x[:-1]
        valid = history[~np.isnan(history)]
        if len(valid) == 0 or np.isnan(x[-1]):
            return np.nan
        return float(np.mean(valid < x[-1]) * 100)

    scored = weekly.rolling(window, min_periods=min_periods).apply(_pct_rank, raw=True)

    if is_inverted:
        scored = 100.0 - scored

    scored.name = series.name
    return scored


# ---------------------------------------------------------------------------
# Macro score computation
# ---------------------------------------------------------------------------

def compute_macro_scores(
    series_dict: dict[str, pd.Series],
    window_years: int | None = None,
) -> dict[str, pd.Series]:
    """Normalize all macro FRED series to individual 0-100 risk scores.

    Iterates over every key in ``config.MACRO_WEIGHTS``, applies
    ``normalize_series`` with the appropriate inversion flag from
    ``MACRO_INVERSION``, and returns a dict of normalized weekly series.

    Parameters
    ----------
    series_dict : dict[str, pd.Series]
        Raw series from ``data.macro_fetcher.fetch_all_macro()``. Keys must
        match ``config.MACRO_WEIGHTS``.
    window_years : int, optional
        Rolling window in years. Defaults to ``config.NORMALIZATION_WINDOW_YEARS``.

    Returns
    -------
    dict[str, pd.Series]
        Normalized 0-100 weekly scores keyed by the same indicator names as
        ``config.MACRO_WEIGHTS``. Missing keys in ``series_dict`` are skipped
        with a warning.
    """
    scores: dict[str, pd.Series] = {}
    for key in config.MACRO_WEIGHTS:
        if key not in series_dict:
            print(f"[macro_indicators] WARNING: '{key}' missing from series_dict — skipping.")
            continue
        is_inv = MACRO_INVERSION.get(key, False)
        s = normalize_series(series_dict[key], window_years=window_years, is_inverted=is_inv)
        s.name = key
        scores[key] = s
    return scores


def compute_macro_composite(
    series_dict: dict[str, pd.Series],
    window_years: int | None = None,
) -> pd.Series:
    """Compute the weighted macro composite risk score from raw FRED series.

    Calls ``compute_macro_scores`` internally, then combines the individual
    normalized scores into a single composite using ``config.MACRO_WEIGHTS``.

    Where an indicator has NaN at a given date (e.g. during the warmup period),
    its weight is redistributed proportionally among the available indicators so
    the composite always reflects the currently observable evidence.

    Parameters
    ----------
    series_dict : dict[str, pd.Series]
        Raw FRED series dict from ``data.macro_fetcher.fetch_all_macro()``.
    window_years : int, optional
        Rolling normalization window in years.

    Returns
    -------
    pd.Series
        Weekly composite macro risk score in [0, 100]. Higher = more risk-off.
        Named ``"macro_composite"``.
    """
    scores = compute_macro_scores(series_dict, window_years=window_years)

    if not scores:
        raise ValueError("No macro scores could be computed — check series_dict.")

    # Align all score series to a common weekly index
    df = pd.DataFrame(scores)
    weights = pd.Series(
        {k: v for k, v in config.MACRO_WEIGHTS.items() if k in df.columns}
    )

    # Weighted average with NaN-renormalized weights:
    # numerator   = sum(score_i * weight_i)  for non-NaN indicators
    # denominator = sum(weight_i)             for non-NaN indicators
    weighted_sum = df.mul(weights).sum(axis=1, min_count=1)
    weight_total = df.notna().mul(weights).sum(axis=1)
    composite = (weighted_sum / weight_total).rename("macro_composite")

    return composite


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _print_score_summary(scores: dict[str, pd.Series], composite: pd.Series) -> None:
    """Print a formatted summary of the latest normalized macro scores."""
    col_w = [24, 8, 12, 12, 10, 10]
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
        inv = "Yes" if MACRO_INVERSION.get(key, False) else "No"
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
            f"\nMacro composite (latest):  {valid_comp.iloc[-1]:.1f} / 100"
            f"  [{valid_comp.index.max().strftime('%Y-%m-%d')}]"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute normalized macro risk scores from cached FRED data."
    )
    parser.add_argument(
        "--start",
        default="2000-01-01",
        metavar="YYYY-MM-DD",
        help="Earliest observation date to fetch (default: 2000-01-01).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-fetch from FRED, bypassing the local cache.",
    )
    args = parser.parse_args()

    print(f"Fetching raw macro series from {args.start} ...")
    raw = fetch_all_macro(start_date=args.start, force_refresh=args.refresh)

    print("Normalizing to 0-100 scores ...")
    scores = compute_macro_scores(raw)
    composite = compute_macro_composite(raw)

    _print_score_summary(scores, composite)
