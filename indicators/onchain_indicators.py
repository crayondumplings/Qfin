"""
indicators/onchain_indicators.py — On-chain indicator normalization (Phase 4).

Takes raw on-chain series (output of data.onchain_fetcher.fetch_all_onchain)
and normalizes each to a 0-100 risk score using the same rolling percentile
rank method as macro_indicators.normalize_series.

Indicators:
    mvrv_z_score   — MVRV Z-score (CoinMetrics CapMVRVCur, no key required).
    puell_multiple — Puell Multiple (CoinMetrics IssContNtv × PriceUSD, no key required).

Both indicators are sourced from the CoinMetrics Community API; no API key is needed.

RHODL Ratio was removed: it was Glassnode-only with no free-tier alternative.
Its weight (35%) has been redistributed proportionally in config.ONCHAIN_WEIGHTS.

All indicators are non-inverted: a high raw value maps to a high risk score
(more risk-off) without flipping. This is consistent with ONCHAIN_INVERSION.

Weights are read from config.ONCHAIN_WEIGHTS. Normalization window from
config.NORMALIZATION_WINDOW_YEARS (default 5 years).

Usage (module):
    from data.onchain_fetcher import fetch_all_onchain
    from indicators.onchain_indicators import compute_onchain_scores, compute_onchain_composite
    data = fetch_all_onchain(start_date="2015-01-01")
    scores = compute_onchain_scores(data)
    composite = compute_onchain_composite(data)

Usage (CLI):
    python -m indicators.onchain_indicators --start 2015-01-01
    python -m indicators.onchain_indicators --start 2015-01-01 --refresh
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config
from indicators.macro_indicators import normalize_series

# ---------------------------------------------------------------------------
# Inversion flags
# All False — high raw on-chain value = overheated market = high risk score.
# ---------------------------------------------------------------------------

ONCHAIN_INVERSION: dict[str, bool] = {
    "mvrv_z_score":   False,  # High Z-score = overvalued vs realized cap → high score
    "puell_multiple": False,  # High multiple = miner distribution phase → high score
    # rhodl_ratio removed — was Glassnode-only, no free-tier alternative.
}


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------

def fetch_onchain_data(
    start_date: str = "2015-01-01",
    force_refresh: bool = False,
) -> dict[str, pd.Series]:
    """Fetch raw on-chain indicator series from the CoinMetrics Community API.

    Delegates to data.onchain_fetcher.fetch_all_onchain, which handles caching
    and per-indicator error isolation. Both indicators (MVRV Z-score and Puell
    Multiple) are sourced from CoinMetrics; no API key is required. If an
    indicator fails, it is omitted from the dict with a warning; the remaining
    indicator is still returned.

    Parameters
    ----------
    start_date : str
        ISO date string for the earliest observation to return.
    force_refresh : bool
        If True, bypass local cache and re-fetch from CoinMetrics.

    Returns
    -------
    dict[str, pd.Series]
        Keys: subset of {'mvrv_z_score', 'puell_multiple'} (omitted if fetch fails).
        Values: daily raw series with DatetimeIndex.
    """
    from data.onchain_fetcher import fetch_all_onchain
    return fetch_all_onchain(start_date=start_date, force_refresh=force_refresh)


# ---------------------------------------------------------------------------
# Score computation
# ---------------------------------------------------------------------------

def compute_onchain_scores(
    onchain_data: dict[str, pd.Series],
    window_years: int | None = None,
) -> dict[str, pd.Series]:
    """Normalize raw on-chain series to individual 0-100 risk scores.

    Applies normalize_series (from macro_indicators) with the ONCHAIN_INVERSION
    flag for each available indicator. Series are resampled to weekly (W-FRI)
    internally by normalize_series.

    Parameters
    ----------
    onchain_data : dict[str, pd.Series]
        Raw on-chain series from fetch_onchain_data(). Keys must be a subset of
        config.ONCHAIN_WEIGHTS.
    window_years : int, optional
        Rolling percentile window in years. Defaults to
        config.NORMALIZATION_WINDOW_YEARS (currently 5).

    Returns
    -------
    dict[str, pd.Series]
        Normalized 0-100 weekly scores. Only keys present in onchain_data are
        returned; missing indicators (failed fetches) are skipped with a warning.
    """
    scores: dict[str, pd.Series] = {}
    for key in config.ONCHAIN_WEIGHTS:
        if key not in onchain_data:
            print(f"[onchain_indicators] WARNING: '{key}' missing - skipping.")
            continue
        if onchain_data[key].empty:
            print(f"[onchain_indicators] WARNING: '{key}' is empty - skipping.")
            continue
        is_inv = ONCHAIN_INVERSION.get(key, False)
        s = normalize_series(onchain_data[key], window_years=window_years, is_inverted=is_inv)
        s.name = key
        scores[key] = s
    return scores


def compute_onchain_composite(
    onchain_data: dict[str, pd.Series],
    window_years: int | None = None,
) -> pd.Series:
    """Compute the weighted on-chain composite risk score from raw series.

    Normalizes each indicator via compute_onchain_scores, then combines them
    using config.ONCHAIN_WEIGHTS. When an indicator has NaN at a given date
    (warmup period or missing data), its weight is redistributed proportionally
    among available indicators.

    Parameters
    ----------
    onchain_data : dict[str, pd.Series]
        Raw series from fetch_onchain_data().
    window_years : int, optional
        Rolling normalization window in years.

    Returns
    -------
    pd.Series
        Weekly on-chain composite risk score in [0, 100]. Higher = more risk-off.
        Named 'onchain_composite'.

    Raises
    ------
    ValueError
        If no on-chain indicators could be normalized (all failed or empty).
    """
    scores = compute_onchain_scores(onchain_data, window_years=window_years)

    if not scores:
        raise ValueError(
            "No on-chain scores could be computed. "
            "Check CoinMetrics API connectivity and indicator fetch errors above."
        )

    df = pd.DataFrame(scores)
    weights = pd.Series(
        {k: v for k, v in config.ONCHAIN_WEIGHTS.items() if k in df.columns}
    )

    weighted_sum = df.mul(weights).sum(axis=1, min_count=1)
    weight_total = df.notna().mul(weights).sum(axis=1)
    composite = (weighted_sum / weight_total).rename("onchain_composite")

    return composite


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _print_score_summary(
    scores: dict[str, pd.Series],
    composite: pd.Series,
) -> None:
    """Print a formatted summary of the latest normalized on-chain scores."""
    col_w = [20, 8, 12, 12, 10, 10]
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
        print(
            f"{key:<{col_w[0]}}"
            f"{len(valid):>{col_w[1]}}"
            f"{valid.index.min().strftime('%Y-%m-%d'):>{col_w[2]}}"
            f"{valid.index.max().strftime('%Y-%m-%d'):>{col_w[3]}}"
            f"{valid.iloc[-1]:>{col_w[4]}.1f}"
            f"{'Yes' if ONCHAIN_INVERSION.get(key) else 'No':>{col_w[5]}}"
        )
    print(sep)
    valid_comp = composite.dropna()
    if not valid_comp.empty:
        print(
            f"\nOn-chain composite (latest):  {valid_comp.iloc[-1]:.1f} / 100"
            f"  [{valid_comp.index.max().strftime('%Y-%m-%d')}]"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compute normalized on-chain risk scores. "
            "Both indicators use the CoinMetrics Community API (no key required)."
        )
    )
    parser.add_argument(
        "--start",
        default="2015-01-01",
        metavar="YYYY-MM-DD",
        help="Earliest observation date (default: 2015-01-01).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-fetch from CoinMetrics, bypassing the local cache.",
    )
    args = parser.parse_args()

    print(f"Fetching on-chain data from {args.start} ...")
    print("  MVRV Z-score  : CoinMetrics Community API (no key required)")
    print("  Puell Multiple: CoinMetrics Community API (no key required)")
    print()
    raw = fetch_onchain_data(start_date=args.start, force_refresh=args.refresh)

    if not raw:
        print("No indicators fetched. Check CoinMetrics API connectivity.")
        sys.exit(1)

    print("Normalizing to 0-100 scores ...")
    scores = compute_onchain_scores(raw)
    composite = compute_onchain_composite(raw)

    _print_score_summary(scores, composite)
