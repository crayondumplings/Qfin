"""
scoring/composite_score.py — Composite Risk Score engine.

Blends the three indicator layers (macro, market structure, on-chain) into a
single composite Risk Score (0-100) per asset class using layer weights from
config.py.  Applies regime classification against config.REGIME_THRESHOLDS.

Score interpretation: higher = more risk-off (worse conditions for deployment).

Layer weight sources (config.py):
    BTC:      LAYER_WEIGHTS_BTC      (macro 40%, market 35%, on-chain 25%)
    Equities: LAYER_WEIGHTS_EQUITIES (macro 55%, market 45%)

When on-chain data is unavailable (Phase 4 not yet complete), the on-chain
weight is redistributed proportionally to the macro and market layers so the
composite still sums to 100%.

Normalization is performed upstream in indicators/. This module only blends
already-normalized 0-100 layer composites.

Usage (module):
    from scoring.composite_score import run_scoring
    df = run_scoring(asset="BTC")
    print(df.tail(4))

Usage (CLI):
    python -m scoring.composite_score --asset BTC --last-n 4
    python -m scoring.composite_score --asset EQUITIES --last-n 8 --refresh
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config


# ---------------------------------------------------------------------------
# Core utilities
# ---------------------------------------------------------------------------

def aggregate_scores(
    scores: dict[str, pd.Series],
    weights: dict[str, float],
) -> pd.Series:
    """Combine normalized 0-100 indicator scores into a single weighted composite.

    Where an indicator has NaN at a given date (warmup period, missing data),
    its weight is redistributed proportionally among available indicators so
    the composite always represents the currently observable evidence.

    Parameters
    ----------
    scores : dict[str, pd.Series]
        Normalized 0-100 weekly score series. Keys must be a subset of weights.
    weights : dict[str, float]
        Weights for each indicator key. Need not sum to 1 — renormalization
        handles missing keys automatically.

    Returns
    -------
    pd.Series
        Weekly composite score in [0, 100]. NaN only where all inputs are NaN.
    """
    available = {k: scores[k] for k in weights if k in scores}
    if not available:
        raise ValueError("No scores overlap with provided weights dict.")

    df = pd.DataFrame(available)
    w = pd.Series({k: weights[k] for k in df.columns})

    weighted_sum = df.mul(w).sum(axis=1, min_count=1)
    weight_total = df.notna().mul(w).sum(axis=1)
    return weighted_sum / weight_total


def classify_regime(score: float) -> tuple[str, str]:
    """Map a composite score to its regime label and recommended posture.

    Regime boundaries are read from config.REGIME_THRESHOLDS — never hardcoded
    here.  Each threshold entry is (min_inclusive, max_inclusive, label, posture).

    Parameters
    ----------
    score : float
        Composite risk score in [0, 100].

    Returns
    -------
    tuple[str, str]
        (regime_label, posture_description). Returns ("Unknown", "") if the
        score falls outside all defined bands (should not occur for valid input).
    """
    if pd.isna(score):
        return ("", "")
    for lo, hi, label, posture in config.REGIME_THRESHOLDS:
        if lo <= score <= hi:
            return (label, posture)
    return ("Unknown", "")


def label_regimes(score_series: pd.Series) -> pd.DataFrame:
    """Attach regime label and posture columns to a composite score Series.

    Parameters
    ----------
    score_series : pd.Series
        Weekly composite risk scores in [0, 100].

    Returns
    -------
    pd.DataFrame
        Columns: 'score', 'regime', 'posture'. Same index as score_series.
    """
    labels, postures = zip(
        *[classify_regime(v) for v in score_series],
        strict=True,
    )
    return pd.DataFrame(
        {"score": score_series, "regime": list(labels), "posture": list(postures)},
        index=score_series.index,
    )


# ---------------------------------------------------------------------------
# Layer blending
# ---------------------------------------------------------------------------

def compute_btc_score(
    macro_composite: pd.Series,
    market_composite: pd.Series,
    onchain_composite: pd.Series | None = None,
) -> pd.Series:
    """Blend macro, market, and (optionally) on-chain layer composites for BTC.

    Layer weights come from config.LAYER_WEIGHTS_BTC.  If onchain_composite is
    None (Phase 4 not yet complete), the on-chain weight is redistributed
    proportionally to the remaining two layers so weights still sum to 1.

    All input series are aligned to a common weekly (W-FRI) index before
    blending. Dates where one layer has NaN are handled via weight
    redistribution (same as aggregate_scores).

    Parameters
    ----------
    macro_composite : pd.Series
        Weighted macro layer score (output of compute_macro_composite or
        aggregate_scores with MACRO_WEIGHTS). Named 'macro_composite'.
    market_composite : pd.Series
        Weighted market structure layer score. Named 'market_composite'.
    onchain_composite : pd.Series, optional
        On-chain layer score. Pass None until Phase 4 is complete.

    Returns
    -------
    pd.Series
        Weekly BTC composite risk score in [0, 100]. Named 'btc_score'.
    """
    weights = dict(config.LAYER_WEIGHTS_BTC)

    if onchain_composite is None:
        # Redistribute on-chain weight proportionally to macro and market
        oc_weight = weights.pop("onchain")
        remaining_total = sum(weights.values())
        for k in weights:
            weights[k] += weights[k] / remaining_total * oc_weight
        layers = {"macro": macro_composite, "market": market_composite}
    else:
        layers = {
            "macro":   macro_composite,
            "market":  market_composite,
            "onchain": onchain_composite,
        }

    composite = aggregate_scores(layers, weights)
    composite.name = "btc_score"
    return composite


def compute_equities_score(
    macro_composite: pd.Series,
    market_composite: pd.Series,
) -> pd.Series:
    """Blend macro and market layer composites for US Equities (SPX).

    Layer weights come from config.LAYER_WEIGHTS_EQUITIES (macro 55%, market 45%).
    There is no on-chain layer for equities.

    Parameters
    ----------
    macro_composite : pd.Series
        Weighted macro layer score.
    market_composite : pd.Series
        Weighted market structure layer score.

    Returns
    -------
    pd.Series
        Weekly equities composite risk score in [0, 100]. Named 'equities_score'.
    """
    layers = {"macro": macro_composite, "market": market_composite}
    composite = aggregate_scores(layers, dict(config.LAYER_WEIGHTS_EQUITIES))
    composite.name = "equities_score"
    return composite


# ---------------------------------------------------------------------------
# FRED forward-fill helper
# ---------------------------------------------------------------------------

def _fill_macro_to_current(
    macro_comp: pd.Series,
    target_index: pd.DatetimeIndex,
) -> tuple[pd.Series, pd.Series]:
    """Forward-fill macro composite to cover weeks where FRED has not published yet.

    FRED data has publication lags (1–35 days depending on the series). When
    market price data is more current than the latest FRED observation, the
    composite would otherwise fall back to using only the market layer for the
    most recent week(s).

    This function extends the macro composite to ``target_index`` by carrying
    the last known value forward. The second return value is a boolean mask
    indicating which dates were estimated (forward-filled) rather than observed.

    Callers should surface the ``(est.)`` flag to the user so they know the
    macro layer is using the previous week's reading.

    Parameters
    ----------
    macro_comp : pd.Series
        Weekly macro composite (output of compute_macro_composite). Ends at the
        latest date for which all FRED series have been published.
    target_index : pd.DatetimeIndex
        The desired output index, typically the market composite's weekly index
        which is more current than FRED.

    Returns
    -------
    tuple[pd.Series, pd.Series]
        (filled_macro, estimated_mask)
        filled_macro    : macro_comp reindexed to target_index, NaN gaps ffilled.
        estimated_mask  : bool Series, True for dates beyond the last real FRED obs.
    """
    filled = macro_comp.reindex(target_index).ffill()
    estimated = pd.Series(False, index=target_index)
    if not macro_comp.empty:
        last_real = macro_comp.last_valid_index()
        if last_real is not None:
            estimated[target_index > last_real] = True
    return filled, estimated


# ---------------------------------------------------------------------------
# High-level pipeline
# ---------------------------------------------------------------------------

def run_scoring(
    asset: str = "BTC",
    macro_start: str = "2000-01-01",
    price_start: str = "2015-01-01",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Full pipeline: fetch data → compute indicators → blend → label regimes.

    This is the primary entry point for live scoring. It calls the fetchers and
    indicator modules, blends the layer composites, and returns a DataFrame with
    one row per week.

    FRED forward-fill: when market price data is more current than the latest
    FRED publication, the macro composite is forward-filled using the last known
    reading. Affected rows are flagged with ``macro_estimated=True`` so the
    caller can surface an ``(est.)`` annotation.

    On-chain layer: sourced from the CoinMetrics Community API (no key required).
    If the API call fails, the on-chain weight is silently redistributed to the
    macro and market layers.

    No release-lag adjustment is applied here — this function represents the
    current, live score using all available data. The backtesting module in
    backtest/regime_backtest.py applies config.FRED_RELEASE_LAGS to reconstruct
    historically accurate scores without lookahead bias.

    Parameters
    ----------
    asset : str
        'BTC' or 'EQUITIES'. Determines which layer weights are used.
    macro_start : str
        Earliest FRED observation date. Older data improves normalization quality.
    price_start : str
        Earliest yfinance bar date. BTC data is available from ~2014-09.
    force_refresh : bool
        If True, bypass all caches and re-fetch from APIs.

    Returns
    -------
    pd.DataFrame
        Weekly rows with columns:
        macro_score, market_score, macro_estimated, score, regime, posture.
        macro_estimated is True for weeks where the FRED macro reading was
        forward-filled (not yet published). Rows with NaN composite score
        (normalization warmup period) are dropped.
    """
    from data.macro_fetcher import fetch_all_macro
    from indicators.macro_indicators import compute_macro_composite
    from indicators.market_indicators import fetch_price_data, compute_market_composite

    # --- Layer 1: Macro ---
    raw_macro = fetch_all_macro(start_date=macro_start, force_refresh=force_refresh)
    macro_comp = compute_macro_composite(raw_macro)

    # --- Layer 2: Market structure ---
    price_data = fetch_price_data(start_date=price_start, force_refresh=force_refresh)
    market_comp = compute_market_composite(price_data)

    # Forward-fill macro to cover the current week when FRED is lagging
    macro_comp_filled, macro_estimated = _fill_macro_to_current(
        macro_comp, market_comp.index
    )

    # --- Layer 3: On-chain ---
    # Both indicators (MVRV Z-score, Puell Multiple) use the CoinMetrics
    # Community API — no API key required. Failures are handled gracefully.
    onchain_comp = None
    try:
        from data.onchain_fetcher import fetch_all_onchain
        from indicators.onchain_indicators import compute_onchain_composite
        onchain_data = fetch_all_onchain(
            start_date=price_start, force_refresh=force_refresh
        )
        if onchain_data:
            onchain_comp = compute_onchain_composite(onchain_data)
    except Exception as exc:
        print(f"[scoring] WARNING: on-chain layer unavailable ({exc}). "
              "On-chain weight redistributed to macro + market.")

    # --- Blend ---
    asset_upper = asset.upper()
    if asset_upper == "BTC":
        composite = compute_btc_score(macro_comp_filled, market_comp, onchain_comp)
    elif asset_upper in ("EQUITIES", "SPX"):
        composite = compute_equities_score(macro_comp_filled, market_comp)
    else:
        raise ValueError(f"Unknown asset '{asset}'. Use 'BTC' or 'EQUITIES'.")

    # --- Label ---
    result = label_regimes(composite)

    # Attach per-layer scores aligned to the composite index
    result.insert(0, "macro_score",    macro_comp_filled.reindex(composite.index))
    result.insert(1, "market_score",   market_comp.reindex(composite.index))
    result.insert(2, "macro_estimated", macro_estimated.reindex(composite.index).fillna(False))
    if onchain_comp is not None and asset_upper == "BTC":
        result.insert(3, "onchain_score", onchain_comp.reindex(composite.index))

    return result.dropna(subset=["score"])


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _print_score_table(df: pd.DataFrame, last_n: int, asset: str) -> None:
    """Print a formatted table of the most recent composite risk scores.

    Rows where the macro layer was forward-filled (FRED not yet published) are
    marked with an asterisk (*) in the Macro column. A footnote explains the flag.
    """
    tail = df.dropna(subset=["score"]).tail(last_n)
    has_onchain = "onchain_score" in tail.columns
    any_estimated = tail.get("macro_estimated", pd.Series(False)).any()

    asset_label = "BTC" if asset.upper() == "BTC" else "EQUITIES"
    width = 90 if has_onchain else 78
    print(f"\n{'=' * width}")
    print(f"  {asset_label} COMPOSITE RISK SCORE -- Last {last_n} Weeks")
    print(f"{'=' * width}")

    header = (
        f"{'Date':<12}"
        f"{'Macro':>9}"
        f"{'Market':>8}"
        + (f"{'OnChain':>9}" if has_onchain else "")
        + f"{'Score':>7}"
        f"  {'Regime':<22}"
        f"Posture"
    )
    print(header)
    print("-" * width)

    for date, row in tail.iterrows():
        is_est   = bool(row.get("macro_estimated", False))
        macro_s  = (f"{row['macro_score']:.1f}*" if is_est else f"{row['macro_score']:.1f}") \
                   if pd.notna(row.get("macro_score")) else "N/A"
        market_s = f"{row['market_score']:.1f}" if pd.notna(row.get("market_score")) else "N/A"
        score_s  = f"{row['score']:.1f}"        if pd.notna(row["score"])            else "N/A"
        onchain_s = ""
        if has_onchain:
            onchain_s = f"{row['onchain_score']:.1f}" if pd.notna(row.get("onchain_score")) else "N/A"
        print(
            f"{date.strftime('%Y-%m-%d'):<12}"
            f"{macro_s:>9}"
            f"{market_s:>8}"
            + (f"{onchain_s:>9}" if has_onchain else "")
            + f"{score_s:>7}"
            f"  {row['regime']:<22}"
            f"{row['posture']}"
        )
    print("-" * width)

    latest = tail.iloc[-1]
    print(
        f"\n  Current regime : {latest['regime']}"
        f"\n  Posture        : {latest['posture']}"
        f"\n  Score          : {latest['score']:.1f} / 100"
        f"  ({latest.name.strftime('%Y-%m-%d')})"
    )
    if any_estimated:
        print(
            "\n  * Macro score estimated: FRED data not yet published for this week.\n"
            "    Value forward-filled from the most recent available reading."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute composite regime risk score for BTC or Equities."
    )
    parser.add_argument(
        "--asset",
        default="BTC",
        choices=["BTC", "EQUITIES"],
        help="Asset to score (default: BTC).",
    )
    parser.add_argument(
        "--last-n",
        type=int,
        default=4,
        dest="last_n",
        metavar="N",
        help="Number of most recent weekly scores to display (default: 4).",
    )
    parser.add_argument(
        "--macro-start",
        default="2000-01-01",
        metavar="YYYY-MM-DD",
        dest="macro_start",
        help="Earliest FRED observation date (default: 2000-01-01).",
    )
    parser.add_argument(
        "--price-start",
        default="2015-01-01",
        metavar="YYYY-MM-DD",
        dest="price_start",
        help="Earliest price data date (default: 2015-01-01).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-fetch from all APIs, bypassing caches.",
    )
    args = parser.parse_args()

    print(f"Running {args.asset} scoring pipeline ...")
    df = run_scoring(
        asset=args.asset,
        macro_start=args.macro_start,
        price_start=args.price_start,
        force_refresh=args.refresh,
    )
    _print_score_table(df, last_n=args.last_n, asset=args.asset)
