"""
config.py — Central configuration for the Regime Dashboard.

All weights, thresholds, and API keys live here. No logic.
Import this module everywhere; never hardcode values in logic files.

SETUP
-----
Copy this file to config.py and fill in your FRED API key:
    cp config.example.py config.py

config.py is gitignored and will never be committed.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"

# ---------------------------------------------------------------------------
# API Keys
# Register at the URLs below, then replace the placeholder strings.
# ---------------------------------------------------------------------------

# https://fred.stlouisfed.org/docs/api/api_key.html
FRED_API_KEY = "your_fred_api_key_here"

# CoinMetrics Community API requires no key.
# Used for: MVRV Z-score (CapMVRVCur) and Puell Multiple (IssTotUSD, PriceUSD).
# https://docs.coinmetrics.io/api/v4/

# ---------------------------------------------------------------------------
# Macro indicator weights  (Phase 1 + 2)
# Keys must match the output keys of fetch_all_macro().
# Weights sum to 1.0.
# ---------------------------------------------------------------------------

MACRO_WEIGHTS = {
    "fed_balance_sheet": 0.15,   # WALCL
    "m2_yoy":            0.15,   # M2SL (YoY % change)
    "real_yield_10y":    0.15,   # DFII10
    "unemployment_rate": 0.10,   # UNRATE
    "jobless_claims":    0.10,   # ICSA
    "yield_curve_10y2y": 0.15,   # T10Y2Y
    "financial_conditions": 0.20, # NFCI
}

# ---------------------------------------------------------------------------
# Market indicator weights  (Phase 2)
# ---------------------------------------------------------------------------

MARKET_WEIGHTS = {
    "price_vs_200w_ma": 0.30,
    "volatility_180d":  0.20,
    "spx_gold_ratio":   0.25,
    "btc_vs_spx":       0.25,
}

# ---------------------------------------------------------------------------
# On-chain indicator weights  (Phase 4)
# ---------------------------------------------------------------------------

ONCHAIN_WEIGHTS = {
    # RHODL Ratio removed: was Glassnode-only, no free-tier alternative.
    # Its 35% weight redistributed proportionally: mvrv 0.35→0.55, puell 0.30→0.45.
    "mvrv_z_score":   0.55,  # CoinMetrics Community API (no key required)
    "puell_multiple": 0.45,  # CoinMetrics Community API (no key required)
}

# ---------------------------------------------------------------------------
# Layer weights — how macro / market / on-chain layers are blended
# ---------------------------------------------------------------------------

LAYER_WEIGHTS_BTC = {
    "macro":   0.40,
    "market":  0.35,
    "onchain": 0.25,
}

LAYER_WEIGHTS_EQUITIES = {
    "macro":  0.55,
    "market": 0.45,
}

# ---------------------------------------------------------------------------
# Regime thresholds
# Each tuple: (score_min_inclusive, score_max_inclusive, label, posture)
# Score range: 0–100 where higher = more risk-off.
# ---------------------------------------------------------------------------

REGIME_THRESHOLDS = [
    (0,  25, "Accumulation",       "Aggressive deployment - cycle bottom conditions"),
    (26, 50, "Neutral / Recovery", "Selective deployment - conditions improving"),
    (51, 75, "Caution",            "Reduce exposure - late-cycle signals present"),
    (76, 100, "Risk-Off",          "Capital preservation - unfavorable risk/reward"),
]

# ---------------------------------------------------------------------------
# Normalization
# Rolling window used to percentile-rank each indicator before scoring.
# ---------------------------------------------------------------------------

NORMALIZATION_WINDOW_YEARS = 5

# ---------------------------------------------------------------------------
# FRED release lags (calendar days)
# Typical delay between the observation date and public release.
# Used exclusively by the backtesting layer to avoid lookahead bias.
# NOT applied in macro_fetcher.py — fetcher always returns observation dates.
# ---------------------------------------------------------------------------

FRED_RELEASE_LAGS = {
    "WALCL":  4,   # Fed balance sheet — weekly, released ~4 days after week-end
    "M2SL":   30,  # M2 — monthly, released ~4 weeks after month-end
    "DFII10": 1,   # 10-year TIPS real yield — daily
    "UNRATE": 35,  # Unemployment rate — monthly, BLS releases ~5 weeks after
    "ICSA":   6,   # Initial jobless claims — weekly, released Thursday after week
    "T10Y2Y": 1,   # 10y-2y spread — daily
    "NFCI":   8,   # Chicago Fed Financial Conditions Index — weekly
}
