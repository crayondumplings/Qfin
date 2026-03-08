# Regime Dashboard — Claude Instructions

## Before Starting Any Phase
Always read `dashboard_blueprint.docx` in the project root before beginning work on any phase. Extract relevant sections for the phase at hand before writing any code.

## Rules

### Configuration
- Never hardcode weights, thresholds, or API keys in logic files.
- All weights live in `config.MACRO_WEIGHTS`, `config.MARKET_WEIGHTS`, `config.ONCHAIN_WEIGHTS`, `config.LAYER_WEIGHTS_BTC`, `config.LAYER_WEIGHTS_EQUITIES`.
- All thresholds live in `config.REGIME_THRESHOLDS`.
- Import from `config.py`; do not redefine values elsewhere.

### Documentation
- Every function must have a docstring: purpose, parameters, return value, and any caveats (e.g. lookahead bias notes).

### Visualization
- Use Plotly exclusively. Never use matplotlib or seaborn.

### Caching
- All data fetched from external APIs (FRED, yfinance, Glassnode, CryptoQuant) must be cached locally in `/cache` as parquet files.
- Check cache freshness before making any API call.

### Phase Order
Phases must be completed strictly in order. Confirm completion of the current phase before starting the next.

1. Phase 1 — Data pipeline: `data/macro_fetcher.py`, `config.py` ✅
2. Phase 2 — Indicators + normalization: `indicators/` ✅
3. Phase 3 — Composite scoring + backtesting: `scoring/`, `backtest/` ✅
4. Phase 4 — On-chain data integration: `data/onchain_fetcher.py`, `indicators/onchain_indicators.py` ✅
5. Phase 5 — Plotly Dash dashboard: `dashboard/` ✅
