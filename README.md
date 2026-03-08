# Regime Dashboard

A macro + on-chain regime classifier for **Bitcoin (BTC)** and **US Equities (SPX)**.
Produces a composite 0–100 risk score across three signal layers — macro conditions,
market structure, and on-chain data — and displays them in an interactive Plotly Dash
dashboard with historical backtesting.

---

## Regime Classification

| Score | Regime | Posture |
|-------|--------|---------|
| 0 – 25 | Accumulation | Aggressive deployment — cycle bottom conditions |
| 26 – 50 | Neutral / Recovery | Selective deployment — conditions improving |
| 51 – 75 | Caution | Reduce exposure — late-cycle signals present |
| 76 – 100 | Risk-Off | Capital preservation — unfavorable risk/reward |

---

## Signal Layers

| Layer | Indicators | Source |
|-------|-----------|--------|
| Macro | Fed Balance Sheet, M2 YoY, 10Y Real Yield, Unemployment, Jobless Claims, Yield Curve, NFCI | FRED API |
| Market Structure | Price vs 200W MA, 180-Day Volatility, SPX/Gold Ratio, BTC vs SPX | yfinance |
| On-Chain *(BTC only)* | MVRV Z-Score, Puell Multiple | CoinMetrics Community API |

---

## Project Structure

```
Qfin/
├── data/
│   ├── macro_fetcher.py       # FRED API data fetching
│   ├── price_fetcher.py       # yfinance price data
│   └── onchain_fetcher.py     # CoinMetrics Community API
├── indicators/
│   ├── macro_indicators.py    # Macro signal computation + normalisation
│   ├── market_indicators.py   # Market structure signals
│   └── onchain_indicators.py  # MVRV Z-Score, Puell Multiple
├── scoring/
│   └── composite_score.py     # Weighted layer aggregation
├── backtest/
│   └── regime_backtest.py     # Historical regime classification
├── dashboard/
│   ├── app.py                 # Plotly Dash web app
│   └── layout.py              # Figure factories + action guidance panel
├── notebooks/
│   └── 01_data.ipynb
├── cache/                     # Local parquet cache (auto-created, gitignored)
├── config.py                  # API keys + weights (gitignored — see setup below)
├── config.example.py          # Template for config.py
└── main.py                    # Weekly run entry point
```

---

## Installation

**Python 3.10+** required.

```bash
# Clone the repository
git clone https://github.com/<your-username>/regime-dashboard.git
cd regime-dashboard

# Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# Install dependencies
pip install pandas numpy plotly dash yfinance fredapi requests scipy
```

---

## Configuration

`config.py` is gitignored because it contains your API key. Create it from the
provided template:

```bash
cp config.example.py config.py
```

Then open `config.py` and add your **FRED API key**:

```python
FRED_API_KEY = "your_fred_api_key_here"
```

Get a free FRED API key at: https://fred.stlouisfed.org/docs/api/api_key.html

The on-chain data (CoinMetrics Community API) requires **no API key**.

---

## Running the Dashboard

```bash
python -m dashboard.app
```

Open your browser at **http://127.0.0.1:8050**

Additional options:

```bash
python -m dashboard.app --port 8080    # custom port
python -m dashboard.app --debug        # hot-reload (development)
python -m dashboard.app --refresh      # force re-fetch from all APIs on startup
```

On first run, data is fetched from FRED, yfinance, and CoinMetrics and cached
locally in `/cache` as parquet files. Subsequent runs load from cache (7-day
freshness window) and start in seconds.

---

## Running the Full Pipeline (no dashboard)

```bash
python main.py
```

Fetches data, computes scores for BTC and EQUITIES, and prints the latest regime
classification to stdout.

---

## Caching

All external API responses are cached in `/cache` as parquet files and are
**excluded from version control** (see `.gitignore`). Delete the `/cache` directory
or run with `--refresh` to force a full re-fetch.
