"""
dashboard/app.py — Plotly Dash web application for the Regime Dashboard (Phase 5).

Page structure
--------------
  Header : title | asset dropdown | refresh button | last-updated timestamp
  Row 1  : score gauge (left, ~30%) | composite score history (right, ~70%)
  Row 2  : layer breakdown chart (macro / market / on-chain, full width)
  Row 3  : indicator bar charts — Macro | Market Structure | On-Chain

Data loading
------------
  All data is read from the local cache on startup; no API calls unless the
  cache is stale or the user clicks Refresh.  A module-level ``_DATA`` dict
  holds the current session's data.  The Refresh button sets ``force_refresh=True``
  which bypasses the cache and re-fetches from all APIs.

Usage
-----
  python -m dashboard.app              # http://127.0.0.1:8050
  python -m dashboard.app --debug      # Dash hot-reload
  python -m dashboard.app --port 8080  # custom port
  python -m dashboard.app --refresh    # force re-fetch on startup
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import dash
from dash import dcc, html, Input, Output, callback, ctx
import plotly.graph_objects as go

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config
from dashboard.layout import (
    PAPER_BG, PLOT_BG, TEXT_COL, MUTED, GRID_COL,
    REGIME_COLORS, LAYER_COLORS,
    make_gauge_chart,
    make_score_history_chart,
    make_layer_breakdown_chart,
    make_indicator_bars_chart,
    make_action_guidance_panel,
)


# ---------------------------------------------------------------------------
# Data loading + module-level cache
# ---------------------------------------------------------------------------

_DATA: dict = {}   # populated on first callback, re-populated on Refresh


def _load_all_data(force_refresh: bool = False) -> dict:
    """Fetch and compute all scoring data for BTC and Equities.

    Calls run_scoring() for each asset (uses local cache unless force_refresh)
    then calls compute_*_scores() functions for individual indicator drill-down
    bars.  Because run_scoring() warms the cache, the subsequent
    compute_*_scores() calls read from parquet without any API traffic.

    Parameters
    ----------
    force_refresh : bool
        If True, bypass all local caches and re-fetch from APIs.

    Returns
    -------
    dict with keys:
        btc_df        : pd.DataFrame  — run_scoring("BTC") output
        eq_df         : pd.DataFrame  — run_scoring("EQUITIES") output
        macro_scores  : dict[str, pd.Series]  — individual macro indicator scores
        market_scores : dict[str, pd.Series]  — individual market indicator scores
        onchain_scores: dict[str, pd.Series]  — individual on-chain indicator scores
        last_updated  : str           — human-readable timestamp
    """
    from scoring.composite_score import run_scoring
    from data.macro_fetcher import fetch_all_macro
    from indicators.macro_indicators import compute_macro_scores
    from indicators.market_indicators import fetch_price_data, compute_market_scores
    from data.onchain_fetcher import fetch_all_onchain
    from indicators.onchain_indicators import compute_onchain_scores

    print("[dashboard] Loading BTC scoring pipeline ...")
    btc_df = run_scoring("BTC",      force_refresh=force_refresh)

    print("[dashboard] Loading Equities scoring pipeline ...")
    eq_df  = run_scoring("EQUITIES", force_refresh=force_refresh)

    # Individual indicator scores — cache is already warm from run_scoring()
    print("[dashboard] Computing individual indicator scores ...")
    raw_macro    = fetch_all_macro(start_date="2000-01-01")
    macro_scores = compute_macro_scores(raw_macro)

    price_data    = fetch_price_data(start_date="2015-01-01")
    market_scores = compute_market_scores(price_data)

    onchain_data   = fetch_all_onchain(start_date="2015-01-01")
    onchain_scores = compute_onchain_scores(onchain_data) if onchain_data else {}

    return {
        "btc_df":         btc_df,
        "eq_df":          eq_df,
        "macro_scores":   macro_scores,
        "market_scores":  market_scores,
        "onchain_scores": onchain_scores,
        "last_updated":   pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
    }


def get_data(force_refresh: bool = False) -> dict:
    """Return cached scoring data, loading it if not yet available.

    Parameters
    ----------
    force_refresh : bool
        If True, discard the current cache and re-fetch from APIs.

    Returns
    -------
    dict
        Same structure as _load_all_data().
    """
    global _DATA
    if not _DATA or force_refresh:
        _DATA = _load_all_data(force_refresh=force_refresh)
    return _DATA


# ---------------------------------------------------------------------------
# Shared styles
# ---------------------------------------------------------------------------

_CARD_STYLE = {
    "backgroundColor": PLOT_BG,
    "borderRadius":    "8px",
    "border":          f"1px solid {GRID_COL}",
    "padding":         "4px",
}

_HEADER_STYLE = {
    "display":         "flex",
    "alignItems":      "center",
    "justifyContent":  "space-between",
    "backgroundColor": "#010409",
    "borderBottom":    f"1px solid {GRID_COL}",
    "padding":         "12px 24px",
    "marginBottom":    "16px",
}

_DROPDOWN_STYLE = {
    "width":           "200px",
    "backgroundColor": PLOT_BG,
    "color":           TEXT_COL,
    "border":          f"1px solid {GRID_COL}",
    "borderRadius":    "6px",
}

_BUTTON_STYLE = {
    "backgroundColor": "#21262d",
    "color":           TEXT_COL,
    "border":          f"1px solid {GRID_COL}",
    "borderRadius":    "6px",
    "padding":         "6px 16px",
    "cursor":          "pointer",
    "fontSize":        "14px",
    "marginLeft":      "12px",
}

_ROW_STYLE = {
    "display":   "flex",
    "gap":       "12px",
    "marginBottom": "12px",
}

_PAGE_STYLE = {
    "backgroundColor": PAPER_BG,
    "minHeight":       "100vh",
    "fontFamily":      "Inter, Segoe UI, Arial, sans-serif",
    "padding":         "0 0 32px 0",
}

_SECTION_STYLE = {
    "padding": "0 16px",
}


# ---------------------------------------------------------------------------
# Dash app instantiation
# ---------------------------------------------------------------------------

app = dash.Dash(
    __name__,
    title="Regime Dashboard",
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server   # expose WSGI server for deployment


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

app.layout = html.Div(
    style=_PAGE_STYLE,
    children=[

        # ----- Header -----
        html.Div(
            style=_HEADER_STYLE,
            children=[
                html.Div([
                    html.Span(
                        "REGIME DASHBOARD",
                        style={
                            "color":      TEXT_COL,
                            "fontSize":   "18px",
                            "fontWeight": "700",
                            "letterSpacing": "2px",
                        },
                    ),
                    html.Span(
                        " — Macro + On-Chain Regime Classifier",
                        style={"color": MUTED, "fontSize": "13px", "marginLeft": "10px"},
                    ),
                ]),
                html.Div(
                    style={"display": "flex", "alignItems": "center", "gap": "8px"},
                    children=[
                        html.Span("Asset:", style={"color": MUTED, "fontSize": "13px"}),
                        dcc.Dropdown(
                            id="asset-dropdown",
                            options=[
                                {"label": "Bitcoin (BTC)",       "value": "BTC"},
                                {"label": "Equities (SPX)",      "value": "EQUITIES"},
                            ],
                            value="BTC",
                            clearable=False,
                            style=_DROPDOWN_STYLE,
                        ),
                        html.Button(
                            "↻  Refresh",
                            id="refresh-button",
                            n_clicks=0,
                            style=_BUTTON_STYLE,
                        ),
                        html.Span(
                            id="last-updated-label",
                            style={"color": MUTED, "fontSize": "12px", "marginLeft": "8px"},
                        ),
                    ],
                ),
            ],
        ),

        # ----- Main content (wrapped in Loading spinner) -----
        dcc.Loading(
            id="loading-spinner",
            type="circle",
            color=REGIME_COLORS["Neutral / Recovery"],
            children=html.Div(
                style=_SECTION_STYLE,
                children=[

                    # Row 1: Left column [Gauge + Action panel] (300px) + Score history (flex 1)
                    html.Div(
                        style=_ROW_STYLE,
                        children=[
                            # Left column: gauge on top, action guidance panel below
                            html.Div(
                                style={
                                    "flex":          "0 0 300px",
                                    "display":       "flex",
                                    "flexDirection": "column",
                                    "gap":           "12px",
                                },
                                children=[
                                    html.Div(
                                        style=_CARD_STYLE,
                                        children=[dcc.Graph(
                                            id="gauge-chart",
                                            config={"displayModeBar": False},
                                        )],
                                    ),
                                    html.Div(id="action-panel"),
                                ],
                            ),
                            html.Div(
                                style={**_CARD_STYLE, "flex": "1"},
                                children=[dcc.Graph(
                                    id="history-chart",
                                    config={"displayModeBar": True, "displaylogo": False},
                                )],
                            ),
                        ],
                    ),

                    # Row 2: Layer breakdown (full width)
                    html.Div(
                        style={**_CARD_STYLE, **{"marginBottom": "12px"}},
                        children=[dcc.Graph(
                            id="layer-chart",
                            config={"displayModeBar": True, "displaylogo": False},
                        )],
                    ),

                    # Row 3: Indicator bars — Macro | Market | On-Chain
                    html.Div(
                        id="indicator-row",
                        style=_ROW_STYLE,
                        children=[
                            html.Div(
                                style={**_CARD_STYLE, "flex": "1"},
                                children=[dcc.Graph(
                                    id="macro-bars",
                                    config={"displayModeBar": False},
                                )],
                            ),
                            html.Div(
                                style={**_CARD_STYLE, "flex": "1"},
                                children=[dcc.Graph(
                                    id="market-bars",
                                    config={"displayModeBar": False},
                                )],
                            ),
                            html.Div(
                                id="onchain-panel",
                                style={**_CARD_STYLE, "flex": "1"},
                                children=[dcc.Graph(
                                    id="onchain-bars",
                                    config={"displayModeBar": False},
                                )],
                            ),
                        ],
                    ),

                ],
            ),
        ),
    ],
)


# ---------------------------------------------------------------------------
# Main callback — update all figures
# ---------------------------------------------------------------------------

@callback(
    Output("gauge-chart",        "figure"),
    Output("action-panel",       "children"),
    Output("history-chart",      "figure"),
    Output("layer-chart",        "figure"),
    Output("macro-bars",         "figure"),
    Output("market-bars",        "figure"),
    Output("onchain-bars",       "figure"),
    Output("onchain-panel",      "style"),
    Output("last-updated-label", "children"),
    Input("asset-dropdown",      "value"),
    Input("refresh-button",      "n_clicks"),
    prevent_initial_call=False,
)
def update_dashboard(asset: str, n_clicks: int):
    """Rebuild all dashboard figures when the asset changes or Refresh is clicked.

    Triggered automatically on page load (prevent_initial_call=False) so the
    dashboard renders immediately with cached data.  When the Refresh button
    is the trigger, force_refresh=True is passed to _load_all_data() which
    bypasses the local parquet cache and re-fetches from all APIs.

    Parameters
    ----------
    asset : str
        Selected asset: 'BTC' or 'EQUITIES'.
    n_clicks : int
        Refresh button click count (used only to detect the trigger).

    Returns
    -------
    tuple
        (gauge_fig, action_panel, history_fig, layer_fig, macro_fig,
         market_fig, onchain_fig, onchain_panel_style, last_updated_text)
    """
    force_refresh = (ctx.triggered_id == "refresh-button") and (n_clicks > 0)
    data = get_data(force_refresh=force_refresh)

    df = data["btc_df"] if asset == "BTC" else data["eq_df"]

    # Extract latest values for the gauge and action panel
    valid_rows = df.dropna(subset=["score"])
    if not valid_rows.empty:
        latest = valid_rows.iloc[-1]
        score  = float(latest["score"])
        regime = str(latest.get("regime", ""))
    else:
        score, regime = 0.0, ""

    # Extract latest layer scores for the action guidance panel
    layer_scores: dict[str, float] = {}
    for col, key in [
        ("macro_score",   "macro"),
        ("market_score",  "market"),
        ("onchain_score", "onchain"),
    ]:
        if col in df.columns:
            valid = df[col].dropna()
            if not valid.empty:
                layer_scores[key] = float(valid.iloc[-1])

    # Build figures and panels
    gauge_fig    = make_gauge_chart(score, regime, asset)
    action_panel = make_action_guidance_panel(score, regime, asset, layer_scores)
    history_fig  = make_score_history_chart(df, asset)
    layer_fig    = make_layer_breakdown_chart(df, asset)
    macro_fig    = make_indicator_bars_chart(data["macro_scores"],  "Macro")
    market_fig   = make_indicator_bars_chart(data["market_scores"], "Market Structure")

    # On-chain panel: only relevant for BTC
    if asset == "BTC":
        onchain_fig   = make_indicator_bars_chart(data["onchain_scores"], "On-Chain")
        onchain_style = {**_CARD_STYLE, "flex": "1"}
    else:
        onchain_fig   = go.Figure(layout=dict(
            paper_bgcolor=PLOT_BG,
            plot_bgcolor=PLOT_BG,
            height=200,
            margin=dict(l=0, r=0, t=0, b=0),
        ))
        onchain_style = {"display": "none"}

    updated_text = f"Updated: {data['last_updated']}"

    return (
        gauge_fig, action_panel, history_fig, layer_fig,
        macro_fig, market_fig, onchain_fig,
        onchain_style,
        updated_text,
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the Regime Dashboard Plotly Dash web app."
    )
    parser.add_argument(
        "--port", type=int, default=8050,
        help="Port to serve the dashboard on (default: 8050).",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Run Dash in debug mode with hot-reload.",
    )
    parser.add_argument(
        "--refresh", action="store_true",
        help="Force re-fetch all data from APIs on startup (bypass cache).",
    )
    args = parser.parse_args()

    if args.refresh:
        print("Pre-loading data with force_refresh=True ...")
        get_data(force_refresh=True)

    print(f"Starting Regime Dashboard on http://127.0.0.1:{args.port}")
    app.run(debug=args.debug, port=args.port)
