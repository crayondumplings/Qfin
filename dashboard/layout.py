"""
dashboard/layout.py — Plotly figure factories for the Regime Dashboard (Phase 5).

All charts use Plotly exclusively (no matplotlib/seaborn) per project rules.

Exported functions
------------------
make_gauge_chart(score, regime, asset)
    Angular gauge showing the current composite score with regime colour.

make_score_history_chart(df, asset)
    Weekly composite score as a line chart, with horizontal shaded bands
    marking each of the four regime zones.

make_layer_breakdown_chart(df, asset)
    Multi-line chart of macro / market / on-chain layer scores over time.
    Useful for diagnosing which layer is driving regime transitions.

make_indicator_bars_chart(scores_dict, layer_name)
    Horizontal bar chart of the latest normalised score (0-100) per
    indicator within a layer, coloured green→red by score level.

Colour conventions
------------------
    Accumulation (0-25)       #00c853  green
    Neutral / Recovery (26-50) #ffd600  amber
    Caution (51-75)           #ff9100  orange
    Risk-Off (76-100)         #ff1744  red
    Background / paper        #0d1117  dark
    Plot area                 #161b22  slightly lighter dark
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import html

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

REGIME_COLORS: dict[str, str] = {
    "Accumulation":       "#00c853",
    "Neutral / Recovery": "#ffd600",
    "Caution":            "#ff9100",
    "Risk-Off":           "#ff1744",
    "Unknown":            "#8b949e",
    "":                   "#8b949e",
}

LAYER_COLORS: dict[str, str] = {
    "macro":   "#5c9df5",   # blue
    "market":  "#b47bda",   # purple
    "onchain": "#26c6da",   # teal
}

PAPER_BG = "#0d1117"
PLOT_BG  = "#161b22"
TEXT_COL = "#e6edf3"
MUTED    = "#8b949e"
GRID_COL = "#21262d"

_FONT = dict(family="Inter, Segoe UI, Arial, sans-serif", color=TEXT_COL)


def _base_layout(**overrides) -> dict:
    """Return a base Plotly layout dict with the dark dashboard theme applied.

    Parameters
    ----------
    **overrides
        Any Plotly layout keys to merge on top of the base. Values in
        ``overrides`` take precedence over defaults.

    Returns
    -------
    dict
        Ready to pass to ``fig.update_layout(**result)``.
    """
    layout = dict(
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=_FONT,
        margin=dict(l=50, r=30, t=50, b=40),
        xaxis=dict(
            gridcolor=GRID_COL,
            zerolinecolor=GRID_COL,
            tickfont=dict(color=MUTED),
        ),
        yaxis=dict(
            gridcolor=GRID_COL,
            zerolinecolor=GRID_COL,
            tickfont=dict(color=MUTED),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor=GRID_COL,
            font=dict(color=TEXT_COL, size=12),
        ),
        hoverlabel=dict(
            bgcolor="#1c2128",
            bordercolor=GRID_COL,
            font=dict(color=TEXT_COL),
        ),
    )
    layout.update(overrides)
    return layout


def _score_to_color(score: float) -> str:
    """Map a 0-100 composite score to its regime hex colour.

    Uses config.REGIME_THRESHOLDS for the bin boundaries so the colour is
    always consistent with the label classification.

    Parameters
    ----------
    score : float
        Composite risk score in [0, 100].

    Returns
    -------
    str
        Hex colour string, e.g. '#00c853'.
    """
    if pd.isna(score):
        return REGIME_COLORS[""]
    for lo, hi, label, _ in config.REGIME_THRESHOLDS:
        if lo <= score <= hi:
            return REGIME_COLORS.get(label, REGIME_COLORS[""])
    return REGIME_COLORS[""]


# Human-readable layer display names.
_LAYER_DISPLAY: dict[str, str] = {
    "macro":   "Macro",
    "market":  "Market Structure",
    "onchain": "On-Chain",
}


def _dominant_layer_description(key: str, score: float) -> str:
    """Return a short interpretation of a layer score using Section 3 signal logic.

    Parameters
    ----------
    key : str
        Layer key: 'macro', 'market', or 'onchain'.
    score : float
        Layer score in [0, 100]; higher = more risk-off.

    Returns
    -------
    str
        One-line human-readable description of what the score implies.
    """
    if score >= 60:
        text = {
            "macro":   "tight financial conditions — high real yields, inverted curve, or elevated NFCI",
            "market":  "weak market structure — price below key MAs, elevated volatility, defensive rotation",
            "onchain": "on-chain stress — MVRV elevated or miner distribution detected",
        }
    elif score <= 40:
        text = {
            "macro":   "supportive macro — QE / M2 expansion, falling real yields, easing financial conditions",
            "market":  "constructive market structure — price above MA, low volatility, risk appetite intact",
            "onchain": "on-chain accumulation — MVRV compressed, miner revenue normalised",
        }
    else:
        text = {
            "macro":   "mixed macro signals — conditions neither clearly tight nor clearly easy",
            "market":  "neutral market structure — price near key levels, volatility moderate",
            "onchain": "neutral on-chain reading — MVRV and miner metrics near historical median",
        }
    return text.get(key, "")


# Human-readable display labels keyed by indicator dict key.
INDICATOR_LABELS: dict[str, str] = {
    # Macro
    "fed_balance_sheet":    "Fed Balance Sheet",
    "m2_yoy":               "M2 YoY Growth",
    "real_yield_10y":       "10Y Real Yield (TIPS)",
    "unemployment_rate":    "Unemployment Rate",
    "jobless_claims":       "Initial Jobless Claims",
    "yield_curve_10y2y":    "Yield Curve 10Y-2Y",
    "financial_conditions": "Financial Conditions (NFCI)",
    # Market
    "price_vs_200w_ma": "Price vs 200W MA",
    "volatility_180d":  "180-Day Volatility",
    "spx_gold_ratio":   "SPX / Gold Ratio",
    "btc_vs_spx":       "BTC vs SPX",
    # On-chain
    "mvrv_z_score":   "MVRV Z-Score",
    "puell_multiple": "Puell Multiple",
}


# ---------------------------------------------------------------------------
# 1. Gauge chart — current composite score
# ---------------------------------------------------------------------------

def make_gauge_chart(score: float, regime: str, asset: str) -> go.Figure:
    """Build a Plotly gauge showing the current composite risk score.

    The needle colour and filled arc both follow the regime colour palette.
    Regime boundary tick marks are drawn at 0, 25, 50, 75, 100.

    Parameters
    ----------
    score : float
        Current composite risk score in [0, 100].
    regime : str
        Current regime label, e.g. 'Neutral / Recovery'.
    asset : str
        'BTC' or 'EQUITIES' — shown in the gauge title.

    Returns
    -------
    go.Figure
        Plotly figure containing a single Indicator (gauge+number) trace.
    """
    color = _score_to_color(score)
    safe_score = round(float(score), 1) if not pd.isna(score) else 0.0

    steps = [
        dict(range=[0,   26],  color="rgba(0,200,83,0.18)"),
        dict(range=[26,  51],  color="rgba(255,214,0,0.18)"),
        dict(range=[51,  76],  color="rgba(255,145,0,0.20)"),
        dict(range=[76, 101],  color="rgba(255,23,68,0.22)"),
    ]

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=safe_score,
        number=dict(
            font=dict(size=52, color=color, family="Inter, Arial, sans-serif"),
            suffix=" / 100",
        ),
        gauge=dict(
            axis=dict(
                range=[0, 100],
                tickvals=[0, 25, 50, 75, 100],
                ticktext=["0", "25", "50", "75", "100"],
                tickfont=dict(color=MUTED, size=11),
            ),
            bar=dict(color=color, thickness=0.22),
            bgcolor=PLOT_BG,
            borderwidth=0,
            steps=steps,
            threshold=dict(
                line=dict(color=color, width=3),
                thickness=0.75,
                value=safe_score,
            ),
        ),
        title=dict(
            text=f"<b>{asset} Risk Score</b>",
            font=dict(size=15, color=TEXT_COL),
        ),
        domain=dict(x=[0, 1], y=[0.1, 1]),
    ))

    fig.update_layout(**_base_layout(
        height=300,
        margin=dict(l=20, r=20, t=60, b=10),
        annotations=[dict(
            text=f"<b>{regime}</b>" if regime else "",
            x=0.5, y=0.04,
            xanchor="center",
            font=dict(size=17, color=color),
            showarrow=False,
        )],
    ))

    return fig


# ---------------------------------------------------------------------------
# 2. Score history chart — composite score over time with regime bands
# ---------------------------------------------------------------------------

def make_score_history_chart(df: pd.DataFrame, asset: str) -> go.Figure:
    """Plot weekly composite risk score history with horizontal regime bands.

    Fills four horizontal bands (0-25, 26-50, 51-75, 76-100) with the
    regime colours at low opacity. The score line is coloured by the current
    regime. Forward-filled macro weeks are marked with yellow open circles.

    Parameters
    ----------
    df : pd.DataFrame
        Output of run_scoring(). Must have columns: 'score', 'regime'.
        Optionally 'macro_estimated'. Index is weekly DatetimeIndex.
    asset : str
        'BTC' or 'EQUITIES'. Used in the chart title.

    Returns
    -------
    go.Figure
    """
    df = df.dropna(subset=["score"])
    if df.empty:
        return go.Figure(layout=_base_layout(
            title="No data available",
            height=360,
        ))

    latest_regime = df["regime"].iloc[-1] if not df.empty else ""
    line_color = REGIME_COLORS.get(latest_regime, MUTED)

    fig = go.Figure()

    # --- Horizontal regime bands ---
    zone_defs = [
        (0,  26, "Accumulation",       "rgba(0,200,83,0.07)",    REGIME_COLORS["Accumulation"]),
        (26, 51, "Neutral / Recovery", "rgba(255,214,0,0.07)",   REGIME_COLORS["Neutral / Recovery"]),
        (51, 76, "Caution",            "rgba(255,145,0,0.09)",   REGIME_COLORS["Caution"]),
        (76, 101, "Risk-Off",          "rgba(255,23,68,0.11)",   REGIME_COLORS["Risk-Off"]),
    ]
    for lo, hi, label, fill, ann_color in zone_defs:
        fig.add_hrect(
            y0=lo, y1=hi,
            fillcolor=fill,
            line_width=0,
            layer="below",
            annotation_text=f"<i>{label}</i>",
            annotation_position="right",
            annotation=dict(
                font=dict(color=ann_color, size=10),
                x=1.0, xanchor="left",
            ),
        )

    # --- Main score line ---
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df["score"],
        mode="lines",
        name="Composite Score",
        line=dict(color=line_color, width=2),
        hovertemplate=(
            "<b>%{x|%Y-%m-%d}</b><br>"
            "Score: %{y:.1f}<extra></extra>"
        ),
    ))

    # --- Mark estimated (FRED forward-fill) weeks ---
    if "macro_estimated" in df.columns:
        est = df[df["macro_estimated"] == True]
        if not est.empty:
            fig.add_trace(go.Scatter(
                x=est.index,
                y=est["score"],
                mode="markers",
                name="Macro estimated",
                marker=dict(
                    color=REGIME_COLORS["Neutral / Recovery"],
                    size=7,
                    symbol="circle-open",
                    line=dict(width=2),
                ),
                hovertemplate=(
                    "<b>%{x|%Y-%m-%d}</b><br>"
                    "Score: %{y:.1f} (est.)<extra></extra>"
                ),
            ))

    fig.update_layout(**_base_layout(
        title=dict(
            text=f"<b>{asset} — Composite Risk Score History</b>",
            font=dict(size=14),
        ),
        yaxis=dict(
            range=[0, 100],
            tickvals=[0, 25, 50, 75, 100],
            gridcolor=GRID_COL,
            zerolinecolor=GRID_COL,
            tickfont=dict(color=MUTED),
            title=dict(text="Risk Score", font=dict(color=MUTED, size=11)),
        ),
        xaxis=dict(
            gridcolor=GRID_COL,
            tickfont=dict(color=MUTED),
            # Default view: last 3 years; user can zoom out
            range=[
                df.index.max() - pd.DateOffset(years=3),
                df.index.max() + pd.DateOffset(weeks=2),
            ],
        ),
        height=360,
        margin=dict(l=55, r=130, t=50, b=40),
        legend=dict(x=0.01, y=0.99, xanchor="left", yanchor="top"),
        showlegend=True,
        hovermode="x unified",
    ))

    return fig


# ---------------------------------------------------------------------------
# 3. Layer breakdown chart — macro / market / on-chain over time
# ---------------------------------------------------------------------------

def make_layer_breakdown_chart(df: pd.DataFrame, asset: str) -> go.Figure:
    """Plot each scoring layer's composite as separate lines over time.

    Shows how the macro, market structure, and (for BTC) on-chain layer
    composites each evolve. Useful for diagnosing which layer is driving
    regime transitions.

    Parameters
    ----------
    df : pd.DataFrame
        Output of run_scoring(). Columns: 'macro_score', 'market_score',
        and optionally 'onchain_score'. Index is weekly DatetimeIndex.
    asset : str
        'BTC' or 'EQUITIES'. Used in the chart title.

    Returns
    -------
    go.Figure
    """
    df = df.dropna(subset=["score"])
    if df.empty:
        return go.Figure(layout=_base_layout(title="No data available", height=300))

    fig = go.Figure()

    layer_defs = [
        ("macro_score",   "Macro",             LAYER_COLORS["macro"]),
        ("market_score",  "Market Structure",   LAYER_COLORS["market"]),
        ("onchain_score", "On-Chain (BTC)",     LAYER_COLORS["onchain"]),
    ]

    for col, label, color in layer_defs:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        if s.empty:
            continue
        fig.add_trace(go.Scatter(
            x=s.index,
            y=s.values,
            mode="lines",
            name=label,
            line=dict(color=color, width=1.8),
            hovertemplate=f"<b>%{{x|%Y-%m-%d}}</b><br>{label}: %{{y:.1f}}<extra></extra>",
        ))

    # Midpoint reference line
    fig.add_hline(y=50, line_dash="dot", line_color=MUTED, line_width=1, opacity=0.4)

    fig.update_layout(**_base_layout(
        title=dict(
            text=f"<b>{asset} — Layer Scores: Macro / Market / On-Chain</b>",
            font=dict(size=14),
        ),
        yaxis=dict(
            range=[0, 100],
            tickvals=[0, 25, 50, 75, 100],
            gridcolor=GRID_COL,
            zerolinecolor=GRID_COL,
            tickfont=dict(color=MUTED),
            title=dict(text="Layer Score (0-100)", font=dict(color=MUTED, size=11)),
        ),
        xaxis=dict(
            gridcolor=GRID_COL,
            tickfont=dict(color=MUTED),
            range=[
                df.index.max() - pd.DateOffset(years=3),
                df.index.max() + pd.DateOffset(weeks=2),
            ],
        ),
        height=300,
        margin=dict(l=55, r=30, t=50, b=40),
        legend=dict(x=0.01, y=0.99, xanchor="left", yanchor="top"),
        hovermode="x unified",
    ))

    return fig


# ---------------------------------------------------------------------------
# 4. Indicator bar chart — latest normalised score per indicator
# ---------------------------------------------------------------------------

def make_indicator_bars_chart(
    scores_dict: dict[str, pd.Series],
    layer_name: str,
) -> go.Figure:
    """Horizontal bar chart of the latest normalised score for each indicator.

    Each bar is coloured using the traffic-light scale (green→red). The most
    recent non-NaN weekly value is used for each indicator.

    Parameters
    ----------
    scores_dict : dict[str, pd.Series]
        Normalised 0-100 weekly score series keyed by indicator name.
        Empty dict renders an empty placeholder chart.
    layer_name : str
        Display name for this indicator group, e.g. 'Macro', 'On-Chain'.

    Returns
    -------
    go.Figure
        Horizontal bar chart. Empty placeholder if scores_dict is empty.
    """
    if not scores_dict:
        return go.Figure(layout=_base_layout(
            title=dict(
                text=f"<b>{layer_name} Indicators</b>",
                font=dict(size=13),
            ),
            height=200,
            annotations=[dict(
                text="No data",
                x=0.5, y=0.5,
                xanchor="center", yanchor="middle",
                font=dict(color=MUTED, size=13),
                showarrow=False,
            )],
        ))

    labels, values, colors = [], [], []
    for key, series in scores_dict.items():
        valid = series.dropna()
        if valid.empty:
            continue
        val = float(valid.iloc[-1])
        labels.append(INDICATOR_LABELS.get(key, key))
        values.append(round(val, 1))
        colors.append(_score_to_color(val))

    if not labels:
        return go.Figure(layout=_base_layout(height=200))

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(width=0),
        ),
        text=[f"<b>{v:.0f}</b>" for v in values],
        textposition="outside",
        textfont=dict(color=TEXT_COL, size=11),
        hovertemplate="<b>%{y}</b><br>Score: %{x:.1f}<extra></extra>",
        cliponaxis=False,
    ))

    # Midpoint reference line
    fig.add_vline(x=50, line_dash="dot", line_color=MUTED, line_width=1, opacity=0.45)

    n = len(labels)
    height = max(200, 44 * n + 70)

    fig.update_layout(**_base_layout(
        title=dict(
            text=f"<b>{layer_name} Indicators</b>",
            font=dict(size=13),
        ),
        xaxis=dict(
            range=[0, 115],
            tickvals=[0, 25, 50, 75, 100],
            gridcolor=GRID_COL,
            zerolinecolor=GRID_COL,
            tickfont=dict(color=MUTED),
        ),
        yaxis=dict(
            gridcolor="rgba(0,0,0,0)",
            zerolinecolor="rgba(0,0,0,0)",
            tickfont=dict(color=TEXT_COL, size=11),
            autorange="reversed",  # highest-risk at top
        ),
        height=height,
        margin=dict(l=10, r=55, t=50, b=30),
        showlegend=False,
        bargap=0.32,
    ))

    return fig


# ---------------------------------------------------------------------------
# 5. Action guidance panel — posture, driver, regime shift trigger
# ---------------------------------------------------------------------------

def make_action_guidance_panel(
    score: float,
    regime: str,
    asset: str,
    layer_scores: dict[str, float],
) -> html.Div:
    """Build the action guidance panel displayed below the gauge.

    Derives three actionable outputs from the composite score and layer
    breakdown, following the signal logic in Section 3 of the blueprint:

      1. Posture statement — one-line recommended action from
         ``config.REGIME_THRESHOLDS`` for the current regime.
      2. Primary driver — the layer contributing most to the score
         (highest layer_score × layer_weight), with a plain-English
         interpretation of what that score level means.
      3. Regime shift trigger — how many points the score must move to
         cross the nearest threshold, and which layer is the key variable.

    Parameters
    ----------
    score : float
        Current composite risk score in [0, 100].
    regime : str
        Current regime label, e.g. 'Neutral / Recovery'.
    asset : str
        'BTC' or 'EQUITIES'. Determines which layer weights to use.
    layer_scores : dict[str, float]
        Latest layer scores keyed by 'macro', 'market', 'onchain'.
        On-chain key is absent for EQUITIES.

    Returns
    -------
    dash.html.Div
        Styled panel ready to be placed as the ``children`` of a Dash
        container element.
    """
    safe_score = float(score) if not pd.isna(score) else 50.0

    # ------------------------------------------------------------------ #
    # 1. Posture statement                                                 #
    # ------------------------------------------------------------------ #
    posture = "—"
    for lo, hi, _label, p in config.REGIME_THRESHOLDS:
        if lo <= safe_score <= hi:
            posture = p
            break

    # ------------------------------------------------------------------ #
    # 2. Dominant layer (highest weighted contribution)                   #
    # ------------------------------------------------------------------ #
    layer_weights = (
        config.LAYER_WEIGHTS_BTC
        if asset.upper() == "BTC"
        else config.LAYER_WEIGHTS_EQUITIES
    )
    contributions = {
        k: layer_scores.get(k, 50.0) * layer_weights.get(k, 0.0)
        for k in layer_weights
        if k in layer_scores
    }

    if contributions:
        dominant_key   = max(contributions, key=lambda k: contributions[k])
        dominant_score = layer_scores[dominant_key]
        dominant_label = _LAYER_DISPLAY.get(dominant_key, dominant_key.title())
        dominant_desc  = _dominant_layer_description(dominant_key, dominant_score)
        driver_text    = f"{dominant_label} ({dominant_score:.0f}/100) — {dominant_desc}"
    else:
        driver_text = "Insufficient layer data"

    # ------------------------------------------------------------------ #
    # 3. Regime shift trigger                                              #
    # ------------------------------------------------------------------ #
    zone_list = [(lo, hi, lbl) for lo, hi, lbl, _ in config.REGIME_THRESHOLDS]
    current_idx = next(
        (i for i, (lo, hi, _) in enumerate(zone_list) if lo <= safe_score <= hi),
        1,  # fallback: Neutral
    )
    lo_curr, hi_curr, _ = zone_list[current_idx]

    # Points needed to cross into adjacent zones
    # (boundary is exclusive: score must be strictly outside [lo_curr, hi_curr])
    pts_to_better = round(safe_score - (lo_curr - 1), 1) if current_idx > 0 else None
    pts_to_worse  = round((hi_curr + 1) - safe_score, 1) if current_idx < len(zone_list) - 1 else None

    better_label = zone_list[current_idx - 1][2] if current_idx > 0 else None
    worse_label  = zone_list[current_idx + 1][2] if current_idx < len(zone_list) - 1 else None

    # Layer with the highest score is most responsible for elevated risk;
    # easing there would pull the composite down most.
    if layer_scores:
        improve_key   = max(layer_scores, key=layer_scores.get)
        improve_label = _LAYER_DISPLAY.get(improve_key, improve_key.title())
        worsen_key    = min(layer_scores, key=layer_scores.get)
        worsen_label  = _LAYER_DISPLAY.get(worsen_key, worsen_key.title())
    else:
        improve_label = worsen_label = "key layer"

    if current_idx == 0:
        # Already in best regime — describe what would cause deterioration
        shift_text = (
            f"Score must exceed {hi_curr} to shift to {worse_label}. "
            f"Monitor {worsen_label} for early deterioration "
            f"(+{pts_to_worse:.0f}pt buffer)."
        )
    elif current_idx == len(zone_list) - 1:
        # Worst regime — describe path to improvement
        shift_text = (
            f"Score must fall below {lo_curr} to improve to {better_label}. "
            f"{improve_label} easing is the key catalyst "
            f"(−{pts_to_better:.0f}pt gap)."
        )
    else:
        # Mid-regime — lead with the nearer threshold
        if pts_to_better is not None and pts_to_worse is not None:
            if pts_to_better <= pts_to_worse:
                shift_text = (
                    f"Score is {pts_to_better:.0f}pt from improving to {better_label} "
                    f"(below {lo_curr}). {improve_label} easing would be the catalyst. "
                    f"Worsens to {worse_label} if score exceeds {hi_curr} "
                    f"(+{pts_to_worse:.0f}pt away)."
                )
            else:
                shift_text = (
                    f"Score is {pts_to_worse:.0f}pt from deteriorating to {worse_label} "
                    f"(above {hi_curr}). {worsen_label} is the layer to watch. "
                    f"Improves to {better_label} if score falls below {lo_curr} "
                    f"(−{pts_to_better:.0f}pt gap)."
                )
        else:
            shift_text = "Insufficient data for regime shift analysis."

    # ------------------------------------------------------------------ #
    # Build panel HTML                                                     #
    # ------------------------------------------------------------------ #
    regime_color = REGIME_COLORS.get(regime, MUTED)

    def _field_label(text: str) -> html.Span:
        """Muted uppercase label for a guidance field."""
        return html.Span(
            text,
            style={
                "color":         MUTED,
                "fontSize":      "10px",
                "fontWeight":    "600",
                "textTransform": "uppercase",
                "letterSpacing": "0.8px",
                "display":       "block",
                "marginBottom":  "3px",
            },
        )

    def _field_value(text: str, color: str = TEXT_COL) -> html.Span:
        """Main value text for a guidance field."""
        return html.Span(
            text,
            style={
                "color":      color,
                "fontSize":   "12px",
                "lineHeight": "1.5",
                "display":    "block",
            },
        )

    def _field(label_text: str, value_text: str, value_color: str = TEXT_COL) -> html.Div:
        """One labelled guidance row."""
        return html.Div(
            style={"marginBottom": "12px"},
            children=[
                _field_label(label_text),
                _field_value(value_text, value_color),
            ],
        )

    return html.Div(
        style={
            "backgroundColor": PLOT_BG,
            "borderRadius":    "8px",
            "border":          f"1px solid {GRID_COL}",
            "padding":         "14px 16px",
        },
        children=[
            html.Div(
                "Action Guidance",
                style={
                    "color":         TEXT_COL,
                    "fontSize":      "13px",
                    "fontWeight":    "600",
                    "marginBottom":  "12px",
                    "paddingBottom": "8px",
                    "borderBottom":  f"1px solid {GRID_COL}",
                },
            ),
            _field("Posture", posture, regime_color),
            _field("Primary Driver", driver_text),
            _field("Regime Shift Trigger", shift_text),
        ],
    )
