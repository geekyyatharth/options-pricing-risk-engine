"""
app.py
======
Phase 3 -- Options Risk Dashboard
Institutional-grade Dash application for portfolio Greeks visualisation.

Layout
------
  [Sidebar: Strategy Controls]   [Main: 4-panel Greeks Chart]
                                 [Bottom: Payoff + Scenario Table]

Reactive callbacks
------------------
  strategy / spot / sigma / expiry -> recompute all Greeks + payoff
  greek selector radio            -> highlight selected Greek in main chart

Run
---
  python app.py
  Open http://127.0.0.1:8050
"""

import numpy as np
import dash
from dash import dcc, html, Input, Output, State, callback_context
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash_bootstrap_components as dbc

from portfolio_engine import (
    BSMPortfolio, build_iron_condor, build_straddle, build_strangle
)

# ---------------------------------------------------------------------------
# App init
# ---------------------------------------------------------------------------
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="Options Risk Dashboard",
    suppress_callback_exceptions=True,
)
server = app.server   # expose for gunicorn if needed

# ---------------------------------------------------------------------------
# Colour palette  (institutional dark theme)
# ---------------------------------------------------------------------------
BG_DARK   = "#0f1117"
BG_CARD   = "#1a1d27"
BG_PANEL  = "#12151f"
ACCENT    = "#00d4ff"
GREEN     = "#00e676"
RED       = "#ff1744"
YELLOW    = "#ffea00"
ORANGE    = "#ff6d00"
GREY      = "#546e7a"
TEXT      = "#e0e0e0"
TEXT_DIM  = "#78909c"

GREEK_COLORS = {
    "delta":  ACCENT,
    "gamma":  GREEN,
    "vega":   YELLOW,
    "theta":  RED,
    "vanna":  ORANGE,
    "charm":  "#ce93d8",
}

STRATEGY_OPTIONS = [
    {"label": "Iron Condor",  "value": "iron_condor"},
    {"label": "Straddle",     "value": "straddle"},
    {"label": "Strangle",     "value": "strangle"},
]

DEFAULT_SPOT = 24000

# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

def card(children, **kwargs):
    return html.Div(
        children,
        style={
            "background": BG_CARD,
            "borderRadius": "8px",
            "padding": "16px",
            "border": f"1px solid {GREY}22",
            **kwargs.get("style", {}),
        },
        **{k: v for k, v in kwargs.items() if k != "style"},
    )


def label(text):
    return html.P(
        text,
        style={"color": TEXT_DIM, "fontSize": "11px",
               "letterSpacing": "0.08em", "marginBottom": "4px",
               "textTransform": "uppercase"},
    )


def stat_box(title, value_id, color=ACCENT):
    return html.Div([
        html.P(title, style={"color": TEXT_DIM, "fontSize": "11px",
                              "margin": "0", "textTransform": "uppercase"}),
        html.H4(id=value_id, style={"color": color, "margin": "2px 0 0 0",
                                     "fontFamily": "monospace"}),
    ], style={"textAlign": "center", "padding": "8px 0"})


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

sidebar = html.Div([
    html.H5("RISK ENGINE", style={"color": ACCENT, "letterSpacing": "0.12em",
                                   "fontWeight": "700", "marginBottom": "4px"}),
    html.P("NIFTY 50 Options", style={"color": TEXT_DIM, "fontSize": "12px",
                                       "marginBottom": "20px"}),
    html.Hr(style={"borderColor": "rgba(84,110,122,0.27)"}),

    label("Strategy"),
    dcc.Dropdown(
        id="dd-strategy",
        options=STRATEGY_OPTIONS,
        value="iron_condor",
        clearable=False,
        style={"background": BG_PANEL, "color": TEXT,
               "border": f"1px solid {GREY}55"},
    ),

    html.Br(),
    label("Spot Price  (₹)"),
    dcc.Slider(
        id="sl-spot",
        min=20000, max=28000, step=100,
        value=DEFAULT_SPOT,
        marks={v: {"label": str(v), "style": {"color": TEXT_DIM, "fontSize": "10px"}}
               for v in range(20000, 28001, 2000)},
        tooltip={"placement": "bottom", "always_visible": True},
    ),

    html.Br(),
    label("ATM Vol  (%)"),
    dcc.Slider(
        id="sl-sigma",
        min=5, max=50, step=1,
        value=16,
        marks={v: {"label": f"{v}%", "style": {"color": TEXT_DIM, "fontSize": "10px"}}
               for v in [5, 15, 25, 35, 50]},
        tooltip={"placement": "bottom", "always_visible": True},
    ),

    html.Br(),
    label("Days to Expiry"),
    dcc.Slider(
        id="sl-dte",
        min=1, max=90, step=1,
        value=30,
        marks={v: {"label": str(v), "style": {"color": TEXT_DIM, "fontSize": "10px"}}
               for v in [1, 15, 30, 60, 90]},
        tooltip={"placement": "bottom", "always_visible": True},
    ),

    html.Br(),
    html.Hr(style={"borderColor": "rgba(84,110,122,0.27)"}),
    label("Greek to Highlight"),
    dcc.RadioItems(
        id="ri-greek",
        options=[{"label": f"  {g.title()}", "value": g}
                 for g in ["delta", "gamma", "vega", "theta", "vanna", "charm"]],
        value="delta",
        labelStyle={"display": "block", "color": TEXT,
                    "fontSize": "13px", "marginBottom": "4px"},
    ),

    html.Br(),
    html.Hr(style={"borderColor": "rgba(84,110,122,0.27)"}),
    label("Portfolio @ Spot"),
    html.Div(id="div-stats"),

], style={
    "width": "240px",
    "minWidth": "240px",
    "background": BG_CARD,
    "padding": "20px",
    "height": "100vh",
    "overflowY": "auto",
    "borderRight": f"1px solid {GREY}33",
})

# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------

main_panel = html.Div([
    # Greeks chart
    html.Div([
        dcc.Graph(id="fig-greeks",
                  style={"height": "420px"},
                  config={"displayModeBar": False}),
    ]),
    # Payoff + scenario row
    html.Div([
        html.Div([
            dcc.Graph(id="fig-payoff",
                      style={"height": "320px"},
                      config={"displayModeBar": False}),
        ], style={"flex": "1"}),
        html.Div([
            dcc.Graph(id="fig-scenario",
                      style={"height": "320px"},
                      config={"displayModeBar": False}),
        ], style={"flex": "1"}),
    ], style={"display": "flex", "gap": "12px"}),

], style={"flex": "1", "padding": "12px", "overflowY": "auto"})

# ---------------------------------------------------------------------------
# Full layout
# ---------------------------------------------------------------------------

app.layout = html.Div([
    sidebar,
    main_panel,
], style={
    "display": "flex",
    "background": BG_DARK,
    "color": TEXT,
    "fontFamily": "'Inter', 'Segoe UI', sans-serif",
    "minHeight": "100vh",
})

# ---------------------------------------------------------------------------
# Helper: build leg list from controls
# ---------------------------------------------------------------------------

def _build_legs(strategy, spot, sigma_pct, dte):
    T     = dte / 365.0
    sigma = sigma_pct / 100.0
    if strategy == "iron_condor":
        return build_iron_condor(spot, T=T, sigma_atm=sigma)
    elif strategy == "straddle":
        return build_straddle(spot, T=T, sigma=sigma)
    else:
        return build_strangle(spot, T=T, sigma_atm=sigma)


def _chart_style():
    return {
        "paper_bgcolor": BG_CARD,
        "plot_bgcolor":  BG_PANEL,
        "font":          {"color": TEXT, "size": 11},
        "xaxis":         {"gridcolor": "rgba(84,110,122,0.2)", "zeroline": False},
        "yaxis":         {"gridcolor": "rgba(84,110,122,0.2)", "zeroline": True,
                          "zerolinecolor": "rgba(84,110,122,0.53)"},
        "margin":        {"l": 50, "r": 20, "t": 36, "b": 40},
        "legend":        {"bgcolor": "rgba(0,0,0,0)",
                          "font": {"size": 10}},
    }


# ---------------------------------------------------------------------------
# Callback: Greeks chart (2x3 subplots)
# ---------------------------------------------------------------------------

@app.callback(
    Output("fig-greeks", "figure"),
    Input("dd-strategy", "value"),
    Input("sl-spot",     "value"),
    Input("sl-sigma",    "value"),
    Input("sl-dte",      "value"),
    Input("ri-greek",    "value"),
)
def update_greeks(strategy, spot, sigma_pct, dte, highlight_greek):
    legs  = _build_legs(strategy, spot, sigma_pct, dte)
    port  = BSMPortfolio(legs)
    grid  = np.linspace(spot * 0.80, spot * 1.20, 600)
    data  = port.compute(grid)

    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=["Delta", "Gamma", "Vega", "Theta", "Vanna", "Charm"],
        vertical_spacing=0.14,
        horizontal_spacing=0.08,
    )

    greek_positions = [
        ("delta", 1, 1), ("gamma", 1, 2), ("vega",  1, 3),
        ("theta", 2, 1), ("vanna", 2, 2), ("charm", 2, 3),
    ]

    for greek, row, col in greek_positions:
        color   = GREEK_COLORS[greek]
        opacity = 1.0 if greek == highlight_greek else 0.35
        width   = 2.2 if greek == highlight_greek else 1.2

        fig.add_trace(
            go.Scatter(
                x=grid, y=data[greek],
                mode="lines",
                name=greek.title(),
                line={"color": color, "width": width},
                opacity=opacity,
                showlegend=False,
            ),
            row=row, col=col,
        )
        # Vertical line at current spot
        y_vals = data[greek]
        y_pad  = (float(y_vals.max()) - float(y_vals.min())) * 0.15 or 1.0
        fig.add_trace(go.Scatter(
            x=[spot, spot],
            y=[float(y_vals.min()) - y_pad, float(y_vals.max()) + y_pad],
            mode="lines", line=dict(color=GREY, dash="dot", width=1),
            showlegend=False, hoverinfo="skip",
        ), row=row, col=col)
        fig.add_trace(go.Scatter(
            x=[float(grid[0]), float(grid[-1])], y=[0, 0],
            mode="lines", line=dict(color="rgba(84,110,122,0.4)", width=0.8),
            showlegend=False, hoverinfo="skip",
        ), row=row, col=col)

    fig.update_layout(
        title={
            "text": f"{strategy.replace('_', ' ').title()} — Greeks vs Spot",
            "font": {"size": 14, "color": ACCENT},
        },
        **_chart_style(),
        height=400,
    )
    return fig


# ---------------------------------------------------------------------------
# Callback: Payoff diagram (current value + expiry)
# ---------------------------------------------------------------------------

@app.callback(
    Output("fig-payoff", "figure"),
    Input("dd-strategy", "value"),
    Input("sl-spot",     "value"),
    Input("sl-sigma",    "value"),
    Input("sl-dte",      "value"),
)
def update_payoff(strategy, spot, sigma_pct, dte):
    legs  = _build_legs(strategy, spot, sigma_pct, dte)
    port  = BSMPortfolio(legs)
    grid  = np.linspace(spot * 0.80, spot * 1.20, 600)

    current_pnl = port.compute(grid)["price"]
    expiry_pnl  = port.pnl_at_expiry(grid)
    net_prem    = port.net_premium(spot)
    # Shift P&L by net premium so chart shows profit/loss from today
    current_pnl_adj = current_pnl - net_prem

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=grid, y=current_pnl_adj,
        name="Current P&L",
        mode="lines",
        line={"color": ACCENT, "width": 2},
        fill="tozeroy",
        fillcolor="rgba(0,212,255,0.09)",
    ))
    fig.add_trace(go.Scatter(
        x=grid, y=expiry_pnl + net_prem,
        name="At Expiry",
        mode="lines",
        line={"color": YELLOW, "width": 1.5, "dash": "dash"},
    ))
    all_y = list(current_pnl_adj) + list(expiry_pnl + net_prem)
    fig.add_trace(go.Scatter(
        x=[spot, spot], y=[float(min(all_y)), float(max(all_y))],
        mode="lines", line=dict(color=GREEN, dash="dot", width=1.5),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=[float(grid[0]), float(grid[-1])], y=[0, 0],
        mode="lines", line=dict(color="rgba(84,110,122,0.4)", width=0.8),
        showlegend=False, hoverinfo="skip",
    ))

    fig.update_layout(
        title={"text": "P&L Profile", "font": {"size": 13, "color": ACCENT}},
        xaxis_title="Spot (INR)",
        yaxis_title="P&L (INR)",
        **_chart_style(),
        height=300,
    )
    return fig


# ---------------------------------------------------------------------------
# Callback: Scenario table (Delta + Gamma at ±5% spot moves)
# ---------------------------------------------------------------------------

@app.callback(
    Output("fig-scenario", "figure"),
    Input("dd-strategy", "value"),
    Input("sl-spot",     "value"),
    Input("sl-sigma",    "value"),
    Input("sl-dte",      "value"),
)
def update_scenario(strategy, spot, sigma_pct, dte):
    legs  = _build_legs(strategy, spot, sigma_pct, dte)
    port  = BSMPortfolio(legs)

    shocks_pct = [-10, -7, -5, -3, -1, 0, +1, +3, +5, +7, +10]
    spots      = np.array([spot * (1 + s/100) for s in shocks_pct])
    data       = port.compute(spots)

    colors_delta = [RED if d < 0 else GREEN for d in data["delta"]]
    colors_gamma = [RED if g < 0 else GREEN for g in data["gamma"]]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Delta Ladder", "Gamma Ladder"],
        horizontal_spacing=0.12,
    )

    shock_labels = [f"{s:+d}%" for s in shocks_pct]

    fig.add_trace(
        go.Bar(
            x=data["delta"], y=shock_labels,
            orientation="h",
            name="Delta",
            marker_color=colors_delta,
            showlegend=False,
        ), row=1, col=1
    )
    fig.add_trace(
        go.Bar(
            x=data["gamma"], y=shock_labels,
            orientation="h",
            name="Gamma",
            marker_color=colors_gamma,
            showlegend=False,
        ), row=1, col=2
    )

    fig.update_layout(
        title={"text": "Scenario Analysis — Spot Shocks", "font": {"size": 13, "color": ACCENT}},
        **_chart_style(),
        height=300,
    )
    return fig


# ---------------------------------------------------------------------------
# Callback: Sidebar stats at current spot
# ---------------------------------------------------------------------------

@app.callback(
    Output("div-stats", "children"),
    Input("dd-strategy", "value"),
    Input("sl-spot",     "value"),
    Input("sl-sigma",    "value"),
    Input("sl-dte",      "value"),
)
def update_stats(strategy, spot, sigma_pct, dte):
    legs = _build_legs(strategy, spot, sigma_pct, dte)
    port = BSMPortfolio(legs)
    g    = port.compute(np.array([float(spot)]))
    prem = port.net_premium(spot)

    def fmt(v, decimals=4):
        return f"{float(v[0]):+.{decimals}f}"

    rows = [
        ("Net Prem",  f"₹{prem:+.0f}",       ACCENT),
        ("Delta",     fmt(g["delta"]),          GREEK_COLORS["delta"]),
        ("Gamma",     fmt(g["gamma"], 6),       GREEK_COLORS["gamma"]),
        ("Vega",      fmt(g["vega"],  2),       GREEK_COLORS["vega"]),
        ("Theta/day", fmt(g["theta"], 2),       GREEK_COLORS["theta"]),
        ("Vanna",     fmt(g["vanna"], 4),       GREEK_COLORS["vanna"]),
        ("Charm/day", fmt(g["charm"], 6),       GREEK_COLORS["charm"]),
    ]

    return [
        html.Div([
            html.Span(name, style={"color": TEXT_DIM, "fontSize": "11px",
                                    "display": "inline-block", "width": "75px"}),
            html.Span(val,  style={"color": color, "fontFamily": "monospace",
                                    "fontSize": "12px", "fontWeight": "600"}),
        ], style={"marginBottom": "5px"})
        for name, val, color in rows
    ]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n  Options Risk Dashboard — starting on http://127.0.0.1:8050\n")
    app.run(debug=True, port=8050)
