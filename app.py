"""
DLR Dashboard – Web-based Dynamic Line Rating Monitoring System
IEEE Std 738-2012 | 2021 Dataset | Plotly Dash

Run:  python app.py
Open: http://127.0.0.1:8050
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc

from src.metrics import build_full_dataset, validation_stats, VOLTAGE_KV

# ---------------------------------------------------------------------------
# Pre-load dataset once at startup
# ---------------------------------------------------------------------------
print("Loading dataset and computing IEEE 738 ampacity…")
DF, SLR = build_full_dataset()

STATS        = validation_stats(DF)
HEATWAVE_PCT = round(DF["heatwave"].mean() * 100, 1)
DLR_GT_SLR   = round((DF["I_dlr_ieee"] > SLR).mean() * 100, 1)
FORECAST_MEAN = round(DF["I_dlr_forecast"].dropna().mean(), 0)

DATE_MIN = DF.index.min().date()
DATE_MAX = DF.index.max().date()

print(f"  SLR: {SLR:.0f} A | IEEE mean: {DF['I_dlr_ieee'].mean():.0f} A | "
      f"Forecast mean: {FORECAST_MEAN:.0f} A | Rows: {len(DF)}")

# ---------------------------------------------------------------------------
# Light-theme colour palette
# ---------------------------------------------------------------------------
TEMPLATE  = "plotly_white"
C_IEEE     = "#1d4ed8"   # blue       – IEEE 738 DLR
C_SENSOR   = "#059669"   # green      – DLR sensor
C_FORECAST = "#7c3aed"   # purple     – 24-hr forecast
C_SLR      = "#b45309"   # amber      – SLR limit line
C_LOAD     = "#ea580c"   # orange     – load current
C_HEATWAVE = "#dc2626"   # red        – heatwave events
C_TREND    = "#374151"   # dark grey  – trendlines / reference lines

PLOT_BG  = "#ffffff"
PAPER_BG = "rgba(0,0,0,0)"
GRID_CLR = "#e5e7eb"
FONT_CLR = "#1e2a3a"

# Seasonal colours (4 quarters) – saturated, readable on white
SEASON_CLR = {
    "Jan-Mar": "#1d4ed8", "Apr-Jun": "#059669",
    "Jul-Sep": "#d97706", "Oct-Dec": "#dc2626",
    # also handle en-dash variants from pandas cut
    "Jan–Mar": "#1d4ed8", "Apr–Jun": "#059669",
    "Jul–Sep": "#d97706", "Oct–Dec": "#dc2626",
}


def _base_layout(**kwargs):
    """Shared Plotly layout for light theme."""
    return dict(
        template=TEMPLATE,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(family="Inter, sans-serif", color=FONT_CLR, size=12),
        xaxis=dict(gridcolor=GRID_CLR, showgrid=True, linecolor="#d1d5db",
                   zerolinecolor="#d1d5db"),
        yaxis=dict(gridcolor=GRID_CLR, showgrid=True, linecolor="#d1d5db",
                   zerolinecolor="#d1d5db"),
        legend=dict(
            bgcolor="rgba(255,255,255,0.9)", bordercolor="#d1d5db",
            borderwidth=1, font=dict(size=11, color=FONT_CLR),
        ),
        margin=dict(l=58, r=20, t=50, b=52),
        hoverlabel=dict(bgcolor="white", bordercolor="#d1d5db",
                        font=dict(size=12, color=FONT_CLR)),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Filter helper
# ---------------------------------------------------------------------------
def _filter(start_date, end_date, heatwave_only):
    df = DF.copy()
    if start_date:
        df = df[df.index >= pd.Timestamp(start_date)]
    if end_date:
        df = df[df.index <= pd.Timestamp(end_date) + pd.Timedelta(days=1)]
    if heatwave_only:
        df = df[df["heatwave"]]
    return df


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------

def fig_ampacity_vs_sensor(df):
    """Tab 1 – Ampacity: IEEE 738 vs DLR Sensor vs 24-hr Forecast."""
    fig = go.Figure()

    valid_s  = df.dropna(subset=["I_dlr_sensor"])
    valid_f  = df.dropna(subset=["I_dlr_forecast"])

    fig.add_trace(go.Scatter(
        x=df.index, y=df["I_dlr_ieee"],
        name="DLR (IEEE 738)", mode="lines",
        line=dict(color=C_IEEE, width=1.8),
        hovertemplate="%{x|%b %d %H:%M}<br>IEEE 738: <b>%{y:.0f} A</b><extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=valid_s.index, y=valid_s["I_dlr_sensor"],
        name="DLR Sensor", mode="lines",
        line=dict(color=C_SENSOR, width=1.8),
        hovertemplate="%{x|%b %d %H:%M}<br>Sensor: <b>%{y:.0f} A</b><extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=valid_f.index, y=valid_f["I_dlr_forecast"],
        name="DLR Forecast (24 hr)", mode="lines",
        line=dict(color=C_FORECAST, width=1.6, dash="dot"),
        hovertemplate="%{x|%b %d %H:%M}<br>Forecast: <b>%{y:.0f} A</b><extra></extra>",
    ))
    fig.add_hline(y=SLR, line_dash="dash", line_color=C_SLR, line_width=1.5,
                  annotation_text=f"SLR = {SLR:.0f} A",
                  annotation_font_color=C_SLR, annotation_font_size=11)
    fig.update_layout(
        **_base_layout(title="Ampacity Comparison: IEEE 738  |  DLR Sensor  |  24-hr Forecast (2021)"),
        yaxis_title="Ampacity (A)", xaxis_title="Date",
    )
    return fig


def fig_ampacity_margin(df):
    """Tab 2 – Available Ampacity Margin: SLR vs DLR IEEE."""
    valid = df.dropna(subset=["I_load", "margin_slr", "margin_dlr"])
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=valid.index, y=valid["margin_slr"],
        name="SLR Margin (SLR − Load)", mode="lines",
        line=dict(color=C_SLR, width=1.6),
        fill="tozeroy", fillcolor="rgba(180,83,9,0.08)",
        hovertemplate="%{x|%b %d %H:%M}<br>SLR margin: <b>%{y:.0f} A</b><extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=valid.index, y=valid["margin_dlr"],
        name="DLR Margin (IEEE − Load)", mode="lines",
        line=dict(color=C_IEEE, width=1.6),
        fill="tozeroy", fillcolor="rgba(29,78,216,0.07)",
        hovertemplate="%{x|%b %d %H:%M}<br>DLR margin: <b>%{y:.0f} A</b><extra></extra>",
    ))
    fig.add_hline(y=0, line_color=C_HEATWAVE, line_dash="dot", line_width=1.5,
                  annotation_text="Zero margin (overload risk)",
                  annotation_font_color=C_HEATWAVE, annotation_font_size=11)
    fig.update_layout(
        **_base_layout(title="Available Ampacity Margin: SLR vs DLR (IEEE 738) — 2021"),
        yaxis_title="Margin (A)", xaxis_title="Date",
    )
    return fig


def fig_ndc(df):
    """Tab 3 – Network Delivery Capability (MW): SLR vs DLR IEEE."""
    valid = df.dropna(subset=["ndc_load"])
    ndc_slr = df["ndc_slr_const"].iloc[0]
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df.index, y=df["ndc_dlr_ieee"],
        name="DLR IEEE Capacity", mode="lines",
        line=dict(color=C_IEEE, width=1.6),
        fill="tozeroy", fillcolor="rgba(29,78,216,0.06)",
        hovertemplate="%{x|%b %d %H:%M}<br>DLR NDC: <b>%{y:.1f} MW</b><extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=valid.index, y=valid["ndc_load"],
        name="Actual Load (NDC)", mode="lines",
        line=dict(color=C_LOAD, width=1.5),
        hovertemplate="%{x|%b %d %H:%M}<br>Load NDC: <b>%{y:.1f} MW</b><extra></extra>",
    ))
    fig.add_hline(y=ndc_slr, line_dash="dash", line_color=C_SLR, line_width=1.5,
                  annotation_text=f"SLR NDC = {ndc_slr:.0f} MW",
                  annotation_font_color=C_SLR, annotation_font_size=11)
    fig.update_layout(
        **_base_layout(title="Network Delivery Capability (NDC): SLR vs DLR IEEE — 2021"),
        yaxis_title="NDC (MW)", xaxis_title="Date",
    )
    return fig


def _scatter_season(df, x_col, y_col, title, xlab, ylab):
    """Seasonal scatter with OLS trendline."""
    valid = df.dropna(subset=[x_col, y_col])
    fig   = go.Figure()

    for season, grp in valid.groupby("season", observed=True):
        label = str(season).replace("–", "-")
        fig.add_trace(go.Scatter(
            x=grp[x_col], y=grp[y_col],
            name=label, mode="markers",
            marker=dict(size=4, color=SEASON_CLR.get(label, "#888"), opacity=0.6),
            hovertemplate=f"{xlab}: %{{x:.2f}}<br>{ylab}: %{{y:.1f}}<extra>{label}</extra>",
        ))

    if len(valid) > 10:
        m, b = np.polyfit(valid[x_col], valid[y_col], 1)
        xr   = np.linspace(valid[x_col].min(), valid[x_col].max(), 100)
        fig.add_trace(go.Scatter(
            x=xr, y=m * xr + b,
            name=f"OLS Trend (slope={m:.2f})", mode="lines",
            line=dict(color=C_TREND, width=2, dash="dash"),
        ))
    fig.update_layout(**_base_layout(title=title),
                      xaxis_title=xlab, yaxis_title=ylab)
    return fig


def fig_wind_speed_ampacity(df):
    return _scatter_season(df, "Vw", "I_dlr_ieee",
                           "Relationship: Wind Speed vs Ampacity (IEEE 738)",
                           "Wind Speed (m/s)", "Ampacity (A)")


def fig_wind_speed_conductor_temp(df):
    return _scatter_season(df.dropna(subset=["Tc_sensor"]), "Vw", "Tc_sensor",
                           "Relationship: Wind Speed vs Conductor Temperature",
                           "Wind Speed (m/s)", "Conductor Temperature (°C)")


def _polar_scatter(df, r_col, title, r_label):
    """Polar scatter: wind direction vs radial variable."""
    valid = df.dropna(subset=[r_col, "wind_dir"])
    fig   = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=valid[r_col], theta=valid["wind_dir"],
        mode="markers",
        marker=dict(
            size=4,
            color=valid[r_col],
            colorscale="RdYlBu_r",
            showscale=True,
            colorbar=dict(title=r_label, tickfont=dict(color=FONT_CLR, size=10)),
            opacity=0.70,
        ),
        hovertemplate=f"Direction: %{{theta:.0f}}°<br>{r_label}: %{{r:.0f}}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor=PAPER_BG,
        font=dict(family="Inter, sans-serif", color=FONT_CLR, size=12),
        polar=dict(
            bgcolor="#f8fafc",
            angularaxis=dict(
                tickcolor=FONT_CLR, gridcolor=GRID_CLR,
                direction="clockwise", rotation=90,
                tickmode="array",
                tickvals=[0, 45, 90, 135, 180, 225, 270, 315],
                ticktext=["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
                linecolor="#d1d5db",
            ),
            radialaxis=dict(
                tickcolor=FONT_CLR, gridcolor=GRID_CLR,
                tickfont=dict(size=10), linecolor="#d1d5db",
            ),
        ),
        title=dict(text=title, font=dict(color=FONT_CLR, size=14)),
        margin=dict(l=60, r=60, t=65, b=60),
        legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor="#d1d5db"),
    )
    return fig


def fig_wind_dir_ampacity(df):
    return _polar_scatter(df, "I_dlr_ieee",
                          "Relationship: Wind Direction vs Ampacity", "Ampacity (A)")


def fig_wind_dir_conductor_temp(df):
    return _polar_scatter(df.dropna(subset=["Tc_sensor"]), "Tc_sensor",
                          "Relationship: Wind Direction vs Conductor Temperature",
                          "Conductor Temp (°C)")


def fig_ambient_temp_ampacity(df):
    """Tab 8 – Ambient Temperature vs Ampacity."""
    valid  = df.dropna(subset=["I_dlr_ieee"])
    normal = valid[~valid["heatwave"]]
    heat   = valid[valid["heatwave"]]
    fig    = go.Figure()

    fig.add_trace(go.Scatter(
        x=normal["Ta"], y=normal["I_dlr_ieee"],
        name="Normal (Ta < 33°C)", mode="markers",
        marker=dict(size=4, color=C_IEEE, opacity=0.45),
    ))
    if len(heat) > 0:
        fig.add_trace(go.Scatter(
            x=heat["Ta"], y=heat["I_dlr_ieee"],
            name="Heatwave (Ta ≥ 33°C)", mode="markers",
            marker=dict(size=6, color=C_HEATWAVE, opacity=0.85, symbol="diamond"),
        ))
    m, b = np.polyfit(valid["Ta"], valid["I_dlr_ieee"], 1)
    xr   = np.linspace(valid["Ta"].min(), valid["Ta"].max(), 100)
    fig.add_trace(go.Scatter(
        x=xr, y=m * xr + b,
        name=f"OLS Trend (slope={m:.0f})", mode="lines",
        line=dict(color=C_TREND, width=2, dash="dash"),
    ))
    fig.add_vline(x=33, line_color=C_HEATWAVE, line_dash="dot", line_width=1.5,
                  annotation_text="Heatwave ≥ 33°C",
                  annotation_font_color=C_HEATWAVE, annotation_font_size=11)
    fig.update_layout(
        **_base_layout(title="Relationship: Ambient Temperature vs Ampacity"),
        xaxis_title="Ambient Temperature (°C)", yaxis_title="Ampacity (A)",
    )
    return fig


def fig_ambient_temp_conductor_temp(df):
    """Tab 9 – Ambient Temperature vs Conductor Temperature."""
    valid  = df.dropna(subset=["Tc_sensor"])
    normal = valid[~valid["heatwave"]]
    heat   = valid[valid["heatwave"]]
    fig    = go.Figure()

    fig.add_trace(go.Scatter(
        x=normal["Ta"], y=normal["Tc_sensor"],
        name="Normal (Ta < 33°C)", mode="markers",
        marker=dict(size=4, color=C_IEEE, opacity=0.45),
    ))
    if len(heat) > 0:
        fig.add_trace(go.Scatter(
            x=heat["Ta"], y=heat["Tc_sensor"],
            name="Heatwave (Ta ≥ 33°C)", mode="markers",
            marker=dict(size=6, color=C_HEATWAVE, opacity=0.85, symbol="diamond"),
        ))
    t_range = [valid["Ta"].min(), max(valid["Ta"].max(), valid["Tc_sensor"].max())]
    fig.add_trace(go.Scatter(
        x=t_range, y=t_range,
        name="Ta = Tc (reference)", mode="lines",
        line=dict(color="#9ca3af", width=1.2, dash="dot"),
    ))
    m, b = np.polyfit(valid["Ta"], valid["Tc_sensor"], 1)
    xr   = np.linspace(valid["Ta"].min(), valid["Ta"].max(), 100)
    fig.add_trace(go.Scatter(
        x=xr, y=m * xr + b,
        name=f"OLS Trend (slope={m:.2f})", mode="lines",
        line=dict(color=C_TREND, width=2, dash="dash"),
    ))
    fig.add_vline(x=33, line_color=C_HEATWAVE, line_dash="dot", line_width=1.5,
                  annotation_text="Heatwave ≥ 33°C",
                  annotation_font_color=C_HEATWAVE, annotation_font_size=11)
    fig.update_layout(
        **_base_layout(title="Relationship: Ambient Temperature vs Conductor Temperature"),
        xaxis_title="Ambient Temperature (°C)",
        yaxis_title="Conductor Temperature (°C)",
    )
    return fig


def fig_annual_load_vs_slr(df):
    """Tab 10 – Annual Load Current Profile vs SLR (2021)."""
    valid = df.dropna(subset=["I_load"])
    fig   = go.Figure()

    # DLR IEEE as upper envelope
    fig.add_trace(go.Scatter(
        x=df.index, y=df["I_dlr_ieee"],
        name="DLR Capacity (IEEE)", mode="lines",
        line=dict(color=C_IEEE, width=1.2, dash="dot"),
        opacity=0.6,
        hovertemplate="%{x|%b %d %H:%M}<br>DLR IEEE: <b>%{y:.0f} A</b><extra></extra>",
    ))
    # SLR reference
    fig.add_hline(y=SLR, line_dash="dash", line_color=C_SLR, line_width=2,
                  annotation_text=f"SLR = {SLR:.0f} A",
                  annotation_font_color=C_SLR, annotation_font_size=11)
    # Actual load (filled)
    fig.add_trace(go.Scatter(
        x=valid.index, y=valid["I_load"],
        name="Measured Load Current", mode="lines",
        line=dict(color=C_LOAD, width=1.5),
        fill="tozeroy", fillcolor="rgba(234,88,12,0.08)",
        hovertemplate="%{x|%b %d %H:%M}<br>Load: <b>%{y:.0f} A</b><extra></extra>",
    ))
    # Overload markers
    overload = valid[valid["I_load"] > SLR]
    if len(overload) > 0:
        fig.add_trace(go.Scatter(
            x=overload.index, y=overload["I_load"],
            name=f"Load > SLR ({len(overload)} hrs)", mode="markers",
            marker=dict(size=5, color=C_HEATWAVE, symbol="circle"),
        ))
    fig.update_layout(
        **_base_layout(title="Annual Load Current Profile vs SLR — 2021"),
        yaxis_title="Current (A)", xaxis_title="Date",
    )
    return fig


def fig_forecast_analysis(df):
    """Tab 12 – DLR 24-hr Forecast Analysis."""
    valid = df.dropna(subset=["I_dlr_forecast", "I_dlr_sensor"])

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Forecast vs Sensor Time-Series",
            "Forecast vs Sensor Scatter",
            "Forecast Error Over Time",
            "Monthly Mean: Forecast vs IEEE vs Sensor",
        ],
        horizontal_spacing=0.1, vertical_spacing=0.16,
    )

    # ── Top-left: time-series ──
    vf = df.dropna(subset=["I_dlr_forecast"])
    vs = df.dropna(subset=["I_dlr_sensor"])
    fig.add_trace(go.Scatter(
        x=vf.index, y=vf["I_dlr_forecast"],
        name="Forecast", mode="lines",
        line=dict(color=C_FORECAST, width=1.4, dash="dot"),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=vs.index, y=vs["I_dlr_sensor"],
        name="Sensor", mode="lines",
        line=dict(color=C_SENSOR, width=1.4),
    ), row=1, col=1)
    fig.add_hline(y=SLR, line_dash="dash", line_color=C_SLR,
                  line_width=1, row=1, col=1)

    # ── Top-right: scatter forecast vs sensor ──
    fig.add_trace(go.Scatter(
        x=valid["I_dlr_sensor"], y=valid["I_dlr_forecast"],
        mode="markers",
        marker=dict(
            size=4, color=valid["Ta"],
            colorscale="RdYlBu_r", opacity=0.55,
            showscale=True,
            colorbar=dict(title="Ta (°C)", x=1.01,
                          tickfont=dict(color=FONT_CLR, size=9)),
        ),
        name="Forecast vs Sensor",
        hovertemplate="Sensor: %{x:.0f} A<br>Forecast: %{y:.0f} A<extra></extra>",
        showlegend=False,
    ), row=1, col=2)
    lim = [min(valid["I_dlr_sensor"].min(), valid["I_dlr_forecast"].min()),
           max(valid["I_dlr_sensor"].max(), valid["I_dlr_forecast"].max())]
    fig.add_trace(go.Scatter(
        x=lim, y=lim, mode="lines",
        line=dict(color="#6b7280", width=1.5, dash="dot"),
        showlegend=False,
    ), row=1, col=2)

    # ── Bottom-left: forecast error over time ──
    err = valid["I_dlr_forecast"] - valid["I_dlr_sensor"]
    fig.add_trace(go.Scatter(
        x=valid.index, y=err, mode="lines",
        line=dict(color=C_FORECAST, width=1),
        name="Forecast Error", showlegend=False,
    ), row=2, col=1)
    bias_f = float(err.mean())
    fig.add_hline(y=0, line_color="#9ca3af", line_dash="dot", row=2, col=1)
    fig.add_hline(y=bias_f, line_color=C_HEATWAVE, line_dash="dash",
                  annotation_text=f"Bias = {bias_f:.0f} A",
                  annotation_font_color=C_HEATWAVE, row=2, col=1)

    # ── Bottom-right: monthly means (3-way) ──
    monthly = df[["I_dlr_ieee", "I_dlr_sensor", "I_dlr_forecast"]].resample("ME").mean()
    for col, color, label in [
        ("I_dlr_ieee",      C_IEEE,     "IEEE 738"),
        ("I_dlr_sensor",    C_SENSOR,   "Sensor"),
        ("I_dlr_forecast",  C_FORECAST, "Forecast"),
    ]:
        m = monthly[col].dropna()
        fig.add_trace(go.Scatter(
            x=m.index, y=m,
            mode="lines+markers", name=label,
            line=dict(color=color, width=2),
            marker=dict(size=6),
            showlegend=False,
        ), row=2, col=2)

    fig.update_layout(
        template=TEMPLATE, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
        font=dict(family="Inter, sans-serif", color=FONT_CLR, size=11),
        title=dict(text="DLR 24-Hour Forecast Analysis — 2021",
                   font=dict(color=FONT_CLR, size=14)),
        height=680,
        margin=dict(l=58, r=20, t=70, b=52),
        legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor="#d1d5db",
                    borderwidth=1, font_color=FONT_CLR, orientation="h",
                    x=0, y=-0.08),
    )
    for r in [1, 2]:
        for c in [1, 2]:
            fig.update_xaxes(gridcolor=GRID_CLR, linecolor="#d1d5db", row=r, col=c)
            fig.update_yaxes(gridcolor=GRID_CLR, linecolor="#d1d5db", row=r, col=c)
    return fig


def fig_validation(df):
    """Tab 11 – Validation: IEEE 738 vs DLR Sensor."""
    valid = df.dropna(subset=["I_dlr_ieee", "I_dlr_sensor"])
    stats = validation_stats(df)

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "IEEE 738 vs Sensor (Scatter, coloured by Ta)",
            "Residuals Over Time  (IEEE − Sensor)",
            "Residual Histogram",
            "Monthly Mean: IEEE 738 vs Sensor",
        ],
        horizontal_spacing=0.1, vertical_spacing=0.16,
    )

    # Top-left: scatter coloured by Ta
    fig.add_trace(go.Scatter(
        x=valid["I_dlr_sensor"], y=valid["I_dlr_ieee"],
        mode="markers",
        marker=dict(
            size=4, color=valid["Ta"], colorscale="RdYlBu_r",
            showscale=True,
            colorbar=dict(title="Ta (°C)", x=0.44,
                          tickfont=dict(color=FONT_CLR, size=9)),
            opacity=0.55,
        ),
        name="IEEE vs Sensor",
        hovertemplate="Sensor: %{x:.0f} A<br>IEEE: %{y:.0f} A<extra></extra>",
    ), row=1, col=1)
    lim = [min(valid["I_dlr_sensor"].min(), valid["I_dlr_ieee"].min()),
           max(valid["I_dlr_sensor"].max(), valid["I_dlr_ieee"].max())]
    fig.add_trace(go.Scatter(
        x=lim, y=lim, mode="lines",
        line=dict(color="#6b7280", width=1.5, dash="dot"),
        showlegend=False,
    ), row=1, col=1)

    # Top-right: residuals
    res = valid["I_dlr_ieee"] - valid["I_dlr_sensor"]
    fig.add_trace(go.Scatter(
        x=valid.index, y=res, mode="lines",
        line=dict(color=C_IEEE, width=1), name="Residual",
    ), row=1, col=2)
    fig.add_hline(y=0, line_color="#9ca3af", line_dash="dot", row=1, col=2)
    if stats.get("Bias") is not None:
        fig.add_hline(y=stats["Bias"], line_color=C_HEATWAVE, line_dash="dash",
                      annotation_text=f"Bias={stats['Bias']:.0f} A",
                      annotation_font_color=C_HEATWAVE, row=1, col=2)

    # Bottom-left: histogram
    fig.add_trace(go.Histogram(
        x=res, nbinsx=60,
        marker_color=C_IEEE, opacity=0.70,
        name="Residual Distribution",
    ), row=2, col=1)

    # Bottom-right: monthly means
    monthly = valid[["I_dlr_ieee", "I_dlr_sensor"]].resample("ME").mean().dropna()
    fig.add_trace(go.Scatter(
        x=monthly.index, y=monthly["I_dlr_sensor"],
        mode="lines+markers", name="Sensor (monthly)",
        line=dict(color=C_SENSOR, width=2), marker=dict(size=6),
    ), row=2, col=2)
    fig.add_trace(go.Scatter(
        x=monthly.index, y=monthly["I_dlr_ieee"],
        mode="lines+markers", name="IEEE 738 (monthly)",
        line=dict(color=C_IEEE, width=2), marker=dict(size=6),
    ), row=2, col=2)

    fig.update_layout(
        template=TEMPLATE, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
        font=dict(family="Inter, sans-serif", color=FONT_CLR, size=11),
        title=dict(text="Validation: IEEE 738 Model vs DLR Sensor",
                   font=dict(color=FONT_CLR, size=14)),
        height=680,
        margin=dict(l=58, r=20, t=70, b=52),
        showlegend=False,
    )
    for r in [1, 2]:
        for c in [1, 2]:
            fig.update_xaxes(gridcolor=GRID_CLR, linecolor="#d1d5db", row=r, col=c)
            fig.update_yaxes(gridcolor=GRID_CLR, linecolor="#d1d5db", row=r, col=c)
    return fig


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap",
    ],
    title="DLR Dashboard | IEEE 738",
    suppress_callback_exceptions=True,
)
server = app.server


def _kpi_card(label, value, unit="", sub="", color="#1d4ed8"):
    return html.Div([
        html.Div(label, className="kpi-label"),
        html.Div([
            html.Span(value, className="kpi-value", style={"color": color}),
            html.Span(unit, className="kpi-unit"),
        ]),
        html.Div(sub, className="kpi-sub"),
    ], className="kpi-card")


def _graph_tab(tab_id, num, label, graph_id, height="520px"):
    return dcc.Tab(
        label=f"{num}  {label}", value=tab_id,
        className="tab", selected_className="tab--selected",
        children=[
            html.Div(
                dcc.Graph(
                    id=graph_id,
                    config={
                        "displayModeBar": True,
                        "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                        "toImageButtonOptions": {
                            "format": "png", "width": 1400, "height": 700,
                        },
                    },
                    style={"height": height},
                ),
                className="graph-card",
            )
        ],
    )


# Compute forecast stats for KPI display
_fcst_valid = DF.dropna(subset=["I_dlr_forecast", "I_dlr_sensor"])
_fcst_rmse = float(np.sqrt(np.mean((_fcst_valid["I_dlr_forecast"] -
                                     _fcst_valid["I_dlr_sensor"]) ** 2)))
_fcst_bias = float((_fcst_valid["I_dlr_forecast"] -
                    _fcst_valid["I_dlr_sensor"]).mean())


app.layout = html.Div([

    # ── Navbar ──────────────────────────────────────────────────────────────
    html.Div([
        html.Span("⚡", className="nav-icon"),
        html.Div([
            html.H1("Dynamic Line Rating Dashboard"),
            html.P(
                "IEEE Std 738-2012  ·  2021 Weather Dataset  ·  "
                "Ampacity Monitoring & Forecast",
                className="nav-sub",
            ),
        ]),
    ], className="dlr-navbar"),

    # ── Main content ─────────────────────────────────────────────────────────
    html.Div([

        # ── KPI Cards ────────────────────────────────────────────────────────
        dbc.Row([
            dbc.Col(_kpi_card(
                "SLR (Static Rating)", f"{SLR:.0f}", " A",
                "IEEE 738 worst-case conditions", C_SLR), md=3),
            dbc.Col(_kpi_card(
                "Avg DLR (IEEE 738)", f"{DF['I_dlr_ieee'].mean():.0f}", " A",
                "Mean dynamic ampacity — 2021"), md=3),
            dbc.Col(_kpi_card(
                "Avg DLR Forecast (24 hr)", f"{FORECAST_MEAN:.0f}", " A",
                f"Forecast RMSE vs sensor: {_fcst_rmse:.0f} A", C_FORECAST), md=3),
            dbc.Col(_kpi_card(
                "Heatwave Hours", f"{HEATWAVE_PCT}", "%",
                "Hours with ambient temp ≥ 33 °C", C_HEATWAVE), md=3),
        ], className="mb-3 g-3"),

        # ── Filter Bar ────────────────────────────────────────────────────────
        html.Div([
            html.Span("Filters", className="filter-label me-2"),
            dcc.DatePickerRange(
                id="date-filter",
                min_date_allowed=str(DATE_MIN),
                max_date_allowed=str(DATE_MAX),
                start_date=str(DATE_MIN),
                end_date=str(DATE_MAX),
                display_format="DD MMM YYYY",
                style={"fontSize": "13px"},
            ),
            dbc.Checklist(
                id="heatwave-toggle",
                options=[{"label": "  Show heatwave periods only (Ta ≥ 33°C)", "value": "hw"}],
                value=[],
                switch=True,
                className="ms-4",
                style={"display": "inline-flex", "alignItems": "center"},
            ),
        ], className="filter-bar"),

        # ── Tabs ──────────────────────────────────────────────────────────────
        dcc.Tabs(
            id="main-tabs", value="tab-01",
            className="custom-tabs",
            children=[
                _graph_tab("tab-01", "01", "Ampacity: IEEE vs Sensor vs Forecast", "graph-01"),
                _graph_tab("tab-02", "02", "Ampacity Margins",                     "graph-02"),
                _graph_tab("tab-03", "03", "NDC Comparison",                       "graph-03"),
                _graph_tab("tab-04", "04", "Wind Speed vs Ampacity",               "graph-04"),
                _graph_tab("tab-05", "05", "Wind Speed vs Cond. Temp",             "graph-05"),
                _graph_tab("tab-06", "06", "Wind Dir vs Ampacity",                 "graph-06"),
                _graph_tab("tab-07", "07", "Wind Dir vs Cond. Temp",               "graph-07"),
                _graph_tab("tab-08", "08", "Ambient Temp vs Ampacity",             "graph-08"),
                _graph_tab("tab-09", "09", "Ambient Temp vs Cond. Temp",           "graph-09"),
                _graph_tab("tab-10", "10", "Annual Load vs SLR",                   "graph-10"),

                # Tab 11 – Validation (with extra KPI row)
                dcc.Tab(
                    label="11  Validation", value="tab-11",
                    className="tab", selected_className="tab--selected",
                    children=[html.Div([
                        dbc.Row([
                            dbc.Col(_kpi_card(
                                "RMSE (IEEE vs Sensor)",
                                f"{STATS['RMSE']:.0f}" if STATS['RMSE'] else "N/A", " A",
                                "Root mean squared error"), md=3),
                            dbc.Col(_kpi_card(
                                "MAE (IEEE vs Sensor)",
                                f"{STATS['MAE']:.0f}" if STATS['MAE'] else "N/A", " A",
                                "Mean absolute error"), md=3),
                            dbc.Col(_kpi_card(
                                "R² (IEEE vs Sensor)",
                                f"{STATS['R2']:.3f}" if STATS['R2'] else "N/A", "",
                                "Coefficient of determination",
                                C_SENSOR if STATS.get('R2', -1) and STATS['R2'] > 0 else C_HEATWAVE), md=3),
                            dbc.Col(_kpi_card(
                                "Bias (IEEE − Sensor)",
                                f"{STATS['Bias']:.0f}" if STATS.get('Bias') else "N/A", " A",
                                "Systematic offset",
                                C_HEATWAVE if STATS.get('Bias', 0) and STATS['Bias'] < 0 else C_IEEE), md=3),
                        ], className="mb-3 g-3"),
                        html.Div(
                            dcc.Graph(id="graph-11", config={"displayModeBar": True},
                                      style={"height": "680px"}),
                            className="graph-card",
                        ),
                    ])],
                ),

                # Tab 12 – DLR Forecast Analysis (with extra KPI row)
                dcc.Tab(
                    label="12  DLR Forecast", value="tab-12",
                    className="tab", selected_className="tab--selected",
                    children=[html.Div([
                        dbc.Row([
                            dbc.Col(_kpi_card(
                                "Forecast Mean (24 hr)", f"{FORECAST_MEAN:.0f}", " A",
                                "Average forecast ampacity — 2021", C_FORECAST), md=3),
                            dbc.Col(_kpi_card(
                                "Forecast RMSE vs Sensor", f"{_fcst_rmse:.0f}", " A",
                                "Root mean squared error"), md=3),
                            dbc.Col(_kpi_card(
                                "Forecast Bias vs Sensor", f"{_fcst_bias:.0f}", " A",
                                "Positive = over-forecast",
                                C_HEATWAVE if _fcst_bias < 0 else C_SENSOR), md=3),
                            dbc.Col(_kpi_card(
                                "Forecast Coverage", f"{DF['I_dlr_forecast'].notna().mean()*100:.1f}", "%",
                                "% of 2021 hours with forecast data"), md=3),
                        ], className="mb-3 g-3"),
                        html.Div(
                            dcc.Graph(id="graph-12", config={"displayModeBar": True},
                                      style={"height": "680px"}),
                            className="graph-card",
                        ),
                    ])],
                ),
            ],
        ),

    ], style={"padding": "20px 28px"}),

], style={"minHeight": "100vh", "backgroundColor": "#f0f4f8"})


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
def _inputs():
    return [
        Input("date-filter", "start_date"),
        Input("date-filter", "end_date"),
        Input("heatwave-toggle", "value"),
    ]


@app.callback(Output("graph-01", "figure"), _inputs())
def cb_01(s, e, hw): return fig_ampacity_vs_sensor(_filter(s, e, hw))

@app.callback(Output("graph-02", "figure"), _inputs())
def cb_02(s, e, hw): return fig_ampacity_margin(_filter(s, e, hw))

@app.callback(Output("graph-03", "figure"), _inputs())
def cb_03(s, e, hw): return fig_ndc(_filter(s, e, hw))

@app.callback(Output("graph-04", "figure"), _inputs())
def cb_04(s, e, hw): return fig_wind_speed_ampacity(_filter(s, e, hw))

@app.callback(Output("graph-05", "figure"), _inputs())
def cb_05(s, e, hw): return fig_wind_speed_conductor_temp(_filter(s, e, hw))

@app.callback(Output("graph-06", "figure"), _inputs())
def cb_06(s, e, hw): return fig_wind_dir_ampacity(_filter(s, e, hw))

@app.callback(Output("graph-07", "figure"), _inputs())
def cb_07(s, e, hw): return fig_wind_dir_conductor_temp(_filter(s, e, hw))

@app.callback(Output("graph-08", "figure"), _inputs())
def cb_08(s, e, hw): return fig_ambient_temp_ampacity(_filter(s, e, hw))

@app.callback(Output("graph-09", "figure"), _inputs())
def cb_09(s, e, hw): return fig_ambient_temp_conductor_temp(_filter(s, e, hw))

@app.callback(Output("graph-10", "figure"), _inputs())
def cb_10(s, e, hw): return fig_annual_load_vs_slr(_filter(s, e, hw))

@app.callback(Output("graph-11", "figure"), _inputs())
def cb_11(s, e, hw): return fig_validation(_filter(s, e, hw))

@app.callback(Output("graph-12", "figure"), _inputs())
def cb_12(s, e, hw): return fig_forecast_analysis(_filter(s, e, hw))


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)
