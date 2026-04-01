"""Visualization module: Folium interactive maps and Plotly charts."""

from typing import Any

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from folium.plugins import HeatMap
from plotly.subplots import make_subplots

from src.utils import OUTPUTS_MAPS, YYZ_CENTER_LAT, YYZ_CENTER_LON


# ---------------------------------------------------------------------------
# Folium Maps
# ---------------------------------------------------------------------------


def create_airport_basemap(
    layout: dict[str, gpd.GeoDataFrame],
    zoom_start: int = 14,
) -> folium.Map:
    """Create a Folium basemap with YYZ airport layout."""
    m = folium.Map(
        location=[YYZ_CENTER_LAT, YYZ_CENTER_LON],
        zoom_start=zoom_start,
        tiles="CartoDB positron",
    )

    # Runways
    for _, row in layout["runways"].iterrows():
        coords = [(c[1], c[0]) for c in row.geometry.exterior.coords]
        folium.Polygon(
            locations=coords,
            color="#333333",
            fill=True,
            fill_color="#555555",
            fill_opacity=0.7,
            popup=f"Runway {row['runway_id']} ({row['length_m']:.0f}m)",
        ).add_to(m)

    # Taxiways
    for _, row in layout["taxiways"].iterrows():
        coords = [(c[1], c[0]) for c in row.geometry.coords]
        folium.PolyLine(
            locations=coords,
            color="#FFD700",
            weight=2,
            opacity=0.6,
            popup=f"Taxiway {row['taxiway_id']} ({row['length_m']:.0f}m)",
        ).add_to(m)

    # Terminals
    for _, row in layout["terminals"].iterrows():
        coords = [(c[1], c[0]) for c in row.geometry.exterior.coords]
        folium.Polygon(
            locations=coords,
            color="#2196F3",
            fill=True,
            fill_color="#64B5F6",
            fill_opacity=0.5,
            popup=row["terminal"],
        ).add_to(m)

    # Gates
    for _, row in layout["gates"].iterrows():
        folium.CircleMarker(
            location=[row.geometry.y, row.geometry.x],
            radius=3,
            color="#E91E63",
            fill=True,
            fill_opacity=0.8,
            popup=f"Gate {row['gate_id']}",
        ).add_to(m)

    return m


def add_taxi_routes_to_map(
    m: folium.Map,
    trajectories: pd.DataFrame,
    summaries: pd.DataFrame,
    n_flights: int = 50,
    color_by: str = "total_taxi_time_min",
) -> folium.Map:
    """Add taxi route traces to the map, color-coded by a summary metric."""
    # Select a sample of flights
    flight_ids = summaries.nsmallest(n_flights // 2, color_by)["flight_id"].tolist()
    flight_ids += summaries.nlargest(n_flights // 2, color_by)["flight_id"].tolist()

    merged = trajectories[trajectories["flight_id"].isin(flight_ids)]

    vmin = summaries[color_by].quantile(0.1)
    vmax = summaries[color_by].quantile(0.9)

    for fid in flight_ids:
        fdata = merged[merged["flight_id"] == fid].sort_values("elapsed_s")
        if len(fdata) < 2:
            continue

        coords = list(zip(fdata["latitude"], fdata["longitude"]))
        taxi_time = summaries.loc[summaries["flight_id"] == fid, color_by].iloc[0]

        # Color gradient: green (fast) → yellow → red (slow)
        norm = np.clip((taxi_time - vmin) / max(vmax - vmin, 0.01), 0, 1)
        r = int(255 * norm)
        g = int(255 * (1 - norm))
        color = f"#{r:02x}{g:02x}00"

        info = summaries[summaries["flight_id"] == fid].iloc[0]
        popup_text = (
            f"<b>{fid}</b><br>"
            f"Op: {info['operation']}<br>"
            f"Runway: {info['runway']}<br>"
            f"Gate: {info['gate']}<br>"
            f"Config: {info['runway_config']}<br>"
            f"Taxi time: {info['total_taxi_time_min']:.1f} min<br>"
            f"Distance: {info['total_distance_m']:.0f} m"
        )

        folium.PolyLine(
            locations=coords,
            color=color,
            weight=2,
            opacity=0.7,
            popup=folium.Popup(popup_text, max_width=250),
        ).add_to(m)

    return m


def create_heatmap(
    trajectories: pd.DataFrame,
    layout: dict[str, gpd.GeoDataFrame],
) -> folium.Map:
    """Create a heatmap of taxi trajectory density and delay locations."""
    m = create_airport_basemap(layout)

    # All points where aircraft were stopped or very slow
    slow_points = trajectories[trajectories["speed_knots"] < 3]
    heat_data = slow_points[["latitude", "longitude"]].values.tolist()

    HeatMap(
        heat_data,
        radius=15,
        blur=10,
        max_zoom=16,
        gradient={0.2: "blue", 0.4: "lime", 0.6: "yellow", 0.8: "orange", 1.0: "red"},
    ).add_to(m)

    return m


def create_hotspot_map(
    hotspots: pd.DataFrame,
    layout: dict[str, gpd.GeoDataFrame],
    top_n: int = 20,
) -> folium.Map:
    """Create a map highlighting the top delay hotspots."""
    m = create_airport_basemap(layout)

    top = hotspots.head(top_n)
    max_score = top["hotspot_score"].max()

    for _, row in top.iterrows():
        norm = row["hotspot_score"] / max_score
        radius = 5 + norm * 25
        folium.CircleMarker(
            location=[row["grid_lat"], row["grid_lon"]],
            radius=radius,
            color="red",
            fill=True,
            fill_color="red",
            fill_opacity=0.3 + norm * 0.5,
            popup=(
                f"Hotspot Score: {row['hotspot_score']:.1f}<br>"
                f"Flights: {row['n_unique_flights']}<br>"
                f"Mean Speed: {row['mean_speed']:.1f} kts<br>"
                f"% Stopped: {row['pct_stopped']:.1f}%<br>"
                f"Holds: {row['n_holds']}"
            ),
        ).add_to(m)

    return m


def save_map(m: folium.Map, filename: str) -> str:
    """Save a Folium map to the outputs/maps directory."""
    path = OUTPUTS_MAPS / filename
    m.save(str(path))
    return str(path)


# ---------------------------------------------------------------------------
# Plotly Charts
# ---------------------------------------------------------------------------


def plot_taxi_time_distribution(
    summaries: pd.DataFrame,
) -> go.Figure:
    """Plotly histogram of taxi times by operation type."""
    fig = px.histogram(
        summaries,
        x="total_taxi_time_min",
        color="operation",
        nbins=40,
        barmode="overlay",
        opacity=0.7,
        color_discrete_map={"arrival": "#2196F3", "departure": "#FF5722"},
        labels={"total_taxi_time_min": "Taxi Time (min)", "operation": "Operation"},
        title="Distribution of Taxi Times by Operation Type — YYZ",
    )
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, sans-serif", size=13),
        xaxis_title="Taxi Time (minutes)",
        yaxis_title="Number of Flights",
        legend=dict(yanchor="top", y=0.95, xanchor="right", x=0.95),
    )
    return fig


def plot_taxi_time_by_config(summaries: pd.DataFrame) -> go.Figure:
    """Box plot of taxi times by runway configuration."""
    fig = px.box(
        summaries,
        x="runway_config",
        y="total_taxi_time_min",
        color="operation",
        color_discrete_map={"arrival": "#2196F3", "departure": "#FF5722"},
        labels={
            "total_taxi_time_min": "Taxi Time (min)",
            "runway_config": "Runway Configuration",
            "operation": "Operation",
        },
        title="Taxi Time Variability by Runway Configuration — YYZ",
    )
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, sans-serif", size=13),
    )
    return fig


def plot_taxi_time_by_runway(summaries: pd.DataFrame) -> go.Figure:
    """Box plot of taxi times by runway."""
    fig = px.box(
        summaries,
        x="runway",
        y="total_taxi_time_min",
        color="operation",
        color_discrete_map={"arrival": "#2196F3", "departure": "#FF5722"},
        labels={
            "total_taxi_time_min": "Taxi Time (min)",
            "runway": "Runway",
            "operation": "Operation",
        },
        title="Taxi Time by Runway — YYZ",
    )
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, sans-serif", size=13),
    )
    return fig


def plot_distance_vs_time(summaries: pd.DataFrame) -> go.Figure:
    """Scatter plot of taxi distance vs. taxi time."""
    fig = px.scatter(
        summaries,
        x="total_distance_m",
        y="total_taxi_time_min",
        color="runway_config",
        symbol="operation",
        opacity=0.6,
        labels={
            "total_distance_m": "Taxi Distance (m)",
            "total_taxi_time_min": "Taxi Time (min)",
            "runway_config": "Configuration",
            "operation": "Operation",
        },
        title="Taxi Distance vs. Taxi Time — YYZ",
    )
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, sans-serif", size=13),
    )
    return fig


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Horizontal bar chart of feature importance."""
    top = importance_df.head(top_n).sort_values("importance")
    fig = px.bar(
        top,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Viridis",
        labels={"importance": "Importance", "feature": "Feature"},
        title=f"Top {top_n} Feature Importances — Taxi Time Prediction",
    )
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, sans-serif", size=13),
        showlegend=False,
        coloraxis_showscale=False,
    )
    return fig


def plot_model_comparison(eval_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing model performance metrics."""
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["MAE (min)", "RMSE (min)", "R²"],
    )

    colors = px.colors.qualitative.Set2[:len(eval_df)]

    for i, metric in enumerate(["mae_min", "rmse_min", "r2"]):
        fig.add_trace(
            go.Bar(
                x=eval_df["model"],
                y=eval_df[metric],
                marker_color=colors,
                showlegend=False,
            ),
            row=1, col=i + 1,
        )

    fig.update_layout(
        template="plotly_white",
        title="Model Performance Comparison — Taxi Time Prediction",
        font=dict(family="Inter, sans-serif", size=13),
        height=400,
    )
    return fig


def plot_hold_analysis(summaries: pd.DataFrame) -> go.Figure:
    """Analyze hold time patterns."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Holds per Flight by Config", "Hold Time Ratio by Operation"],
    )

    for i, config in enumerate(summaries["runway_config"].unique()):
        subset = summaries[summaries["runway_config"] == config]
        fig.add_trace(
            go.Box(y=subset["n_holds"], name=config, showlegend=True),
            row=1, col=1,
        )

    for op in ["arrival", "departure"]:
        subset = summaries[summaries["operation"] == op]
        fig.add_trace(
            go.Histogram(
                x=subset["total_hold_time_s"],
                name=op,
                opacity=0.7,
                showlegend=True,
            ),
            row=1, col=2,
        )

    fig.update_layout(
        template="plotly_white",
        title="Hold Time Analysis — YYZ",
        font=dict(family="Inter, sans-serif", size=13),
        height=400,
    )
    return fig


def plot_terminal_comparison(summaries: pd.DataFrame) -> go.Figure:
    """Compare taxi times between Terminal 1 and Terminal 3."""
    fig = px.violin(
        summaries,
        x="terminal",
        y="total_taxi_time_min",
        color="operation",
        box=True,
        points="outliers",
        color_discrete_map={"arrival": "#2196F3", "departure": "#FF5722"},
        labels={
            "total_taxi_time_min": "Taxi Time (min)",
            "terminal": "Terminal",
            "operation": "Operation",
        },
        title="Taxi Time Distribution by Terminal — YYZ",
    )
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, sans-serif", size=13),
    )
    return fig
