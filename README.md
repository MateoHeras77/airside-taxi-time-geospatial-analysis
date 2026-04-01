# Geospatial Analysis of Airside Taxi Times at YYZ

Spatial analysis of aircraft taxi routes and durations at Toronto Pearson International Airport (YYZ) using simulated position data and airport layout geometries. Built with GeoPandas, Folium, Plotly, and XGBoost.

## Objective

Map and quantify taxi time patterns across YYZ's airside to identify inefficiencies, predict taxi durations, and support ground movement optimization.

## Project Structure

```
airside-taxi-time-geospatial-analysis/
├── src/                          # Python source modules
│   ├── __init__.py
│   ├── data_generation.py        # Synthetic data generation (airport layout + trajectories)
│   ├── etl.py                    # ETL pipeline (load, validate, summarize)
│   ├── features.py               # Feature engineering
│   ├── models.py                 # ML models & hotspot detection
│   ├── visualization.py          # Folium maps & Plotly charts
│   ├── pipeline.py               # End-to-end pipeline orchestration
│   └── utils.py                  # Utility functions & constants
├── notebooks/                    # Jupyter notebooks (analysis & storytelling)
│   ├── 01_data_exploration.ipynb       # Data quality & EDA
│   ├── 02_spatial_analysis.ipynb       # GeoPandas & Folium mapping
│   └── 03_modeling_and_insights.ipynb  # ML, SHAP, simulation, recommendations
├── data/
│   ├── raw/                      # Generated raw data (parquet)
│   └── processed/                # Cleaned & enriched data
├── outputs/
│   ├── maps/                     # Interactive Folium HTML maps
│   └── figures/                  # Static figures
├── pyproject.toml                # Project configuration & dependencies
├── idea.md                       # Original project idea
└── README.md
```

## Data

All data is **synthetically generated** to simulate realistic YYZ operations:

- **Aircraft position traces** — GPS-like trajectories with variable speeds, turns, and hold points
- **Airport layout** — Simplified geometries of runways, taxiways, terminals, and gates
- **Runway configurations** — South flow, north flow, and east flow scenarios

## Quick Start

```bash
# Install dependencies
uv sync

# Generate data and run the full pipeline
uv run python -m src.pipeline

# Launch Jupyter for interactive analysis
uv run jupyter lab
```

## Key Outputs

| Output | Description |
|--------|-------------|
| `outputs/maps/yyz_airport_layout.html` | Interactive airport layout map |
| `outputs/maps/yyz_taxi_routes.html` | Taxi routes color-coded by duration |
| `outputs/maps/yyz_delay_heatmap.html` | Congestion density heatmap |
| `outputs/maps/yyz_hotspots.html` | Delay hotspot locations |

## Analysis Highlights

- **Taxi time prediction** using Linear Regression, Random Forest, Gradient Boosting, and XGBoost
- **SHAP analysis** for interpretable feature importance
- **Spatial hotspot detection** using grid-based congestion scoring
- **Monte Carlo simulation** for fuel savings and CO2 reduction estimation
- **Configuration-dependent analysis** of taxi patterns by runway flow direction

## Tech Stack

- **GeoPandas** — spatial operations, joins, and buffer analysis
- **Folium** — interactive maps with heatmaps and route visualization
- **Plotly** — high-quality interactive charts
- **XGBoost / scikit-learn** — predictive modeling
- **SHAP** — model interpretability
- **Shapely** — geometric primitives

## License

MIT
