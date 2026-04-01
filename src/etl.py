"""ETL module: load, validate, and clean taxi trajectory and airport layout data."""

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from src.utils import DATA_PROCESSED, DATA_RAW, ensure_directories, haversine_distance


def load_trajectories() -> pd.DataFrame:
    """Load taxi trajectory data from parquet."""
    df = pd.read_parquet(DATA_RAW / "taxi_trajectories.parquet")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def load_airport_layout() -> dict[str, gpd.GeoDataFrame]:
    """Load all airport layout GeoDataFrames."""
    layout = {}
    for name in ["runways", "taxiways", "terminals", "gates"]:
        layout[name] = gpd.read_parquet(DATA_RAW / f"yyz_{name}.parquet")
    return layout


def validate_trajectories(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean trajectory data.

    - Remove records with null coordinates
    - Ensure timestamps are monotonically increasing per flight
    - Clip speed values to [0, 30] knots
    """
    initial_count = len(df)

    # Drop nulls in critical columns
    df = df.dropna(subset=["latitude", "longitude", "timestamp"])

    # Clip speed
    df["speed_knots"] = df["speed_knots"].clip(lower=0, upper=30)

    # Sort and deduplicate
    df = (
        df.sort_values(["flight_id", "elapsed_s"])
        .drop_duplicates(subset=["flight_id", "elapsed_s"])
        .reset_index(drop=True)
    )

    dropped = initial_count - len(df)
    if dropped > 0:
        print(f"Validation: dropped {dropped} records ({dropped/initial_count:.1%})")

    return df


def trajectories_to_geodataframe(df: pd.DataFrame) -> gpd.GeoDataFrame:
    """Convert trajectory DataFrame to GeoDataFrame with Point geometry."""
    geometry = [Point(lon, lat) for lon, lat in zip(df["longitude"], df["latitude"])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    return gdf


def compute_flight_summaries(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate trajectory points into per-flight summaries.

    Returns a DataFrame with one row per flight containing:
        flight_id, operation, runway, gate, terminal, runway_config,
        total_taxi_time_s, total_taxi_time_min, mean_speed_knots,
        max_speed_knots, n_holds, total_hold_time_s, start_lat, start_lon,
        end_lat, end_lon, total_distance_m
    """

    records = []
    for flight_id, group in df.groupby("flight_id"):
        meta = group.iloc[0]
        total_time = group["elapsed_s"].max() - group["elapsed_s"].min()
        holds = group[group["segment"] == "hold"]
        n_holds = len(holds)

        # Estimate hold time: sum of gaps where speed is 0
        hold_time = 0.0
        elapsed = group["elapsed_s"].values
        speed = group["speed_knots"].values
        for i in range(1, len(elapsed)):
            if speed[i] == 0:
                hold_time += elapsed[i] - elapsed[i - 1]

        # Distance (sum of Haversine segments)
        lats = group["latitude"].values
        lons = group["longitude"].values
        total_dist = sum(
            haversine_distance(lats[i], lons[i], lats[i + 1], lons[i + 1])
            for i in range(len(lats) - 1)
        )

        records.append({
            "flight_id": flight_id,
            "operation": meta["operation"],
            "runway": meta["runway"],
            "gate": meta["gate"],
            "terminal": meta["terminal"],
            "runway_config": meta["runway_config"],
            "total_taxi_time_s": round(total_time, 1),
            "total_taxi_time_min": round(total_time / 60, 2),
            "mean_speed_knots": round(group["speed_knots"].mean(), 2),
            "max_speed_knots": round(group["speed_knots"].max(), 2),
            "n_holds": n_holds,
            "total_hold_time_s": round(hold_time, 1),
            "start_lat": lats[0],
            "start_lon": lons[0],
            "end_lat": lats[-1],
            "end_lon": lons[-1],
            "total_distance_m": round(total_dist, 1),
            "n_position_reports": len(group),
        })

    return pd.DataFrame(records)


def run_etl() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, gpd.GeoDataFrame]]:
    """Execute the full ETL pipeline.

    Returns (trajectories_df, flight_summaries_df, airport_layout_dict).
    """
    ensure_directories()

    # Load
    trajectories = load_trajectories()
    layout = load_airport_layout()

    # Validate
    trajectories = validate_trajectories(trajectories)

    # Compute summaries
    summaries = compute_flight_summaries(trajectories)

    # Save processed data
    trajectories.to_parquet(DATA_PROCESSED / "trajectories_clean.parquet", index=False)
    summaries.to_parquet(DATA_PROCESSED / "flight_summaries.parquet", index=False)

    return trajectories, summaries, layout
