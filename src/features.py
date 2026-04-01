"""Feature engineering for taxi time analysis and modeling."""

import numpy as np
import pandas as pd

from src.utils import haversine_distance


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-of-day and traffic density features to flight summaries."""
    # We need to recover the start time from trajectories or approximate
    # For now we use the gate/runway info and config
    df = df.copy()

    # Encode categorical features
    df["is_arrival"] = (df["operation"] == "arrival").astype(int)
    df["is_terminal_1"] = (df["terminal"] == "Terminal 1").astype(int)

    # Runway config one-hot
    config_dummies = pd.get_dummies(df["runway_config"], prefix="config")
    df = pd.concat([df, config_dummies], axis=1)

    # Runway one-hot
    runway_dummies = pd.get_dummies(df["runway"], prefix="rwy")
    df = pd.concat([df, runway_dummies], axis=1)

    return df


def add_distance_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add distance-based features."""
    df = df.copy()

    # Straight-line distance from start to end
    df["straight_line_dist_m"] = [
        haversine_distance(row["start_lat"], row["start_lon"],
                           row["end_lat"], row["end_lon"])
        for _, row in df.iterrows()
    ]

    # Route efficiency ratio (actual distance / straight-line distance)
    df["route_efficiency"] = np.where(
        df["straight_line_dist_m"] > 0,
        df["total_distance_m"] / df["straight_line_dist_m"],
        1.0,
    )

    # Taxi speed efficiency (distance / time)
    df["effective_speed_mps"] = np.where(
        df["total_taxi_time_s"] > 0,
        df["total_distance_m"] / df["total_taxi_time_s"],
        0.0,
    )

    # Hold time ratio
    df["hold_time_ratio"] = np.where(
        df["total_taxi_time_s"] > 0,
        df["total_hold_time_s"] / df["total_taxi_time_s"],
        0.0,
    )

    return df


def build_feature_matrix(summaries: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build the feature matrix and target variable for modeling.

    Target: total_taxi_time_min
    Features: operation type, terminal, runway config, runway, distance metrics,
              hold metrics, speed metrics.
    """
    df = add_temporal_features(summaries)
    df = add_distance_features(df)

    # Define feature columns
    feature_cols = [
        "is_arrival", "is_terminal_1",
        "total_distance_m", "straight_line_dist_m", "route_efficiency",
        "n_holds", "total_hold_time_s", "hold_time_ratio",
        "mean_speed_knots", "max_speed_knots",
        "n_position_reports",
    ]

    # Add one-hot columns
    config_cols = [c for c in df.columns if c.startswith("config_")]
    runway_cols = [c for c in df.columns if c.startswith("rwy_")]
    feature_cols.extend(config_cols)
    feature_cols.extend(runway_cols)

    X = df[feature_cols].copy()
    y = df["total_taxi_time_min"].copy()

    # Fill any remaining NaNs
    X = X.fillna(0)

    return X, y
