"""Utility functions for the airside taxi time analysis project."""

from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS_MAPS = PROJECT_ROOT / "outputs" / "maps"
OUTPUTS_FIGURES = PROJECT_ROOT / "outputs" / "figures"

RANDOM_SEED = 42

# YYZ geographic reference (approximate centroid)
YYZ_CENTER_LAT = 43.6777
YYZ_CENTER_LON = -79.6248

# Typical taxi speeds (knots converted to degrees/second for simulation)
TAXI_SPEED_KNOTS_NORMAL = 15.0
TAXI_SPEED_KNOTS_SLOW = 5.0
TAXI_SPEED_KNOTS_FAST = 25.0

# Conversion factor: 1 knot ≈ 0.000004997 degrees/second at YYZ latitude
KNOTS_TO_DEG_PER_SEC = 0.000004997


def ensure_directories() -> None:
    """Create all required output directories if they do not exist."""
    for d in [DATA_RAW, DATA_PROCESSED, OUTPUTS_MAPS, OUTPUTS_FIGURES]:
        d.mkdir(parents=True, exist_ok=True)


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute the Haversine distance in meters between two geographic points."""
    R = 6_371_000  # Earth radius in meters
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return float(R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))


def meters_to_nm(meters: float) -> float:
    """Convert meters to nautical miles."""
    return meters / 1852.0


def knots_to_mps(knots: float) -> float:
    """Convert knots to meters per second."""
    return knots * 0.514444
