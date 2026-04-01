"""Synthetic data generation for YYZ airport layout and aircraft taxi trajectories.

Generates:
    - Airport layout geometries (runways, taxiways, terminals, aprons)
    - Aircraft taxi trajectories with realistic speeds, holds, and route variation
    - Runway configuration scenarios (north flow, south flow)
"""

import datetime
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, Polygon

from src.utils import (
    DATA_RAW,
    RANDOM_SEED,
    YYZ_CENTER_LAT,
    YYZ_CENTER_LON,
    ensure_directories,
    haversine_distance,
)

# ---------------------------------------------------------------------------
# YYZ airport layout coordinates (simplified, realistic orientation)
# ---------------------------------------------------------------------------

# Runway endpoints (lat, lon) — simplified but respecting real YYZ geometry
RUNWAYS: dict[str, dict[str, Any]] = {
    "05-23": {
        "start": (43.6720, -79.6400),
        "end": (43.6850, -79.6180),
        "width": 0.0004,
    },
    "06L-24R": {
        "start": (43.6690, -79.6350),
        "end": (43.6810, -79.6100),
        "width": 0.0004,
    },
    "06R-24L": {
        "start": (43.6650, -79.6380),
        "end": (43.6770, -79.6130),
        "width": 0.0004,
    },
    "15L-33R": {
        "start": (43.6880, -79.6350),
        "end": (43.6700, -79.6200),
        "width": 0.0004,
    },
    "15R-33L": {
        "start": (43.6860, -79.6250),
        "end": (43.6680, -79.6100),
        "width": 0.0004,
    },
}

# Gate positions along Terminal 1 and Terminal 3
TERMINAL_1_GATES: list[dict[str, Any]] = [
    {"gate": f"T1-{g}", "lat": 43.6785 + i * 0.0004, "lon": -79.6275 + i * 0.0002}
    for i, g in enumerate(
        ["D21", "D23", "D25", "D27", "D31", "D33", "D35", "D37", "D41", "D43",
         "E71", "E73", "E75", "E77", "E79", "F91", "F93", "F95", "F97"]
    )
]

TERMINAL_3_GATES: list[dict[str, Any]] = [
    {"gate": f"T3-{g}", "lat": 43.6740 + i * 0.0003, "lon": -79.6160 + i * 0.0002}
    for i, g in enumerate(
        ["A1", "A3", "A5", "A7", "B21", "B23", "B25", "B27",
         "C31", "C33", "C35", "C37", "C39"]
    )
]

ALL_GATES = TERMINAL_1_GATES + TERMINAL_3_GATES

# Taxiway network waypoints (simplified graph nodes)
TAXIWAY_NODES: dict[str, tuple[float, float]] = {
    "TW_A1": (43.6730, -79.6360),
    "TW_A2": (43.6750, -79.6310),
    "TW_A3": (43.6770, -79.6260),
    "TW_A4": (43.6790, -79.6210),
    "TW_B1": (43.6710, -79.6340),
    "TW_B2": (43.6730, -79.6290),
    "TW_B3": (43.6755, -79.6240),
    "TW_B4": (43.6775, -79.6190),
    "TW_C1": (43.6695, -79.6310),
    "TW_C2": (43.6715, -79.6260),
    "TW_C3": (43.6735, -79.6210),
    "TW_C4": (43.6755, -79.6170),
    "TW_D1": (43.6760, -79.6280),
    "TW_D2": (43.6780, -79.6230),
    "TW_E1": (43.6800, -79.6250),
    "TW_E2": (43.6820, -79.6200),
    "TW_HOLD_N": (43.6840, -79.6220),
    "TW_HOLD_S": (43.6680, -79.6290),
    "TW_HOLD_E": (43.6760, -79.6140),
    "TW_CROSS_1": (43.6745, -79.6270),
    "TW_CROSS_2": (43.6765, -79.6220),
}

# Taxiway edges (connectivity)
TAXIWAY_EDGES: list[tuple[str, str, str]] = [
    ("TW_A1", "TW_A2", "A"), ("TW_A2", "TW_A3", "A"), ("TW_A3", "TW_A4", "A"),
    ("TW_B1", "TW_B2", "B"), ("TW_B2", "TW_B3", "B"), ("TW_B3", "TW_B4", "B"),
    ("TW_C1", "TW_C2", "C"), ("TW_C2", "TW_C3", "C"), ("TW_C3", "TW_C4", "C"),
    ("TW_A2", "TW_B2", "cross"), ("TW_A3", "TW_B3", "cross"),
    ("TW_B2", "TW_C2", "cross"), ("TW_B3", "TW_C3", "cross"),
    ("TW_D1", "TW_D2", "D"), ("TW_D1", "TW_CROSS_1", "D"),
    ("TW_D2", "TW_CROSS_2", "D"),
    ("TW_E1", "TW_E2", "E"), ("TW_E1", "TW_A4", "cross"),
    ("TW_E2", "TW_HOLD_N", "E"),
    ("TW_A1", "TW_HOLD_S", "approach"),
    ("TW_CROSS_1", "TW_A3", "cross"), ("TW_CROSS_2", "TW_A4", "cross"),
    ("TW_B4", "TW_HOLD_E", "exit"), ("TW_C4", "TW_HOLD_E", "exit"),
]

# Runway configurations
RUNWAY_CONFIGS: dict[str, dict[str, list[str]]] = {
    "south_flow": {
        "arrivals": ["05-23", "06L-24R"],
        "departures": ["06R-24L", "15L-33R"],
    },
    "north_flow": {
        "arrivals": ["06R-24L", "15R-33L"],
        "departures": ["05-23", "06L-24R"],
    },
    "east_flow": {
        "arrivals": ["05-23", "15R-33L"],
        "departures": ["06L-24R", "06R-24L"],
    },
}


def _runway_polygon(start: tuple, end: tuple, width: float) -> Polygon:
    """Create a polygon representing a runway from start/end points and width."""
    dx = end[1] - start[1]
    dy = end[0] - start[0]
    length = np.sqrt(dx**2 + dy**2)
    nx, ny = -dy / length * width / 2, dx / length * width / 2
    return Polygon([
        (start[1] - nx, start[0] - ny),
        (start[1] + nx, start[0] + ny),
        (end[1] + nx, end[0] + ny),
        (end[1] - nx, end[0] - ny),
    ])


def generate_airport_layout() -> dict[str, gpd.GeoDataFrame]:
    """Generate GeoDataFrames representing the YYZ airport layout.

    Returns a dictionary with keys: runways, taxiways, terminals, gates.
    """
    rng = np.random.default_rng(RANDOM_SEED)

    # --- Runways ---
    runway_records = []
    for name, info in RUNWAYS.items():
        poly = _runway_polygon(info["start"], info["end"], info["width"])
        length_m = haversine_distance(*info["start"], *info["end"])
        runway_records.append({
            "runway_id": name,
            "length_m": round(length_m, 1),
            "start_lat": info["start"][0],
            "start_lon": info["start"][1],
            "end_lat": info["end"][0],
            "end_lon": info["end"][1],
            "geometry": poly,
        })
    runways_gdf = gpd.GeoDataFrame(runway_records, crs="EPSG:4326")

    # --- Taxiways ---
    taxiway_records = []
    for n1, n2, tw_name in TAXIWAY_EDGES:
        p1, p2 = TAXIWAY_NODES[n1], TAXIWAY_NODES[n2]
        line = LineString([(p1[1], p1[0]), (p2[1], p2[0])])
        seg_length = haversine_distance(*p1, *p2)
        taxiway_records.append({
            "taxiway_id": tw_name,
            "segment": f"{n1}-{n2}",
            "length_m": round(seg_length, 1),
            "geometry": line,
        })
    taxiways_gdf = gpd.GeoDataFrame(taxiway_records, crs="EPSG:4326")

    # --- Terminals ---
    t1_lats = [g["lat"] for g in TERMINAL_1_GATES]
    t1_lons = [g["lon"] for g in TERMINAL_1_GATES]
    t1_poly = Polygon([
        (min(t1_lons) - 0.001, min(t1_lats) - 0.0005),
        (max(t1_lons) + 0.001, min(t1_lats) - 0.0005),
        (max(t1_lons) + 0.001, max(t1_lats) + 0.0005),
        (min(t1_lons) - 0.001, max(t1_lats) + 0.0005),
    ])
    t3_lats = [g["lat"] for g in TERMINAL_3_GATES]
    t3_lons = [g["lon"] for g in TERMINAL_3_GATES]
    t3_poly = Polygon([
        (min(t3_lons) - 0.001, min(t3_lats) - 0.0005),
        (max(t3_lons) + 0.001, min(t3_lats) - 0.0005),
        (max(t3_lons) + 0.001, max(t3_lats) + 0.0005),
        (min(t3_lons) - 0.001, max(t3_lats) + 0.0005),
    ])
    terminals_gdf = gpd.GeoDataFrame(
        [
            {"terminal": "Terminal 1", "operator": "GTAA", "geometry": t1_poly},
            {"terminal": "Terminal 3", "operator": "GTAA", "geometry": t3_poly},
        ],
        crs="EPSG:4326",
    )

    # --- Gates ---
    gate_records = []
    for g in ALL_GATES:
        gate_records.append({
            "gate_id": g["gate"],
            "terminal": "Terminal 1" if g["gate"].startswith("T1") else "Terminal 3",
            "geometry": Point(g["lon"], g["lat"]),
        })
    gates_gdf = gpd.GeoDataFrame(gate_records, crs="EPSG:4326")

    return {
        "runways": runways_gdf,
        "taxiways": taxiways_gdf,
        "terminals": terminals_gdf,
        "gates": gates_gdf,
    }


def _interpolate_path(
    waypoints: list[tuple[float, float]],
    rng: np.random.Generator,
    base_speed_knots: float = 15.0,
    add_holds: bool = True,
) -> list[dict[str, Any]]:
    """Interpolate a smooth taxi path along waypoints with speed variation.

    Returns a list of position records with timestamp, lat, lon, speed.
    """
    records: list[dict[str, Any]] = []
    t = 0.0  # elapsed seconds

    for i in range(len(waypoints) - 1):
        lat1, lon1 = waypoints[i]
        lat2, lon2 = waypoints[i + 1]
        seg_dist = haversine_distance(lat1, lon1, lat2, lon2)
        speed_knots = base_speed_knots * rng.uniform(0.7, 1.3)
        speed_mps = speed_knots * 0.514444
        seg_time = seg_dist / max(speed_mps, 0.1)

        n_points = max(int(seg_time / 2), 3)  # one point every ~2 seconds
        for j in range(n_points):
            frac = j / n_points
            lat = lat1 + frac * (lat2 - lat1) + rng.normal(0, 0.00001)
            lon = lon1 + frac * (lon2 - lon1) + rng.normal(0, 0.00001)
            records.append({
                "elapsed_s": round(t + frac * seg_time, 1),
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "speed_knots": round(speed_knots * rng.uniform(0.9, 1.1), 1),
                "segment": f"seg_{i}",
            })

        # Simulate a hold at certain waypoints
        if add_holds and rng.random() < 0.25:
            hold_duration = rng.uniform(15, 120)
            lat, lon = waypoints[i + 1]
            records.append({
                "elapsed_s": round(t + seg_time, 1),
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "speed_knots": 0.0,
                "segment": "hold",
            })
            t += seg_time + hold_duration
        else:
            t += seg_time

    # Final point
    lat_f, lon_f = waypoints[-1]
    records.append({
        "elapsed_s": round(t, 1),
        "latitude": round(lat_f, 6),
        "longitude": round(lon_f, 6),
        "speed_knots": 0.0,
        "segment": "end",
    })
    return records


def _select_route(
    origin_type: str,
    runway: str,
    gate: dict[str, Any],
    rng: np.random.Generator,
) -> list[tuple[float, float]]:
    """Select a taxi route (list of waypoints) between a runway and a gate.

    origin_type: 'arrival' (runway → gate) or 'departure' (gate → runway).
    """
    rwy = RUNWAYS[runway]
    if origin_type == "arrival":
        rwy_point = rwy["end"]  # land and exit near the end
    else:
        rwy_point = rwy["start"]  # line up at the start

    gate_point = (gate["lat"], gate["lon"])

    # Pick a subset of taxiway nodes to create a plausible route
    node_names = list(TAXIWAY_NODES.keys())
    node_coords = [TAXIWAY_NODES[n] for n in node_names]

    # Find the 2 closest nodes to the runway point
    rwy_dists = [haversine_distance(*rwy_point, *c) for c in node_coords]
    rwy_nearest_idxs = np.argsort(rwy_dists)[:2]

    # Find the 2 closest nodes to the gate
    gate_dists = [haversine_distance(*gate_point, *c) for c in node_coords]
    gate_nearest_idxs = np.argsort(gate_dists)[:2]

    # Build a route: runway → nearest nodes → some intermediate → gate nearest → gate
    intermediate_count = rng.integers(1, 4)
    available = set(range(len(node_names))) - set(rwy_nearest_idxs) - set(gate_nearest_idxs)
    intermediates = rng.choice(list(available), size=min(intermediate_count, len(available)), replace=False)

    if origin_type == "arrival":
        route_idxs = list(rwy_nearest_idxs) + sorted(intermediates) + list(gate_nearest_idxs)
        waypoints = [rwy_point] + [node_coords[i] for i in route_idxs] + [gate_point]
    else:
        route_idxs = list(gate_nearest_idxs) + sorted(intermediates) + list(rwy_nearest_idxs)
        waypoints = [gate_point] + [node_coords[i] for i in route_idxs] + [rwy_point]

    return waypoints


def generate_taxi_trajectories(
    n_flights: int = 500,
    start_date: str = "2025-06-15",
) -> pd.DataFrame:
    """Generate synthetic taxi trajectory data for n_flights at YYZ.

    Returns a DataFrame with columns:
        flight_id, operation (arrival/departure), runway, gate, terminal,
        runway_config, timestamp, latitude, longitude, speed_knots,
        elapsed_s, segment
    """
    rng = np.random.default_rng(RANDOM_SEED)
    base_dt = datetime.datetime.fromisoformat(start_date)

    all_records: list[dict[str, Any]] = []

    config_names = list(RUNWAY_CONFIGS.keys())
    config_weights = [0.50, 0.35, 0.15]  # south_flow most common

    for flight_idx in range(n_flights):
        flight_id = f"YYZ{flight_idx:04d}"
        operation = rng.choice(["arrival", "departure"], p=[0.52, 0.48])

        # Select runway configuration
        config_name = rng.choice(config_names, p=config_weights)
        config = RUNWAY_CONFIGS[config_name]

        if operation == "arrival":
            runway = rng.choice(config["arrivals"])
        else:
            runway = rng.choice(config["departures"])

        gate = rng.choice(ALL_GATES)
        terminal = "Terminal 1" if gate["gate"].startswith("T1") else "Terminal 3"

        # Time offset — spread flights across the day
        hour = rng.choice(range(6, 24), p=np.array(
            [0.03, 0.06, 0.08, 0.09, 0.08, 0.07, 0.06, 0.05,
             0.06, 0.07, 0.07, 0.06, 0.05, 0.04, 0.04, 0.04, 0.03, 0.02]
        ))
        minute = rng.integers(0, 60)
        flight_dt = base_dt.replace(hour=int(hour), minute=int(minute), second=0)

        # Generate route and trajectory
        base_speed = rng.uniform(10, 20)
        waypoints = _select_route(operation, runway, gate, rng)
        positions = _interpolate_path(waypoints, rng, base_speed, add_holds=True)

        for pos in positions:
            ts = flight_dt + datetime.timedelta(seconds=pos["elapsed_s"])
            all_records.append({
                "flight_id": flight_id,
                "operation": operation,
                "runway": runway,
                "gate": gate["gate"],
                "terminal": terminal,
                "runway_config": config_name,
                "timestamp": ts,
                "latitude": pos["latitude"],
                "longitude": pos["longitude"],
                "speed_knots": pos["speed_knots"],
                "elapsed_s": pos["elapsed_s"],
                "segment": pos["segment"],
            })

    df = pd.DataFrame(all_records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values(["flight_id", "elapsed_s"]).reset_index(drop=True)


def save_raw_data() -> dict[str, str]:
    """Generate and save all raw data to the data/raw directory.

    Returns a dict mapping dataset name to file path.
    """
    ensure_directories()

    # Airport layout
    layout = generate_airport_layout()
    paths: dict[str, str] = {}
    for name, gdf in layout.items():
        path = DATA_RAW / f"yyz_{name}.parquet"
        gdf.to_parquet(path)
        paths[name] = str(path)

    # Trajectories
    trajectories = generate_taxi_trajectories(n_flights=500)
    traj_path = DATA_RAW / "taxi_trajectories.parquet"
    trajectories.to_parquet(traj_path, index=False)
    paths["trajectories"] = str(traj_path)

    return paths
