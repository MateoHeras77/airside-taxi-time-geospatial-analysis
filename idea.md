# Geospatial Analysis of Airside Taxi Times at YYZ

## Overview

Analyze aircraft taxi routes and durations at YYZ using simulated position data combined with airport layout shapefiles. The project uses GeoPandas and Folium to visualize taxi paths, identify bottleneck areas, and quantify taxi time variability by runway configuration.

## Objective

Map and quantify taxi time patterns across YYZ's airside to identify inefficiencies and support ground movement optimization.

## Data

All data is **simulated**:

- **Aircraft position traces**: Synthetic GPS-like trajectories of aircraft moving between runways and gates, generated with realistic speeds, turns, and hold points.
- **Airport layout**: Simplified shapefiles of YYZ runways, taxiways, terminals, and apron areas.
- **Runway configurations**: Simulated operational configurations (e.g., north flow, south flow) with associated traffic patterns.

## Approach

1. Generate synthetic taxi trajectories following YYZ's taxiway network with variable speeds and hold delays.
2. Create airport layout shapefiles for spatial context.
3. Compute taxi times by origin-destination (runway-gate) pair and runway configuration.
4. Use GeoPandas for spatial joins and route analysis.
5. Build interactive Folium maps showing taxi routes color-coded by duration.
6. Identify hotspot areas with frequent delays and analyze configuration-dependent patterns.

## Impact

Provides airside operations with spatial intelligence to reduce taxi times, fuel burn, and surface congestion.
