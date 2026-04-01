"""Main pipeline orchestration for the airside taxi time analysis."""

import pandas as pd

from src.data_generation import save_raw_data
from src.etl import run_etl
from src.features import add_distance_features, add_temporal_features, build_feature_matrix
from src.models import (
    cross_validate_best_model,
    detect_hotspots,
    evaluate_models,
    get_feature_importance,
    train_models,
    train_test_split_flights,
)
from src.utils import DATA_PROCESSED, ensure_directories
from src.visualization import (
    create_airport_basemap,
    create_heatmap,
    create_hotspot_map,
    add_taxi_routes_to_map,
    save_map,
)


def run_full_pipeline() -> dict:
    """Execute the full analysis pipeline end-to-end.

    Steps:
        1. Generate synthetic data
        2. Run ETL (load, validate, summarize)
        3. Feature engineering
        4. Train and evaluate models
        5. Detect hotspots
        6. Generate maps

    Returns a dictionary with all results for notebook consumption.
    """
    ensure_directories()
    results = {}

    # --- Step 1: Data Generation ---
    print("Step 1/6: Generating synthetic data...")
    data_paths = save_raw_data()
    results["data_paths"] = data_paths

    # --- Step 2: ETL ---
    print("Step 2/6: Running ETL pipeline...")
    trajectories, summaries, layout = run_etl()
    results["trajectories"] = trajectories
    results["summaries"] = summaries
    results["layout"] = layout

    # --- Step 3: Feature Engineering ---
    print("Step 3/6: Engineering features...")
    summaries_enriched = add_temporal_features(summaries)
    summaries_enriched = add_distance_features(summaries_enriched)
    results["summaries_enriched"] = summaries_enriched

    X, y = build_feature_matrix(summaries)
    results["X"] = X
    results["y"] = y

    # --- Step 4: Modeling ---
    print("Step 4/6: Training and evaluating models...")
    X_train, X_test, y_train, y_test = train_test_split_flights(X, y)
    fitted_models = train_models(X_train, y_train)
    eval_df = evaluate_models(fitted_models, X_test, y_test)
    results["fitted_models"] = fitted_models
    results["eval_df"] = eval_df
    results["X_train"] = X_train
    results["X_test"] = X_test
    results["y_train"] = y_train
    results["y_test"] = y_test

    # Best model analysis
    best_model_name = eval_df.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    results["best_model_name"] = best_model_name
    results["best_model"] = best_model

    if hasattr(best_model, "feature_importances_"):
        importance_df = get_feature_importance(best_model, X.columns.tolist())
        results["importance_df"] = importance_df

    cv_results = cross_validate_best_model(best_model, X, y)
    results["cv_results"] = cv_results

    # --- Step 5: Hotspot Detection ---
    print("Step 5/6: Detecting delay hotspots...")
    hotspots = detect_hotspots(trajectories)
    results["hotspots"] = hotspots

    # --- Step 6: Map Generation ---
    print("Step 6/6: Generating interactive maps...")
    basemap = create_airport_basemap(layout)
    save_map(basemap, "yyz_airport_layout.html")

    route_map = create_airport_basemap(layout)
    route_map = add_taxi_routes_to_map(route_map, trajectories, summaries, n_flights=60)
    save_map(route_map, "yyz_taxi_routes.html")

    heatmap = create_heatmap(trajectories, layout)
    save_map(heatmap, "yyz_delay_heatmap.html")

    hotspot_map = create_hotspot_map(hotspots, layout)
    save_map(hotspot_map, "yyz_hotspots.html")

    print("Pipeline complete.")
    return results


if __name__ == "__main__":
    run_full_pipeline()
