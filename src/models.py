"""Modeling module: taxi time prediction and hotspot detection."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from xgboost import XGBRegressor


def train_test_split_flights(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into train/test sets."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Any]:
    """Train multiple regression models for taxi time prediction.

    Returns a dictionary of model_name -> fitted model.
    """
    models = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            random_state=42, n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            min_samples_leaf=5, random_state=42,
        ),
        "xgboost": XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            min_child_weight=5, random_state=42, n_jobs=-1,
        ),
    }

    fitted: dict[str, Any] = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model

    return fitted


def evaluate_models(
    models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Evaluate all models on the test set.

    Returns a DataFrame with columns: model, mae, rmse, r2, mape.
    """
    results = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / np.where(y_test == 0, 1, y_test))) * 100

        results.append({
            "model": name,
            "mae_min": round(mae, 3),
            "rmse_min": round(rmse, 3),
            "r2": round(r2, 4),
            "mape_pct": round(mape, 2),
        })

    return pd.DataFrame(results).sort_values("mae_min")


def cross_validate_best_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5,
) -> dict[str, float]:
    """Run cross-validation on the best model."""
    mae_scores = -cross_val_score(model, X, y, cv=cv, scoring="neg_mean_absolute_error")
    r2_scores = cross_val_score(model, X, y, cv=cv, scoring="r2")
    return {
        "cv_mae_mean": round(mae_scores.mean(), 3),
        "cv_mae_std": round(mae_scores.std(), 3),
        "cv_r2_mean": round(r2_scores.mean(), 4),
        "cv_r2_std": round(r2_scores.std(), 4),
    }


def get_feature_importance(
    model: Any,
    feature_names: list[str],
) -> pd.DataFrame:
    """Extract feature importance from a tree-based model."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        raise ValueError("Model does not have feature_importances_ attribute")

    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def detect_hotspots(
    trajectories: pd.DataFrame,
    grid_size: float = 0.001,
) -> pd.DataFrame:
    """Detect spatial hotspots where aircraft frequently experience delays.

    Bins trajectory points into a grid and identifies cells with high hold
    frequency and low average speed.
    """
    df = trajectories.copy()

    # Create grid cells
    df["grid_lat"] = (df["latitude"] / grid_size).round() * grid_size
    df["grid_lon"] = (df["longitude"] / grid_size).round() * grid_size
    df["grid_cell"] = df["grid_lat"].astype(str) + "," + df["grid_lon"].astype(str)

    # Aggregate per grid cell
    grid_stats = df.groupby(["grid_lat", "grid_lon"]).agg(
        n_observations=("flight_id", "count"),
        n_unique_flights=("flight_id", "nunique"),
        mean_speed=("speed_knots", "mean"),
        pct_stopped=("speed_knots", lambda x: (x == 0).mean() * 100),
        n_holds=("segment", lambda x: (x == "hold").sum()),
    ).reset_index()

    # Hotspot score: high stopped percentage + high traffic
    grid_stats["hotspot_score"] = (
        grid_stats["pct_stopped"] * 0.4
        + (grid_stats["n_holds"] / grid_stats["n_observations"].clip(lower=1)) * 100 * 0.3
        + (1 / grid_stats["mean_speed"].clip(lower=0.1)) * 10 * 0.3
    )

    return grid_stats.sort_values("hotspot_score", ascending=False).reset_index(drop=True)
