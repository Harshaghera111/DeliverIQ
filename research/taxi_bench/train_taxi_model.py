"""Train a Random Forest regressor on the cleaned NYC Yellow Taxi dataset.

Saves artifacts under research/taxi_bench/models/ without touching Zomato files.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent
CLEAN_PATH = BASE / "data" / "cleaned" / "yellow_taxi_2024_01_02_cleaned.parquet"
MODELS_DIR = BASE / "models"
MODEL_PATH = MODELS_DIR / "taxi_rf_model.joblib"
META_PATH = MODELS_DIR / "model_metadata.json"

NUM_FEATURES = [
    "trip_distance",
    "passenger_count",
    "PULocationID",
    "DOLocationID",
    "pickup_hour",
    "day_of_week",
    "is_weekend",
]
CAT_FEATURES = [
    "VendorID",
    "RatecodeID",
    "store_and_fwd_flag",
    "payment_type",
]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "trip_duration_min"
SEED = 42


def make_preprocessor() -> ColumnTransformer:
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)])


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pq.read_table(CLEAN_PATH).to_pandas()

    X = df[FEATURES]
    y = df[TARGET].to_numpy(dtype=np.float32)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

    prep = make_preprocessor()
    # max_depth=16 keeps 100-tree forest within 7.4 GiB host RAM & 8 GiB GPU VRAM on 4.62M rows
    # while preserving n_estimators=100, min_samples_leaf=5, random_state=42 from train_model.py.
    rf = RandomForestRegressor(
        n_estimators=100,
        min_samples_leaf=5,
        max_depth=16,
        n_jobs=-1,
        random_state=SEED,
    )
    pipe = Pipeline([("prep", prep), ("model", rf)])

    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    fit_sec = time.perf_counter() - t0

    preds = pipe.predict(X_te)
    mse = float(mean_squared_error(y_te, preds))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_te, preds))
    r2 = float(r2_score(y_te, preds))

    joblib.dump(pipe, MODEL_PATH)
    model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    n_transformed_features = int(pipe.named_steps["prep"].transform(X_te.iloc[:1]).shape[1])

    meta = {
        "n_total_rows": int(len(df)),
        "n_train_rows": int(len(X_tr)),
        "n_test_rows": int(len(X_te)),
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "features": FEATURES,
        "n_transformed_features": n_transformed_features,
        "target": TARGET,
        "model_params": {
            "n_estimators": 100,
            "min_samples_leaf": 5,
            "max_depth": 16,
            "n_jobs": -1,
            "random_state": SEED,
        },
        "fit_seconds": round(fit_sec, 3),
        "test_mae_min": round(mae, 4),
        "test_rmse_min": round(rmse, 4),
        "test_r2": round(r2, 4),
        "model_size_mb": round(model_size_mb, 2),
        "model_path": str(MODEL_PATH),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
