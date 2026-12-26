"""Prepare and clean two months (2024-01, 2024-02) of NYC Yellow Taxi Parquet data.

Standalone script for the taxi benchmark; does not touch Zomato data or code.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parent
RAW_FILES = [
    BASE / "data" / "raw" / "yellow_tripdata_2024-01.parquet",
    BASE / "data" / "raw" / "yellow_tripdata_2024-02.parquet",
]
CLEAN_DIR = BASE / "data" / "cleaned"
CLEAN_PATH = CLEAN_DIR / "yellow_taxi_2024_01_02_cleaned.parquet"
SUMMARY_PATH = CLEAN_DIR / "cleaning_summary.json"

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

READ_COLS = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "RatecodeID",
    "store_and_fwd_flag",
    "PULocationID",
    "DOLocationID",
    "payment_type",
]


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    per_file_raw_rows = {}
    for p in RAW_FILES:
        df_m = pq.read_table(p, columns=READ_COLS).to_pandas()
        per_file_raw_rows[p.name] = int(len(df_m))
        frames.append(df_m)

    df = pd.concat(frames, ignore_index=True)
    raw_rows = int(len(df))

    # Compute target: trip duration in minutes
    pickup = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    dropoff = pd.to_datetime(df["tpep_dropoff_datetime"], errors="coerce")
    df[TARGET] = (dropoff - pickup).dt.total_seconds() / 60.0

    # Time features from pickup timestamp
    df["pickup_hour"] = pickup.dt.hour
    df["day_of_week"] = pickup.dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(np.int8)

    # Filter impossible / out-of-range values
    valid_ts = (
        pickup.notna()
        & dropoff.notna()
        & (pickup >= pd.Timestamp("2024-01-01"))
        & (pickup < pd.Timestamp("2024-03-01"))
    )
    valid_dist = df["trip_distance"].notna() & (df["trip_distance"] > 0.0) & (df["trip_distance"] <= 200.0)
    valid_dur = df[TARGET].notna() & (df[TARGET] > 0.0) & (df[TARGET] <= 360.0)
    valid_pax = df["passenger_count"].isna() | ((df["passenger_count"] >= 1) & (df["passenger_count"] <= 9))

    mask = valid_ts & valid_dist & valid_dur & valid_pax
    clean_df = df.loc[mask, FEATURES + [TARGET]].copy()

    # Normalize categorical columns to clean string labels (preserving NaN as missing for imputer)
    for col in ["VendorID", "RatecodeID", "payment_type"]:
        s = clean_df[col]
        clean_df[col] = s.where(s.isna(), s.astype("Int64").astype(str)).astype("object")
    clean_df["store_and_fwd_flag"] = (
        clean_df["store_and_fwd_flag"]
        .astype("object")
        .where(clean_df["store_and_fwd_flag"].notna(), np.nan)
    )

    # Downcast numeric columns to float32 / int32 to keep memory footprint lean
    clean_df["trip_distance"] = clean_df["trip_distance"].astype(np.float32)
    clean_df["passenger_count"] = clean_df["passenger_count"].astype(np.float32)
    for col in ["PULocationID", "DOLocationID", "pickup_hour", "day_of_week", "is_weekend"]:
        clean_df[col] = clean_df[col].astype(np.int32)
    clean_df[TARGET] = clean_df[TARGET].astype(np.float32)

    clean_df = clean_df.reset_index(drop=True)
    clean_rows = int(len(clean_df))

    clean_df.to_parquet(CLEAN_PATH, index=False)

    summary = {
        "raw_files": per_file_raw_rows,
        "raw_rows": raw_rows,
        "clean_rows": clean_rows,
        "rows_removed": raw_rows - clean_rows,
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "features": FEATURES,
        "target": TARGET,
        "filters": {
            "pickup_window": ["2024-01-01", "2024-03-01"],
            "trip_distance": "> 0 and <= 200 miles",
            "trip_duration_min": "> 0 and <= 360 minutes",
            "passenger_count": "NaN or in [1, 9]",
        },
        "output_path": str(CLEAN_PATH),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
