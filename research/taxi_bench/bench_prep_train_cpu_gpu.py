"""Benchmark CPU vs GPU preprocessing and Random Forest training across growing dataset sizes.

Runs each (backend, size) in an isolated subprocess so OOM failures are caught
cleanly and recorded without crashing the orchestrator.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
CLEAN_PATH = BASE / "data" / "cleaned" / "yellow_taxi_2024_01_02_cleaned.parquet"
OUT_DIR = BASE / "results" / "prep_train_cpu_gpu"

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

DEFAULT_SIZES = [100_000, 250_000, 500_000, 1_000_000, 2_000_000, 4_000_000, 5_776_213]


def _run_single(backend: str, n_rows: int) -> dict:
    import numpy as np
    import pyarrow.parquet as pq

    table = pq.read_table(CLEAN_PATH, columns=FEATURES + [TARGET])
    if n_rows < table.num_rows:
        table = table.slice(0, n_rows)

    if backend == "cpu":
        import pandas as pd
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        df = table.to_pandas()
        X_df = df[FEATURES]
        y = df[TARGET].to_numpy(dtype=np.float32)

        num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        cat = Pipeline(
            [
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        prep = ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)])

        t0 = time.perf_counter_ns()
        X_prep = np.ascontiguousarray(prep.fit_transform(X_df), dtype=np.float32)
        t1 = time.perf_counter_ns()

        rf = RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=5,
            max_depth=16,
            n_jobs=-1,
            random_state=SEED,
        )
        t2 = time.perf_counter_ns()
        rf.fit(X_prep, y)
        t3 = time.perf_counter_ns()

        return {
            "backend": "cpu",
            "n_rows": int(len(df)),
            "n_features_out": int(X_prep.shape[1]),
            "status": "ok",
            "preprocess_ms": round((t1 - t0) / 1e6, 3),
            "train_ms": round((t3 - t2) / 1e6, 3),
            "total_ms": round(((t1 - t0) + (t3 - t2)) / 1e6, 3),
            "error": "",
        }

    elif backend == "gpu":
        import cudf
        import cupy as cp
        from cuml.ensemble import RandomForestRegressor as cuRF

        gdf = cudf.DataFrame.from_arrow(table)
        y_gpu = gdf[TARGET].astype("float32")
        X_gdf = gdf[FEATURES].copy()

        cp.cuda.runtime.deviceSynchronize()
        t0 = time.perf_counter_ns()

        # GPU preprocessing: median impute + standardize numeric, mode impute + one-hot categorical
        for col in NUM_FEATURES:
            s = X_gdf[col].astype("float32")
            med = float(s.median())
            s = s.fillna(med)
            mean = float(s.mean())
            std = float(s.std())
            if std > 0:
                s = (s - mean) / std
            else:
                s = s - mean
            X_gdf[col] = s

        for col in CAT_FEATURES:
            mode_val = X_gdf[col].dropna().mode()
            fill_v = mode_val.iloc[0] if len(mode_val) > 0 else "missing"
            X_gdf[col] = X_gdf[col].fillna(fill_v).astype("str")

        X_enc = cudf.get_dummies(X_gdf, columns=CAT_FEATURES, dtype="float32")
        X_gpu = X_enc.to_cupy(dtype=cp.float32)
        cp.cuda.runtime.deviceSynchronize()
        t1 = time.perf_counter_ns()

        rf_gpu = cuRF(
            n_estimators=100,
            min_samples_leaf=5,
            max_depth=16,
            random_state=SEED,
        )
        t2 = time.perf_counter_ns()
        rf_gpu.fit(X_gpu, y_gpu)
        cp.cuda.runtime.deviceSynchronize()
        t3 = time.perf_counter_ns()

        return {
            "backend": "gpu",
            "n_rows": int(len(gdf)),
            "n_features_out": int(X_gpu.shape[1]),
            "status": "ok",
            "preprocess_ms": round((t1 - t0) / 1e6, 3),
            "train_ms": round((t3 - t2) / 1e6, 3),
            "total_ms": round(((t1 - t0) + (t3 - t2)) / 1e6, 3),
            "error": "",
        }

    raise ValueError(f"Unknown backend: {backend}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--backend", choices=["cpu", "gpu"])
    parser.add_argument("--n-rows", type=int)
    parser.add_argument("--out-json", type=str)
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    args = parser.parse_args()

    if args.worker:
        res = _run_single(args.backend, args.n_rows)
        Path(args.out_json).write_text(json.dumps(res), encoding="utf-8")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for backend in ["cpu", "gpu"]:
        for n_rows in args.sizes:
            out_json = OUT_DIR / f"{backend}_{n_rows}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--backend",
                backend,
                "--n-rows",
                str(n_rows),
                "--out-json",
                str(out_json),
            ]
            print(f"[RUN] backend={backend} n_rows={n_rows}", flush=True)
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and out_json.exists():
                res = json.loads(out_json.read_text(encoding="utf-8"))
                rows.append(res)
                print(
                    f"  -> OK prep={res['preprocess_ms']} ms train={res['train_ms']} ms total={res['total_ms']} ms",
                    flush=True,
                )
            else:
                err_msg = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip().splitlines()[-1:]
                err_str = f"exit_code={proc.returncode}: {' | '.join(err_msg)}"
                rows.append(
                    {
                        "backend": backend,
                        "n_rows": n_rows,
                        "n_features_out": None,
                        "status": "failed",
                        "preprocess_ms": None,
                        "train_ms": None,
                        "total_ms": None,
                        "error": err_str,
                    }
                )
                print(f"  -> FAILED ({err_str}); stopping {backend} sweep.", flush=True)
                break

    csv_path = OUT_DIR / "prep_train_results.csv"
    fieldnames = [
        "backend",
        "n_rows",
        "n_features_out",
        "status",
        "preprocess_ms",
        "train_ms",
        "total_ms",
        "error",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
