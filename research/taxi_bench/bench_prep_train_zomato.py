"""CPU vs GPU preprocessing + RF training benchmark for Zomato (DeliverIQ).

Full dataset (data/cleaned_data.csv) x 5 runs, seeded identical 80/20 splits
across CPU and GPU, untimed GPU warmup, test MAE/RMSE/R2 on identical test
rows, full model.get_params() saved, isolated subprocess per run, resumable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPO_ROOT = BASE.parent.parent
CLEAN_PATH = REPO_ROOT / "data" / "cleaned_data.csv"
DEFAULT_OUT_DIR = BASE / "results" / "v3" / "zomato_prep_train"

NUM_FEATURES = [
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "distance_km",
    "Vehicle_condition",
    "multiple_deliveries",
    "prep_time_min",
    "pickup_hour",
    "day_of_week",
    "is_weekend",
]
CAT_FEATURES = [
    "Weather_conditions",
    "Road_traffic_density",
    "Type_of_order",
    "Type_of_vehicle",
    "Festival",
    "City",
]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "Time_taken (min)"


def _select_indices(n_avail: int, n_rows: int | None, seed: int):
    import numpy as np
    from sklearn.model_selection import train_test_split

    rng = np.random.default_rng(seed)
    if n_rows is None or n_rows >= n_avail:
        idx = np.arange(n_avail, dtype=np.int64)
        rng.shuffle(idx)
    else:
        idx = rng.choice(n_avail, size=n_rows, replace=False)
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=seed)
    return idx, tr_idx, te_idx


def _run_single(backend: str, n_rows: int | None, run_idx: int, seed: int) -> dict:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    df = pd.read_csv(CLEAN_PATH, usecols=FEATURES + [TARGET])
    n_avail = len(df)
    all_idx, tr_idx, te_idx = _select_indices(n_avail, n_rows, seed)
    sample_hash = hashlib.sha256(all_idx.tobytes()).hexdigest()[:16]

    if backend == "cpu":
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        X_tr = df.iloc[tr_idx][FEATURES]
        X_te = df.iloc[te_idx][FEATURES]
        y_tr = df.iloc[tr_idx][TARGET].to_numpy(dtype=np.float32)
        y_te = df.iloc[te_idx][TARGET].to_numpy(dtype=np.float32)

        num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        cat = Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        prep = ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)])

        t0 = time.perf_counter_ns()
        X_tr_p = np.ascontiguousarray(prep.fit_transform(X_tr), dtype=np.float32)
        X_te_p = np.ascontiguousarray(prep.transform(X_te), dtype=np.float32)
        t1 = time.perf_counter_ns()

        rf = RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=seed,
        )
        t2 = time.perf_counter_ns()
        rf.fit(X_tr_p, y_tr)
        t3 = time.perf_counter_ns()

        t4 = time.perf_counter_ns()
        preds = rf.predict(X_te_p)
        t5 = time.perf_counter_ns()

        params = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                  for k, v in rf.get_params().items()}

    elif backend == "gpu":
        import cudf
        import cupy as cp
        from cuml.ensemble import RandomForestRegressor as cuRF

        # Untimed GPU warmup (CUDA context, cuDF string/get_dummies, RMM/CuPy pool, cuML RF kernels)
        w_gdf = cudf.DataFrame({
            "a": cp.arange(1000, dtype=cp.float32),
            "c": cudf.Series(["x", "y"] * 500, dtype="str"),
        })
        _ = float(w_gdf["a"].median()), float(w_gdf["a"].mean()), float(w_gdf["a"].std())
        w_enc = cudf.get_dummies(w_gdf, columns=["c"], dtype="float32")
        w_y = cp.ones(1000, dtype=cp.float32)
        cuRF(n_estimators=2, min_samples_leaf=5, random_state=seed).fit(
            w_enc.to_cupy(dtype=cp.float32), w_y
        )
        cp.cuda.runtime.deviceSynchronize()
        del w_gdf, w_enc, w_y

        gdf = cudf.DataFrame(df)
        tr_gdf = gdf.iloc[tr_idx]
        te_gdf = gdf.iloc[te_idx]
        y_tr = tr_gdf[TARGET].astype("float32")
        y_te_np = te_gdf[TARGET].to_numpy().astype(np.float32)
        X_tr_g = tr_gdf[FEATURES].copy()
        X_te_g = te_gdf[FEATURES].copy()

        cp.cuda.runtime.deviceSynchronize()
        t0 = time.perf_counter_ns()

        for col in NUM_FEATURES:
            s_tr = X_tr_g[col].astype("float32")
            med = float(s_tr.median())
            s_tr = s_tr.fillna(med)
            mean = float(s_tr.mean())
            std = float(s_tr.std())
            X_tr_g[col] = (s_tr - mean) / std if std > 0 else (s_tr - mean)

            s_te = X_te_g[col].astype("float32").fillna(med)
            X_te_g[col] = (s_te - mean) / std if std > 0 else (s_te - mean)

        for col in CAT_FEATURES:
            m = X_tr_g[col].dropna().mode()
            fill_v = m.iloc[0] if len(m) > 0 else "missing"
            X_tr_g[col] = X_tr_g[col].fillna(fill_v).astype("str")
            X_te_g[col] = X_te_g[col].fillna(fill_v).astype("str")

        X_tr_enc = cudf.get_dummies(X_tr_g, columns=CAT_FEATURES, dtype="float32")
        X_te_enc = cudf.get_dummies(X_te_g, columns=CAT_FEATURES, dtype="float32")
        X_te_enc = X_te_enc.reindex(columns=X_tr_enc.columns, fill_value=0.0).astype("float32")

        X_tr_p = X_tr_enc.to_cupy(dtype=cp.float32)
        X_te_p = X_te_enc.to_cupy(dtype=cp.float32)
        cp.cuda.runtime.deviceSynchronize()
        t1 = time.perf_counter_ns()

        rf_gpu = cuRF(
            n_estimators=100,
            min_samples_leaf=5,
            random_state=seed,
        )
        t2 = time.perf_counter_ns()
        rf_gpu.fit(X_tr_p, y_tr)
        cp.cuda.runtime.deviceSynchronize()
        t3 = time.perf_counter_ns()

        t4 = time.perf_counter_ns()
        preds_gpu = rf_gpu.predict(X_te_p)
        cp.cuda.runtime.deviceSynchronize()
        t5 = time.perf_counter_ns()

        preds = cp.asnumpy(preds_gpu).ravel()
        y_te = y_te_np
        params = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                  for k, v in rf_gpu.get_params().items()}
    else:
        raise ValueError(f"Unknown backend: {backend}")

    mae = float(mean_absolute_error(y_te, preds))
    rmse = float(np.sqrt(mean_squared_error(y_te, preds)))
    r2 = float(r2_score(y_te, preds))

    return {
        "backend": backend,
        "n_rows": int(len(all_idx)),
        "run_idx": run_idx,
        "seed": seed,
        "sample_hash": sample_hash,
        "n_train_rows": int(len(tr_idx)),
        "n_test_rows": int(len(te_idx)),
        "n_features_out": int(X_tr_p.shape[1]),
        "status": "ok",
        "preprocess_ms": round((t1 - t0) / 1e6, 3),
        "train_ms": round((t3 - t2) / 1e6, 3),
        "total_ms": round(((t1 - t0) + (t3 - t2)) / 1e6, 3),
        "predict_test_ms": round((t5 - t4) / 1e6, 3),
        "test_mae_min": round(mae, 6),
        "test_rmse_min": round(rmse, 6),
        "test_r2": round(r2, 6),
        "model_params": params,
        "error": "",
    }


def main() -> None:
    p = argparse.ArgumentParser(description="CPU vs GPU prep+train benchmark for Zomato.")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--backend", choices=["cpu", "gpu"])
    p.add_argument("--n-rows", type=int, default=None)
    p.add_argument("--run-idx", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--out-json", type=str)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--base-seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    if args.worker:
        res = _run_single(args.backend, args.n_rows, args.run_idx, args.seed)
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    import pandas as pd
    n_avail = len(pd.read_csv(CLEAN_PATH, usecols=[TARGET]))
    n_rows = n_avail if args.n_rows is None else min(args.n_rows, n_avail)

    out_dir = Path(args.out_dir).resolve()
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for backend in ["cpu", "gpu"]:
        for run_idx in range(1, args.runs + 1):
            seed = args.base_seed + (run_idx - 1) * 1000
            out_json = ckpt_dir / f"{backend}_{n_rows}_run{run_idx:02d}.json"
            if args.resume and out_json.exists() and out_json.stat().st_size > 0:
                res = json.loads(out_json.read_text(encoding="utf-8"))
                if res.get("status") == "ok":
                    rows.append(res)
                    print(f"[SKIP] {backend} n={n_rows} run={run_idx} (cached)", flush=True)
                    continue

            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--worker", "--backend", backend,
                "--n-rows", str(n_rows), "--run-idx", str(run_idx),
                "--seed", str(seed), "--out-json", str(out_json),
            ]
            print(f"[RUN] {backend} n={n_rows} run={run_idx} seed={seed}", flush=True)
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and out_json.exists():
                res = json.loads(out_json.read_text(encoding="utf-8"))
                rows.append(res)
                print(
                    f"  -> OK prep={res['preprocess_ms']}ms train={res['train_ms']}ms "
                    f"MAE={res['test_mae_min']:.4f} RMSE={res['test_rmse_min']:.4f} R2={res['test_r2']:.4f}",
                    flush=True,
                )
            else:
                tail = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip().splitlines()[-2:]
                err_str = f"exit={proc.returncode}: {' | '.join(tail)}"
                fail_rec = {
                    "backend": backend, "n_rows": n_rows, "run_idx": run_idx, "seed": seed,
                    "sample_hash": "", "n_train_rows": None, "n_test_rows": None,
                    "n_features_out": None, "status": "failed",
                    "preprocess_ms": None, "train_ms": None, "total_ms": None,
                    "predict_test_ms": None, "test_mae_min": None,
                    "test_rmse_min": None, "test_r2": None,
                    "model_params": {}, "error": err_str,
                }
                out_json.write_text(json.dumps(fail_rec, indent=2), encoding="utf-8")
                rows.append(fail_rec)
                print(f"  -> FAILED ({err_str}); stopping {backend} runs.", flush=True)
                break

    csv_path = out_dir / "prep_train_zomato_results.csv"
    fields = [
        "backend", "n_rows", "run_idx", "seed", "sample_hash",
        "n_train_rows", "n_test_rows", "n_features_out", "status",
        "preprocess_ms", "train_ms", "total_ms", "predict_test_ms",
        "test_mae_min", "test_rmse_min", "test_r2", "model_params", "error",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            row_out = dict(r)
            row_out["model_params"] = json.dumps(r.get("model_params", {}), sort_keys=True)
            w.writerow(row_out)
    print(f"Saved: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
