# NYC Yellow Taxi CPU vs GPU Benchmark — Run Notes

## 1. Environment & Package Versions
- **OS / Platform:** Windows 11 WSL2 (`Ubuntu`), `x86_64`
- **CPU / RAM:** 16 logical cores, `7.4 GiB` host RAM
- **GPU:** NVIDIA GeForce RTX 5050 Laptop GPU (`8,151 MiB` VRAM, driver `621.14`)
- **Python:** `3.12.16` (`.venv-taxi`)
- **Packages:**
  - `numpy==2.4.6`
  - `pandas==3.0.6`
  - `pyarrow==27.0.0`
  - `scikit-learn==1.10.0`
  - `scipy==1.18.1`
  - `joblib==1.6.0`
  - `cupy-cuda13x==14.3.0`
  - `nvforest-cu13==26.12.0`
  - `cudf-cu13==26.12.0`
  - `cuml-cu13==26.12.0`
  - `treelite==4.8.1`

---

## 2. Exact Commands Run (from repository root)
1. **Download Jan–Feb 2024 NYC Yellow Taxi Parquet files:**
   ```bash
   mkdir -p research/taxi_bench/data/raw
   cd research/taxi_bench/data/raw
   curl -fSL -o yellow_tripdata_2024-01.parquet https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet
   curl -fSL -o yellow_tripdata_2024-02.parquet https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-02.parquet
   ```
2. **Clean dataset:**
   ```bash
   .venv-taxi/bin/python research/taxi_bench/prepare_taxi_data.py
   ```
3. **Train Random Forest model (80/20 split):**
   ```bash
   .venv-taxi/bin/python research/taxi_bench/train_taxi_model.py
   ```
4. **CPU vs GPU preprocessing & training timing sweep:**
   ```bash
   .venv-taxi/bin/python research/taxi_bench/bench_prep_train_cpu_gpu.py
   ```
5. **Memory-limit probe (1 repeat, 0 warmup, up to full dataset):**
   ```bash
   .venv-taxi/bin/python research/taxi_bench/probe_memory.py
   ```
6. **5-session Phase 2 inference benchmark:**
   ```bash
   .venv-taxi/bin/python research/taxi_bench/run_taxi_sessions.py \
     --sessions 5 --suite-id 20261226T084000Z_taxi_phase2 \
     --batch-sizes 100000 250000 --warmup 5 --repeats 100 --base-seed 42 --resume
   ```

---

## 3. Dataset Cleaning & Features
- **Raw files:** `yellow_tripdata_2024-01.parquet` (`2,964,624` rows) + `yellow_tripdata_2024-02.parquet` (`3,007,526` rows)
- **Raw row count:** `5,972,150`
- **Cleaned row count:** `5,776,213` (`195,937` rows removed)
- **Filters applied:**
  - `tpep_pickup_datetime` in `[2024-01-01, 2024-03-01)`
  - `0 < trip_distance <= 200` miles
  - `0 < trip_duration_min <= 360` minutes
  - `passenger_count` is `NaN` or in `[1, 9]`
- **Target:** `trip_duration_min`
- **Final raw features (11 total -> 24 transformed features after `ColumnTransformer`):**
  - **Numeric (7):** `trip_distance`, `passenger_count`, `PULocationID`, `DOLocationID`, `pickup_hour`, `day_of_week`, `is_weekend`
  - **Categorical (4):** `VendorID`, `RatecodeID`, `store_and_fwd_flag`, `payment_type`
- **Model test metrics (80/20 split, `4,620,970` train / `1,155,243` test):**
  - Fit time: `760.715 s` | MAE: `3.1133 min` | RMSE: `5.3741 min` | $R^2$: `0.8044`

---

## 4. Batch Sizes Completed & Failures
- **5-session Phase 2 inference suite (`20261226T084000Z_taxi_phase2`):**
  - Completed batch sizes: `100,000` and `250,000` across all 5 modes (`cpu_n1`, `cpu_nall`, `gpu_compute`, `gpu_transfer_predict`, `gpu_full_e2e`), 5 sessions, randomized execution order, `warmup=5`, `repeats=100` (`5,000` raw measurements total).
  - Failures recorded in `run_metadata.json`: none (`failures: []`).
- **Memory probe (`results/memory_probe/probe_summary.json`):**
  - Tested `100,000`, `250,000`, `500,000`, `1,000,000`, `2,000,000`, `4,000,000`, and `5,776,213` (full cleaned dataset) on `gpu_full_e2e` and `cpu_nall`. All succeeded (peak CUDA memory `2,833.75 MiB` at `5,776,213` rows). No OOM failure occurred.
- **CPU vs GPU preprocessing & training (`results/prep_train_cpu_gpu/prep_train_results.csv`):**
  - Completed all 7 sizes (`100,000` to `5,776,213`) on both CPU and GPU without failure.

---

## 5. Differences from the Zomato Phase 2 Method
1. **Zomato Phase 2 scripts:** `research/deliveriq_bench/worker.py`, `run_benchmark.py`, and `run_sessions.py` were already committed unedited at `3f09697`.
2. **Model `max_depth`:** `taxi_rf_model.joblib` uses `max_depth=16` (in addition to `n_estimators=100`, `min_samples_leaf=5`, `n_jobs=-1`, `random_state=42`) so the 100-tree forest trained on `4.62M` rows fits within `7.4 GiB` host RAM and `8,151 MiB` GPU VRAM (`501.7 MB` serialized).
3. **Input format:** `taxi_worker.py` reads Parquet via `pyarrow.parquet` instead of CSV via `pandas.read_csv`.
4. **Batch sizes in 5-session inference suite:** Tested `[100000, 250000]` instead of Zomato's `[1, 2, 4, 8, 16, 32, 128, 512, 1024, 4096, 8192]` because `cpu_n1` requires ~`2.3 s` (100k) and ~`5.9 s` (250k) per `predict()` call across 211 calls per session; larger sizes up to `5,776,213` were verified via `probe_memory.py` and `bench_prep_train_cpu_gpu.py`.
5. **Checkpointing & failure recording:** `run_taxi_benchmark.py` writes per-configuration JSONs to `out_dir/checkpoints/` and records any non-zero worker exit in `run_metadata.json` (`failures`).
6. **Missing items:** No standalone statistical post-processing script/report (equivalent to `research/deliveriq_bench/analysis/analyze_sessions.py`) was generated for `taxi_bench`.

---

## 6. Excluded Large Artifacts (Size & SHA-256)
Excluded from Git via `research/taxi_bench/.gitignore`:

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `research/taxi_bench/data/raw/yellow_tripdata_2024-01.parquet` | `49,961,641` | `c4d59da7bbc8abaeeeb1727947ee93d9891a71acb42854bd80db1571b2030510` |
| `research/taxi_bench/data/raw/yellow_tripdata_2024-02.parquet` | `50,349,284` | `c76c43c18c6c6664080dd920baab4928988d5786a6b65980792ca7cd796f9f20` |
| `research/taxi_bench/data/cleaned/yellow_taxi_2024_01_02_cleaned.parquet` | `35,048,257` | `307d8e933a4f8c8275abccc37e2929e9e32a47e416c8ea3ccabb4028550da216` |
| `research/taxi_bench/models/taxi_rf_model.joblib` | `526,065,636` | `5924dca6c6b4d076cdc5e077dae8c048fff55c473bbfa904e8697cc67ea3453b` |
