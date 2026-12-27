# DeliverIQ CPU vs. GPU Random Forest Inference Study — Final Paper Reference

**Document Role:** Single source of truth for drafting the research paper.  
**Primary Dataset (Authoritative):** **Phase 2 Multi-Session Suite** `20261225T125713Z_phase2` (5 independent sessions, 5 modes × 11 batch sizes × 100 measured repeats = **27,500** measured iterations).  
**Secondary / Exploratory Dataset:** **Phase 1 Pilot Suite** `20261223T142015Z_phase1_full` (35 configs, 1,050 rows) and follow-up `20261223T171207Z_phase1_small_batch_crossover` (20 configs, 600 rows).  
**Integrity Guarantee:** All numbers below are copied directly from verified CSV/JSON outputs and source code. No values are invented, no outliers are discarded, and no historical files or benchmark code were modified.

---

## 1. Research Title, Problem, Motivation, and Objectives

- **Working Research Title (Draft):** *End-to-End Evaluation of GPU-Accelerated Random Forest Inference in Production Tabular ML: Bottlenecks, Batch-Size Crossovers, and Multi-Session Statistical Rigor (DeliverIQ Case Study)*
- **Problem:** GPU tree-inference libraries (e.g., NVIDIA RAPIDS FIL / `nvforest`) report dramatic kernel speedups over CPU `scikit-learn`, yet real-world tabular inference services execute a full pipeline: raw tabular `DataFrame` → CPU imputation/scaling/one-hot encoding (`ColumnTransformer`) → host-to-device (H2D) copy → GPU forest traversal → device-to-host (D2H) copy. Isolated kernel benchmarks obscure CPU preprocessing bottlenecks, PCIe transfer overhead, cold-start initialization costs, CPU multi-core dispatch penalties, and tail-latency spikes.
- **Motivation:** Food-delivery ETA prediction (`DeliverIQ`) is a representative latency-sensitive tabular ML workload using a fitted `RandomForestRegressor` pipeline (`models/best_model.joblib`). Quantifying *where* time is actually spent across batch sizes 1 to 8,192 determines when GPU acceleration pays off in production.
- **Objectives:**
  1. Measure compute-only, transfer+predict, and full end-to-end (E2E) latency/throughput of `nvforest` vs. `scikit-learn` (`n_jobs=1` and `n_jobs=-1`) with strict numerical parity.
  2. Decompose E2E latency within the **same loop iteration** to quantify Amdahl's Law limits from CPU preprocessing without separate-loop artifacts.
  3. Characterize batch-size crossover points (GPU vs. CPU, and CPU multi-core vs. single-core).
  4. Quantify cold-start overhead and batch break-even amortization.
  5. Evaluate reproducibility and uncertainty across **5 independent randomized benchmark sessions** using session-cluster bootstrap 95% confidence intervals.

---

## 2. Research Contributions and Defensible Novelty

1. **Controlled End-to-End Decomposition of GPU Random Forest Serving:** Unlike compute-only microbenchmarks, we evaluate five explicit timing boundaries (`cpu_n1`, `cpu_nall`, `gpu_compute`, `gpu_transfer_predict`, `gpu_full_e2e`) on the exact same production `scikit-learn` pipeline (`ColumnTransformer` + `RandomForestRegressor`), isolating CPU preprocessing, H2D, GPU predict, and D2H in the **same iteration** (`research/deliveriq_bench/worker.py`).
2. **Empirical Quantification of the Amdahl's Law Bottleneck:** In Phase 2 same-loop measurements, CPU `ColumnTransformer` preprocessing consumes **84.5%–89.5%** of `gpu_full_e2e` latency across all batch sizes `1–8,192`, capping E2E speedup at **10.42x** (**465k rows/s**) even though GPU compute alone reaches **238.50x** (**11.54M rows/s**).
3. **Sub-Millimeter/Multi-Core Crossover Characterization:** We quantify the `scikit-learn` / `joblib` multi-core dispatch overhead (~45–55 ms fixed penalty), showing `n_jobs=-1` is **1.8×–8.8× slower** than `n_jobs=1` for batches `≤ 1,024` and only overtakes `n_jobs=1` between `batch_size=1,024` and `4,096`.
4. **Multi-Session, Order-Randomized Benchmarking Methodology:** Phase 2 replaces single-seed sequential runs with **5 independent sessions**, distinct data-sampling seeds, randomized execution order (`order_seed`), subprocess isolation per `(mode, batch_size)`, SHA-256 `input_hash` parity checks, and **session-cluster bootstrap 95% CIs** that preserve within-session correlation.
5. **Tail-Latency Diagnostics Without Outlier Deletion:** We document both Phase 1's Python Generation-2 cyclic GC pauses (`69.2–166.7 ms`, reproduced with `gc.disable()` ablation) and Phase 2 Session 4's simultaneous multi-stage burst (`iter=37–39`, `52.2–79.8 ms`), retaining all outliers in reported metrics.

*(Note: Novelty is framed as an empirical systems study and rigorous benchmarking methodology on a real-world tabular ML pipeline—not a new tree-traversal algorithm.)*

---

## 3. Dataset Details, Cleaning, and Preprocessing

- **Raw Dataset:** `data/Zomato_Dataset.csv` — **45,584 rows × 20 columns**.
- **Cleaned Dataset:** `data/cleaned_data.csv` — **41,944 rows × 25 columns** (verified via `models/metadata.json` and direct pandas inspection).
- **Target Variable:** `Time_taken (min)` (pickup-to-delivery duration in minutes).
- **Cleaning & Feature Engineering (`data_preprocessing.py`):**
  - Duplicate row removal and string whitespace stripping.
  - GPS sign correction (`abs()` on negative restaurant coordinates) and India bounding-box filter (`lat ∈ [6, 38]`, `lon ∈ [68, 98]`).
  - Impossible values converted to `NaN` for in-pipeline imputation: `Delivery_person_Ratings > 5` and `Delivery_person_Age < 18`.
  - Derived features: `distance_km` (Haversine great-circle distance), `prep_time_min` (parsed mixed `HH:MM`, `HH:MM:SS`, and Excel day-fraction formats with midnight wrap handling), `pickup_hour`, `day_of_week`, `is_weekend`.
  - Leakage control: IDs, raw dates, and raw coordinates are excluded from model features.
- **Model Features (15 raw → 32 transformed; `models/metadata.json`):**
  - **9 Numeric (`NUM_FEATURES`):** `Delivery_person_Age`, `Delivery_person_Ratings`, `distance_km`, `Vehicle_condition`, `multiple_deliveries`, `prep_time_min`, `pickup_hour`, `day_of_week`, `is_weekend`.
  - **6 Categorical (`CAT_FEATURES`):**
    - `Weather_conditions` (6): `Cloudy`, `Fog`, `Sandstorms`, `Stormy`, `Sunny`, `Windy`
    - `Road_traffic_density` (4): `High`, `Jam`, `Low`, `Medium`
    - `Type_of_order` (4): `Buffet`, `Drinks`, `Meal`, `Snack`
    - `Type_of_vehicle` (4): `bicycle`, `electric_scooter`, `motorcycle`, `scooter`
    - `Festival` (2): `No`, `Yes`
    - `City` (3): `Metropolitian`, `Semi-Urban`, `Urban`
- **Preprocessing Pipeline (`train_model.py`):** `ColumnTransformer(name="prep")` fit strictly on the 80% training split:
  - Numeric: `SimpleImputer(strategy="median")` → `StandardScaler()` (9 output cols).
  - Categorical: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")` (23 output cols).
  - Total transformed width: **`32` features** (`rf.n_features_in_ == 32`).

---

## 4. Random Forest Model Architecture and Configuration

- **Source:** `train_model.py`, `models/best_model.joblib` (**48,647,491 bytes / ~46.4 MiB**), `reports/model_comparison.csv`.
- **Selected Model:** `RandomForestRegressor` (best of 4 evaluated regressors on 80/20 split, `random_state=42`):

| Model | MAE (min) | MSE | RMSE (min) | Test R² | Train R² |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | **3.1508** | **15.6381** | **3.9545** | **0.8226** | **0.9076** |
| Gradient Boosting | 3.3269 | 17.3096 | 4.1605 | 0.8036 | 0.8076 |
| Decision Tree | 3.7636 | 22.7273 | 4.7673 | 0.7421 | 0.7422 |
| Linear Regression | 4.8443 | 37.0273 | 6.0850 | 0.5799 | 0.5818 |

- **Hyperparameters (`rf.get_params()`):** `n_estimators=100`, `criterion='squared_error'`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=5`, `max_features=1.0`, `bootstrap=True`, `n_jobs=-1`, `random_state=42`, `ccp_alpha=0.0`.
- **Fitted Structure:** **100 decision trees**, **675,068 total tree nodes**, **max tree depth = 33**, **`32` input features**.
- *(Note: `train_model.py` also fits a 2-cluster K-Means model with `silhouette=0.250` for the DeliverIQ app; it is unrelated to the RF inference benchmark.)*

---

## 5. GPU Inference Implementation and CPU Baseline

- **CPU Baseline (`predict.py`):** Lazy `joblib.load("models/best_model.joblib")`, single-row `predict_delivery_time(dict)` used by `api.py` (`/api/predict`) and `app.py` (Streamlit UI). In benchmarks, `worker.py` sets `rf.n_jobs=1` (`cpu_n1`) or `rf.n_jobs=-1` (`cpu_nall`) and casts preprocessed features to C-contiguous `np.float32`.
- **GPU Inference Module (`predict_gpu.py`):**
  - Thread-safe lazy initialization (`load_gpu_model()` guarded by `threading.Lock()`).
  - Loads the exact same `models/best_model.joblib` pipeline steps (`prep` and `rf`) and converts `rf` via `nvforest.load_from_sklearn(rf, device="gpu")`.
  - **Fail-fast design:** Raises `RuntimeError` if `cupy`/`nvforest`, CUDA device, or model load fails; never silently falls back to CPU.
  - Exposes `predict_batch_gpu(rows, chunk_size=100_000)` and `predict_delivery_time_gpu(inputs)`, returning 1D `np.float64` arrays via `gpu_out.get().ravel()`.
  - Verified by 13 unit tests in `test_predict_gpu.py` (single/batch/dict parity, unseen categories, sparse preprocessing branch, chunking, thread safety, error handling).
- **Benchmark Worker (`research/deliveriq_bench/worker.py`):** Independent of DeliverIQ application code (reads only `models/best_model.joblib`, `models/metadata.json`, and `data/cleaned_data.csv`).

---

## 6. Hardware and Software Environment

Source: `run_metadata.json` (identical across Phase 1 and Phase 2) and `requirements-gpu.txt`.

| Component | Specification |
|---|---|
| **OS** | `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43` (`wsl2: true`) |
| **CPU** | `AMD Ryzen 7 250 w/ Radeon 780M Graphics` (**16 logical cores**) |
| **System RAM (WSL2)** | `7.41 GiB` |
| **GPU** | `NVIDIA GeForce RTX 5050 Laptop GPU` (Compute Capability `12.0`, `8,151 MiB` VRAM, Driver `621.14`) |
| **Python** | `3.12.16` (`.venv-gpu/bin/python`) |
| **CPU ML Stack** | `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `joblib==1.6.0` |
| **GPU ML Stack** | `nvforest-cu13==26.12.0`, `libnvforest-cu13==26.12.0`, `treelite==4.8.1`, `cupy-cuda13x==14.3.0`, `rmm-cu13==26.12.0`, `pylibraft-cu13==26.12.0` |
| **CUDA Runtime Packages** | `cuda-toolkit==13.5.1`, `cuda-bindings==13.5.1`, `nvidia-cuda-runtime==13.5.76` (full 36-package pin in `requirements-gpu.txt`) |
| **GPU Telemetry** | `cuda_mem_used_mib` median `1,105.8 MiB` (`1,105.8–1,111.8 MiB`); `cupy_pool_total_mib` median `0.03 MiB`; **`pynvml: null` (unsupported on WSL2; `nvml_power_w`, `nvml_temp_c`, `nvml_gpu_util_pct` all empty)** |

---

## 7. Complete Benchmark Methodology and Fairness Measures

Source: `research/deliveriq_bench/run_benchmark.py`, `worker.py`, `run_sessions.py`, `README.md`.

### 7.1 Execution Modes & Exact Timing Boundaries
| Mode | Primary Metric | CPU Prep? | H2D/D2H? | Timing Boundary |
|---|---|---:|---:|---|
| `cpu_n1` | `cpu_predict_only_ms` | No* | No | Host `X_f32` → `rf.predict(X_f32, n_jobs=1)` |
| `cpu_nall` | `cpu_predict_only_ms` | No* | No | Host `X_f32` → `rf.predict(X_f32, n_jobs=-1)` |
| `gpu_compute` | `gpu_compute_only_ms` | No* | No | `sync` → VRAM `X_gpu` → `nvforest.predict(X_gpu)` → `sync` |
| `gpu_transfer_predict` | `gpu_transfer_predict_ms` | No* | Yes | `sync` → Host `X_f32` → `cp.asarray` → `nvforest.predict` → `.get().ravel()` → `sync` |
| `gpu_full_e2e` | `gpu_full_e2e_ms` | Yes | Yes | `sync` → Raw `DataFrame` → CPU prep+`float32` → `cp.asarray` → `nvforest.predict` → `.get().ravel()` → `sync` |

*\*In Phase 2, `cpu_n1` and `cpu_nall` record `preprocess_ms`, `cpu_predict_ms`, and `full_e2e_ms` in the **same E2E loop**; `gpu_full_e2e` records `preprocess_ms`, `h2d_ms`, `predict_ms`, `d2h_ms`, and `full_e2e_ms` in the **same E2E loop** with `cp.cuda.runtime.deviceSynchronize()` at every GPU stage boundary. In `gpu_transfer_predict`, primary `latency_ms` stays unsplit while stage breakdowns run separately.*

### 7.2 Fairness, Isolation, and Evolution from Phase 1 to Phase 2
- **Process Isolation:** Every `(mode, batch_size)` runs in a dedicated `subprocess.run` invocation of `worker.py` so CUDA contexts and allocator pools never leak across configurations.
- **Input & Precision Parity:** Identical rows sampled per `(session_id, batch_size)` via `np.random.default_rng(seed)` from `data/cleaned_data.csv`, cast to C-contiguous `np.float32`. `run_benchmark.py` asserts identical SHA-256 `input_hash` prefix across all 5 modes at every batch size.
- **Explicit CUDA Synchronization:** `cp.cuda.runtime.deviceSynchronize()` called before `t0` and after every GPU stage/loop end.
- **Key Phase 2 Methodological Upgrades over Phase 1:**
  1. **5 independent sessions** (`seed = 42, 1042, 2042, 3042, 4042`; **5 distinct `input_hash` sets** across sessions) instead of 1 seed (`42`).
  2. **Randomized execution order** per session (`order_seed = 542, 1542, 2542, 3542, 4542`), recorded in `run_metadata.json["execution_order"]`.
  3. **Same-loop stage timing** (eliminating Phase 1's separate-loop `105.76%` artifact) plus `cpu_predict_ms` for CPU E2E.
  4. **100 measured repeats** per config (`warmup=5`, **27,500** total rows across 55 configs × 5 sessions) instead of 30 repeats (`1,050` rows).
  5. **Session-cluster bootstrap 95% CIs** (`analyze_sessions.py`, 2,000 replicates) instead of treating correlated iterations as i.i.d.
  6. **Overwrite protection & safe resume** (`FileExistsError` guards + `--resume` in `run_sessions.py`).

### 7.3 Timer Overhead Note
`time.perf_counter_ns()` reads and intermediate `deviceSynchronize()` calls add small per-stage synchronization overhead (sub-0.1 ms order) inside `gpu_full_e2e`. Per-iteration additivity holds to floating-point precision in Phase 2 (`max |sum(stages) - full_e2e_ms| = 7.105e-15 ms` for `gpu_full_e2e`, `2.842e-14 ms` for CPU E2E). Because the median operator is non-additive, `median(A) + median(B)` may slightly differ from `median(A + B)`; stage percentage shares are therefore computed per iteration before taking medians.

---

## 8. Phase 1 Experimental Results (Pilot / Exploratory — Not Primary)

Source: `research/deliveriq_bench/results/20261223T142015Z_phase1_full/`, `20261223T171207Z_phase1_small_batch_crossover/`, `analysis/outputs/20261223T142015Z_phase1_full/FINAL_RESULTS_REFERENCE.md`.

- **Primary Phase 1 Run (`20261223T142015Z_phase1_full`):** 5 modes × 7 batch sizes (`1, 32, 128, 512, 1024, 4096, 8192`), `warmup=5`, `repeats=30`, `seed=42`, sequential order (35 configs, 1,050 rows).
  - Peak `gpu_compute`: `0.775 ms` (**10,563,528 rows/s**, **215.90x** vs `cpu_n1`, **95.09x** vs `cpu_nall`).
  - Peak `gpu_transfer_predict`: `1.007 ms` (**8,133,044 rows/s**, **166.22x** vs `cpu_n1`).
  - Peak `gpu_full_e2e`: `16.996 ms` (**481,986 rows/s**, **10.39x** vs `cpu_n1` E2E `176.597 ms`).
  - Batch-1 `gpu_full_e2e` anomaly: Median `12.356 ms` (**1.14x** vs `cpu_n1` `14.086 ms`), P95 `30.849 ms` (**0.56x**, losing to `cpu_n1` `17.240 ms`) due to a `166.66 ms` GC spike at `iter=27`.
  - Cold-start (`n=7`/mode): `cpu_n1` `1,248.66 ms`, `gpu_full_e2e` `2,920.40 ms` (`+1,671.75 ms` extra); break-even vs `cpu_n1`: `966.1` batches (`bs=1`), `108.7` (`bs=128`), `10.5` (`bs=8,192`).
  - Separate-loop stage artifact: `gpu_preprocess_ms` (`5.625 ms`) > `gpu_e2e_median_ms` (`5.319 ms`) at `bs=128` → **`105.76%`**.
- **Follow-Up Small-Batch Run (`20261223T171207Z_phase1_small_batch_crossover`):** `batch_size = 2, 4, 8, 16`, `warmup=5`, `repeats=30`, `seed=42` (20 configs, 600 rows).
  - `gpu_full_e2e` vs `cpu_n1` E2E (Med / P95 speedup): `bs=2`: `1.86x / 1.68x`; `bs=4`: `1.65x / 1.85x`; `bs=8`: `1.53x / 1.34x`; `bs=16`: `2.08x / 2.23x`.
- **Historical Early Validation Runs (Pre-Phase-1 Schema):** `20261223T141223Z_validate` and `20261223T141659Z_validate_v2` (2 batch sizes, 5 repeats; preserved but excluded from paper tables).

---

## 9. Phase 2 Experimental Results — Primary Authoritative Dataset

Source: `research/deliveriq_bench/results/20261225T125713Z_phase2_session_01_seed42` through `session_05_seed4042` (5 sessions × 55 configs × 100 repeats = **27,500 rows**).

### 9.1 Session Inventory
| Session ID | Run ID | Data Seed | Order Seed | Warmup | Repeats | Configs | Raw Rows | Max `abs_err` | `gpu_full_e2e > 50 ms` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `session_01` | `20261225T125713Z_phase2_session_01_seed42` | 42 | 542 | 5 | 100 | 55 | 5,500 | `3.553e-14` | 0 |
| `session_02` | `20261225T125713Z_phase2_session_02_seed1042` | 1042 | 1542 | 5 | 100 | 55 | 5,500 | `4.263e-14` | 0 |
| `session_03` | `20261225T125713Z_phase2_session_03_seed2042` | 2042 | 2542 | 5 | 100 | 55 | 5,500 | `4.974e-14` | 0 |
| `session_04` | `20261225T125713Z_phase2_session_04_seed3042` | 3042 | 3542 | 5 | 100 | 55 | 5,500 | `4.263e-14` | **3** (`bs=8192, iter=37–39`) |
| `session_05` | `20261225T125713Z_phase2_session_05_seed4042` | 4042 | 4542 | 5 | 100 | 55 | 5,500 | `4.263e-14` | 0 |

- **Integrity Verified:** 5 distinct `input_hash` values across sessions for every `batch_size`; 1 unique `input_hash` across all 5 modes inside each session; 0 failed subprocesses.

---

## 10. Latency, Throughput, Speedups, and Same-Loop Stage Breakdowns (Phase 2)

Source: `research/deliveriq_bench/analysis/outputs/20261225T125713Z_phase2/pooled_summary.csv`, `paired_comparisons.csv`, and `PHASE2_ANALYSIS_REPORT.md`.

### 10.1 Full E2E Latency & Throughput (Pooled, `n=500` per config)
| Batch Size | `cpu_n1` E2E Med / P95 (ms) | `cpu_nall` E2E Med / P95 (ms) | `gpu_full_e2e` Med [95% CI] / P95 (ms) | GPU E2E Throughput (rows/s) |
|---:|---:|---:|---|---:|
| 1 | 10.880 / 19.525 | 58.002 / 68.677 | **6.054** [5.376, 7.084] / 10.135 | 165 |
| 2 | 11.868 / 20.874 | 54.791 / 67.864 | **6.037** [5.604, 7.216] / 9.428 | 331 |
| 4 | 11.804 / 17.651 | 53.341 / 68.172 | **6.197** [5.687, 7.281] / 10.294 | 645 |
| 8 | 11.922 / 20.861 | 53.377 / 67.314 | **5.854** [5.458, 8.316] / 10.219 | 1,367 |
| 16 | 13.968 / 20.378 | 52.939 / 65.830 | **6.130** [5.602, 7.258] / 9.238 | 2,610 |
| 32 | 15.319 / 23.446 | 53.568 / 68.065 | **5.816** [5.505, 6.096] / 8.655 | 5,502 |
| 128 | 19.299 / 30.876 | 63.109 / 74.822 | **6.790** [6.036, 8.493] / 10.759 | 18,851 |
| 512 | 33.838 / 48.514 | 82.555 / 99.018 | **6.663** [6.420, 7.148] / 10.663 | 76,846 |
| 1024 | 46.222 / 66.886 | 83.885 / 97.618 | **7.419** [6.943, 9.151] / 13.362 | 138,018 |
| 4096 | 108.934 / 150.213 | 89.343 / 107.693 | **12.379** [11.476, 13.429] / 16.888 | 330,889 |
| 8192 | 183.382 / 217.033 | 92.408 / 112.422 | **17.601** [17.137, 19.208] / 25.053 | **465,420** |

### 10.2 Predict-Only / GPU Compute & Transfer+Predict (Selected Key Batch Sizes)
| Batch Size | `cpu_n1` Med (ms) | `cpu_nall` Med (ms) | `gpu_compute` Med [95% CI] (ms) / rows/s | `gpu_transfer_predict` Med [95% CI] (ms) / rows/s |
|---:|---:|---:|---|---|
| 1 | 5.969 | 52.163 | **0.173** [0.160, 0.224] / 5,770 | **0.418** [0.395, 0.446] / 2,391 |
| 32 | 9.083 | 45.474 | **0.290** [0.233, 0.427] / 110,198 | **0.413** [0.373, 0.452] / 77,566 |
| 128 | 13.383 | 55.162 | **0.227** [0.206, 0.274] / 563,869 | **0.460** [0.442, 0.484] / 278,084 |
| 512 | 26.549 | 73.844 | **0.233** [0.214, 0.450] / 2,198,321 | **0.448** [0.373, 0.510] / 1,141,850 |
| 1024 | 39.217 | 74.491 | **0.233** [0.225, 0.242] / 4,393,172 | **0.473** [0.448, 0.550] / 2,162,993 |
| 4096 | 101.654 | 75.348 | **0.477** [0.461, 0.487] / 8,578,181 | **0.718** [0.672, 0.886] / 5,707,975 |
| 8192 | 169.238 | 75.399 | **0.710** [0.692, 0.755] / **11,544,890** | **1.051** [1.015, 1.137] / **7,791,364** |

*(Full 11-batch-size table is in `analysis/outputs/20261225T125713Z_phase2/session_statistical_report.md`.)*

### 10.3 Same-Loop Stage-Wise Breakdown (`gpu_full_e2e`, Phase 2 Pooled `n=500`/bs)
| Batch Size | E2E Med (ms) | CPU Preprocess Med / Share | H2D Med (ms) | GPU Predict Med (ms) | D2H Med (ms) | GPU Stages Sum Med / Share |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.054 | 5.115 ms / **85.0%** | 0.356 | 0.379 | 0.181 | 0.941 ms / **15.0%** |
| 2 | 6.037 | 5.127 ms / **85.2%** | 0.345 | 0.388 | 0.178 | 0.937 ms / **14.8%** |
| 4 | 6.197 | 5.221 ms / **84.8%** | 0.354 | 0.417 | 0.182 | 0.978 ms / **15.2%** |
| 8 | 5.854 | 4.939 ms / **85.2%** | 0.330 | 0.389 | 0.179 | 0.912 ms / **14.8%** |
| 16 | 6.130 | 5.180 ms / **84.5%** | 0.341 | 0.412 | 0.187 | 0.941 ms / **15.5%** |
| 32 | 5.816 | 4.873 ms / **84.7%** | 0.322 | 0.401 | 0.180 | 0.921 ms / **15.3%** |
| 128 | 6.790 | 5.757 ms / **84.9%** | 0.363 | 0.444 | 0.191 | 1.027 ms / **15.1%** |
| 512 | 6.663 | 5.663 ms / **85.6%** | 0.347 | 0.428 | 0.191 | 0.984 ms / **14.4%** |
| 1024 | 7.419 | 6.382 ms / **87.0%** | 0.358 | 0.434 | 0.192 | 0.998 ms / **13.0%** |
| 4096 | 12.379 | 10.857 ms / **88.2%** | 0.518 | 0.708 | 0.218 | 1.477 ms / **11.8%** |
| 8192 | 17.601 | 15.747 ms / **89.5%** | 0.648 | 0.954 | 0.226 | 1.862 ms / **10.5%** |

- **CPU E2E Same-Loop Check (selected batches):** `cpu_n1` `bs=1`: `prep=5.109 ms`, `cpu_pred=5.797 ms` (`e2e=10.880 ms`); `bs=8192`: `prep=15.343 ms`, `cpu_pred=167.416 ms` (`e2e=183.382 ms`). `cpu_nall` `bs=1`: `prep=7.125 ms`, `cpu_pred=50.418 ms` (`e2e=58.002 ms`); `bs=8192`: `prep=18.576 ms`, `cpu_pred=73.531 ms` (`e2e=92.408 ms`).

---

## 11. 95% Bootstrap Confidence Intervals and Statistical Interpretation

Source: `research/deliveriq_bench/analysis/outputs/20261225T125713Z_phase2/paired_comparisons.csv`.

### 11.1 Session-Paired Speedup Summary (`S=5` independent sessions, 2,000 cluster bootstrap replicates)
| Batch Size | E2E: `gpu_full_e2e` vs `cpu_n1` [95% CI] | E2E: `gpu_full_e2e` vs `cpu_nall` [95% CI] | Compute: vs `cpu_n1` [95% CI] | T+P: vs `cpu_n1` [95% CI] |
|---:|---|---|---|---|
| 1 | **1.80x** [1.49x, 2.47x] | **9.58x** [8.31x, 10.71x] | **34.44x** [24.74x, 39.26x] | **14.27x** [13.30x, 15.47x] |
| 32 | **2.63x** [2.41x, 3.01x] | **9.21x** [8.73x, 9.60x] | **31.28x** [22.54x, 39.11x] | **22.02x** [18.68x, 25.69x] |
| 128 | **2.84x** [2.64x, 3.11x] | **9.29x** [7.86x, 10.26x] | **58.95x** [50.07x, 65.04x] | **29.07x** [27.28x, 30.60x] |
| 512 | **5.08x** [4.58x, 5.66x] | **12.39x** [11.46x, 13.04x] | **113.99x** [57.01x, 143.58x] | **59.21x** [52.87x, 71.45x] |
| 1024 | **6.23x** [4.98x, 7.29x] | **11.31x** [9.41x, 11.99x] | **168.25x** [160.35x, 181.85x] | **82.84x** [70.66x, 94.84x] |
| 4096 | **8.80x** [8.19x, 10.21x] | **7.22x** [7.02x, 7.61x] | **212.89x** [200.07x, 238.33x] | **141.66x** [122.49x, 154.97x] |
| 8192 | **10.42x** [9.56x, 10.82x] | **5.25x** [4.80x, 5.63x] | **238.50x** [227.10x, 246.24x] | **160.96x** [152.80x, 165.70x] |

- **Exact Wilcoxon Limitation ($S=5$):** With $S=5$ independent sessions, a two-sided paired Wilcoxon signed-rank test on session medians has a mathematical minimum achievable $p$-value of $2 / 2^5 = \mathbf{0.0625}$. Every single comparison (88/88 rows) achieved `p = 0.0625`, indicating **unanimous directional agreement across all 5 sessions**, *not* traditional $\alpha=0.05$ significance. Report the 95% session-cluster bootstrap CIs and unanimous session consistency rather than claiming $p < 0.05$.

---

## 12. Cold-Start Performance and Amortization Findings (Phase 2)

Source: Direct aggregation over Phase 2 `summary.csv` (`n=55` subprocess loads per mode) and `raw_measurements.csv`.

- **Measured Cold-Start Overhead:**
  - `cpu_n1`: `joblib_load_ms` median **1,252.08 ms** (range `1,084.81–1,990.97 ms`).
  - `cpu_nall`: `joblib_load_ms` median **1,233.21 ms** (range `1,131.34–2,272.05 ms`).
  - `gpu_compute`: `joblib` **1,219.40 ms** + `gpu_model_load_ms` **1,567.93 ms**; median total **2,869.41 ms**.
  - `gpu_transfer_predict`: `joblib` **1,240.15 ms** + `gpu_model_load_ms` **1,657.40 ms**; median total **3,010.95 ms**.
  - `gpu_full_e2e`: `joblib` **1,249.63 ms** + `gpu_model_load_ms` **1,563.46 ms**; median total **2,870.36 ms**.
- **Extra GPU Cold-Start Penalty:** **`+1,618.28 ms`** vs `cpu_n1` and **`+1,637.16 ms`** vs `cpu_nall`.
- **Break-Even Amortization (`gpu_full_e2e` vs. CPU E2E medians):**
  - `bs=1`: **335.3 batches** (335 rows) vs `cpu_n1` | **31.5 batches** vs `cpu_nall`
  - `bs=32`: **170.3 batches** (5,450 rows) vs `cpu_n1` | **34.3 batches** vs `cpu_nall`
  - `bs=128`: **129.4 batches** (16,559 rows) vs `cpu_n1` | **29.1 batches** vs `cpu_nall`
  - `bs=512`: **59.6 batches** (30,490 rows) vs `cpu_n1` | **21.6 batches** vs `cpu_nall`
  - `bs=1024`: **41.7 batches** (42,706 rows) vs `cpu_n1` | **21.4 batches** vs `cpu_nall`
  - `bs=4096`: **16.8 batches** (68,650 rows) vs `cpu_n1` | **21.3 batches** vs `cpu_nall`
  - `bs=8192`: **9.8 batches** (79,967 rows) vs `cpu_n1` | **21.9 batches** vs `cpu_nall`

---

## 13. CPU Parallelization Findings (`cpu_nall` vs. `cpu_n1`)

- In Phase 2 (`paired_comparisons.csv`), `cpu_nall` (`n_jobs=-1`, 16 logical cores) is **slower** than `cpu_n1` (`n_jobs=1`) for every batch size from `1` to `1,024`:
  - Predict-only: `0.11x` (`bs=1`, ~9× slower) to `0.53x` (`bs=1,024`, ~1.9× slower).
  - Full E2E: `0.19x` (`bs=1`) to `0.55x` (`bs=1,024`).
- Crossover occurs between `batch_size=1,024` and `4,096` (Phase 1 log2-interpolated crossover: `~2,208` predict-only / `~2,507` E2E).
- At `bs=4,096`: `cpu_nall` achieves **1.35x [1.29x, 1.43x]** predict-only (**1.22x [1.15x, 1.38x]** E2E).
- At `bs=8,192`: `cpu_nall` achieves **2.24x [2.03x, 2.30x]** predict-only (**1.98x [1.90x, 2.02x]** E2E).
- **Takeaway:** Always compare GPU against `n_jobs=1` for small/medium batches; comparing only against `n_jobs=-1` inflates apparent GPU speedups by ~5–9×.

---

## 14. GC Investigation (Phase 1) and Session 4 Anomalies (Phase 2)

- **Phase 1 Periodic Spikes (Confirmed Python Gen-2 GC):** Every `gpu_full_e2e` batch size in Phase 1 exhibited a single extreme spike of `69.17–166.66 ms` (`iter=27` at `bs=1, 32`; `iter=21` at `bs=128–8,192`). In a controlled `batch_size=128` test documented in `validation_report.md`:
  - GC enabled: Gen-2 collections fired (`48.94 ms`, `82.47 ms`), producing a **90.13 ms** spike.
  - `gc.disable()`: Spike disappeared completely (`max = 11.76 ms`).
- **Phase 2 Session 4 Burst (`batch_size=8192`, `iter=37–39`, `order_index=6`):**
  - 4 of 5 Phase 2 sessions had **0** `gpu_full_e2e` iterations `> 50 ms`.
  - Session 4 recorded **3 consecutive spikes** slowing **both CPU and GPU stages simultaneously**:
    - `iter=37`: `full_e2e_ms=52.207` (`preprocess=40.045`, `h2d=0.685`, `predict=10.900`, `d2h=0.577`)
    - `iter=38`: `full_e2e_ms=79.788` (`preprocess=49.740`, `h2d=13.493`, `predict=15.957`, `d2h=0.598`)
    - `iter=39`: `full_e2e_ms=59.440` (`preprocess=49.421`, `h2d=0.953`, `predict=8.640`, `d2h=0.426`)
    - Recovered immediately: `iter=40` (`25.510 ms`), `iter=41` (`20.716 ms`).
  - Other 97 normal iterations in `session_04`: `full_e2e_ms` median `17.743 ms` (`preprocess` `15.733 ms`, `predict` `0.979 ms`).
  - **Diagnosis:** Simultaneous multi-stage slowdown across CPU preprocessing, H2D, and GPU predict indicates a transient host/OS/WSL2 scheduling, memory-pressure, or thermal/DVFS stall rather than a single-stage Python GC pause. Exact root cause is unconfirmed due to missing OS/`pynvml` telemetry under WSL2. All 3 spikes are **retained untouched**.

---

## 15. Prediction Accuracy and CPU/GPU Parity

- **Offline Regression Accuracy (`reports/model_comparison.csv`):** Random Forest `MAE=3.1508 min`, `RMSE=3.9545 min`, `R²=0.8226` (test split), `Train R²=0.9076`.
- **Numerical Parity (`max_abs_err_vs_cpu`):**
  - **Phase 1 (35 configs):** max `3.552714e-14` (`float32`/`float64` precision).
  - **Phase 2 (275 configs / 27,500 rows):** max `4.973799e-14` (per-session max `3.553e-14` to `4.974e-14`).
  - **Unit Tests (`test_predict_gpu.py`):** 13/13 passed; single/batch/unseen-category parity `≤ 1.42e-14`.

---

## 16. Limitations, Threats to Validity, and Future Work

1. **WSL2 Virtualization & Missing Power/Thermal Telemetry:** `pynvml` returns `null` under WSL2; power efficiency (rows/Joule), GPU clock throttling, and host scheduler preemption cannot be directly measured.
2. **Statistical Power at $S=5$ Sessions:** Two-sided paired Wilcoxon floor is `p = 0.0625`; increasing to $S \ge 6$–$10$ sessions would enable $p < 0.05$ (`S=6` allows `0.03125`).
3. **Single Hardware Platform:** Tested on one laptop system (`AMD Ryzen 7 250`, `RTX 5050 Laptop GPU`, `7.41 GiB` WSL2 RAM). Desktop/datacenter GPUs (e.g., A100/L4/H100) and native Linux will shift transfer/compute ratios.
4. **Single Dataset & Model:** One tabular dataset (`41,944` cleaned rows, `32` transformed features) and one `RandomForestRegressor` (`n_estimators=100`, `675,068` nodes). Larger ensembles, deeper trees, or wider feature matrices would increase GPU compute advantage.
5. **Repeated Identical Batch Per Subprocess:** Within a session's subprocess, the same `batch_df` is repeated 100 times (favorable to CPU L1/L2/L3 cache reuse), though Phase 2 mitigates cross-session bias via 5 distinct seeds.
6. **Future Work:** Native Linux power/thermal profiling; GPU-side/fused preprocessing (cuDF/cuML) to break the 84.5%–89.5% CPU bottleneck; batch sizes `> 8,192` exercising `predict_gpu.py` chunking (`100,000`); model-size scaling (`n_estimators` sweep); `S ≥ 10` sessions; explicit `gc.disable()` production serving evaluation.

---

## 17. Important Tables, Figures, and Source Files

| Artifact | Path (relative to `DeliverIQ/`) | Dataset |
|---|---|---|
| **Phase 2 Analysis Report** | `research/deliveriq_bench/analysis/outputs/20261225T125713Z_phase2/PHASE2_ANALYSIS_REPORT.md` | Phase 2 |
| **Phase 2 Statistical Tables (MD)** | `research/deliveriq_bench/analysis/outputs/20261225T125713Z_phase2/session_statistical_report.md` | Phase 2 |
| **Phase 2 Pooled / Per-Session / Paired CSVs** | `research/deliveriq_bench/analysis/outputs/20261225T125713Z_phase2/{pooled_summary,per_session_summary,paired_comparisons}.csv` | Phase 2 |
| **Phase 2 Raw Session Directories (×5)** | `research/deliveriq_bench/results/20261225T125713Z_phase2_session_0{1..5}_seed{42,1042,2042,3042,4042}/` | Phase 2 |
| **Phase 1 Reference & Validation Reports** | `research/deliveriq_bench/analysis/outputs/20261223T142015Z_phase1_full/{FINAL_RESULTS_REFERENCE,phase1_statistical_analysis,validation_report}.md` | Phase 1 |
| **Phase 1 Figures (300 DPI, 6 PNGs)** | `research/deliveriq_bench/analysis/outputs/20261223T142015Z_phase1_full/figures/fig{1..6}_*.png` | Phase 1 *(no Phase 2 figures generated yet)* |
| **Framework & Environment** | `research/deliveriq_bench/{run_benchmark,worker,run_sessions}.py`, `analysis/analyze_sessions.py`, `requirements-gpu.txt` | Code/Env |
| **Audit & Checklist** | `RESEARCH_AUDIT.md`, `PRE_EXPERIMENT_CHECKLIST.md` | QA Docs |
| **Application & Model** | `data_preprocessing.py`, `train_model.py`, `predict.py`, `predict_gpu.py`, `test_predict_gpu.py`, `models/metadata.json`, `reports/model_comparison.csv` | App/Model |

---

## 18. Suggested Paper Structure

1. **Abstract** — Problem, 5-session methodology, headline numbers (`11.54M rows/s` compute, `238.5x` compute speedup, `10.42x` E2E speedup, `84.5%–89.5%` CPU preprocessing bottleneck, `335→9.8` batches cold-start break-even).
2. **Introduction** — Motivation for end-to-end GPU tabular inference evaluation; contributions bullet list.
3. **Background & Related Work** — CPU vs. GPU tree traversal (`scikit-learn`, Treelite, RAPIDS FIL/`nvforest`), Amdahl's Law in ML serving, benchmarking pitfalls (GC, multi-core dispatch, correlated repeats).
4. **System & Experimental Methodology** — DeliverIQ dataset/model, `predict_gpu.py`, 5 timing boundaries, same-loop decomposition, subprocess isolation, randomization, session-cluster bootstrap.
5. **Results** — Latency/throughput scaling, paired speedups with 95% CIs, same-loop stage breakdown, CPU `n_jobs=-1` vs `n_jobs=1` crossover, cold-start amortization, numerical parity, Phase 1 vs. Phase 2 consistency.
6. **Tail-Latency Diagnostics & Anomalies** — Phase 1 Gen-2 GC ablation vs. Phase 2 Session 4 multi-stage burst (retained outliers).
7. **Threats to Validity, Limitations & Future Work** — WSL2, `S=5` Wilcoxon floor, single laptop/dataset/model, fused GPU preprocessing roadmap.
8. **Conclusion** — Actionable deployment guidance (when to use CPU `n=1`, CPU `n=-1`, or GPU `nvforest`).

---

## 19. Details Still Requiring Literature Research or Author Confirmation

- **Literature Citations Needed:** Related work papers on GPU decision-forest inference (RAPIDS FIL, Treelite, Hummingbird, cuDF/cuML end-to-end pipelines), Amdahl's Law in ML inference serving, and cluster-bootstrap benchmarking methodology (e.g., Hoefler & Belli).
- **Author Confirmation Needed:**
  - Final paper title, author list, affiliations, and target venue/formatting (IEEE/ACM/Springer).
  - Whether to generate **Phase 2 publication figures** (300 DPI) mirroring Phase 1's `fig1–fig6` (currently only Phase 1 PNGs exist).
  - Whether to cite the original Zomato dataset source/Kaggle attribution and exact license.
  - Whether to run an optional native-Linux / datacenter GPU verification or `S ≥ 6–10` session extension prior to submission.
