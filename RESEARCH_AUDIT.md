# DeliverIQ CPU–GPU Research Study: Read-Only Repository Audit

**Audit Date:** 2026-12-25  
**Scope:** Read-only inspection of benchmark harness, raw CSVs/metadata, statistical analysis, figure generation, dataset/model configuration, and CPU/GPU inference code. No existing files were modified and no benchmarks were rerun.

---

## 1. Existing Assets and Paths

### 1.1 Benchmark Harness (`research/deliveriq_bench/`)
- [run_benchmark.py](research/deliveriq_bench/run_benchmark.py) — Subprocess-isolated orchestrator (`worker.py` per `(mode, batch_size)`), verifies `input_hash` parity, writes `raw_measurements.csv`, `summary.csv`, and `run_metadata.json`.
- [worker.py](research/deliveriq_bench/worker.py) — Single-experiment worker implementing 5 modes (`cpu_n1`, `cpu_nall`, `gpu_compute`, `gpu_transfer_predict`, `gpu_full_e2e`), CUDA `deviceSynchronize()` boundaries, separate preprocessing and H2D/predict/D2H stage-breakdown loops, and WSL2-safe GPU telemetry.
- [README.md](research/deliveriq_bench/README.md) — Benchmark design rules, mode definitions, and usage instructions.

### 1.2 Raw Benchmark Results & Metadata (`research/deliveriq_bench/results/`)
| Run Directory | Scope | Status / Notes |
|---|---|---|
| `results/20261223T141223Z_validate/` | 3 modes (`cpu`, `gpu_compute`, `gpu_e2e`), batch sizes `1, 128`, `warmup=2, repeats=5` | Early pre-refactor schema (`cpu_n_jobs=-1`) |
| `results/20261223T141659Z_validate_v2/` | 5 modes, batch sizes `1, 128`, `warmup=2, repeats=5` | Pre-Phase-1 schema validation |
| `results/20261223T142015Z_phase1_full/` | 5 modes × 7 batch sizes (`1, 32, 128, 512, 1024, 4096, 8192`), `warmup=5, repeats=30` | **Primary dataset** (35 configs, 1,050 rows) |
| `results/20261223T171207Z_phase1_small_batch_crossover/` | 5 modes × 4 batch sizes (`2, 4, 8, 16`), `warmup=5, repeats=30` | **Follow-up crossover dataset** (20 configs, 600 rows) |

Each run directory contains `raw_measurements.csv`, `summary.csv`, and `run_metadata.json`.

### 1.3 Statistical Analysis & Figures (`research/deliveriq_bench/analysis/`)
- [analyze_phase1.py](research/deliveriq_bench/analysis/analyze_phase1.py) — Computes integrity checks, 35-config descriptive/normality/outlier stats, 56 pairwise comparisons, E2E stage decomposition, cold-start amortization, log2 crossover interpolation, and generates 6 figures (300 DPI).
- Outputs under `analysis/outputs/20261223T142015Z_phase1_full/`:
  - Reports: `FINAL_RESULTS_REFERENCE.md`, `phase1_statistical_analysis.md`, `validation_report.md`, `analysis_summary.json`
  - Tables (`tables/`): `all_35_configs_detailed.csv`, `pairwise_comparisons.csv`, `e2e_stage_decomposition.csv`, `cold_start_summary.csv`, `cold_start_amortization.csv`, `iter0_vs_rest.csv`
  - Figures (`figures/`): `fig1_latency_scaling.png`, `fig2_throughput_scaling.png`, `fig3_speedup_curves.png`, `fig4_e2e_stage_breakdown.png`, `fig5_variability_and_outliers.png`, `fig6_cold_start_amortization.png`

### 1.4 Dataset, Model Training & Inference (`./`)
- Data: [data/Zomato_Dataset.csv](data/Zomato_Dataset.csv) (45,584 × 20), [data/cleaned_data.csv](data/cleaned_data.csv) (41,944 × 25)
- Pipeline & Training: [data_preprocessing.py](data_preprocessing.py), [train_model.py](train_model.py), [models/best_model.joblib](models/best_model.joblib), [models/metadata.json](models/metadata.json), [reports/model_comparison.csv](reports/model_comparison.csv)
- Inference & App: [predict.py](predict.py), [predict_gpu.py](predict_gpu.py), [test_predict_gpu.py](test_predict_gpu.py), [api.py](api.py), [app.py](app.py), [requirements.txt](requirements.txt)

---

## 2. Verified Facts and Missing Information

### 2.1 Dataset, Features, Preprocessing, and RF Configuration
- **Dataset Size:** `Zomato_Dataset.csv` has **45,584 rows × 20 columns**; after deduplication and India GPS bounds filtering in `data_preprocessing.py`, `cleaned_data.csv` has **41,944 rows × 25 columns**.
- **Features (15 raw → 32 transformed):**
  - 9 numeric (`NUM_FEATURES`): `Delivery_person_Age`, `Delivery_person_Ratings`, `distance_km`, `Vehicle_condition`, `multiple_deliveries`, `prep_time_min`, `pickup_hour`, `day_of_week`, `is_weekend`.
  - 6 categorical (`CAT_FEATURES`): `Weather_conditions` (6), `Road_traffic_density` (4), `Type_of_order` (4), `Type_of_vehicle` (4), `Festival` (2), `City` (3).
  - `ColumnTransformer` (`prep`): numeric `SimpleImputer(strategy="median")` + `StandardScaler()`; categorical `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`, yielding **`32` dense/sparse features** (`rf.n_features_in_ == 32`).
- **Random Forest Configuration (`models/best_model.joblib`):**
  - `RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_depth=None, max_features=1.0, bootstrap=True, n_jobs=-1, random_state=42)`.
  - Verified fitted structure: **100 trees**, **675,068 total tree nodes**, **max tree depth = 33**.
  - Offline 80/20 test metrics (`reports/model_comparison.csv`): `MAE=3.1508`, `RMSE=3.9545`, `R2=0.8226` (`Train R2=0.9076`).

### 2.2 Statistical Analysis & Welch Comparator Source
- In `analyze_phase1.py` (`compute_pairwise_comparisons`), 8 comparison pairs × 7 batch sizes = **56 pairwise comparisons** are computed using:
  - Non-parametric: `scipy.stats.mannwhitneyu(x, y, alternative="two-sided")` (`mann_whitney_u`, `mann_whitney_p`) and `cliffs_delta(x, y)`.
  - Parametric Welch comparator: **`scipy.stats.ttest_ind(x, y, equal_var=False)`** (`welch_t_p`).
  - Normality & spread (`compute_detailed_35_configs`): `scipy.stats.shapiro(lat)` (`shapiro_p`), `scipy.stats.skew(lat)`, `cv_pct`, `robust_cv_pct` (`IQR / median`), and 1.5×IQR upper outlier counts.

### 2.3 Figure Generation Details (Especially Figures 3 and 4)
- **Figure 3 (`plot_fig3_speedup_curves` in `analyze_phase1.py`):**
  - **Panel A (log-y):** Plots `median_speedup_x` for `gpu_compute` and `gpu_transfer_predict` vs. `cpu_n1` and `cpu_nall`, plus `cpu_nall` vs. `cpu_n1` (`1.0x` parity line).
  - **Panel B (linear-y):** Plots `gpu_full_e2e` vs. `cpu_n1` (both `median_speedup_x` and `p95_speedup_x`), `gpu_full_e2e` vs. `cpu_nall` (`median_speedup_x`), and `cpu_nall` vs. `cpu_n1` E2E (`median_speedup_x`).
- **Figure 4 (`plot_fig4_e2e_stage_breakdown` in `analyze_phase1.py`):**
  - **Panel A:** Stacked bars of `gpu_preprocess_ms`, `gpu_h2d_ms`, `gpu_predict_ms`, `gpu_d2h_ms`, and `max(gpu_unsplit_residual_ms, 0)` from `e2e_stage_decomposition.csv`.
  - **Panel B:** Percentage share of `gpu_e2e_median_ms` (`prep_pct`, `gpu_pct`, `res_pct`).
  - **Verified Caveat:** `preprocess_ms` and `h2d_ms`/`predict_ms`/`d2h_ms` are measured in **separate loops** from the unsplit `full_e2e_ms` loop (`worker.py`). Consequently, at `batch_size=128`, `gpu_preprocess_ms` (`5.625 ms`) exceeds `gpu_e2e_median_ms` (`5.319 ms`), producing **`105.76%`** CPU preprocess share in Panel B.

### 2.4 Existing CPU/GPU Inference Implementations
- **CPU (`predict.py`):** Single-row `predict_delivery_time(dict)` using lazy `joblib.load("models/best_model.joblib")`. Used by `api.py` (`/api/predict`) and `app.py` (Streamlit UI).
- **GPU (`predict_gpu.py`):** Thread-safe lazy `load_gpu_model()` initializing `nvforest.load_from_sklearn(rf, device="gpu")` (explicit `RuntimeError` on failure, no CPU fallback). Exposes `predict_batch_gpu(rows, chunk_size=100_000)` and `predict_delivery_time_gpu(inputs)`. Note that `predict_gpu.py` passes host `np.float32` array directly to `gpu_model.predict(features_f32)` and calls `.get().ravel()`.
- **Tests (`test_predict_gpu.py`):** 13 `unittest` cases covering lazy init reuse, thread safety, single/batch DataFrame/dict parity vs. CPU, unseen categories, missing columns, input validation, chunking, empty batch, sparse preprocessing branch, and error handling.

### 2.5 Missing Information
- **Environment Lockfile:** `requirements.txt` does not include `nvforest-cu13`, `cupy-cuda13x`, `treelite`, or `scipy`; there is no `requirements-gpu.txt` or `pip freeze` lockfile for `.venv-gpu`.
- **Unpersisted Validation Scripts:** `validation_report.md` reports Holm-Bonferroni correction (56/56), Levene's test (38/56), lag-1 autocorrelation (15/35), and a controlled `gc.disable()` reproduction at `batch_size=128`, as well as small-batch crossover metrics (`20261223T171207Z_phase1_small_batch_crossover`). None of these checks are implemented in `analyze_phase1.py` or another committed script.
- **Hardware Telemetry & Baselines:** `pynvml` is `null` on WSL2 (`nvml_power_w`, `nvml_temp_c`, `nvml_gpu_util_pct` all empty). Only `seed=42`, one RF model (`n_estimators=100`), WSL2 (`7.41 GiB` RAM), and batch sizes `≤ 8,192` were evaluated.

---

## 3. Reproducibility Issues

1. **Broken Default Path After Consolidation:** `DEFAULT_DELIVERIQ_DIR` in both `run_benchmark.py` and `worker.py` is `Path(__file__).resolve().parent.parent / "DeliverIQ"`, which resolves to `DeliverIQ/research/DeliverIQ` inside the consolidated repo unless `--deliveriq-dir ../..` is passed manually.
2. **Hardcoded Analysis Target:** `analyze_phase1.py` hardcodes `RUN_ID = "20261223T142015Z_phase1_full"` and `BATCH_SIZES = [1, 32, 128, 512, 1024, 4096, 8192]`, preventing out-of-the-box re-analysis of `20261223T171207Z_phase1_small_batch_crossover` or future runs via CLI flags.
3. **Missing GPU Dependency Manifest:** Independent reproduction requires exact versions from `run_metadata.json` (`python 3.12.16`, `nvforest-cu13 26.12.0`, `cupy-cuda13x 14.3.0`, `treelite 4.8.1`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `numpy 2.5.5`, `pandas 3.1.2`), which are not captured in a `requirements-gpu.txt` file.
4. **Missing Diagnostic/Statistical Scripts:** Holm-Bonferroni, Levene's test, lag-1 autocorrelation, and the `gc.disable()` ablation cited in `validation_report.md` cannot be reproduced from committed scripts.
5. **Separate-Loop Stage Timing Artifact (Figure 4):** Measuring `preprocess_ms` and `h2d/predict/d2h` outside the unsplit `full_e2e_ms` loop allows stage sums to exceed 100% of E2E latency (`105.76%` at `batch_size=128`), complicating Amdahl's Law visual interpretation.
6. **Repeated Identical Batch & Statistical Assumptions:** `worker.py` reuses the same `batch_df` across all 30 repeats (optimistic CPU cache reuse), uses a single seed (`42`), and exhibits positive lag-1 autocorrelation in 15/35 configs (`r = 0.375–0.819`) alongside non-normality in 30/35 configs.

---

## 4. Recommended Implementation Priorities

1. **P1 — Reproducible Environment & Path Fixes (Low Effort, High Impact):**
   - Add `research/deliveriq_bench/requirements-gpu.txt` (pinned from `run_metadata.json`).
   - Fix `DEFAULT_DELIVERIQ_DIR` in `run_benchmark.py` and `worker.py` to auto-detect `DeliverIQ` (`BENCH_DIR.parent.parent` when inside `research/deliveriq_bench`).
   - Parameterize `analyze_phase1.py` with `--run-id` / `--results-dir` CLI arguments.
2. **P2 — Persist Statistical & GC Validation Scripts (Medium Effort, High Rigor):**
   - Add Levene's test, Holm-Bonferroni adjusted $p$-values, and lag-1 autocorrelation diagnostics directly into `analyze_phase1.py` (or a dedicated `validate_stats.py` script), plus a CLI flag (`--disable-gc`) in `worker.py` to make the Gen-2 GC ablation reproducible.
   - Generate a unified crossover analysis covering both `phase1_full` and `phase1_small_batch_crossover` (`batch_size` 1–8,192).
3. **P3 — Address Reviewer Methodology & Bottleneck Questions (Medium–High Effort):**
   - **Pre-encoded / Optimized Preprocessing Baseline:** Add a benchmark mode (or ablation) isolating `ColumnTransformer` overhead (e.g., pre-allocated/fast encoding or `predict_gpu.py` batch path) to quantify how much of the 80–96% CPU bottleneck is `pandas`/`sklearn` dispatch vs. true feature work.
   - **Multi-Seed & Larger-Batch Scaling:** Run multi-seed trials (e.g., 5 seeds) and extend batch sizes beyond `8,192` (e.g., `32,768`, `65,536`, `131,072`) to test `predict_gpu.py` chunking (`DEFAULT_CHUNK_SIZE=100_000`) and VRAM scaling.
   - **Figure 4 Clarity:** Annotate or plot `preprocess_ms` + `gpu_stages` vs. `unsplit_e2e_ms` cleanly (or measure inline per-iteration wall-clock components without CUDA syncs on CPU prep) so percentages sum cleanly to 100%.
4. **P4 — Native Linux / Power Telemetry (Optional Hardware Scope):**
   - If native Linux (non-WSL2) access is available, run a supplementary verification to capture `pynvml` GPU power/clock telemetry and remove WSL2 virtualization overhead.
