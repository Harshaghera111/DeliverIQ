# DeliverIQ Phase 1 CPU vs. GPU Inference Benchmark: Final Results Reference

**Document Purpose:** Single verified quantitative reference for drafting the research paper.  
**Primary Run ID:** `20261223T142015Z_phase1_full` (35 configurations; 1,050 measured runs)  
**Follow-Up Small-Batch Run ID:** `20261223T171207Z_phase1_small_batch_crossover` (20 configurations; 600 measured runs)  
**Integrity Status:** All original benchmark CSVs and DeliverIQ application files are preserved unmodified.

---

## 1. Experiment Setup & Hardware/Software Configuration

### 1.1 Hardware & OS Environment (from `run_metadata.json`)
- **Operating System:** `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43` (`wsl2: true`)
- **CPU:** `AMD Ryzen 7 250 w/ Radeon 780M Graphics` (16 logical cores)
- **System Memory (WSL2):** `7.41 GiB`
- **GPU:** `NVIDIA GeForce RTX 5050 Laptop GPU` (`compute_cap: 12.0`, `memory_total_mib: 8151`, `driver_version: 621.14`)

### 1.2 Software Stack (from `run_metadata.json`)
- **Python:** `3.12.16` (`.venv-gpu/bin/python`)
- **CPU ML Stack:** `scikit-learn 1.9.1`, `joblib 1.6.0`, `pandas 3.1.2`, `numpy 2.5.5`, `scipy 1.18.1`
- **GPU ML Stack:** `nvforest-cu13 26.12.0`, `treelite 4.8.1`, `cupy-cuda13x 14.3.0`
- **Telemetry:** `pynvml: null` (unsupported on WSL2; `nvml_power_w` is empty in all outputs)
- **Target Model:** DeliverIQ `RandomForestRegressor` (`n_estimators=100`, git commit `2cb413a`)

### 1.3 Benchmark Design & Timing Boundaries
- **Process Isolation:** Each `(mode, batch_size)` ran in an isolated Python subprocess (`worker.py`) to prevent CUDA context or memory-pool leakage.
- **Input Parity:** All modes sampled identical rows per batch size from `DeliverIQ/data/cleaned_data.csv` using `np.random.default_rng(42)` and cast preprocessed features to C-contiguous `np.float32`. `input_hash` (SHA-256 prefix) matched across all 5 modes at every batch size.
- **Warmup & Repeats:** `warmup=5`, `repeats=30` per configuration.
- **Mode Definitions:**
  - `cpu_n1`: `cpu_predict_only_ms` — Host `X_f32` $\rightarrow$ `rf.predict(X_f32, n_jobs=1)` (also records separate unsplit `full_e2e_ms`: raw `DataFrame` $\rightarrow$ `prep.transform` $\rightarrow$ `rf.predict`).
  - `cpu_nall`: `cpu_predict_only_ms` — Host `X_f32` $\rightarrow$ `rf.predict(X_f32, n_jobs=-1)` (also records unsplit `full_e2e_ms`).
  - `gpu_compute`: `gpu_compute_only_ms` — `deviceSynchronize()` $\rightarrow$ VRAM `X_gpu` $\rightarrow$ `nvforest.predict(X_gpu)` $\rightarrow$ `deviceSynchronize()`.
  - `gpu_transfer_predict`: `gpu_transfer_predict_ms` — `deviceSynchronize()` $\rightarrow$ Host `X_f32` $\rightarrow$ `cp.asarray` $\rightarrow$ `nvforest.predict` $\rightarrow$ `.get().ravel()` $\rightarrow$ `deviceSynchronize()`.
  - `gpu_full_e2e`: `gpu_full_e2e_ms` — `deviceSynchronize()` $\rightarrow$ Raw `DataFrame` $\rightarrow$ CPU `prep.transform` + `float32` $\rightarrow$ `cp.asarray` $\rightarrow$ `nvforest.predict` $\rightarrow$ `.get().ravel()` $\rightarrow$ `deviceSynchronize()`.
- **Numerical Parity:** Maximum `max_abs_err_vs_cpu` across all 35 Phase 1 configurations was `3.552714e-14` (`float32`/`float64` precision).

---

## 2. Complete CPU / GPU Performance Comparisons Across Batch Sizes

### 2.1 Phase 1 Primary Suite (`batch_size` = 1, 32, 128, 512, 1024, 4096, 8192)

| Batch Size | Mode | Median (ms) | P95 (ms) | Mean (ms) | Std (ms) | CV (%) | Robust CV (IQR/Med, %) | Median Throughput (rows/s) | Full E2E Median (ms) | Full E2E P95 (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `cpu_n1` | 7.061 | 9.664 | 7.054 | 1.494 | 21.18 | 31.05 | 141.62 | 14.086 | 17.240 |
| 1 | `cpu_nall` | 56.161 | 65.463 | 55.192 | 6.503 | 11.78 | 9.69 | 17.81 | 67.203 | 78.152 |
| 1 | `gpu_compute` | 0.203 | 0.367 | 0.226 | 0.078 | 34.45 | 48.84 | 4,928.26 | — | — |
| 1 | `gpu_transfer_predict` | 0.543 | 1.137 | 0.605 | 0.255 | 42.16 | 41.44 | 1,842.51 | — | — |
| 1 | `gpu_full_e2e` | 12.356 | 30.849 | 18.455 | 28.459 | 154.21 | 32.55 | 80.93 | 12.356 | 30.849 |
| 32 | `cpu_n1` | 10.327 | 13.440 | 10.415 | 1.990 | 19.11 | 25.78 | 3,098.78 | 15.760 | 25.930 |
| 32 | `cpu_nall` | 45.535 | 59.643 | 48.048 | 7.182 | 14.95 | 17.83 | 702.75 | 61.091 | 72.785 |
| 32 | `gpu_compute` | 0.231 | 0.559 | 0.299 | 0.180 | 60.34 | 48.74 | 138,426.87 | — | — |
| 32 | `gpu_transfer_predict` | 0.419 | 0.970 | 0.555 | 0.392 | 70.60 | 44.60 | 76,446.75 | — | — |
| 32 | `gpu_full_e2e` | 8.156 | 11.237 | 12.347 | 22.737 | 184.15 | 20.87 | 3,923.61 | 8.156 | 11.237 |
| 128 | `cpu_n1` | 15.236 | 18.253 | 15.568 | 1.942 | 12.48 | 17.28 | 8,401.22 | 20.694 | 25.971 |
| 128 | `cpu_nall` | 54.893 | 58.689 | 52.521 | 5.241 | 9.98 | 14.19 | 2,331.81 | 65.949 | 70.647 |
| 128 | `gpu_compute` | 0.198 | 0.322 | 0.218 | 0.058 | 26.56 | 33.18 | 645,641.29 | — | — |
| 128 | `gpu_transfer_predict` | 0.394 | 0.613 | 0.418 | 0.094 | 22.59 | 24.89 | 325,004.67 | — | — |
| 128 | `gpu_full_e2e` | 5.319 | 10.552 | 7.874 | 11.661 | 148.09 | 9.71 | 24,064.70 | 5.319 | 10.552 |
| 512 | `cpu_n1` | 29.289 | 38.135 | 29.877 | 4.030 | 13.49 | 14.45 | 17,480.72 | 33.579 | 39.843 |
| 512 | `cpu_nall` | 63.591 | 74.909 | 64.584 | 5.238 | 8.11 | 3.58 | 8,051.41 | 78.767 | 85.142 |
| 512 | `gpu_compute` | 0.266 | 0.373 | 0.270 | 0.055 | 20.38 | 28.27 | 1,922,037.36 | — | — |
| 512 | `gpu_transfer_predict` | 0.331 | 0.456 | 0.349 | 0.049 | 14.19 | 15.39 | 1,548,165.48 | — | — |
| 512 | `gpu_full_e2e` | 7.726 | 10.526 | 10.368 | 14.118 | 136.18 | 30.68 | 66,265.79 | 7.726 | 10.526 |
| 1024 | `cpu_n1` | 38.593 | 41.932 | 38.493 | 2.133 | 5.54 | 6.48 | 26,533.05 | 46.728 | 55.393 |
| 1024 | `cpu_nall` | 65.077 | 74.585 | 67.066 | 6.130 | 9.14 | 16.08 | 15,735.17 | 82.444 | 91.081 |
| 1024 | `gpu_compute` | 0.210 | 0.402 | 0.251 | 0.103 | 40.87 | 23.07 | 4,870,739.89 | — | — |
| 1024 | `gpu_transfer_predict` | 0.481 | 0.652 | 0.497 | 0.100 | 20.08 | 27.71 | 2,130,907.21 | — | — |
| 1024 | `gpu_full_e2e` | 8.087 | 12.257 | 10.721 | 12.982 | 121.08 | 22.09 | 126,625.10 | 8.087 | 12.257 |
| 4096 | `cpu_n1` | 95.270 | 111.175 | 97.877 | 7.972 | 8.14 | 10.46 | 42,993.57 | 107.072 | 119.631 |
| 4096 | `cpu_nall` | 73.975 | 75.621 | 73.499 | 2.682 | 3.65 | 2.29 | 55,369.79 | 87.490 | 103.822 |
| 4096 | `gpu_compute` | 0.480 | 0.558 | 0.485 | 0.037 | 7.67 | 8.14 | 8,535,102.59 | — | — |
| 4096 | `gpu_transfer_predict` | 0.686 | 1.030 | 0.742 | 0.146 | 19.64 | 13.14 | 5,967,118.21 | — | — |
| 4096 | `gpu_full_e2e` | 10.770 | 14.725 | 13.452 | 12.000 | 89.21 | 15.76 | 380,301.32 | 10.770 | 14.725 |
| 8192 | `cpu_n1` | 167.427 | 199.749 | 172.647 | 15.856 | 9.18 | 9.98 | 48,928.79 | 176.597 | 186.656 |
| 8192 | `cpu_nall` | 73.745 | 76.195 | 73.598 | 3.415 | 4.64 | 2.17 | 111,085.90 | 90.538 | 98.057 |
| 8192 | `gpu_compute` | 0.775 | 0.923 | 0.814 | 0.087 | 10.69 | 12.29 | 10,563,527.85 | — | — |
| 8192 | `gpu_transfer_predict` | 1.007 | 1.281 | 1.047 | 0.144 | 13.75 | 6.68 | 8,133,043.57 | — | — |
| 8192 | `gpu_full_e2e` | 16.996 | 22.349 | 19.953 | 13.066 | 65.48 | 17.38 | 481,985.72 | 16.996 | 22.349 |

### 2.2 Small-Batch Crossover Suite (`batch_size` = 2, 4, 8, 16; Full E2E Comparison)

| Batch Size | `cpu_n1` E2E Med / P95 (ms) | `gpu_full_e2e` Med / P95 / Max (ms) | Median Speedup (`n=1` / GPU) | P95 Speedup (`n=1` / GPU) | Mann-Whitney $p$ |
|---:|---:|---:|---:|---:|---:|
| 2 | 15.39 / 21.09 | 8.29 / 12.54 / 80.02 | 1.86x | 1.68x | `7.380e-10` |
| 4 | 15.67 / 20.09 | 9.47 / 10.87 / 89.95 | 1.65x | 1.85x | `5.573e-10` |
| 8 | 16.36 / 18.23 | 10.69 / 13.64 / 14.34 | 1.53x | 1.34x | `3.338e-11` |
| 16 | 17.67 / 21.85 | 8.49 / 9.79 / 86.37 | 2.08x | 2.23x | `5.573e-10` |

---

## 3. Speedup Ratios & End-to-End Stage Breakdowns

### 3.1 Speedup Summary (Median Basis)

| Batch Size | `gpu_compute` vs `cpu_n1` | `gpu_compute` vs `cpu_nall` | `gpu_transfer_predict` vs `cpu_n1` | `gpu_transfer_predict` vs `cpu_nall` | `gpu_full_e2e` vs `cpu_n1` (Med / P95) | `gpu_full_e2e` vs `cpu_nall` (Med / P95) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34.80x | 276.77x | 13.01x | 103.48x | 1.14x / **0.56x** | 5.44x / 2.53x |
| 32 | 44.67x | 196.98x | 24.67x | 108.78x | 1.93x / 2.31x | 7.49x / 6.48x |
| 128 | 76.85x | 276.88x | 38.69x | 139.38x | 3.89x / 2.46x | 12.40x / 6.70x |
| 512 | 109.95x | 238.72x | 88.56x | 192.28x | 4.35x / 3.79x | 10.19x / 8.09x |
| 1024 | 183.57x | 309.54x | 80.31x | 135.42x | 5.78x / 4.52x | 10.19x / 7.43x |
| 4096 | 198.52x | 154.15x | 138.79x | 107.77x | 9.94x / 8.12x | 8.12x / 7.05x |
| 8192 | 215.90x | 95.09x | 166.22x | 73.21x | 10.39x / 8.35x | 5.33x / 4.39x |

### 3.2 `gpu_full_e2e` Stage Decomposition (Measured Medians)

| Batch Size | Full E2E (ms) | CPU Preprocess (ms) | H2D (ms) | GPU Predict (ms) | D2H (ms) | GPU Stages Sum (ms) | CPU Preprocess Share (%) | GPU Stages Share (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12.356 | 6.371 | 0.270 | 0.428 | 0.173 | 0.870 | 51.56% | 7.04% |
| 32 | 8.156 | 4.878 | 0.262 | 0.509 | 0.232 | 1.004 | 59.81% | 12.30% |
| 128 | 5.319 | 5.625 | 0.091 | 0.211 | 0.072 | 0.373 | 105.76%* | 7.02% |
| 512 | 7.726 | 6.313 | 0.092 | 0.213 | 0.062 | 0.368 | 81.71% | 4.76% |
| 1024 | 8.087 | 6.482 | 0.110 | 0.229 | 0.071 | 0.409 | 80.16% | 5.06% |
| 4096 | 10.770 | 10.347 | 0.161 | 0.440 | 0.092 | 0.693 | 96.07% | 6.43% |
| 8192 | 16.996 | 14.407 | 0.247 | 0.678 | 0.105 | 1.031 | 84.77% | 6.06% |

*\*Note: `preprocess_ms` and `h2d/predict/d2h` are measured in separate timing loops from `full_e2e_ms`; at batch 128, separate-loop `preprocess_median_ms` (`5.625 ms`) slightly exceeds `full_e2e_median_ms` (`5.319 ms`) due to run-to-run variance.*

---

## 4. Cold-Start & Amortization Findings

- **Measured Cold-Start Costs (7 runs per mode):**
  - `cpu_n1`: `joblib_load_ms` median **1,248.66 ms** (range `1,169.26–2,303.17 ms`).
  - `cpu_nall`: `joblib_load_ms` median **1,226.33 ms** (range `1,199.90–1,539.34 ms`).
  - `gpu_compute`: `joblib_load_ms` median **1,160.71 ms** + `gpu_model_load_ms` median **2,022.09 ms**; median total **3,312.65 ms**.
  - `gpu_transfer_predict`: `joblib_load_ms` median **1,286.29 ms** + `gpu_model_load_ms` median **1,561.32 ms**; median total **2,981.87 ms**.
  - `gpu_full_e2e`: `joblib_load_ms` median **1,288.90 ms** + `gpu_model_load_ms` median **1,632.50 ms**; median total **2,920.40 ms**.
- **Amortization Break-Even (`gpu_full_e2e` vs. CPU E2E):**
  - Extra GPU cold-start overhead is **+1,671.75 ms** vs. `cpu_n1` and **+1,694.07 ms** vs. `cpu_nall`.
  - Break-even vs. `cpu_n1`: **966.1 batches** (966 rows) at batch 1; **219.8 batches** at batch 32; **108.7 batches** (13,918 rows) at batch 128; **43.3 batches** at batch 1,024; **17.4 batches** at batch 4,096; **10.5 batches** (85,808 rows) at batch 8,192.
  - Break-even vs. `cpu_nall`: **22.1–32.0 batches** across all batch sizes (`1–8,192`).
- **Warmup Effectiveness:** Across all 35 configs, `iter=0` closely tracks `iter=1..29` medians (`iter0_vs_rest.csv`), indicating 5 warmup iterations eliminated initial JIT/cache warmup effects.

---

## 5. CPU Parallelization Overhead (`cpu_nall` vs. `cpu_n1`)

- **Measured Behavior:** For batches `1–1,024`, `cpu_nall` (`n_jobs=-1`, 16 logical cores) is **1.69x–7.95x slower** than `cpu_n1` (`n_jobs=1`) on predict-only (`56.16` vs `7.06 ms` at batch 1; `65.08` vs `38.59 ms` at batch 1,024), and **1.76x–4.77x slower** on full E2E.
- **Crossover Points (log2-interpolated):**
  - Predict-only: **~2,208 rows** (median) / **~1,989 rows** (p95).
  - Full E2E: **~2,507 rows** (median) / **~2,676 rows** (p95).
- **Interpretation:** `scikit-learn` / `joblib` multi-core worker dispatch incurs a ~45–55 ms fixed overhead that dominates until batch size exceeds ~2,000–2,700 rows. At batch 8,192, `cpu_nall` achieves **2.27x** predict-only speedup (`73.74` vs `167.43 ms`) and **1.95x** E2E speedup (`90.54` vs `176.60 ms`) over `cpu_n1`.

---

## 6. Generation-2 GC Investigation (`gpu_full_e2e` Spikes)

- **Observed Phenomenon:** Every batch size in `gpu_full_e2e` exhibited one extreme spike of **69.17–166.66 ms** (`iter=27` for batches 1 & 32; `iter=21` for batches 128–8,192). Separately timed `preprocess_ms` and `h2d/predict/d2h` on those iterations were normal, inflating parametric CV% to **65.48%–184.15%** while robust CV (`IQR/median`) remained **9.71%–32.55%**.
- **Controlled Reproduction (`worker.py`, `batch_size=128`):**
  - **GC Enabled:** `gc.callbacks` recorded Python Generation-2 GC collections (`48.94 ms`, `82.47 ms`), coinciding with a **90.13 ms** latency spike (`med = 8.68 ms`).
  - **GC Disabled (`gc.disable()`):** Spike disappeared completely (`max = 11.76 ms`, `med = 7.92 ms`).
- **Interpretation:** Repeated per-iteration `pandas`/`scikit-learn` `ColumnTransformer` + `CuPy` object allocations trigger periodic Python Gen-2 stop-the-world GC pauses. All outliers are retained in the reported Phase 1 metrics.

---

## 7. Final Statistical Validation & Unresolved Issues

- **Distributional Normality:** **30 of 35** configs reject Shapiro-Wilk normality ($p < 0.05$). Welch's t-test is sensitive to `gpu_full_e2e` GC outliers (e.g., `p = 0.406` at batch 1, `p = 0.245` at batch 32 despite Mann-Whitney $p \le 0.0184$ and $5.57 \times 10^{-10}$).
- **Heteroscedasticity:** **38 of 56** pairwise comparisons reject equal variance under Levene's test ($p < 0.05$). Mann-Whitney U therefore tests **stochastic dominance** ($P(X > Y) \neq 0.5$) rather than pure location shift.
- **Multiple Comparisons:** All **56 of 56** Mann-Whitney U tests remain statistically significant at $\alpha = 0.05$ after **Holm-Bonferroni** correction.
- **Unresolved Statistical Issue — Serial Autocorrelation:** **15 of 35** configurations exhibit statistically significant positive lag-1 autocorrelation ($r = 0.375\text{–}0.819$, $p < 0.05$) across `iter=0..29`, violating strict i.i.d. assumptions (likely due to DVFS/thermal drift or memory-pool state). Standard two-sample $p$-values may therefore slightly overstate effective sample size; however, for all comparisons at `batch_size >= 2`, effect sizes are maximal or near-maximal (Cliff's $\delta \in [0.933, 1.000]$, $p \le 7.38 \times 10^{-10}$).
- **Unresolved Measurement Limitations:** `pynvml` power telemetry is unavailable on WSL2 (`nvml_power_w` empty); single random seed (`seed=42`); laptop thermal/power throttling (`RTX 5050 Laptop GPU`) and WSL2 virtualization overhead (`7.41 GiB` RAM).

---

## 8. Key Findings & Verified Conclusions

1. **Compute-Only & Transfer+Predict:** `nvforest` on GPU is **34.8x–215.9x** faster than `cpu_n1` and **95.1x–309.5x** faster than `cpu_nall` (compute-only), and **13.0x–192.3x** faster even with H2D/D2H transfers, peaking at **10.56M rows/s** (`gpu_compute`) and **8.13M rows/s** (`gpu_transfer_predict`).
2. **End-to-End Bottleneck:** In `gpu_full_e2e`, CPU preprocessing (`prep.transform`) accounts for **80.2%–96.1%** of latency for batches 512–8,192 (Amdahl's Law bottleneck), capping E2E speedup over `cpu_n1` at **10.39x** (**482k rows/s**).
3. **Small-Batch Crossover:** `batch_size = 1` is the only tested batch size where `gpu_full_e2e` loses to `cpu_n1` on p95 (`0.56x`) and mean (`0.76x`). Starting at **`batch_size = 2`**, GPU E2E wins on both median (**1.86x**) and p95 (**1.68x**).
4. **Tail Latency Risk:** Uncontrolled Python Gen-2 GC causes ~70–167 ms tail spikes in `gpu_full_e2e` every ~25–30 iterations when `pandas`/`sklearn` preprocessing runs in-loop.
5. **Cold-Start Trade-Off:** GPU adds **~1.67 s** cold-start overhead over `cpu_n1`, amortizing in **~10.5–109 batches** for batch sizes `128–8,192`.

---

## 9. References to Supporting CSVs, Reports & Figures

### Raw & Summary Benchmark Data (Unmodified)
- Phase 1 Full: [summary.csv](../../../results/20261223T142015Z_phase1_full/summary.csv), [raw_measurements.csv](../../../results/20261223T142015Z_phase1_full/raw_measurements.csv), [run_metadata.json](../../../results/20261223T142015Z_phase1_full/run_metadata.json)
- Small-Batch Crossover: [summary.csv](../../../results/20261223T171207Z_phase1_small_batch_crossover/summary.csv), [raw_measurements.csv](../../../results/20261223T171207Z_phase1_small_batch_crossover/raw_measurements.csv), [run_metadata.json](../../../results/20261223T171207Z_phase1_small_batch_crossover/run_metadata.json)

### Analysis Scripts, Tables & Reports
- Script: [analyze_phase1.py](../../analyze_phase1.py)
- Reports: [phase1_statistical_analysis.md](phase1_statistical_analysis.md), [validation_report.md](validation_report.md), [analysis_summary.json](analysis_summary.json)
- Tables: [all_35_configs_detailed.csv](tables/all_35_configs_detailed.csv), [pairwise_comparisons.csv](tables/pairwise_comparisons.csv), [e2e_stage_decomposition.csv](tables/e2e_stage_decomposition.csv), [cold_start_summary.csv](tables/cold_start_summary.csv), [cold_start_amortization.csv](tables/cold_start_amortization.csv), [iter0_vs_rest.csv](tables/iter0_vs_rest.csv)

### Publication-Quality Figures (300 DPI)
- [fig1_latency_scaling.png](figures/fig1_latency_scaling.png) — Latency scaling (predict-only & full E2E)
- [fig2_throughput_scaling.png](figures/fig2_throughput_scaling.png) — Throughput scaling (rows/s)
- [fig3_speedup_curves.png](figures/fig3_speedup_curves.png) — Speedup ratios & crossover points
- [fig4_e2e_stage_breakdown.png](figures/fig4_e2e_stage_breakdown.png) — E2E stage decomposition & CPU preprocess bottleneck
- [fig5_variability_and_outliers.png](figures/fig5_variability_and_outliers.png) — Variability (CV%) & Gen-2 GC outlier diagnostics
- [fig6_cold_start_amortization.png](figures/fig6_cold_start_amortization.png) — Cold-start breakdown & amortization break-even curves
