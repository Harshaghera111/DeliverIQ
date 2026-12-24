# DeliverIQ Phase 1 CPU vs. GPU Benchmark: Statistical Analysis Report

**Run ID:** `20261223T142015Z_phase1_full`  
**Environment:** WSL2 (`Linux-6.18.58.1-microsoft-standard-WSL2`), AMD Ryzen 7 250 (16 logical cores), 7.41 GiB RAM, NVIDIA GeForce RTX 5050 Laptop GPU (8,151 MiB VRAM, CC 12.0, Driver 621.14), `scikit-learn 1.9.1`, `nvforest-cu13 26.12.0`, `cupy-cuda13x 14.3.0`.  
**Model:** `RandomForestRegressor` (`n_estimators=100`), `seed=42`, `warmup=5`, `repeats=30`.

---

## 1. Data Integrity & Distributional Properties (All 35 Configurations)

- **Completeness:** 5 modes × 7 batch sizes (`1, 32, 128, 512, 1024, 4096, 8192`) = **35 configurations**, **1,050 raw measurements** (`30` repeats each).
- **Input & Numerical Parity:** `input_hash` is identical across all 5 modes at each batch size (`1` unique SHA-256 prefix per batch size). Maximum absolute prediction difference vs. CPU reference (`max_abs_err_vs_cpu`) across all 35 configurations is `3.55e-14`.
- **Non-Normality:** **30 of 35** configurations reject normality under the Shapiro-Wilk test ($p < 0.05$) due to right-skewed latency tails and periodic outlier spikes. Accordingly, **median**, **IQR**, **p95**, **Mann-Whitney U**, and **Cliff's $\delta$** are used as primary statistical estimators alongside mean/std.

Full per-configuration metrics are saved in [all_35_configs_detailed.csv](tables/all_35_configs_detailed.csv).

---

## 2. CPU Full E2E vs. GPU Full E2E

| Batch Size | CPU `n=1` E2E Median (ms) | CPU `n=-1` E2E Median (ms) | GPU Full E2E Median (ms) | Speedup vs `n=1` (Med / P95) | Speedup vs `n=-1` (Med / P95) | Mann-Whitney $p$ (vs `n=1`) | Cliff's $\delta$ (vs `n=1`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14.09 | 67.20 | **12.36** | **1.14x** / 0.56x | **5.44x** / 2.53x | `1.84e-02` | +0.356 |
| 32 | 15.76 | 61.09 | **8.16** | **1.93x** / 2.31x | **7.49x** / 6.48x | `5.57e-10` | +0.933 |
| 128 | 20.69 | 65.95 | **5.32** | **3.89x** / 2.46x | **12.40x** / 6.70x | `5.57e-10` | +0.933 |
| 512 | 33.58 | 78.77 | **7.73** | **4.35x** / 3.79x | **10.19x** / 8.09x | `5.57e-10` | +0.933 |
| 1024 | 46.73 | 82.44 | **8.09** | **5.78x** / 4.52x | **10.19x** / 7.43x | `5.57e-10` | +0.933 |
| 4096 | 107.07 | 87.49 | **10.77** | **9.94x** / 8.12x | **8.12x** / 7.05x | `3.02e-11` | +1.000 |
| 8192 | 176.60 | 90.54 | **17.00** | **10.39x** / 8.35x | **5.33x** / 4.39x | `3.02e-11` | +1.000 |

- **Amdahl's Law Bottleneck:** In `gpu_full_e2e`, CPU preprocessing (`prep.transform` → `float32`) consumes **51.6%–105.8%** of total E2E median latency (specifically **80.2%–96.1%** for batches 512–8192), while actual GPU stages (`H2D + predict + D2H`) take only **0.37–1.03 ms** (**4.8%–12.3%**).
- **Peak E2E Throughput:** GPU Full E2E reaches **481,986 rows/s** at batch 8,192 (vs. **90,482 rows/s** for `cpu_nall` and **46,388 rows/s** for `cpu_n1`).

---

## 3. CPU Prediction-Only vs. GPU Compute-Only (and Transfer+Predict)

| Batch Size | CPU `n=1` Pred (ms) | CPU `n=-1` Pred (ms) | GPU Compute (ms) | GPU Transfer+Pred (ms) | Speedup: GPU Compute vs `n=1` / `n=-1` | Speedup: GPU T+P vs `n=1` / `n=-1` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.061 | 56.161 | **0.203** | 0.543 | **34.8x** / **276.8x** | **13.0x** / **103.5x** |
| 32 | 10.327 | 45.535 | **0.231** | 0.419 | **44.7x** / **197.0x** | **24.7x** / **108.8x** |
| 128 | 15.236 | 54.893 | **0.198** | 0.394 | **76.9x** / **276.9x** | **38.7x** / **139.4x** |
| 512 | 29.289 | 63.591 | **0.266** | 0.331 | **110.0x** / **238.7x** | **88.6x** / **192.3x** |
| 1024 | 38.593 | 65.077 | **0.210** | 0.481 | **183.6x** / **309.5x** | **80.3x** / **135.4x** |
| 4096 | 95.270 | 73.975 | **0.480** | 0.686 | **198.5x** / **154.1x** | **138.8x** / **107.8x** |
| 8192 | 167.427 | 73.745 | **0.775** | 1.007 | **215.9x** / **95.1x** | **166.2x** / **73.2x** |

- All predict-only GPU vs. CPU comparisons are statistically significant ($p = 3.02 \times 10^{-11}$, Cliff's $\delta = +1.000$ across all 7 batch sizes).
- **Peak Predict-Only Throughput:** `gpu_compute` reaches **10,563,528 rows/s** at batch 8,192 (`gpu_transfer_predict`: **8,133,044 rows/s**), compared to **111,086 rows/s** (`cpu_nall`) and **48,929 rows/s** (`cpu_n1`).

---

## 4. Variability & Tail Behavior

- **Parametric vs. Robust Variability:**
  - `cpu_n1` CV: **5.54%–21.18%** (median 12.48%); Robust CV (IQR/median): **6.48%–31.05%**.
  - `cpu_nall` CV: **3.65%–14.95%** (median 9.14%); Robust CV: **2.17%–17.83%**.
  - `gpu_compute` CV: **7.67%–60.34%** (median 26.56%); Robust CV: **8.14%–48.84%**.
  - `gpu_transfer_predict` CV: **13.75%–70.60%** (median 20.08%); Robust CV: **6.68%–44.60%**.
  - `gpu_full_e2e` CV: **65.48%–184.15%** (median 136.18%) due to single extreme spikes, whereas Robust CV is only **9.71%–32.55%** (median 20.87%).

---

## 5. Batch-Size Crossover Points

1. **CPU `n_jobs=-1` vs. `n_jobs=1` (Multi-Core Crossover):**
   - **Predict-Only:** `cpu_nall` is slower than `cpu_n1` for batches 1–1024 (e.g., 8.0x slower at batch 1) due to joblib thread/process dispatch overhead. Log-linear interpolation places the crossover at **~2,208 rows** (median) / **~1,989 rows** (p95).
   - **Full E2E:** Crossover occurs at **~2,507 rows** (median) / **~2,676 rows** (p95).
2. **GPU Full E2E vs. CPU `n=1` E2E:**
   - **Median:** GPU already wins at **batch = 1** (`12.36 ms` vs `14.09 ms`, 1.14x).
   - **Mean & P95 (Tail Reliability):** At batch = 1, GPU E2E is slower on mean (`18.45 ms` vs `14.07 ms`) and p95 (`30.85 ms` vs `17.24 ms`). The p95 crossover occurs between batch 1 and 32 (interpolated at **~5.3 rows**); from **batch $\ge$ 32** onward, GPU wins decisively on median, mean, and p95.
3. **GPU Compute / Transfer+Predict vs. CPU:** No crossover within `[1, 8192]` — GPU wins at **batch = 1** (`13.0x` with transfer, `34.8x` compute-only).

---

## 6. Cold-Start Costs vs. Warm Inference

| Mode | `joblib_load_ms` Median (Range) | `gpu_model_load_ms` Median (Range) | Total Cold-Start Median (ms) |
|---|---:|---:|---:|
| `cpu_n1` | 1,248.7 (1,169.3–2,303.2) | — | **1,248.7** |
| `cpu_nall` | 1,226.3 (1,199.9–1,539.3) | — | **1,226.3** |
| `gpu_compute` | 1,160.7 (1,139.5–1,648.8) | 2,022.1 (1,376.4–2,969.5) | **3,312.6** |
| `gpu_transfer_predict` | 1,286.3 (1,215.6–1,525.0) | 1,561.3 (1,325.5–1,899.3) | **2,981.9** |
| `gpu_full_e2e` | 1,288.9 (1,152.7–1,606.5) | 1,632.5 (1,313.3–2,197.4) | **2,920.4** |

- **Amortization Break-Even:** `gpu_full_e2e` incurs **+1,671.7 ms** extra median cold-start over `cpu_n1` (and **+1,694.1 ms** over `cpu_nall`).
  - At **batch = 1**, offsetting this against `cpu_n1` (`1.73 ms`/req saving) requires **~966 requests**.
  - At **batch = 128**, it amortizes in **~109 batches** (~13,918 rows) vs. `cpu_n1`, or **~28 batches** vs. `cpu_nall`.
  - At **batch = 8,192**, it amortizes in just **~10.5 batches** (~85,808 rows) vs. `cpu_n1`, or **~23 batches** vs. `cpu_nall`.
- **Warmup Effectiveness:** Across all 35 configs, `iter=0` closely matches `iter=1..29` medians (see [iter0_vs_rest.csv](tables/iter0_vs_rest.csv)), confirming 5 warmup iterations eliminated initial JIT/cache warmup bias.

---

## 7. Anomalies, Limitations & Sources of Measurement Noise

1. **Deterministic Periodic Spikes in `gpu_full_e2e` (`iter=21` and `iter=27`):**
   Every batch size in `gpu_full_e2e` exhibits a single extreme spike of **69.17–166.66 ms** (`iter=27` for batches 1 & 32; `iter=21` for batches 128–8192). Notably, the separately timed `preprocess_ms` and `h2d/predict/d2h` values on those exact iterations are normal (`5.2–13.7 ms` and `<1.1 ms`), indicating a **periodic Python cyclic GC / pandas-sklearn object allocation or WSL2 memory-page pause** inside the unsplit E2E loop.
2. **Batch-1 `gpu_full_e2e` Inversion (`12.36 ms` > `5.32 ms` at batch 128):**
   At batch = 1, `gpu_full_e2e` median (`12.36 ms`) exceeds `preprocess_median + h2d + predict + d2h` (`7.24 ms`) by `5.11 ms` and is slower than batch = 128 (`5.32 ms`), likely due to CPU frequency scaling (powersave/boost ramp) and per-iteration DataFrame/CuPy overhead at minimal batch work.
3. **Sub-millisecond Non-Monotonicity (`gpu_compute` / `gpu_transfer_predict`):**
   `gpu_compute` median at batch 512 (`0.266 ms`) slightly exceeds batch 1024 (`0.210 ms`), and `gpu_transfer_predict` at batch 512 (`0.331 ms`) is faster than batch 1024 (`0.481 ms`). At `< 0.5 ms`, CUDA kernel launch jitter, WSL2 WDDM/GPU scheduling, and CuPy pool allocation granularity dominate.
4. **Stage-Sum vs. Unsplit Loop Discrepancy:**
   In `gpu_transfer_predict` at batch = 1, `h2d + predict + d2h` (`0.599 ms`) exceeds unsplit `transfer_predict_median_ms` (`0.543 ms`) because the stage breakdown loop inserts 3 extra `deviceSynchronize()` calls per iteration.
5. **WSL2 & Laptop Hardware Limitations:**
   - `pynvml` is unsupported (`nvml_power_w` is empty), preventing power/energy-per-inference analysis.
   - `ram_total_gib` is `7.41 GiB` inside WSL2; laptop GPU (`RTX 5050 Laptop GPU`) is subject to dynamic thermal/power limits.
   - Single random seed (`seed=42`) and sampling with replacement if `batch_size > len(cleaned_data.csv)`.

---

## 8. Generated Artifacts

- **Script:** [analyze_phase1.py](../../analyze_phase1.py)
- **Tables:** [all_35_configs_detailed.csv](tables/all_35_configs_detailed.csv), [pairwise_comparisons.csv](tables/pairwise_comparisons.csv), [e2e_stage_decomposition.csv](tables/e2e_stage_decomposition.csv), [cold_start_summary.csv](tables/cold_start_summary.csv), [cold_start_amortization.csv](tables/cold_start_amortization.csv), [iter0_vs_rest.csv](tables/iter0_vs_rest.csv)
- **Figures (300 DPI):**
  - [fig1_latency_scaling.png](figures/fig1_latency_scaling.png)
  - [fig2_throughput_scaling.png](figures/fig2_throughput_scaling.png)
  - [fig3_speedup_curves.png](figures/fig3_speedup_curves.png)
  - [fig4_e2e_stage_breakdown.png](figures/fig4_e2e_stage_breakdown.png)
  - [fig5_variability_and_outliers.png](figures/fig5_variability_and_outliers.png)
  - [fig6_cold_start_amortization.png](figures/fig6_cold_start_amortization.png)
