# Phase 1 Statistical Analysis: Pre-Freeze Validation Report

**Validated Run:** `20261223T142015Z_phase1_full`  
**Follow-Up Small-Batch Run:** `20261223T171207Z_phase1_small_batch_crossover` (`batch_size` = 2, 4, 8, 16; `warmup=5`, `repeats=30`)

---

## 1. Root Cause of `gpu_full_e2e` Periodic Spikes (`iter=21` / `iter=27`)
- **Confirmed Cause:** **Python Generation-2 cyclic garbage collection (GC)** triggered by repeated per-iteration `pandas`/`scikit-learn` `ColumnTransformer` + `CuPy` object allocations inside the unsplit `gpu_full_e2e` loop.
- **Controlled Reproduction (`worker.py`, `batch_size=128`):**
  - **GC Enabled:** Gen-2 GC fired during the measured loop (`gen2_durations_ms = [48.94, 82.47]`), producing a **90.13 ms** spike (`med = 8.68 ms`).
  - **GC Disabled (`gc.disable()`):** Spike disappeared completely (`max = 11.76 ms`, `med = 7.92 ms`).
- **Outliers Retained:** All outliers remain preserved in the Phase 1 dataset and tables.

---

## 2. Small-Batch Crossover Investigation (`batch_size` = 2, 4, 8, 16)

| Batch Size | Run | CPU `n=1` E2E Med / P95 (ms) | GPU Full E2E Med / P95 / Max (ms) | Median Speedup | P95 Speedup | Mann-Whitney $p$ |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Phase 1 | 14.09 / 17.24 | 12.36 / 30.85 / 166.66 | 1.14x | **0.56x** | `1.84e-02` |
| **2** | Small-Batch | 15.39 / 21.09 | 8.29 / 12.54 / 80.02 | **1.86x** | **1.68x** | `7.38e-10` |
| **4** | Small-Batch | 15.67 / 20.09 | 9.47 / 10.87 / 89.95 | **1.65x** | **1.85x** | `5.57e-10` |
| **8** | Small-Batch | 16.36 / 18.23 | 10.69 / 13.64 / 14.34 | **1.53x** | **1.34x** | `3.34e-11` |
| **16** | Small-Batch | 17.67 / 21.85 | 8.49 / 9.79 / 86.37 | **2.08x** | **2.23x** | `5.57e-10` |
| 32 | Phase 1 | 15.76 / 25.93 | 8.16 / 11.24 / 132.56 | 1.93x | 2.31x | `5.57e-10` |

- **Confirmed Finding:** `batch_size = 1` is the **only** tested batch size where `gpu_full_e2e` loses to `cpu_n1` on p95 (`0.56x`) and mean (`0.76x`). Starting at **`batch_size = 2`**, GPU Full E2E wins decisively on both median (**1.86x**) and p95 (**1.68x**). Notice the same ~80–90 ms Gen-2 GC `max` spikes also appear at `bs=2, 4, 16`.

---

## 3. Validation of Speedup, Crossover & Cold-Start Calculations
- **Numerical Cross-Check:** `all_35_configs_detailed.csv`, `e2e_stage_decomposition.csv`, and `cold_start_amortization.csv` match `summary.csv` and `raw_measurements.csv` within `5e-07 ms` (CSV 6-decimal rounding).
- **Cold-Start Note:** `cold_start_amortization.csv` uses `median(joblib_load_ms + gpu_model_load_ms) = 2,920.402 ms` for `gpu_full_e2e` vs `1,248.656 ms` for `cpu_n1` (`+1,671.746 ms` extra). Note that in `fig6` Panel A, stacked bars plot `median(joblib_load_ms) + median(gpu_load_ms)` (`2,921 ms` for `gpu_full_e2e`, `3,183 ms` for `gpu_compute` vs `3,312.6 ms` median-of-sum) — expected since $\text{med}(A)+\text{med}(B) \neq \text{med}(A+B)$ for $n=7$.

---

## 4. Statistical Test Assumptions & Limitations
1. **Non-Normality:** 30/35 configs fail Shapiro-Wilk ($p < 0.05$); Welch's t-test is sensitive to extreme GC outliers in `gpu_full_e2e`, so non-parametric tests are primary.
2. **Heteroscedasticity (Levene's Test):** 38/56 pairwise comparisons reject equal variance ($p < 0.05$). Thus Mann-Whitney U tests **stochastic dominance** ($P(X > Y) \neq 0.5$) rather than pure location shift.
3. **Multiple Comparisons:** All **56/56** Mann-Whitney U tests remain significant at $\alpha = 0.05$ after **Holm-Bonferroni** correction.
4. **Serial Dependence (Autocorrelation):** **15/35** configs exhibit significant positive lag-1 autocorrelation ($r = 0.375\text{–}0.819$, $p < 0.05$) across `iter=0..29` (likely DVFS/thermal drift or memory-pool state), slightly violating strict i.i.d. assumptions.

---

## 5. Graph-to-CSV Verification & Remaining Issues
- **Verified:** All 6 figures (`fig1`–`fig6`) were visually inspected and numerically cross-checked against `summary.csv` and `raw_measurements.csv`.
- **Fixed During Review:** Adjusted `fig6` Panel A y-axis limit (`ylim` 1.32x) so the legend no longer overlaps the `GPU Compute-Only` bar label.
- **Remaining Issues (Documented, Not Altered):**
  - `fig4` Panel B shows `105.8%` CPU preprocess share at `batch_size=128` because `preprocess_ms` (`5.63 ms`) is timed in a separate loop from `gpu_full_e2e` (`5.32 ms`).
  - `pynvml` is unsupported on WSL2 (`nvml_power_w` empty).
