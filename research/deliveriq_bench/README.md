# DeliverIQ Phase 1 CPU vs GPU Benchmark Framework

Independent benchmark harness targeting the existing DeliverIQ Random Forest model (`../../models/best_model.joblib`) using `../../.venv-gpu/bin/python`. Does not import or modify DeliverIQ application code.

## Design Rules Followed
- **Process isolation:** Every `(mode, batch_size)` runs in its own Python subprocess (`worker.py`) via `subprocess.run`.
- **Precision & sample parity:** Every mode deterministically samples the exact same rows from `../../data/cleaned_data.csv` via `np.random.default_rng(seed)` and casts preprocessed features to C-contiguous `np.float32`. `run_benchmark.py` verifies identical SHA-256 `input_hash` across all modes per batch size.
- **Explicit CUDA synchronization:** Every GPU timing window calls `cp.cuda.runtime.deviceSynchronize()` immediately before `t0` and after `t1`. Primary unsplit loops contain no intermediate syncs; stage breakdowns (`h2d_ms`, `predict_ms`, `d2h_ms`) run in a separate loop with syncs at every stage boundary.
- **WSL2 telemetry safety:** CUDA `memGetInfo()` and CuPy memory pool metrics are collected safely; optional `pynvml` calls catch `NVMLError` and record empty/`null` when unsupported.

## Mode & Timing Definitions

| Mode | Primary Metric (`latency_ms`) | CPU Preprocess? | H2D/D2H Transfer? | Exact Timing Boundary |
| :--- | :--- | :---: | :---: | :--- |
| `cpu_n1` | `cpu_predict_only_ms` | No* | No | Host `X_f32` → `rf.predict(X_f32, n_jobs=1)` |
| `cpu_nall` | `cpu_predict_only_ms` | No* | No | Host `X_f32` → `rf.predict(X_f32, n_jobs=-1)` |
| `gpu_compute` | `gpu_compute_only_ms` | No* | No | `sync` → VRAM `X_gpu` → `nvforest.predict(X_gpu)` → `sync` |
| `gpu_transfer_predict` | `gpu_transfer_predict_ms` | No* | Yes | `sync` → Host `X_f32` → `cp.asarray` → `nvforest.predict` → `.get().ravel()` → `sync` |
| `gpu_full_e2e` | `gpu_full_e2e_ms` | Yes | Yes | `sync` → Raw `DataFrame` → CPU prep+`float32` → `cp.asarray` → `nvforest.predict` → `.get().ravel()` → `sync` |

*\*`preprocess_ms` (raw `DataFrame` → `prep.transform` → dense contiguous `float32`) is timed separately in every mode. `cpu_n1` and `cpu_nall` also record an unsplit `full_e2e_ms` loop (raw `DataFrame` → CPU prep+`float32` → `rf.predict`) for apples-to-apples comparison against `gpu_full_e2e`.*

### Comparable Pairs
- **Prediction compute only:** `cpu_n1` / `cpu_nall` (`latency_ms`) vs `gpu_compute` (`latency_ms`).
- **Preprocessed host input → host output:** `cpu_n1` / `cpu_nall` (`latency_ms`) vs `gpu_transfer_predict` (`latency_ms`).
- **Raw DataFrame → host output:** `cpu_n1` / `cpu_nall` (`full_e2e_ms`) vs `gpu_full_e2e` (`latency_ms` / `full_e2e_ms`).

*Note:* In `gpu_transfer_predict` and `gpu_full_e2e`, `h2d_ms`, `predict_ms`, and `d2h_ms` come from a separate stage-synced breakdown loop on the exact same batch; their sum can slightly exceed the unsplit `transfer_predict_ms` at small batch sizes due to intermediate sync overhead. H2D/D2H timings include per-call CuPy array allocation + copy.

## Usage
```bash
cd research/deliveriq_bench
PYTHON=../../.venv-gpu/bin/python
# Note: when running from inside the consolidated repo, pass --deliveriq-dir ../..

# Small validation run (batch sizes 1 and 128)
$PYTHON run_benchmark.py --batch-sizes 1 128 --warmup 2 --repeats 5 --tag validate --deliveriq-dir ../..

# Full Phase 1 suite (default batch sizes: 1 32 128 512 1024 4096 8192)
$PYTHON run_benchmark.py --warmup 5 --repeats 30 --tag phase1 --deliveriq-dir ../..
```

## Outputs (`results/<run_id>/`)
- `raw_measurements.csv` — Per-iteration timings (`latency_ms`, `throughput_rows_s`, `preprocess_ms`, `h2d_ms`, `predict_ms`, `d2h_ms`, `transfer_predict_ms`, `full_e2e_ms`), mode metadata (`primary_metric`, `includes_cpu_preprocess`, `includes_transfer`, `effective_cpu_n_jobs`), `input_hash`, `max_abs_err_vs_cpu`, memory telemetry, and hardware/software versions. Empty cells indicate metrics not applicable to that mode or unsupported on WSL2.
- `summary.csv` — Per-`(mode, batch_size)` `median_ms`, `p95_ms`, `mean_ms`, `std_ms`, `min_ms`, `max_ms`, `median_throughput_rows_s`, stage medians, `full_e2e_median_ms`, `full_e2e_p95_ms`, and `gpu_model_load_ms`.
- `run_metadata.json` — Full reproducibility snapshot including `mode_definitions`, `timing_notes`, CLI args, CPU/RAM/GPU/driver/package versions, and DeliverIQ git commit.
