# Pre-Experiment Validation Checklist

**Validation Date:** 2026-12-25  
**Scope:** Lightweight unit + temporary-directory end-to-end smoke validation of the multi-session DeliverIQ CPU–GPU benchmark framework (`research/deliveriq_bench/`). No full benchmark was launched and no historical Phase 1 results were modified.

---

## 1. Requirement Validation Matrix

| # | Requirement | Status | Evidence |
|---:|---|---|---|
| 1 | Session runner correctly launches 5 independent sessions | **PASS** | `run_sessions.py` defaults to `DEFAULT_NUM_SESSIONS = 5`, `DEFAULT_SESSION_REPEATS = 100`; verified by `test_benchmark_sessions.py` (3/3) and real 5-session temp smoke run (`SMOKE_VALIDATION_OK`). |
| 2 | Each session uses unique data and execution-order seeds | **PASS** | `derive_session_seed()` (`42, 1042, 2042, 3042, 4042`) and `derive_order_seed()` (`542, 1542, 2542, 3542, 4542`) produce 5 distinct, reproducible seeds per suite; verified in `test_five_sessions_have_unique_ids_dirs_and_reproducible_seeds` and smoke run metadata. |
| 3 | Randomized schedules cover every configuration exactly once | **PASS** | `build_execution_schedule()` shuffles the full Cartesian product `(batch_size, mode)` via `random.Random(order_seed)`; verified in `test_schedule_is_reproducible_and_complete` and `test_main_runs_isolated_subprocesses_and_records_order_metadata`. |
| 4 | Same-loop CPU/GPU stage timing is correct | **PASS** | `worker.py` measures `preprocess_ms`, `h2d_ms`, `predict_ms`, `d2h_ms`, and `full_e2e_ms` within the same iteration for `gpu_full_e2e` and `preprocess_ms`, `cpu_predict_ms`, and `full_e2e_ms` within the same iteration for `cpu_n1`/`cpu_nall`; `test_stage_timing.py` (5/5) verifies non-negativity, additivity within `1e-9` ms, and CPU/GPU parity (`max_abs_err_vs_cpu <= 1.42e-14`). |
| 5 | Raw CSVs contain all required measurements and input hashes | **PASS** | `run_benchmark.write_outputs()` writes `raw_measurements.csv` with per-iteration `latency_ms`, `preprocess_ms`, `cpu_predict_ms`, `h2d_ms`, `predict_ms`, `d2h_ms`, `full_e2e_ms`, `input_hash`, and `max_abs_err_vs_cpu`; verified by `test_raw_csv_and_stage_decomposition_from_same_iteration` and smoke run. |
| 6 | Resume and overwrite protection work correctly | **PASS** | `run_sessions.py --resume` skips completed sessions (`[SKIP] session_01..05`) without touching existing bytes; `run_sessions.py` (without `--resume`) and `run_benchmark.write_outputs()` raise `FileExistsError` on non-empty directories. |
| 7 | Session-aware bootstrap analysis handles all generated session outputs | **PASS** | `analyze_sessions.py` discovered all 5 temp smoke sessions, verified `n_paired_sessions == 5` and `input_hashes_matched == True`, computed 95% session-cluster bootstrap CIs, and generated CSV/Markdown/JSON reports (`test_session_analysis.py` 3/3 + `SMOKE_VALIDATION_OK`). |
| 8 | No historical results can be overwritten | **PASS** | Targeting `20261223T142015Z_phase1_full` in `run_benchmark.main()` raised `FileExistsError`; `test_historical_csv_without_cpu_predict_ms_does_not_invent_values` passed; `git status -s` confirms all historical files under `results/` and `analysis/outputs/` are untouched. |

---

## 2. Automated Verification Summary

- **Unit & Integration Suites (`.venv-gpu/bin/python -m unittest`):** **32/32 passed** (`14.713s`) across:
  - `research/deliveriq_bench/test_session_analysis.py` (3 tests)
  - `research/deliveriq_bench/test_benchmark_sessions.py` (3 tests)
  - `research/deliveriq_bench/test_benchmark_order.py` (2 tests)
  - `research/deliveriq_bench/test_stage_timing.py` (5 tests)
  - `research/deliveriq_bench/test_benchmark_config.py` (6 tests)
  - `test_predict_gpu.py` (13 tests)
- **Live 5-Session Temp Smoke Run:** `run_sessions.py` (`--sessions 5 --modes cpu_n1 gpu_full_e2e --batch-sizes 1 32 --warmup 1 --repeats 2`) + `--resume` + `analyze_sessions.py` + historical overwrite check -> **`SMOKE_VALIDATION_OK`**.

---

## 3. Remaining Risks Before Launching Full 5-Session Experiment

1. **Runtime & Thermal Drift (Laptop WSL2):** 5 sessions × 35 configs × (5 warmup + 100 repeats) = 18,375 measured iterations across 175 isolated subprocesses; sustained laptop execution may experience thermal/DVFS throttling (mitigated in part by randomized per-session execution order and session-cluster analysis).
2. **WSL2 `pynvml` Telemetry Unavailable:** `nvml_power_w`, `nvml_temp_c`, and `nvml_gpu_util_pct` remain `null` under WSL2; power/thermal correlation cannot be logged automatically in this environment.
3. **Resuming Requires `--suite-id`:** When resuming an interrupted `run_sessions.py` run, pass the exact `--suite-id` printed at session start together with `--resume` so `run_sessions.py` targets the same session directories.
4. **Statistical Power at $S=5$:** With 5 independent sessions, a two-sided paired Wilcoxon signed-rank test on session medians has a minimum achievable $p$-value of `0.0625`; primary inference should rely on the 95% session-cluster bootstrap CIs and per-session consistency alongside Wilcoxon $p$-values.
5. **Plotting Dependency Separation:** `matplotlib` is not installed in `.venv-gpu` (it is in `requirements.txt`); `analyze_phase1.py` figure generation requires an environment with `matplotlib`, while `analyze_sessions.py` runs directly in `.venv-gpu`.
