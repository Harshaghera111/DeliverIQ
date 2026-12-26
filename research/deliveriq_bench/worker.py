"""Isolated single-experiment benchmark worker for DeliverIQ Random Forest.

Invoked in a dedicated subprocess per (mode, batch_size) by run_benchmark.py
so CUDA contexts, RMM/CuPy memory pools, and allocator caches never leak across runs.

Independent of DeliverIQ application code: reads only model/data artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp


def resolve_default_deliveriq_dir(bench_dir: Path | None = None) -> Path:
    """Resolve the DeliverIQ repository root from the benchmark directory."""
    root = (bench_dir or Path(__file__).resolve().parent).resolve()
    repo_root = root.parent.parent
    if (repo_root / "models" / "best_model.joblib").exists():
        return repo_root
    sibling_root = root.parent / "DeliverIQ"
    if (sibling_root / "models" / "best_model.joblib").exists():
        return sibling_root
    return repo_root


DEFAULT_DELIVERIQ_DIR = resolve_default_deliveriq_dir()

MODE_SPECS: dict[str, dict[str, Any]] = {
    "cpu_n1": {
        "primary_metric": "cpu_predict_only_ms",
        "includes_cpu_preprocess": False,
        "includes_transfer": False,
        "cpu_n_jobs": 1,
        "timing_boundary": "Host X_f32 -> sklearn rf.predict(X_f32, n_jobs=1)",
    },
    "cpu_nall": {
        "primary_metric": "cpu_predict_only_ms",
        "includes_cpu_preprocess": False,
        "includes_transfer": False,
        "cpu_n_jobs": -1,
        "timing_boundary": "Host X_f32 -> sklearn rf.predict(X_f32, n_jobs=-1)",
    },
    "gpu_compute": {
        "primary_metric": "gpu_compute_only_ms",
        "includes_cpu_preprocess": False,
        "includes_transfer": False,
        "cpu_n_jobs": None,
        "timing_boundary": "sync -> VRAM X_gpu -> nvforest.predict(X_gpu) -> sync",
    },
    "gpu_transfer_predict": {
        "primary_metric": "gpu_transfer_predict_ms",
        "includes_cpu_preprocess": False,
        "includes_transfer": True,
        "cpu_n_jobs": None,
        "timing_boundary": "sync -> Host X_f32 -> H2D cp.asarray -> nvforest.predict -> D2H .get().ravel() -> sync",
    },
    "gpu_full_e2e": {
        "primary_metric": "gpu_full_e2e_ms",
        "includes_cpu_preprocess": True,
        "includes_transfer": True,
        "cpu_n_jobs": None,
        "timing_boundary": "sync -> Raw DataFrame -> CPU prep+float32 -> H2D cp.asarray -> nvforest.predict -> D2H .get().ravel() -> sync",
    },
}


def _preprocess_to_float32(prep: Any, df: pd.DataFrame) -> np.ndarray:
    transformed = prep.transform(df)
    if sp.issparse(transformed):
        transformed = transformed.toarray()
    return np.ascontiguousarray(transformed, dtype=np.float32)


def _sample_batch(data_path: Path, features: list[str], batch_size: int, seed: int) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns in {data_path}: {missing}")
    feat_df = df[features]
    n_avail = len(feat_df)
    rng = np.random.default_rng(seed)
    replace = batch_size > n_avail
    idx = rng.choice(n_avail, size=batch_size, replace=replace)
    return feat_df.iloc[idx].reset_index(drop=True)


def _array_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def _stats(values_ms: list[float], batch_size: int | None = None) -> dict[str, float | None]:
    if not values_ms:
        return {
            "median_ms": None,
            "p95_ms": None,
            "mean_ms": None,
            "std_ms": None,
            "min_ms": None,
            "max_ms": None,
            "median_throughput_rows_s": None,
        }
    arr = np.asarray(values_ms, dtype=np.float64)
    med = float(np.median(arr))
    return {
        "median_ms": med,
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "median_throughput_rows_s": (batch_size / (med / 1000.0)) if (batch_size and med > 0) else None,
    }


def _collect_gpu_telemetry(cp: Any | None) -> dict[str, Any]:
    """WSL2-safe GPU telemetry collection. Unsupported metrics log None."""
    telemetry: dict[str, Any] = {
        "cuda_mem_used_mib": None,
        "cuda_mem_free_mib": None,
        "cuda_mem_total_mib": None,
        "cupy_pool_used_mib": None,
        "cupy_pool_total_mib": None,
        "nvml_mem_used_mib": None,
        "nvml_power_w": None,
        "nvml_temp_c": None,
        "nvml_gpu_util_pct": None,
    }

    if cp is not None:
        try:
            free_b, total_b = cp.cuda.runtime.memGetInfo()
            telemetry["cuda_mem_free_mib"] = round(free_b / (1024 * 1024), 2)
            telemetry["cuda_mem_total_mib"] = round(total_b / (1024 * 1024), 2)
            telemetry["cuda_mem_used_mib"] = round((total_b - free_b) / (1024 * 1024), 2)
        except Exception:
            pass

        try:
            pool = cp.get_default_memory_pool()
            telemetry["cupy_pool_used_mib"] = round(pool.used_bytes() / (1024 * 1024), 2)
            telemetry["cupy_pool_total_mib"] = round(pool.total_bytes() / (1024 * 1024), 2)
        except Exception:
            pass

    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            try:
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                telemetry["nvml_mem_used_mib"] = round(mem_info.used / (1024 * 1024), 2)
            except pynvml.NVMLError:
                pass
            try:
                telemetry["nvml_power_w"] = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 2)
            except pynvml.NVMLError:
                pass
            try:
                telemetry["nvml_temp_c"] = int(
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                )
            except pynvml.NVMLError:
                pass
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                telemetry["nvml_gpu_util_pct"] = int(util.gpu)
            except pynvml.NVMLError:
                pass
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        pass

    return telemetry


def _time_preprocessing(prep: Any, batch_df: pd.DataFrame, warmup: int, repeats: int) -> list[float]:
    for _ in range(warmup):
        _ = _preprocess_to_float32(prep, batch_df)
    timings: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        _ = _preprocess_to_float32(prep, batch_df)
        t1 = time.perf_counter_ns()
        timings.append((t1 - t0) / 1e6)
    return timings


def _time_gpu_stage_breakdown(
    cp: Any,
    gpu_model: Any,
    X_f32: np.ndarray,
    warmup: int,
    repeats: int,
) -> tuple[list[float], list[float], list[float]]:
    """Measure H2D, GPU predict, and D2H separately with explicit CUDA sync at every boundary."""
    for _ in range(warmup):
        X_w = cp.asarray(X_f32)
        out_w = gpu_model.predict(X_w)
        _ = out_w.get().ravel()
    cp.cuda.runtime.deviceSynchronize()

    h2d_ms: list[float] = []
    predict_ms: list[float] = []
    d2h_ms: list[float] = []
    for _ in range(repeats):
        cp.cuda.runtime.deviceSynchronize()
        t0 = time.perf_counter_ns()
        X_gpu = cp.asarray(X_f32)
        cp.cuda.runtime.deviceSynchronize()
        t1 = time.perf_counter_ns()
        gpu_out = gpu_model.predict(X_gpu)
        cp.cuda.runtime.deviceSynchronize()
        t2 = time.perf_counter_ns()
        _ = gpu_out.get().ravel()
        cp.cuda.runtime.deviceSynchronize()
        t3 = time.perf_counter_ns()

        h2d_ms.append((t1 - t0) / 1e6)
        predict_ms.append((t2 - t1) / 1e6)
        d2h_ms.append((t3 - t2) / 1e6)

    return h2d_ms, predict_ms, d2h_ms


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    spec = MODE_SPECS[args.mode]
    deliveriq_dir = Path(args.deliveriq_dir).resolve()
    model_path = deliveriq_dir / "models" / "best_model.joblib"
    meta_path = deliveriq_dir / "models" / "metadata.json"
    data_path = deliveriq_dir / "data" / "cleaned_data.csv"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    features: list[str] = list(meta["features"])

    batch_df = _sample_batch(data_path, features, args.batch_size, args.seed)
    t_joblib0 = time.perf_counter_ns()
    pipeline = joblib.load(model_path)
    joblib_load_ms = (time.perf_counter_ns() - t_joblib0) / 1e6
    prep = pipeline.named_steps["prep"]
    rf = pipeline.named_steps["model"]

    # Configure CPU threads strictly from the selected mode
    effective_cpu_n_jobs = spec["cpu_n_jobs"]
    if effective_cpu_n_jobs is not None:
        rf.n_jobs = effective_cpu_n_jobs

    # Measure CPU preprocessing separately (raw DataFrame -> contiguous float32)
    preprocess_ms = _time_preprocessing(prep, batch_df, args.warmup, args.repeats)
    X_f32 = _preprocess_to_float32(prep, batch_df)
    input_hash = _array_hash(X_f32)

    # Reference CPU prediction computed outside timed loops for parity verification
    cpu_ref = np.asarray(rf.predict(X_f32), dtype=np.float64)

    result: dict[str, Any] = {
        "mode": args.mode,
        "primary_metric": spec["primary_metric"],
        "includes_cpu_preprocess": spec["includes_cpu_preprocess"],
        "includes_transfer": spec["includes_transfer"],
        "timing_boundary": spec["timing_boundary"],
        "batch_size": args.batch_size,
        "seed": args.seed,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "effective_cpu_n_jobs": effective_cpu_n_jobs,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "input_shape": list(X_f32.shape),
        "input_dtype": str(X_f32.dtype),
        "input_hash": input_hash,
        "model_type": type(rf).__name__,
        "n_estimators": int(getattr(rf, "n_estimators", -1)),
        "pid": os.getpid(),
        "python_version": platform.python_version(),
        "preprocess_ms": preprocess_ms,
        "cpu_predict_ms": [],
        "h2d_ms": [],
        "predict_ms": [],
        "d2h_ms": [],
        "transfer_predict_ms": [],
        "full_e2e_ms": [],
        "latency_ms": [],
        "max_abs_err_vs_cpu": None,
        "pred_mean": None,
        "pred_std": None,
        "joblib_load_ms": joblib_load_ms,
        "gpu_model_load_ms": None,
        "telemetry_after_load": _collect_gpu_telemetry(None),
        "telemetry_after_run": _collect_gpu_telemetry(None),
    }

    if args.mode in ("cpu_n1", "cpu_nall"):
        # Prediction-only loop on pre-computed contiguous float32 array
        for _ in range(args.warmup):
            _ = rf.predict(X_f32)

        predict_ms: list[float] = []
        last_pred = cpu_ref
        for _ in range(args.repeats):
            t0 = time.perf_counter_ns()
            last_pred = np.asarray(rf.predict(X_f32), dtype=np.float64)
            t1 = time.perf_counter_ns()
            predict_ms.append((t1 - t0) / 1e6)

        # Same-iteration CPU full end-to-end loop: raw DataFrame -> prep+float32 -> predict
        for _ in range(args.warmup):
            _ = rf.predict(_preprocess_to_float32(prep, batch_df))

        e2e_preprocess_ms: list[float] = []
        e2e_cpu_predict_ms: list[float] = []
        full_e2e_ms: list[float] = []
        for _ in range(args.repeats):
            t0 = time.perf_counter_ns()
            x_iter = _preprocess_to_float32(prep, batch_df)
            t1 = time.perf_counter_ns()
            _ = rf.predict(x_iter)
            t2 = time.perf_counter_ns()
            e2e_preprocess_ms.append((t1 - t0) / 1e6)
            e2e_cpu_predict_ms.append((t2 - t1) / 1e6)
            full_e2e_ms.append((t2 - t0) / 1e6)

        result["latency_ms"] = predict_ms
        result["predict_ms"] = list(predict_ms)
        result["preprocess_ms"] = e2e_preprocess_ms
        result["cpu_predict_ms"] = e2e_cpu_predict_ms
        result["full_e2e_ms"] = full_e2e_ms
        result["max_abs_err_vs_cpu"] = float(np.max(np.abs(last_pred - cpu_ref)))
        result["pred_mean"] = float(np.mean(last_pred))
        result["pred_std"] = float(np.std(last_pred))

    elif args.mode in ("gpu_compute", "gpu_transfer_predict", "gpu_full_e2e"):
        import cupy as cp
        import nvforest

        t_load0 = time.perf_counter_ns()
        gpu_model = nvforest.load_from_sklearn(rf, device="gpu")
        cp.cuda.runtime.deviceSynchronize()
        result["gpu_model_load_ms"] = (time.perf_counter_ns() - t_load0) / 1e6
        result["telemetry_after_load"] = _collect_gpu_telemetry(cp)

        if args.mode == "gpu_compute":
            X_gpu = cp.asarray(X_f32)
            cp.cuda.runtime.deviceSynchronize()

            for _ in range(args.warmup):
                _ = gpu_model.predict(X_gpu)
            cp.cuda.runtime.deviceSynchronize()

            compute_ms: list[float] = []
            gpu_out = None
            for _ in range(args.repeats):
                cp.cuda.runtime.deviceSynchronize()
                t0 = time.perf_counter_ns()
                gpu_out = gpu_model.predict(X_gpu)
                cp.cuda.runtime.deviceSynchronize()
                t1 = time.perf_counter_ns()
                compute_ms.append((t1 - t0) / 1e6)

            last_pred = np.asarray(gpu_out.get().ravel(), dtype=np.float64)
            result["latency_ms"] = compute_ms
            result["predict_ms"] = list(compute_ms)

        elif args.mode == "gpu_transfer_predict":
            for _ in range(args.warmup):
                X_w = cp.asarray(X_f32)
                out_w = gpu_model.predict(X_w)
                _ = out_w.get().ravel()
            cp.cuda.runtime.deviceSynchronize()

            # Clean unsplit transfer+predict loop (no intermediate syncs)
            tp_ms: list[float] = []
            last_pred = np.empty((0,), dtype=np.float64)
            for _ in range(args.repeats):
                cp.cuda.runtime.deviceSynchronize()
                t0 = time.perf_counter_ns()
                X_gpu = cp.asarray(X_f32)
                gpu_out = gpu_model.predict(X_gpu)
                last_pred = np.asarray(gpu_out.get().ravel(), dtype=np.float64)
                cp.cuda.runtime.deviceSynchronize()
                t1 = time.perf_counter_ns()
                tp_ms.append((t1 - t0) / 1e6)

            h2d_ms, predict_ms, d2h_ms = _time_gpu_stage_breakdown(
                cp, gpu_model, X_f32, args.warmup, args.repeats
            )
            result["latency_ms"] = tp_ms
            result["transfer_predict_ms"] = list(tp_ms)
            result["h2d_ms"] = h2d_ms
            result["predict_ms"] = predict_ms
            result["d2h_ms"] = d2h_ms

        else:  # gpu_full_e2e
            for _ in range(args.warmup):
                x_w = _preprocess_to_float32(prep, batch_df)
                X_w = cp.asarray(x_w)
                out_w = gpu_model.predict(X_w)
                _ = out_w.get().ravel()
            cp.cuda.runtime.deviceSynchronize()

            # Same-iteration stage-synced full E2E loop:
            # raw DataFrame -> CPU prep+float32 -> H2D -> GPU predict -> D2H
            e2e_preprocess_ms: list[float] = []
            h2d_ms: list[float] = []
            predict_ms: list[float] = []
            d2h_ms: list[float] = []
            full_ms: list[float] = []
            last_pred = np.empty((0,), dtype=np.float64)
            for _ in range(args.repeats):
                cp.cuda.runtime.deviceSynchronize()
                t0 = time.perf_counter_ns()
                x_iter = _preprocess_to_float32(prep, batch_df)
                t1 = time.perf_counter_ns()
                X_gpu = cp.asarray(x_iter)
                cp.cuda.runtime.deviceSynchronize()
                t2 = time.perf_counter_ns()
                gpu_out = gpu_model.predict(X_gpu)
                cp.cuda.runtime.deviceSynchronize()
                t3 = time.perf_counter_ns()
                last_pred = np.asarray(gpu_out.get().ravel(), dtype=np.float64)
                cp.cuda.runtime.deviceSynchronize()
                t4 = time.perf_counter_ns()

                e2e_preprocess_ms.append((t1 - t0) / 1e6)
                h2d_ms.append((t2 - t1) / 1e6)
                predict_ms.append((t3 - t2) / 1e6)
                d2h_ms.append((t4 - t3) / 1e6)
                full_ms.append((t4 - t0) / 1e6)

            result["latency_ms"] = full_ms
            result["full_e2e_ms"] = list(full_ms)
            result["preprocess_ms"] = e2e_preprocess_ms
            result["h2d_ms"] = h2d_ms
            result["predict_ms"] = predict_ms
            result["d2h_ms"] = d2h_ms

        result["telemetry_after_run"] = _collect_gpu_telemetry(cp)
        result["max_abs_err_vs_cpu"] = float(np.max(np.abs(last_pred - cpu_ref)))
        result["pred_mean"] = float(np.mean(last_pred))
        result["pred_std"] = float(np.std(last_pred))

    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    result["summary"] = {
        "latency": _stats(result["latency_ms"], args.batch_size),
        "preprocess": _stats(result["preprocess_ms"], args.batch_size),
        "cpu_predict": _stats(result["cpu_predict_ms"], args.batch_size),
        "h2d": _stats(result["h2d_ms"]),
        "predict": _stats(result["predict_ms"]),
        "d2h": _stats(result["d2h_ms"]),
        "transfer_predict": _stats(result["transfer_predict_ms"], args.batch_size),
        "full_e2e": _stats(result["full_e2e_ms"], args.batch_size),
    }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated DeliverIQ RF benchmark worker.")
    parser.add_argument("--mode", choices=list(MODE_SPECS.keys()), required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deliveriq-dir", type=str, default=str(DEFAULT_DELIVERIQ_DIR))
    parser.add_argument("--output-json", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("warmup must be >= 0 and repeats must be >= 1")

    payload = run_worker(args)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
