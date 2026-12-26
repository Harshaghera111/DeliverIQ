"""Phase 2 CPU vs GPU Random Forest benchmark orchestrator for NYC Taxi model.

Runs each (mode, batch_size) configuration in a fresh isolated subprocess
via taxi_worker.py and writes raw_measurements.csv, summary.csv, and
run_metadata.json under research/taxi_bench/results/<run_id>/.
If a subprocess fails (e.g. OOM), records the failure without discarding
successful configurations.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from taxi_worker import DEFAULT_DELIVERIQ_DIR, MODE_SPECS

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_BATCH_SIZES = [100_000, 250_000, 500_000, 1_000_000]
DEFAULT_MODES = ["cpu_n1", "cpu_nall", "gpu_compute", "gpu_transfer_predict", "gpu_full_e2e"]


def _fmt_float(val: float | None, precision: int = 6) -> str:
    return "" if val is None else f"{val:.{precision}f}"


def _series_val(values: list[float], idx: int) -> str:
    return f"{values[idx]:.6f}" if idx < len(values) else ""


def _run_cmd_text(cmd: list[str]) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10)
        return proc.stdout.strip()
    except Exception:
        return None


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_environment_metadata(deliveriq_dir: Path) -> dict[str, Any]:
    cpu_model = None
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass

    ram_gib = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_gib = round(kb / (1024 * 1024), 2)
                break
    except Exception:
        pass

    gpu_info: dict[str, Any] = {
        "name": None,
        "compute_cap": None,
        "driver_version": None,
        "memory_total_mib": None,
    }
    nvidia_csv = _run_cmd_text(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if nvidia_csv:
        parts = [p.strip() for p in nvidia_csv.splitlines()[0].split(",")]
        if len(parts) >= 4:
            gpu_info = {
                "name": parts[0],
                "compute_cap": parts[1],
                "driver_version": parts[2],
                "memory_total_mib": int(parts[3]),
            }

    deliveriq_commit = _run_cmd_text(["git", "-C", str(deliveriq_dir), "rev-parse", "--short", "HEAD"])

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "wsl2": "microsoft" in platform.release().lower(),
        "cpu_model": cpu_model,
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gib": ram_gib,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "gpu": gpu_info,
        "packages": {
            "numpy": _pkg_version("numpy"),
            "pandas": _pkg_version("pandas"),
            "scipy": _pkg_version("scipy"),
            "scikit-learn": _pkg_version("scikit-learn"),
            "joblib": _pkg_version("joblib"),
            "pyarrow": _pkg_version("pyarrow"),
            "nvforest-cu13": _pkg_version("nvforest-cu13"),
            "treelite": _pkg_version("treelite"),
            "cupy-cuda13x": _pkg_version("cupy-cuda13x"),
            "cudf-cu13": _pkg_version("cudf-cu13"),
            "cuml-cu13": _pkg_version("cuml-cu13"),
            "pynvml": _pkg_version("pynvml") or _pkg_version("nvidia-ml-py"),
        },
        "deliveriq_git_commit": deliveriq_commit,
    }


def _verify_input_hashes(results: list[dict[str, Any]]) -> None:
    by_bs: dict[int, set[str]] = {}
    for res in results:
        by_bs.setdefault(res["batch_size"], set()).add(res["input_hash"])
    mismatches = {bs: sorted(hashes) for bs, hashes in by_bs.items() if len(hashes) > 1}
    if mismatches:
        raise RuntimeError(f"Input sample hash mismatch across modes for batch sizes: {mismatches}")


def build_execution_schedule(
    modes: Sequence[str],
    batch_sizes: Sequence[int],
    order_seed: int,
) -> list[tuple[int, str]]:
    configs = [(int(bs), str(mode)) for bs in batch_sizes for mode in modes]
    rng = random.Random(order_seed)
    rng.shuffle(configs)
    return configs


def write_outputs(
    out_dir: Path,
    run_meta: dict[str, Any],
    results: list[dict[str, Any]],
) -> tuple[Path, Path, Path]:
    if (out_dir / "raw_measurements.csv").exists() and (out_dir / "summary.csv").exists():
        raise FileExistsError(f"Refusing to overwrite completed results directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = out_dir / "raw_measurements.csv"
    summary_csv = out_dir / "summary.csv"
    meta_json = out_dir / "run_metadata.json"

    env = run_meta["environment"]
    gpu = env["gpu"]

    raw_fields = [
        "run_id",
        "timestamp_utc",
        "mode",
        "primary_metric",
        "includes_cpu_preprocess",
        "includes_transfer",
        "effective_cpu_n_jobs",
        "batch_size",
        "iter",
        "latency_ms",
        "throughput_rows_s",
        "preprocess_ms",
        "cpu_predict_ms",
        "h2d_ms",
        "predict_ms",
        "d2h_ms",
        "transfer_predict_ms",
        "full_e2e_ms",
        "seed",
        "warmup",
        "repeats",
        "input_hash",
        "max_abs_err_vs_cpu",
        "gpu_mem_used_mib",
        "cupy_pool_used_mib",
        "cupy_pool_total_mib",
        "nvml_power_w",
        "model_type",
        "n_estimators",
        "cpu_model",
        "cpu_cores",
        "gpu_name",
        "gpu_cc",
        "driver_version",
        "python_version",
        "sklearn_version",
        "nvforest_version",
    ]
    with raw_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=raw_fields)
        writer.writeheader()
        for res in results:
            tel = res["telemetry_after_run"]
            bs = res["batch_size"]
            for idx, lat in enumerate(res["latency_ms"]):
                writer.writerow(
                    {
                        "run_id": run_meta["run_id"],
                        "timestamp_utc": env["timestamp_utc"],
                        "mode": res["mode"],
                        "primary_metric": res["primary_metric"],
                        "includes_cpu_preprocess": res["includes_cpu_preprocess"],
                        "includes_transfer": res["includes_transfer"],
                        "effective_cpu_n_jobs": (
                            "" if res["effective_cpu_n_jobs"] is None else res["effective_cpu_n_jobs"]
                        ),
                        "batch_size": bs,
                        "iter": idx,
                        "latency_ms": f"{lat:.6f}",
                        "throughput_rows_s": f"{(bs / (lat / 1000.0)):.2f}" if lat > 0 else "",
                        "preprocess_ms": _series_val(res["preprocess_ms"], idx),
                        "cpu_predict_ms": _series_val(res.get("cpu_predict_ms", []), idx),
                        "h2d_ms": _series_val(res["h2d_ms"], idx),
                        "predict_ms": _series_val(res["predict_ms"], idx),
                        "d2h_ms": _series_val(res["d2h_ms"], idx),
                        "transfer_predict_ms": _series_val(res["transfer_predict_ms"], idx),
                        "full_e2e_ms": _series_val(res["full_e2e_ms"], idx),
                        "seed": res["seed"],
                        "warmup": res["warmup"],
                        "repeats": res["repeats"],
                        "input_hash": res["input_hash"],
                        "max_abs_err_vs_cpu": f"{res['max_abs_err_vs_cpu']:.6e}",
                        "gpu_mem_used_mib": tel["cuda_mem_used_mib"],
                        "cupy_pool_used_mib": tel["cupy_pool_used_mib"],
                        "cupy_pool_total_mib": tel["cupy_pool_total_mib"],
                        "nvml_power_w": tel["nvml_power_w"],
                        "model_type": res["model_type"],
                        "n_estimators": res["n_estimators"],
                        "cpu_model": env["cpu_model"],
                        "cpu_cores": env["cpu_logical_cores"],
                        "gpu_name": gpu["name"],
                        "gpu_cc": gpu["compute_cap"],
                        "driver_version": gpu["driver_version"],
                        "python_version": env["python_version"],
                        "sklearn_version": env["packages"]["scikit-learn"],
                        "nvforest_version": env["packages"]["nvforest-cu13"],
                    }
                )

    summary_fields = [
        "run_id",
        "mode",
        "primary_metric",
        "includes_cpu_preprocess",
        "includes_transfer",
        "effective_cpu_n_jobs",
        "batch_size",
        "median_ms",
        "p95_ms",
        "mean_ms",
        "std_ms",
        "min_ms",
        "max_ms",
        "median_throughput_rows_s",
        "preprocess_median_ms",
        "cpu_predict_median_ms",
        "h2d_median_ms",
        "predict_median_ms",
        "d2h_median_ms",
        "transfer_predict_median_ms",
        "full_e2e_median_ms",
        "full_e2e_p95_ms",
        "joblib_load_ms",
        "gpu_model_load_ms",
        "gpu_mem_used_mib",
        "cupy_pool_used_mib",
        "cupy_pool_total_mib",
        "nvml_power_w",
        "max_abs_err_vs_cpu",
        "input_hash",
        "repeats",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields)
        writer.writeheader()
        for res in results:
            s = res["summary"]
            tel = res["telemetry_after_run"]
            writer.writerow(
                {
                    "run_id": run_meta["run_id"],
                    "mode": res["mode"],
                    "primary_metric": res["primary_metric"],
                    "includes_cpu_preprocess": res["includes_cpu_preprocess"],
                    "includes_transfer": res["includes_transfer"],
                    "effective_cpu_n_jobs": (
                        "" if res["effective_cpu_n_jobs"] is None else res["effective_cpu_n_jobs"]
                    ),
                    "batch_size": res["batch_size"],
                    "median_ms": _fmt_float(s["latency"]["median_ms"]),
                    "p95_ms": _fmt_float(s["latency"]["p95_ms"]),
                    "mean_ms": _fmt_float(s["latency"]["mean_ms"]),
                    "std_ms": _fmt_float(s["latency"]["std_ms"]),
                    "min_ms": _fmt_float(s["latency"]["min_ms"]),
                    "max_ms": _fmt_float(s["latency"]["max_ms"]),
                    "median_throughput_rows_s": _fmt_float(s["latency"]["median_throughput_rows_s"], 2),
                    "preprocess_median_ms": _fmt_float(s["preprocess"]["median_ms"]),
                    "cpu_predict_median_ms": _fmt_float(s.get("cpu_predict", {}).get("median_ms")),
                    "h2d_median_ms": _fmt_float(s["h2d"]["median_ms"]),
                    "predict_median_ms": _fmt_float(s["predict"]["median_ms"]),
                    "d2h_median_ms": _fmt_float(s["d2h"]["median_ms"]),
                    "transfer_predict_median_ms": _fmt_float(s["transfer_predict"]["median_ms"]),
                    "full_e2e_median_ms": _fmt_float(s["full_e2e"]["median_ms"]),
                    "full_e2e_p95_ms": _fmt_float(s["full_e2e"]["p95_ms"]),
                    "joblib_load_ms": _fmt_float(res.get("joblib_load_ms"), 3),
                    "gpu_model_load_ms": _fmt_float(res["gpu_model_load_ms"], 3),
                    "gpu_mem_used_mib": tel["cuda_mem_used_mib"],
                    "cupy_pool_used_mib": tel["cupy_pool_used_mib"],
                    "cupy_pool_total_mib": tel["cupy_pool_total_mib"],
                    "nvml_power_w": tel["nvml_power_w"],
                    "max_abs_err_vs_cpu": f"{res['max_abs_err_vs_cpu']:.6e}",
                    "input_hash": res["input_hash"],
                    "repeats": res["repeats"],
                }
            )

    meta_json.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    return raw_csv, summary_csv, meta_json


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NYC Taxi RF CPU vs GPU benchmark runner.")
    parser.add_argument("--modes", nargs="+", choices=DEFAULT_MODES, default=DEFAULT_MODES)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=DEFAULT_BATCH_SIZES)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--order-seed", type=int, default=None)
    parser.add_argument("--session-id", type=str, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--deliveriq-dir", type=str, default=str(DEFAULT_DELIVERIQ_DIR))
    parser.add_argument("--tag", type=str, default="taxi_phase2")
    parser.add_argument("--output-root", type=str, default=str(BENCH_DIR / "results"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> Path:
    args = parse_args(argv)
    deliveriq_dir = Path(args.deliveriq_dir).resolve()
    worker_path = BENCH_DIR / "taxi_worker.py"
    order_seed = args.seed if args.order_seed is None else args.order_seed
    schedule = build_execution_schedule(args.modes, args.batch_sizes, order_seed)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = args.run_id or f"{stamp}_{args.tag}"
    out_dir = Path(args.output_root).resolve() / run_id
    if (out_dir / "raw_measurements.csv").exists() and (out_dir / "summary.csv").exists():
        raise FileExistsError(f"Refusing to overwrite completed results directory: {out_dir}")

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env_meta = collect_environment_metadata(deliveriq_dir)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    execution_order: list[dict[str, Any]] = []

    print(f"Benchmark run: {run_id}")
    print(f"Modes: {args.modes}")
    print(f"Batch sizes: {args.batch_sizes} | Warmup: {args.warmup} | Repeats: {args.repeats} | Order seed: {order_seed}")

    for order_idx, (batch_size, mode) in enumerate(schedule):
        tmp_json = ckpt_dir / f"{mode}_b{batch_size}.json"
        if tmp_json.exists() and tmp_json.stat().st_size > 0:
            res = json.loads(tmp_json.read_text(encoding="utf-8"))
            results.append(res)
            execution_order.append({
                "order_index": order_idx,
                "batch_size": batch_size,
                "mode": mode,
            })
            s = res["summary"]["latency"]
            print(
                f"  -> [{order_idx + 1}/{len(schedule)}] cached:     mode={mode:<20} batch_size={batch_size:<8} "
                f"median={s['median_ms']:.4f} ms"
            )
            continue

        cmd = [
            sys.executable,
            str(worker_path),
            "--mode",
            mode,
            "--batch-size",
            str(batch_size),
            "--warmup",
            str(args.warmup),
            "--repeats",
            str(args.repeats),
            "--seed",
            str(args.seed),
            "--deliveriq-dir",
            str(deliveriq_dir),
            "--output-json",
            str(tmp_json),
        ]
        print(f"  -> [{order_idx + 1}/{len(schedule)}] subprocess: mode={mode:<20} batch_size={batch_size:<8}", end=" ", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip().splitlines()[-3:]
            print(f"FAILED (exit={proc.returncode})")
            failures.append({
                "order_index": order_idx,
                "batch_size": batch_size,
                "mode": mode,
                "returncode": proc.returncode,
                "error": " | ".join(err_tail),
            })
            continue
        res = json.loads(tmp_json.read_text(encoding="utf-8"))
        results.append(res)
        execution_order.append({
            "order_index": order_idx,
            "batch_size": batch_size,
            "mode": mode,
        })
        s = res["summary"]["latency"]
        print(
            f"median={s['median_ms']:.4f} ms | p95={s['p95_ms']:.4f} ms | "
            f"thr={s['median_throughput_rows_s']:.0f} rows/s | max_err={res['max_abs_err_vs_cpu']:.2e}"
        )

    _verify_input_hashes(results)

    run_meta = {
        "run_id": run_id,
        "session_id": args.session_id,
        "command": sys.argv,
        "config": {
            "modes": args.modes,
            "batch_sizes": args.batch_sizes,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "seed": args.seed,
            "order_seed": order_seed,
            "session_id": args.session_id,
            "deliveriq_dir": str(deliveriq_dir),
            "tag": args.tag,
        },
        "execution_order": execution_order,
        "failures": failures,
        "mode_definitions": {m: MODE_SPECS[m] for m in args.modes},
        "environment": env_meta,
    }
    raw_csv, summary_csv, meta_json = write_outputs(out_dir, run_meta, results)
    print(f"\nSaved:\n  - {raw_csv}\n  - {summary_csv}\n  - {meta_json}")
    return out_dir


if __name__ == "__main__":
    main()
