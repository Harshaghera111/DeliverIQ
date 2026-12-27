"""Unit tests for reproducible randomized benchmark configuration order."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import run_benchmark  # noqa: E402


def _make_stub_worker_payload(mode: str, batch_size: int) -> dict:
    return {
        "mode": mode,
        "primary_metric": f"{mode}_ms",
        "includes_cpu_preprocess": mode == "gpu_full_e2e",
        "includes_transfer": mode in ("gpu_transfer_predict", "gpu_full_e2e"),
        "effective_cpu_n_jobs": 1 if mode == "cpu_n1" else (-1 if mode == "cpu_nall" else None),
        "batch_size": batch_size,
        "seed": 42,
        "warmup": 1,
        "repeats": 2,
        "input_hash": f"hash_{batch_size}",
        "max_abs_err_vs_cpu": 0.0,
        "model_type": "RandomForestRegressor",
        "n_estimators": 100,
        "latency_ms": [1.0, 1.1],
        "preprocess_ms": [0.4, 0.4],
        "cpu_predict_ms": [0.6, 0.7] if mode in ("cpu_n1", "cpu_nall") else [],
        "h2d_ms": [],
        "predict_ms": [1.0, 1.1],
        "d2h_ms": [],
        "transfer_predict_ms": [],
        "full_e2e_ms": [1.0, 1.1] if mode in ("cpu_n1", "cpu_nall", "gpu_full_e2e") else [],
        "joblib_load_ms": 100.0,
        "gpu_model_load_ms": None,
        "telemetry_after_run": {
            "cuda_mem_used_mib": None,
            "cupy_pool_used_mib": None,
            "cupy_pool_total_mib": None,
            "nvml_power_w": None,
        },
        "summary": {
            "latency": {
                "median_ms": 1.05,
                "p95_ms": 1.095,
                "mean_ms": 1.05,
                "std_ms": 0.07,
                "min_ms": 1.0,
                "max_ms": 1.1,
                "median_throughput_rows_s": batch_size / 0.00105,
            },
            "preprocess": {"median_ms": 0.4},
            "cpu_predict": {"median_ms": 0.65 if mode in ("cpu_n1", "cpu_nall") else None},
            "h2d": {"median_ms": None},
            "predict": {"median_ms": 1.05},
            "d2h": {"median_ms": None},
            "transfer_predict": {"median_ms": None},
            "full_e2e": {"median_ms": 1.05, "p95_ms": 1.095},
        },
    }


class TestBenchmarkExecutionOrder(unittest.TestCase):
    def test_schedule_is_reproducible_and_complete(self) -> None:
        modes = ["cpu_n1", "cpu_nall", "gpu_compute", "gpu_transfer_predict", "gpu_full_e2e"]
        batch_sizes = [1, 32, 128, 512]
        expected = {(bs, m) for bs in batch_sizes for m in modes}

        sched_a = run_benchmark.build_execution_schedule(modes, batch_sizes, order_seed=123)
        sched_b = run_benchmark.build_execution_schedule(modes, batch_sizes, order_seed=123)
        sched_c = run_benchmark.build_execution_schedule(modes, batch_sizes, order_seed=999)

        self.assertEqual(sched_a, sched_b)
        self.assertNotEqual(sched_a, sched_c)
        self.assertEqual(len(sched_a), len(expected))
        self.assertEqual(set(sched_a), expected)

    def test_main_runs_isolated_subprocesses_and_records_order_metadata(self) -> None:
        modes = ["cpu_n1", "gpu_compute", "gpu_full_e2e"]
        batch_sizes = [1, 32, 128]
        order_seed = 777
        expected_schedule = run_benchmark.build_execution_schedule(modes, batch_sizes, order_seed)

        invoked_pairs: list[tuple[int, str]] = []

        def fake_subprocess_run(cmd, **kwargs):
            # Handle platform.platform() / collect_environment_metadata() calls vs worker.py calls
            if len(cmd) < 2 or "worker.py" not in str(cmd[1]):
                out = "" if kwargs.get("text") else b""
                return type("Proc", (), {"returncode": 0, "stdout": out, "stderr": out})()

            mode = cmd[cmd.index("--mode") + 1]
            bs = int(cmd[cmd.index("--batch-size") + 1])
            out_json = Path(cmd[cmd.index("--output-json") + 1])
            invoked_pairs.append((bs, mode))
            out_json.write_text(json.dumps(_make_stub_worker_payload(mode, bs)), encoding="utf-8")
            return type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        with tempfile.TemporaryDirectory() as tmp:
            with patch("run_benchmark.subprocess.run", side_effect=fake_subprocess_run):
                run_benchmark.main([
                    "--modes", *modes,
                    "--batch-sizes", *(str(b) for b in batch_sizes),
                    "--warmup", "1",
                    "--repeats", "2",
                    "--seed", "42",
                    "--order-seed", str(order_seed),
                    "--tag", "order_test",
                    "--output-root", tmp,
                ])

            self.assertEqual(invoked_pairs, expected_schedule)
            self.assertEqual(len(invoked_pairs), len(modes) * len(batch_sizes))

            run_dirs = list(Path(tmp).iterdir())
            self.assertEqual(len(run_dirs), 1)
            meta = json.loads((run_dirs[0] / "run_metadata.json").read_text(encoding="utf-8"))

            self.assertEqual(meta["config"]["order_seed"], order_seed)
            recorded_pairs = [(e["batch_size"], e["mode"]) for e in meta["execution_order"]]
            self.assertEqual(recorded_pairs, expected_schedule)
            self.assertEqual(
                [e["order_index"] for e in meta["execution_order"]],
                list(range(len(expected_schedule))),
            )


if __name__ == "__main__":
    unittest.main()
