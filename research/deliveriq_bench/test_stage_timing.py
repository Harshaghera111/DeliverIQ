"""Tests for same-iteration stage timing, CSV persistence, and stage aggregation."""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = BENCH_DIR / "analysis"

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import analyze_phase1  # noqa: E402
import run_benchmark  # noqa: E402
import worker  # noqa: E402


class TestSameIterationStageTiming(unittest.TestCase):
    def _run_mode(self, mode: str, batch_size: int = 4, warmup: int = 1, repeats: int = 3) -> dict:
        args = argparse.Namespace(
            mode=mode,
            batch_size=batch_size,
            warmup=warmup,
            repeats=repeats,
            seed=42,
            deliveriq_dir=str(worker.DEFAULT_DELIVERIQ_DIR),
            output_json="",
        )
        return worker.run_worker(args)

    def test_gpu_full_e2e_same_iteration_additivity_and_parity(self) -> None:
        res = self._run_mode("gpu_full_e2e", batch_size=4, warmup=1, repeats=4)
        self.assertEqual(len(res["latency_ms"]), 4)
        self.assertEqual(len(res["preprocess_ms"]), 4)
        self.assertEqual(len(res["h2d_ms"]), 4)
        self.assertEqual(len(res["predict_ms"]), 4)
        self.assertEqual(len(res["d2h_ms"]), 4)
        self.assertEqual(len(res["full_e2e_ms"]), 4)

        for i in range(4):
            prep = res["preprocess_ms"][i]
            h2d = res["h2d_ms"][i]
            pred = res["predict_ms"][i]
            d2h = res["d2h_ms"][i]
            e2e = res["full_e2e_ms"][i]

            self.assertGreaterEqual(prep, 0.0)
            self.assertGreaterEqual(h2d, 0.0)
            self.assertGreaterEqual(pred, 0.0)
            self.assertGreaterEqual(d2h, 0.0)
            self.assertGreaterEqual(e2e, 0.0)
            self.assertAlmostEqual(prep + h2d + pred + d2h, e2e, places=9)

        self.assertLess(res["max_abs_err_vs_cpu"], 1e-10)

    def test_cpu_e2e_same_iteration_additivity_and_preserve_predict_only(self) -> None:
        for mode in ("cpu_n1", "cpu_nall"):
            res = self._run_mode(mode, batch_size=4, warmup=1, repeats=3)
            self.assertEqual(len(res["latency_ms"]), 3)
            self.assertEqual(len(res["preprocess_ms"]), 3)
            self.assertEqual(len(res["cpu_predict_ms"]), 3)
            self.assertEqual(len(res["full_e2e_ms"]), 3)
            for prep, cpu_pred, e2e, pred_only in zip(
                res["preprocess_ms"], res["cpu_predict_ms"], res["full_e2e_ms"], res["latency_ms"]
            ):
                self.assertGreaterEqual(prep, 0.0)
                self.assertGreaterEqual(cpu_pred, 0.0)
                self.assertGreaterEqual(pred_only, 0.0)
                self.assertAlmostEqual(prep + cpu_pred, e2e, places=9)
            self.assertLess(res["max_abs_err_vs_cpu"], 1e-12)

    def test_gpu_compute_and_transfer_predict_preserved(self) -> None:
        gc_res = self._run_mode("gpu_compute", batch_size=4, warmup=1, repeats=3)
        gtp_res = self._run_mode("gpu_transfer_predict", batch_size=4, warmup=1, repeats=3)

        self.assertEqual(gc_res["primary_metric"], "gpu_compute_only_ms")
        self.assertEqual(gtp_res["primary_metric"], "gpu_transfer_predict_ms")
        self.assertEqual(len(gc_res["latency_ms"]), 3)
        self.assertEqual(len(gtp_res["latency_ms"]), 3)
        self.assertTrue(all(v >= 0.0 for v in gc_res["latency_ms"]))
        self.assertTrue(all(v >= 0.0 for v in gtp_res["latency_ms"]))
        self.assertLess(gc_res["max_abs_err_vs_cpu"], 1e-10)
        self.assertLess(gtp_res["max_abs_err_vs_cpu"], 1e-10)

    def test_raw_csv_and_stage_decomposition_from_same_iteration(self) -> None:
        results = [
            self._run_mode("cpu_n1", batch_size=4, warmup=1, repeats=3),
            self._run_mode("cpu_nall", batch_size=4, warmup=1, repeats=3),
            self._run_mode("gpu_full_e2e", batch_size=4, warmup=1, repeats=3),
        ]
        run_meta = {
            "run_id": "test_same_iter",
            "environment": {
                "timestamp_utc": "2026-12-25T00:00:00+00:00",
                "cpu_model": "test-cpu",
                "cpu_logical_cores": 4,
                "python_version": "3.12",
                "gpu": {"name": "test-gpu", "compute_cap": "12.0", "driver_version": "000"},
                "packages": {"scikit-learn": "1.9.1", "nvforest-cu13": "26.12.0"},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            table_dir = Path(tmp) / "tables"
            table_dir.mkdir(parents=True, exist_ok=True)

            raw_csv, summary_csv, _ = run_benchmark.write_outputs(out_dir, run_meta, results)
            with raw_csv.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 9)

            raw_df = pd.read_csv(raw_csv)
            summary_df = pd.read_csv(summary_csv)
            self.assertIn("cpu_predict_ms", raw_df.columns)
            self.assertTrue(raw_df[raw_df["mode"] == "cpu_n1"]["cpu_predict_ms"].notna().all())
            self.assertTrue(raw_df[raw_df["mode"] == "gpu_full_e2e"]["cpu_predict_ms"].isna().all())

            decomp_df = analyze_phase1.compute_e2e_decomposition(
                raw_df, summary_df, table_dir, batch_sizes=[4]
            )
            row = decomp_df.iloc[0]
            self.assertAlmostEqual(row["gpu_unsplit_residual_ms"], 0.0, places=5)
            self.assertAlmostEqual(
                row["gpu_preprocess_pct_of_e2e"] + row["gpu_stages_pct_of_e2e"],
                100.0,
                places=4,
            )
            self.assertTrue(pd.notna(row["cpu_n1_e2e_predict_ms"]))
            self.assertTrue(pd.notna(row["cpu_nall_e2e_predict_ms"]))

    def test_historical_csv_without_cpu_predict_ms_does_not_invent_values(self) -> None:
        hist_dir, _, _, _ = analyze_phase1.resolve_run_paths("20261223T142015Z_phase1_full")
        raw_df, summary_df, _ = analyze_phase1.load_data(hist_dir)
        self.assertNotIn("cpu_predict_ms", raw_df.columns)
        batch_sizes = sorted(int(b) for b in summary_df["batch_size"].unique())

        with tempfile.TemporaryDirectory() as tmp:
            decomp_df = analyze_phase1.compute_e2e_decomposition(
                raw_df, summary_df, Path(tmp), batch_sizes=batch_sizes
            )
            self.assertEqual(len(decomp_df), len(batch_sizes))
            self.assertTrue(decomp_df["cpu_n1_e2e_predict_ms"].isna().all())
            self.assertTrue(decomp_df["cpu_nall_e2e_predict_ms"].isna().all())


if __name__ == "__main__":
    unittest.main()
