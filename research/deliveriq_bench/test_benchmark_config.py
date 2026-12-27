"""Unit tests for benchmark path resolution and analysis run-ID CLI selection."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = BENCH_DIR / "analysis"

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import analyze_phase1  # noqa: E402
import run_benchmark  # noqa: E402
import worker  # noqa: E402


class TestBenchmarkPathResolution(unittest.TestCase):
    def test_default_deliveriq_dir_points_to_repo_root(self) -> None:
        expected_root = BENCH_DIR.parent.parent.resolve()
        self.assertEqual(worker.DEFAULT_DELIVERIQ_DIR, expected_root)
        self.assertEqual(run_benchmark.DEFAULT_DELIVERIQ_DIR, expected_root)
        self.assertTrue((worker.DEFAULT_DELIVERIQ_DIR / "models" / "best_model.joblib").is_file())
        self.assertTrue((worker.DEFAULT_DELIVERIQ_DIR / "data" / "cleaned_data.csv").is_file())

    def test_resolve_consolidated_and_sibling_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Consolidated layout: <repo>/research/deliveriq_bench
            consolidated_repo = tmp_path / "consolidated"
            bench_a = consolidated_repo / "research" / "deliveriq_bench"
            bench_a.mkdir(parents=True)
            (consolidated_repo / "models").mkdir()
            (consolidated_repo / "models" / "best_model.joblib").write_bytes(b"stub")
            self.assertEqual(worker.resolve_default_deliveriq_dir(bench_a), consolidated_repo.resolve())

            # Sibling layout: <ws>/deliveriq_bench alongside <ws>/DeliverIQ
            ws = tmp_path / "workspace"
            bench_b = ws / "deliveriq_bench"
            sibling_repo = ws / "DeliverIQ"
            bench_b.mkdir(parents=True)
            (sibling_repo / "models").mkdir(parents=True)
            (sibling_repo / "models" / "best_model.joblib").write_bytes(b"stub")
            self.assertEqual(worker.resolve_default_deliveriq_dir(bench_b), sibling_repo.resolve())


class TestAnalysisRunIdSelection(unittest.TestCase):
    def test_parse_args_requires_run_id(self) -> None:
        with self.assertRaises(SystemExit):
            analyze_phase1.parse_args([])

    def test_parse_args_accepts_run_id(self) -> None:
        args = analyze_phase1.parse_args(["--run-id", "20261223T142015Z_phase1_full"])
        self.assertEqual(args.run_id, "20261223T142015Z_phase1_full")

    def test_resolve_run_paths_existing_runs(self) -> None:
        for run_id in ("20261223T142015Z_phase1_full", "20261223T171207Z_phase1_small_batch_crossover"):
            results_dir, out_dir, fig_dir, table_dir = analyze_phase1.resolve_run_paths(run_id)
            self.assertTrue((results_dir / "raw_measurements.csv").is_file())
            self.assertTrue((results_dir / "summary.csv").is_file())
            self.assertEqual(out_dir, BENCH_DIR / "analysis" / "outputs" / run_id)
            self.assertEqual(fig_dir, out_dir / "figures")
            self.assertEqual(table_dir, out_dir / "tables")

    def test_resolve_run_paths_missing_run_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            analyze_phase1.resolve_run_paths("nonexistent_run_id")


if __name__ == "__main__":
    unittest.main()
