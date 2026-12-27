"""Synthetic-data tests for session-aware statistical analysis."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = BENCH_DIR / "analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import analyze_sessions  # noqa: E402


def _write_synthetic_session(
    root: Path,
    suite_id: str,
    session_idx: int,
    seed: int,
    order_seed: int,
    cpu_latencies: list[float],
    gpu_latencies: list[float],
    batch_size: int = 128,
) -> Path:
    session_id = f"session_{session_idx:02d}"
    run_id = f"{suite_id}_{session_id}_seed{seed}"
    s_dir = root / run_id
    s_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    input_hash = f"hash_{session_id}_{batch_size}"
    for mode, vals in (("cpu_n1", cpu_latencies), ("gpu_full_e2e", gpu_latencies)):
        for idx, lat in enumerate(vals):
            rows.append({
                "run_id": run_id,
                "mode": mode,
                "batch_size": batch_size,
                "iter": idx,
                "latency_ms": lat,
                "full_e2e_ms": lat,
                "input_hash": input_hash,
            })
    pd.DataFrame(rows).to_csv(s_dir / "raw_measurements.csv", index=False)
    (s_dir / "run_metadata.json").write_text(
        json.dumps({
            "run_id": run_id,
            "session_id": session_id,
            "config": {"seed": seed, "order_seed": order_seed, "warmup": 5, "repeats": len(cpu_latencies)},
        }),
        encoding="utf-8",
    )
    return s_dir


class TestSessionStatisticalAnalysis(unittest.TestCase):
    def test_cluster_bootstrap_preserves_session_correlation_and_reproducibility(self) -> None:
        # 5 sessions where all 40 iterations inside each session are identical (10, 20, 30, 40, 50 ms)
        session_arrays = [np.full(40, val, dtype=np.float64) for val in (10.0, 20.0, 30.0, 40.0, 50.0)]

        pt1, lo1, hi1 = analyze_sessions.session_cluster_bootstrap_ci(
            session_arrays, np.median, n_bootstrap=1000, seed=123
        )
        pt2, lo2, hi2 = analyze_sessions.session_cluster_bootstrap_ci(
            session_arrays, np.median, n_bootstrap=1000, seed=123
        )

        self.assertEqual(pt1, 30.0)
        self.assertEqual((pt1, lo1, hi1), (pt2, lo2, hi2))
        # Cluster bootstrap over [10,20,30,40,50] must yield a wide CI (not collapsed by 40x repeats)
        self.assertLessEqual(lo1, 20.0)
        self.assertGreaterEqual(hi1, 40.0)

    def test_synthetic_5_sessions_speedup_null_effect_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            results_root = tmp_path / "results"
            out_dir = tmp_path / "out"
            suite_id = "20261225T000000Z_synth"

            rng = np.random.default_rng(7)
            session_dirs = []
            for s in range(1, 6):
                # True 5x speedup in E2E (cpu_n1 ~ 10 ms, gpu_full_e2e ~ 2 ms)
                cpu_vals = (10.0 + rng.normal(0.0, 0.2, size=50)).tolist()
                gpu_vals = (2.0 + rng.normal(0.0, 0.05, size=50)).tolist()
                session_dirs.append(
                    _write_synthetic_session(
                        results_root, suite_id, s, seed=42 + s * 100, order_seed=500 + s,
                        cpu_latencies=cpu_vals, gpu_latencies=gpu_vals, batch_size=128,
                    )
                )

            outputs = analyze_sessions.run_analysis(
                session_dirs=session_dirs,
                out_dir=out_dir,
                suite_label=suite_id,
                n_bootstrap=1000,
                bootstrap_seed=42,
            )

            for path in outputs.values():
                self.assertTrue(path.is_file(), f"Missing output file: {path}")

            per_sess = pd.read_csv(outputs["per_session_summary"])
            pooled = pd.read_csv(outputs["pooled_summary"])
            paired = pd.read_csv(outputs["paired_comparisons"])
            md_text = outputs["markdown_report"].read_text(encoding="utf-8")

            self.assertEqual(len(per_sess), 10)  # 5 sessions * 2 modes
            self.assertEqual(len(pooled), 2)
            self.assertEqual(len(paired), 1)

            row_p = paired.iloc[0]
            self.assertEqual(row_p["n_paired_sessions"], 5)
            self.assertTrue(bool(row_p["input_hashes_matched"]))
            self.assertAlmostEqual(row_p["pooled_speedup_x"], 5.0, delta=0.2)
            self.assertLess(row_p["speedup_ci95_low_x"], row_p["pooled_speedup_x"])
            self.assertGreater(row_p["speedup_ci95_high_x"], row_p["pooled_speedup_x"])
            # With S=5 paired sessions, two-sided Wilcoxon p cannot be < 0.0625
            self.assertGreaterEqual(row_p["session_paired_wilcoxon_p"], 0.0625 - 1e-12)

            self.assertIn("Assumptions and Limitations", md_text)
            self.assertIn("0.0625", md_text)

    def test_null_effect_does_not_invent_significance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            results_root = tmp_path / "results"
            out_dir = tmp_path / "out_null"
            suite_id = "20261225T000000Z_null"

            session_dirs = []
            for s in range(1, 6):
                # Alternating slight differences -> true speedup ~ 1.0x
                offset = 0.2 if s % 2 == 0 else -0.2
                cpu_vals = [5.0 + offset] * 30
                gpu_vals = [5.0 - offset] * 30
                session_dirs.append(
                    _write_synthetic_session(
                        results_root, suite_id, s, seed=10 + s, order_seed=20 + s,
                        cpu_latencies=cpu_vals, gpu_latencies=gpu_vals, batch_size=32,
                    )
                )

            outputs = analyze_sessions.run_analysis(
                session_dirs=session_dirs,
                out_dir=out_dir,
                suite_label=suite_id,
                n_bootstrap=1000,
                bootstrap_seed=42,
            )
            paired = pd.read_csv(outputs["paired_comparisons"])
            row = paired.iloc[0]
            self.assertLessEqual(row["speedup_ci95_low_x"], 1.0)
            self.assertGreaterEqual(row["speedup_ci95_high_x"], 1.0)
            self.assertGreater(row["session_paired_wilcoxon_p"], 0.5)


if __name__ == "__main__":
    unittest.main()
