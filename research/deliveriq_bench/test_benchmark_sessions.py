"""Unit tests for independent multi-session benchmark support."""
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
import run_sessions  # noqa: E402
from test_benchmark_order import _make_stub_worker_payload  # noqa: E402


class TestIndependentBenchmarkSessions(unittest.TestCase):
    def test_five_sessions_have_unique_ids_dirs_and_reproducible_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            specs_a = run_sessions.build_session_specs(
                num_sessions=5,
                suite_id="20261225T000000Z_phase2",
                base_seed=42,
                base_order_seed=542,
                output_root=Path(tmp),
            )
            specs_b = run_sessions.build_session_specs(
                num_sessions=5,
                suite_id="20261225T000000Z_phase2",
                base_seed=42,
                base_order_seed=542,
                output_root=Path(tmp),
            )

        self.assertEqual(len(specs_a), 5)
        self.assertEqual(specs_a, specs_b)

        session_ids = [s["session_id"] for s in specs_a]
        run_ids = [s["run_id"] for s in specs_a]
        out_dirs = [s["out_dir"] for s in specs_a]
        seeds = [s["seed"] for s in specs_a]
        order_seeds = [s["order_seed"] for s in specs_a]

        self.assertEqual(len(set(session_ids)), 5)
        self.assertEqual(len(set(run_ids)), 5)
        self.assertEqual(len(set(out_dirs)), 5)
        self.assertEqual(len(set(seeds)), 5)
        self.assertEqual(len(set(order_seeds)), 5)

    def test_default_repeats_supports_at_least_100(self) -> None:
        args = run_sessions.parse_args([])
        self.assertEqual(args.sessions, 5)
        self.assertGreaterEqual(args.repeats, 100)

    def test_sessions_execution_metadata_resume_and_no_overwrite(self) -> None:
        modes = ["cpu_n1", "gpu_compute"]
        batch_sizes = [1, 32]

        def fake_subprocess_run(cmd, **kwargs):
            if len(cmd) < 2 or "worker.py" not in str(cmd[1]):
                out = "" if kwargs.get("text") else b""
                return type("Proc", (), {"returncode": 0, "stdout": out, "stderr": out})()

            mode = cmd[cmd.index("--mode") + 1]
            bs = int(cmd[cmd.index("--batch-size") + 1])
            out_json = Path(cmd[cmd.index("--output-json") + 1])
            payload = _make_stub_worker_payload(mode, bs)
            payload["seed"] = int(cmd[cmd.index("--seed") + 1])
            payload["warmup"] = int(cmd[cmd.index("--warmup") + 1])
            payload["repeats"] = int(cmd[cmd.index("--repeats") + 1])
            out_json.write_text(json.dumps(payload), encoding="utf-8")
            return type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        with tempfile.TemporaryDirectory() as tmp:
            suite_id = "20261225T111111Z_phase2"
            with patch("run_benchmark.subprocess.run", side_effect=fake_subprocess_run):
                # Run first 2 sessions with repeats=100
                outcomes1 = run_sessions.main([
                    "--sessions", "2",
                    "--suite-id", suite_id,
                    "--modes", *modes,
                    "--batch-sizes", *(str(b) for b in batch_sizes),
                    "--warmup", "5",
                    "--repeats", "100",
                    "--base-seed", "42",
                    "--output-root", tmp,
                ])

                self.assertEqual([o["status"] for o in outcomes1], ["completed", "completed"])

                # Verify metadata of session 1 and session 2
                meta1 = json.loads((outcomes1[0]["out_dir"] / "run_metadata.json").read_text(encoding="utf-8"))
                meta2 = json.loads((outcomes1[1]["out_dir"] / "run_metadata.json").read_text(encoding="utf-8"))
                self.assertEqual(meta1["session_id"], "session_01")
                self.assertEqual(meta2["session_id"], "session_02")
                self.assertNotEqual(meta1["config"]["seed"], meta2["config"]["seed"])
                self.assertNotEqual(meta1["config"]["order_seed"], meta2["config"]["order_seed"])
                self.assertEqual(meta1["config"]["warmup"], 5)
                self.assertEqual(meta1["config"]["repeats"], 100)
                self.assertEqual(len(meta1["execution_order"]), len(modes) * len(batch_sizes))

                # Without --resume, refusing to overwrite existing results
                with self.assertRaises(FileExistsError):
                    run_sessions.main([
                        "--sessions", "2",
                        "--suite-id", suite_id,
                        "--modes", *modes,
                        "--batch-sizes", *(str(b) for b in batch_sizes),
                        "--output-root", tmp,
                    ])

                # Sentinel file in session_01 must remain untouched on --resume
                sentinel = outcomes1[0]["out_dir"] / "raw_measurements.csv"
                original_bytes = sentinel.read_bytes()

                # Resume with --sessions 3: skips 01 & 02, runs 03
                outcomes2 = run_sessions.main([
                    "--sessions", "3",
                    "--suite-id", suite_id,
                    "--modes", *modes,
                    "--batch-sizes", *(str(b) for b in batch_sizes),
                    "--warmup", "5",
                    "--repeats", "100",
                    "--base-seed", "42",
                    "--output-root", tmp,
                    "--resume",
                ])

                self.assertEqual(
                    [o["status"] for o in outcomes2],
                    ["skipped", "skipped", "completed"],
                )
                self.assertEqual(sentinel.read_bytes(), original_bytes)

            # Direct run_benchmark overwrite guard
            with self.assertRaises(FileExistsError):
                run_benchmark.write_outputs(outcomes1[0]["out_dir"], meta1, [])


if __name__ == "__main__":
    unittest.main()
