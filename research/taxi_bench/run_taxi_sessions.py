"""Independent multi-session Phase 2 benchmark orchestrator for NYC Taxi RF."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import run_taxi_benchmark

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_NUM_SESSIONS = 5
DEFAULT_SESSION_WARMUP = 5
DEFAULT_SESSION_REPEATS = 100


def derive_session_seed(base_seed: int, session_index: int) -> int:
    return base_seed + (session_index - 1) * 1000


def derive_order_seed(base_order_seed: int, session_index: int) -> int:
    return base_order_seed + (session_index - 1) * 1000


def is_session_completed(out_dir: Path) -> bool:
    required = ("raw_measurements.csv", "summary.csv", "run_metadata.json")
    return all((out_dir / name).is_file() and (out_dir / name).stat().st_size > 0 for name in required)


def build_session_specs(
    num_sessions: int,
    suite_id: str,
    base_seed: int,
    base_order_seed: int,
    output_root: Path,
) -> list[dict[str, Any]]:
    root = output_root.resolve()
    specs: list[dict[str, Any]] = []
    for idx in range(1, num_sessions + 1):
        session_id = f"session_{idx:02d}"
        seed = derive_session_seed(base_seed, idx)
        order_seed = derive_order_seed(base_order_seed, idx)
        run_id = f"{suite_id}_{session_id}_seed{seed}"
        specs.append({
            "session_index": idx,
            "session_id": session_id,
            "run_id": run_id,
            "seed": seed,
            "order_seed": order_seed,
            "out_dir": root / run_id,
        })
    return specs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 5-session Phase 2 NYC Taxi benchmarks.")
    parser.add_argument("--sessions", type=int, default=DEFAULT_NUM_SESSIONS)
    parser.add_argument("--suite-id", type=str, default=None)
    parser.add_argument("--modes", nargs="+", choices=run_taxi_benchmark.DEFAULT_MODES, default=run_taxi_benchmark.DEFAULT_MODES)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=run_taxi_benchmark.DEFAULT_BATCH_SIZES)
    parser.add_argument("--warmup", type=int, default=DEFAULT_SESSION_WARMUP)
    parser.add_argument("--repeats", type=int, default=DEFAULT_SESSION_REPEATS)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--base-order-seed", type=int, default=None)
    parser.add_argument("--deliveriq-dir", type=str, default=str(run_taxi_benchmark.DEFAULT_DELIVERIQ_DIR))
    parser.add_argument("--tag", type=str, default="taxi_phase2")
    parser.add_argument("--output-root", type=str, default=str(BENCH_DIR / "results"))
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> list[dict[str, Any]]:
    args = parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suite_id = args.suite_id or f"{stamp}_{args.tag}"
    base_order_seed = (args.base_seed + 500) if args.base_order_seed is None else args.base_order_seed
    output_root = Path(args.output_root).resolve()

    specs = build_session_specs(
        num_sessions=args.sessions,
        suite_id=suite_id,
        base_seed=args.base_seed,
        base_order_seed=base_order_seed,
        output_root=output_root,
    )

    print(f"Suite ID: {suite_id} | Sessions: {args.sessions}")
    for spec in specs:
        out_dir = spec["out_dir"]
        if is_session_completed(out_dir):
            if args.resume:
                print(f"[SKIP] {spec['session_id']} ({spec['run_id']}) already completed.")
                continue
            raise FileExistsError(f"Session {spec['session_id']} already exists at {out_dir}.")

        print(
            f"\n=== Running {spec['session_id']} ({spec['run_id']}) | "
            f"seed={spec['seed']} | order_seed={spec['order_seed']} ==="
        )
        run_taxi_benchmark.main([
            "--modes", *args.modes,
            "--batch-sizes", *[str(b) for b in args.batch_sizes],
            "--warmup", str(args.warmup),
            "--repeats", str(args.repeats),
            "--seed", str(spec["seed"]),
            "--order-seed", str(spec["order_seed"]),
            "--session-id", spec["session_id"],
            "--run-id", spec["run_id"],
            "--deliveriq-dir", args.deliveriq_dir,
            "--tag", args.tag,
            "--output-root", str(output_root),
        ])
    return specs


if __name__ == "__main__":
    main()
