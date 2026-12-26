"""Probe the largest batch size that fits in host RAM and GPU VRAM."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT_DIR = BASE / "results" / "memory_probe"
WORKER = BASE / "taxi_worker.py"

SIZES = [100_000, 250_000, 500_000, 1_000_000, 2_000_000, 4_000_000, 5_776_213]
MODES = ["gpu_full_e2e", "cpu_nall"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for m in MODES:
        for s in SIZES:
            oj = OUT_DIR / f"{m}_{s}.json"
            cmd = [
                sys.executable,
                str(WORKER),
                "--mode",
                m,
                "--batch-size",
                str(s),
                "--warmup",
                "0",
                "--repeats",
                "1",
                "--seed",
                "42",
                "--output-json",
                str(oj),
            ]
            print(f"Probing {m} {s}...", flush=True)
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode == 0 and oj.exists():
                d = json.loads(oj.read_text(encoding="utf-8"))
                cuda_used = d["telemetry_after_run"]["cuda_mem_used_mib"]
                lat = d["latency_ms"][0]
                print(f"  OK lat={lat:.2f} ms cuda_used={cuda_used} MiB", flush=True)
                out.append({
                    "mode": m,
                    "size": s,
                    "status": "ok",
                    "latency_ms": lat,
                    "cuda_mem_used_mib": cuda_used,
                })
            else:
                err = (p.stderr or p.stdout or f"exit={p.returncode}").strip().splitlines()[-2:]
                print(f"  FAIL exit={p.returncode}: {err}", flush=True)
                out.append({
                    "mode": m,
                    "size": s,
                    "status": "failed",
                    "returncode": p.returncode,
                    "error": " | ".join(err),
                })
                break
    (OUT_DIR / "probe_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
