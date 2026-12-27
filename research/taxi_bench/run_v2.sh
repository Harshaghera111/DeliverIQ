#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAXI_DIR="$REPO_ROOT/research/taxi_bench"
PYTHON="$REPO_ROOT/.venv-taxi/bin/python"
OUT_ROOT="${OUT_ROOT:-$TAXI_DIR/results/v2}"
LOG_FILE="$OUT_ROOT/run_v2.log"

mkdir -p "$OUT_ROOT/prep_train" "$OUT_ROOT/inference"

{
  echo "=== Taxi v2 Benchmark Started: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  echo "=== Step 1: CPU vs GPU Prep + RF Training (7 sizes x 5 runs, untimed GPU warmup) ==="
  "$PYTHON" "$TAXI_DIR/bench_prep_train_v2.py" \
    --sizes 100000 250000 500000 1000000 2000000 4000000 5776213 \
    --runs 5 \
    --base-seed 42 \
    --out-dir "$OUT_ROOT/prep_train" \
    --resume

  echo "=== Step 2: 5-Session Inference Benchmark (500000 & 1000000, warmup=5, repeats=20) ==="
  "$PYTHON" "$TAXI_DIR/run_taxi_sessions.py" \
    --sessions 5 \
    --suite-id v2_taxi_phase2 \
    --batch-sizes 500000 1000000 \
    --warmup 5 \
    --repeats 20 \
    --base-seed 42 \
    --output-root "$OUT_ROOT/inference" \
    --resume

  echo "=== Taxi v2 Benchmark Finished: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
} 2>&1 | tee -a "$LOG_FILE"
