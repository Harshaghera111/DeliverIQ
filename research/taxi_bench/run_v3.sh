#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAXI_DIR="$REPO_ROOT/research/taxi_bench"
PYTHON="$REPO_ROOT/.venv-taxi/bin/python"
OUT_ROOT="${OUT_ROOT:-$TAXI_DIR/results/v3}"
LOG_FILE="$OUT_ROOT/run_v3.log"

mkdir -p "$OUT_ROOT/taxi_inference" "$OUT_ROOT/zomato_prep_train"

{
  echo "=== v3 Benchmark Started: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  echo "=== Step 1: Taxi 5-Session Inference Benchmark (1..8192, warmup=5, repeats=100) ==="
  "$PYTHON" "$TAXI_DIR/run_taxi_sessions.py" \
    --sessions 5 \
    --suite-id v3_taxi_phase2 \
    --batch-sizes 1 2 4 8 16 32 128 512 1024 4096 8192 \
    --warmup 5 \
    --repeats 100 \
    --base-seed 42 \
    --output-root "$OUT_ROOT/taxi_inference" \
    --resume

  echo "=== Step 2: Zomato CPU vs GPU Prep + RF Training (full data, 5 runs, untimed GPU warmup) ==="
  "$PYTHON" "$TAXI_DIR/bench_prep_train_zomato.py" \
    --runs 5 \
    --base-seed 42 \
    --out-dir "$OUT_ROOT/zomato_prep_train" \
    --resume

  echo "=== v3 Benchmark Finished: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
} 2>&1 | tee -a "$LOG_FILE"
