#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BENCHMARK_DIR="$REPO_ROOT/benchmarks"
mkdir -p "$BENCHMARK_DIR"

BATCH_SIZES=(1 64)

for batch_size in "${BATCH_SIZES[@]}"; do
    python -O "$SCRIPT_DIR/benchmark_implementations.py" \
        --input-shapes 1024 2048 4096 8192 \
        --batch-size "$batch_size" \
        -O "$BENCHMARK_DIR/results_1d_${batch_size}b.json"

    python -O "$SCRIPT_DIR/benchmark_implementations.py" \
        --input-shapes 32x32 64x64 128x128 256x256 \
        --batch-size "$batch_size" \
        -O "$BENCHMARK_DIR/results_2d_${batch_size}b.json"
done
