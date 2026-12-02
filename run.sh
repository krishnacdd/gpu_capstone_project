#!/usr/bin/env bash
# Copyright 2026 CUDA Batch Image Processing Capstone Project.
# End-to-end build, dataset preparation, execution, and logging script.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_ROOT}"

FILTER="${1:-gaussian}"
MODE="${2:-all}"
STREAMS="${3:-4}"

echo "============================================================"
echo " CUDA Batch Image Processing & Multi-Stream Convolution"
echo "============================================================"

echo "[1/3] Building binaries with Make..."
make build

if [ ! -d "data/input" ] || [ -z "$(ls -A data/input/*.png 2>/dev/null || true)" ]; then
  echo "[2/3] Generating multi-resolution test image dataset..."
  ./bin/generate_test_images --output-dir data/input --count 16
else
  echo "[2/3] Using existing test images in data/input/ ($(ls -1 data/input/*.png | wc -l) files)"
fi

mkdir -p data/output results

echo "[3/3] Executing GPU batch pipeline (filter=${FILTER}, mode=${MODE}, streams=${STREAMS})..."
./bin/cuda_batch_imgproc \
  --input-dir data/input \
  --output-dir data/output \
  --csv results/benchmark_metrics.csv \
  --summary-csv results/summary_report.csv \
  --filter "${FILTER}" \
  --mode "${MODE}" \
  --streams "${STREAMS}" \
  --verify \
  --save-comparisons | tee results/execution.log

echo ""
echo "Execution complete!"
echo "  Output images : data/output/"
echo "  Per-image CSV : results/benchmark_metrics.csv"
echo "  Summary CSV   : results/summary_report.csv"
echo "  Execution log : results/execution.log"
