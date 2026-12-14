#!/usr/bin/env bash
set -euo pipefail

# Run the same benchmarks for the checked-out code and an optional baseline.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASELINE_DIR="${BENCH_BASELINE_DIR:-$ROOT/.baseline}"
RUNS="${BENCH_RUNS:-5}"

run_suite() {
  local label="$1"
  local dir="$2"
  echo "========================================================================"
  echo "==> Benchmark $label"
  echo "========================================================================"
  cd "$dir"
  go version
  lscpu
  go test -v -run '^TestDispatchAndSelectBackend$' ./internal/kernels
  GOMAXPROCS=1 go test -run '^$' -bench '^BenchmarkTranslateEnDe(Greedy|Beam4)$' -benchmem -count="$RUNS" ./internal/model
  GOMAXPROCS=1 go test -run '^$' -bench '^Benchmark(MatMulI8(Shortlist)?|DotF32|QuantizeF32)$' -benchtime=300ms -benchmem -count="$RUNS" ./internal/kernels
  go test -run '^$' -bench '^BenchmarkDocument16Sentences$' -benchtime=3x -count="$RUNS" ./internal/engine
  go test -run '^$' -bench '^BenchmarkTranslateBatchGreedy(4|8)$' -benchtime=3x -count="$RUNS" ./internal/model
}

run_suite current "$ROOT"
if [[ -f "$BASELINE_DIR/go.mod" ]]; then
  run_suite baseline "$BASELINE_DIR"
fi
