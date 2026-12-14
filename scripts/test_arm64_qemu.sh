#!/usr/bin/env bash
set -euo pipefail

# Cross-architecture ARM64 verification script for bergamot-go (v4).
# Cross-compiles Linux/ARM64 binaries on an x86-64 host and runs them under
# qemu-aarch64-static across 3 CPU profiles:
#   1. -cpu max         -> ARMv8.6 I8MM (SMMLA) + neon (SDOT) + neon-base + generic
#   2. -cpu neoverse-n1 -> ARMv8.2 DotProd (SDOT) auto-dispatch
#   3. -cpu cortex-a53  -> ARMv8.0 NEON baseline (SMULL/SMLAL+SADALP) auto-dispatch
# If ./model_data (or $1) exists, also runs an end-to-end en -> de smoke test.

ORIG_PWD="$(pwd)"
MODEL_ARG="${1:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# Resolve model directory (explicit $1 or default ./model_data)
MODEL_DIR=""
if [[ -n "$MODEL_ARG" ]]; then
  if [[ "$MODEL_ARG" = /* ]]; then
    MODEL_DIR="$MODEL_ARG"
  elif [[ -d "$ORIG_PWD/$MODEL_ARG" ]]; then
    MODEL_DIR="$ORIG_PWD/$MODEL_ARG"
  else
    MODEL_DIR="$PROJECT_ROOT/$MODEL_ARG"
  fi
else
  MODEL_DIR="$PROJECT_ROOT/model_data"
fi

# 1. Locate Go toolchain
if ! command -v go >/dev/null 2>&1; then
  for candidate in /usr/local/go/bin/go "$HOME/.local/go/bin/go" "$HOME/go/bin/go"; do
    if [[ -x "$candidate" ]]; then
      export PATH="$(dirname "$candidate"):$PATH"
      break
    fi
  done
fi
if ! command -v go >/dev/null 2>&1; then
  echo "ERROR: 'go' binary not found in PATH or standard locations." >&2
  exit 1
fi

# 2. Locate qemu-aarch64-static
QEMU_BIN=""
if [[ -n "${QEMU_AARCH64:-}" ]]; then
  if [[ -x "$QEMU_AARCH64" ]]; then
    QEMU_BIN="$QEMU_AARCH64"
  else
    echo "ERROR: QEMU_AARCH64 is set to '$QEMU_AARCH64' but is not executable." >&2
    exit 1
  fi
elif command -v qemu-aarch64-static >/dev/null 2>&1; then
  QEMU_BIN="$(command -v qemu-aarch64-static)"
elif [[ -x "$HOME/.local/qemu/usr/bin/qemu-aarch64-static" ]]; then
  QEMU_BIN="$HOME/.local/qemu/usr/bin/qemu-aarch64-static"
else
  echo "ERROR: qemu-aarch64-static not found." >&2
  echo "Checked: \$QEMU_AARCH64, PATH, and \$HOME/.local/qemu/usr/bin/qemu-aarch64-static" >&2
  echo "Install qemu-user-static or set QEMU_AARCH64=/path/to/qemu-aarch64-static." >&2
  exit 1
fi

echo "==> Using Go:   $(go version)"
echo "==> Using QEMU: $QEMU_BIN ($("$QEMU_BIN" --version | head -n 1))"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/bergamot-arm64-qemu.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

# 3. Cross-compile Linux/ARM64 test & CLI binaries
echo ""
echo "==> Cross-compiling Linux/ARM64 binaries (CGO_ENABLED=0)..."
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go test -c -o "$TMP_DIR/kernels.test" ./internal/kernels
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -o "$TMP_DIR/translate-arm64" ./cmd/translate
echo "    Built: kernels.test, translate-arm64"

# 4. Run internal/kernels unit tests across 3 ARM64 ISA profiles
run_qemu_profile() {
  local cpu_profile="$1"
  local desc="$2"
  echo ""
  echo "========================================================================"
  echo "==> [QEMU -cpu $cpu_profile] $desc"
  echo "========================================================================"
  "$QEMU_BIN" -cpu "$cpu_profile" "$TMP_DIR/kernels.test" -test.v
}

run_qemu_profile "max"         "ARMv8.6 I8MM (SMMLA), neon (SDOT), neon-base, generic"
run_qemu_profile "neoverse-n1" "ARMv8.2 DotProd (SDOT) auto-dispatch"
run_qemu_profile "cortex-a53"  "ARMv8.0 NEON baseline (neon-base) auto-dispatch"

# 5. Optional end-to-end translate-arm64 smoke test (en -> de)
if [[ -d "$MODEL_DIR" ]]; then
  echo ""
  echo "========================================================================"
  echo "==> [QEMU -cpu max] End-to-End Smoke Test (en -> de) using $MODEL_DIR"
  echo "========================================================================"
  SMOKE_INPUT="Hello, world! This is a pure Go neural machine translation engine running on ARM64."
  echo "Input  (en): $SMOKE_INPUT"
  SMOKE_OUTPUT="$("$QEMU_BIN" -cpu max "$TMP_DIR/translate-arm64" \
    -models-dir "$MODEL_DIR" \
    -from en \
    -to de \
    -backend auto \
    -bench \
    -text "$SMOKE_INPUT")"
  echo "Output (de): $SMOKE_OUTPUT"
  if [[ -z "${SMOKE_OUTPUT//[[:space:]]/}" ]]; then
    echo "ERROR: End-to-end translation produced empty output!" >&2
    exit 1
  fi
else
  echo ""
  echo "==> Skipping end-to-end smoke test ('$MODEL_DIR' not found)."
  echo "    Pass a model directory to enable it: bash scripts/test_arm64_qemu.sh /path/to/model_data"
fi

echo ""
echo "==> All ARM64 QEMU verification checks passed!"
