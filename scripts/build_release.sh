#!/usr/bin/env bash
set -euo pipefail

# Build the standalone CLI by default, or pass lib for the native C SDK.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$ROOT/dist}"
GOOS_VALUE="${GOOS:-$(go env GOOS)}"
GOARCH_VALUE="${GOARCH:-$(go env GOARCH)}"
SHORT_SHA="$(git -C "$ROOT" rev-parse --short HEAD)"
if [[ "${GITHUB_REF_TYPE:-}" == tag && -n "${GITHUB_REF_NAME:-}" ]]; then
  VERSION="$GITHUB_REF_NAME"
else
  VERSION="$SHORT_SHA"
fi
TARGET="${2:-cli}"
case "$TARGET" in
  cli) NAME=bergamot-go ;;
  lib) NAME=libbergamot ;;
  *) echo "Usage: $0 [output-directory] [cli|lib]" >&2; exit 2 ;;
esac
BASE="${NAME}-${VERSION//\//-}-${GOOS_VALUE}-${GOARCH_VALUE}"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

PACKAGE="$WORK_DIR/$BASE"
mkdir -p "$PACKAGE" "$OUT_DIR"
export GOOS="$GOOS_VALUE" GOARCH="$GOARCH_VALUE"
build=(go build -C "$ROOT" -trimpath -ldflags='-s -w')
if [[ "$TARGET" == lib ]]; then
  export CGO_ENABLED=1
  "${build[@]}" -buildmode=c-shared -o "$PACKAGE/libbergamot.so" ./cmd/libbergamot
  "${build[@]}" -buildmode=c-archive -o "$PACKAGE/libbergamot.a" ./cmd/libbergamot
  cp "$ROOT/examples/translate.c" "$ROOT/BUILD.md" "$PACKAGE/"
else
  CGO_ENABLED=0 "${build[@]}" -o "$PACKAGE/translate" ./cmd/translate
fi
cp "$ROOT/LICENSE" "$ROOT/README.md" "$WORK_DIR/$BASE/"
printf '%s\n' "$VERSION" > "$WORK_DIR/$BASE/VERSION"
printf '%s/%s go%s %s\n' "$GOOS_VALUE" "$GOARCH_VALUE" \
  "$(go env GOVERSION | sed 's/^go//')" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$WORK_DIR/$BASE/BUILDINFO"

ARCHIVE="$OUT_DIR/$BASE.tar.gz"
tar -C "$WORK_DIR" -czf "$ARCHIVE" "$BASE"
(cd "$OUT_DIR" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256")
echo "Created $ARCHIVE"
