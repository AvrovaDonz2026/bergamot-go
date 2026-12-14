#!/usr/bin/env bash
set -euo pipefail

# Build a release-ready CLI archive for the current platform.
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
BASE="bergamot-go-${VERSION}-${GOOS_VALUE}-${GOARCH_VALUE}"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

# Force a static pure-Go build regardless of the host environment.
mkdir -p "$WORK_DIR/$BASE" "$OUT_DIR"
CGO_ENABLED=0 GOOS="$GOOS_VALUE" GOARCH="$GOARCH_VALUE" \
  go build -C "$ROOT" -trimpath -ldflags='-s -w' \
  -o "$WORK_DIR/$BASE/translate" ./cmd/translate
cp "$ROOT/LICENSE" "$ROOT/README.md" "$WORK_DIR/$BASE/"
printf '%s\n' "$VERSION" > "$WORK_DIR/$BASE/VERSION"
printf '%s/%s go%s %s\n' "$GOOS_VALUE" "$GOARCH_VALUE" \
  "$(go env GOVERSION | sed 's/^go//')" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$WORK_DIR/$BASE/BUILDINFO"

ARCHIVE="$OUT_DIR/$BASE.tar.gz"
tar -C "$WORK_DIR" -czf "$ARCHIVE" "$BASE"
(cd "$OUT_DIR" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256")
echo "Created $ARCHIVE"
