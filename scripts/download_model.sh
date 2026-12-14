#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-./model_data/ende}"
PAIR="${2:-en-de}"
case "$PAIR" in
  en-de) code=ende ;;
  zh-Hans-en) code=zhen ;;
  *) echo "Unsupported model pair: $PAIR" >&2; exit 1 ;;
esac
mkdir -p "$OUT_DIR"

BASE="https://huggingface.co/serzhserg98/marian-mt-int8/resolve/${MODEL_REVISION:-main}/$PAIR"
for f in "model.$code.intgemm.alphas.bin.gz" "vocab.$code.spm.gz" "lex.50.50.$code.s2t.bin.gz"; do
  echo "Downloading $f ..."
  curl -fsSL --retry 3 "$BASE/$f" -o "$OUT_DIR/$f"
  gunzip -f "$OUT_DIR/$f"
done
echo "Model ready in $OUT_DIR:"
ls -lh "$OUT_DIR"
