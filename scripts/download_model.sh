#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-./model_data/ende}"
mkdir -p "$OUT_DIR"

BASE="https://huggingface.co/serzhserg98/marian-mt-int8/resolve/main/en-de"
for f in model.ende.intgemm.alphas.bin.gz vocab.ende.spm.gz lex.50.50.ende.s2t.bin.gz; do
  echo "Downloading $f ..."
  curl -fL "$BASE/$f" -o "$OUT_DIR/$f"
done

gunzip -f "$OUT_DIR"/*.gz
echo "Model ready in $OUT_DIR:"
ls -lh "$OUT_DIR"
