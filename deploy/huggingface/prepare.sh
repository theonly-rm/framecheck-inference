#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
OUT_DIR="${1:-$ROOT_DIR/dist/hf-space}"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR/models" "$OUT_DIR/checkpoints"

cp "$ROOT_DIR/deploy/huggingface/Dockerfile" "$OUT_DIR/Dockerfile"
cp "$ROOT_DIR/deploy/huggingface/requirements.txt" "$OUT_DIR/requirements.txt"
cp "$ROOT_DIR/deploy/huggingface/README.md" "$OUT_DIR/README.md"
cp -R "$ROOT_DIR/deepfake_detector" "$OUT_DIR/deepfake_detector"
find "$OUT_DIR/deepfake_detector" -name "__pycache__" -type d -exec rm -rf {} +

if [ -f "$ROOT_DIR/models/face_detection_yunet_2023mar.onnx" ]; then
  cp "$ROOT_DIR/models/face_detection_yunet_2023mar.onnx" "$OUT_DIR/models/"
fi
[ -f "$ROOT_DIR/models/README.md" ] && cp "$ROOT_DIR/models/README.md" "$OUT_DIR/models/"

# Prefer fine-tuned Celeb-DF+FF++ checkpoint, then YuNet r1, then first-run
for ckpt_dir in \
  "$ROOT_DIR/checkpoints/efficientnet-celebdf-r1" \
  "$ROOT_DIR/checkpoints/yunet-efficientnet-r1" \
  "$ROOT_DIR/checkpoints/first-run"; do
  if [ -d "$ckpt_dir" ]; then
    for pt in "$ckpt_dir"/*.pt; do
      [ -f "$pt" ] || continue
      base="$(basename "$pt")"
      if [ ! -f "$OUT_DIR/checkpoints/$base" ]; then
        cp "$pt" "$OUT_DIR/checkpoints/$base"
      fi
    done
  fi
done

echo "Prepared Hugging Face Space bundle at: $OUT_DIR"
ls -lh "$OUT_DIR/checkpoints"
