#!/usr/bin/env bash
set -euo pipefail

mkdir -p public/models

if [ ! -f public/models/efficientnet_b0.onnx ]; then
  curl -fsSL "https://huggingface.co/theonly-rm/framecheck-weights/resolve/main/efficientnet_b0.onnx" \
    -o public/models/efficientnet_b0.onnx
fi

if [ ! -f public/models/face_detection_yunet_2023mar.onnx ]; then
  curl -fsSL "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx" \
    -o public/models/face_detection_yunet_2023mar.onnx
fi
