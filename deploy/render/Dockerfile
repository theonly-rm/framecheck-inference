FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY deploy/render/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY deepfake_detector ./deepfake_detector
COPY models ./models
COPY public/models ./public/models

RUN if [ ! -f models/face_detection_yunet_2023mar.onnx ]; then \
      curl -fsSL https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx \
        -o models/face_detection_yunet_2023mar.onnx; \
    fi \
 && printf '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  models/face_detection_yunet_2023mar.onnx\n' | sha256sum -c - \
 && if [ ! -f public/models/efficientnet_b0.onnx ]; then \
      curl -fsSL https://huggingface.co/theonly-rm/framecheck-weights/resolve/main/efficientnet_b0.onnx \
        -o public/models/efficientnet_b0.onnx; \
    fi \
 && if [ ! -f public/models/ai_video_vit.onnx ]; then \
      curl -fsSL https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT/resolve/main/onnx/model_int8.onnx \
        -o public/models/ai_video_vit.onnx; \
    fi

ENV PORT=10000 \
    ONNX_MODEL_DIR=/app/public/models \
    MODEL_BASE_URL=https://huggingface.co/theonly-rm/framecheck-weights/resolve/main \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2

EXPOSE 10000

CMD ["sh", "-c", "uvicorn deepfake_detector.onnx_service:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
