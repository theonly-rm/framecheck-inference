FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/tmp/torch \
    CHECKPOINT_DIR=/app/checkpoints \
    ALLOWED_ORIGINS=https://framecheck-deepfake.vercel.app,http://localhost:3000

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements.txt

COPY deepfake_detector ./deepfake_detector
COPY models ./models
COPY checkpoints ./checkpoints

# Ensure YuNet face detector weights exist and match upstream SHA-256
RUN if [ ! -f models/face_detection_yunet_2023mar.onnx ]; then \
      curl -fsSL -o models/face_detection_yunet_2023mar.onnx \
        https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx; \
    fi \
    && echo "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  models/face_detection_yunet_2023mar.onnx" | sha256sum -c -

RUN chown -R user:user /app
USER user

EXPOSE 7860
CMD ["uvicorn", "deepfake_detector.service:app", "--host", "0.0.0.0", "--port", "7860"]
