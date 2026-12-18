"""Lightweight FastAPI entrypoint backed by ONNX Runtime for 512 MB RAM hosts."""
from __future__ import annotations

import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from deepfake_detector.faces import MODEL_PATH as YUNET_PATH
from deepfake_detector.onnx_inference import analyze_video_onnx, available_models, resolve_model_dir

MAX_UPLOAD_BYTES = 500 * 1024 * 1024
YUNET_URL = "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
DEFAULT_HF_BASE = "https://huggingface.co/theonly-rm/framecheck-weights/resolve/main"
AI_VIDEO_URL = "https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT/resolve/main/onnx/model_uint8.onnx"

app = FastAPI(title="Framecheck ONNX inference API", version="0.1.0")
default_origins = "https://framecheck-deepfake.vercel.app,https://framecheck-deepfake-rm-8005.vercel.app,http://localhost:3000"
origins = [origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", default_origins).split(",") if origin.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"])


def _download_if_missing(url: str, dest: Path, required: bool = False) -> None:
    if dest.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=30) as resp, open(dest, "wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if dest.exists():
            dest.unlink(missing_ok=True)
        if required:
            raise RuntimeError(f"Failed to download {dest.name}: {exc}") from exc


def _bootstrap_models() -> None:
    _download_if_missing(YUNET_URL, YUNET_PATH, required=True)
    base = os.getenv("MODEL_BASE_URL", DEFAULT_HF_BASE).rstrip("/")
    model_dir = resolve_model_dir()
    if base:
        for arch in ("efficientnet_b0", "resnet50", "3d_cnn"):
            _download_if_missing(f"{base}/{arch}.onnx", model_dir / f"{arch}.onnx")
            _download_if_missing(f"{base}/{arch}.meta.json", model_dir / f"{arch}.meta.json")
        _download_if_missing(f"{base}/ensemble-threshold.json", model_dir / "ensemble-threshold.json")
    _download_if_missing(AI_VIDEO_URL, model_dir / "ai_video_vit.onnx")


@app.on_event("startup")
def startup_event() -> None:
    _bootstrap_models()


@app.get("/")
@app.get("/health")
def health():
    model_dir = resolve_model_dir()
    return {
        "status": "ok",
        "service": "Framecheck ONNX inference API",
        "runtime": "onnxruntime-cpu",
        "model_dir": str(model_dir),
        "available_models": available_models(model_dir),
    }


@app.post("/analyze")
async def analyze(video: UploadFile = File(...), model: str = Form("Ensemble"), robustness: bool = Form(False)):
    content_type = (video.content_type or "").lower()
    is_ai_model = model in ("AI Video Detector", "CommunityForensics ViT")
    if content_type.startswith("image/"):
        if not is_ai_model:
            raise HTTPException(400, "Photo uploads are supported by the AI Video & Photo detector.")
    elif not content_type.startswith("video/"):
        raise HTTPException(400, "Upload must be a video or image file.")

    suffix = Path(video.filename or "upload.mp4").suffix or ".mp4"
    written = 0
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        while chunk := await video.read(1024 * 1024):
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Video exceeds 500 MB.")
            tmp.write(chunk)
        tmp.flush()

        try:
            result = await run_in_threadpool(analyze_video_onnx, tmp.name, model, robustness)
            result["upload_retention"] = "temporary; deleted when analysis finishes"
            return result
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        except RuntimeError as e:
            raise HTTPException(503, str(e)) from e
        except Exception as e:
            raise HTTPException(500, f"Inference error ({type(e).__name__}): {e}") from e
