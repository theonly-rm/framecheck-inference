from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import os
import tempfile
from deepfake_detector.inference import ROOT, analyze_video

app = FastAPI(title="Framecheck inference API", version="0.1.0")
default_origins = "https://framecheck-deepfake.vercel.app,http://localhost:3000"
origins = [origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", default_origins).split(",") if origin.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["POST", "GET"], allow_headers=["*"])


def _available_models() -> list[str]:
    return [arch for arch in ("efficientnet_b0", "resnet50", "3d_cnn") if (ROOT / f"{arch}.pt").is_file()]


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "Framecheck inference API",
        "checkpoint_dir": str(ROOT),
        "available_models": _available_models(),
    }


@app.post("/analyze")
async def analyze(video: UploadFile = File(...), model: str = Form("Ensemble"), robustness: bool = Form(False)):
    if not video.content_type or not video.content_type.startswith("video/"):
        raise HTTPException(400, "Upload must be a video.")
    suffix = Path(video.filename or "upload.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        data = await video.read(500 * 1024 * 1024 + 1)
        if len(data) > 500 * 1024 * 1024:
            raise HTTPException(413, "Video exceeds 500 MB.")
        tmp.write(data)
        tmp.flush()
        try:
            result = analyze_video(tmp.name, model, robustness=robustness)
            result["upload_retention"] = "temporary; deleted when analysis finishes"
            return result
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        except RuntimeError as e:
            raise HTTPException(503, str(e)) from e
