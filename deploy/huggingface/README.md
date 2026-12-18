---
title: Framecheck Inference API
emoji: 🎬
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Framecheck Inference API

FastAPI + PyTorch deepfake video inference backend for Framecheck.

## Quick setup on Hugging Face Spaces

1. Create a new Space at https://huggingface.co/new-space with **Space SDK: Docker (Blank)**.
2. On your Mac inside the `DeepFake` project folder, run:
   ```bash
   bash deploy/huggingface/prepare.sh
   ```
   This builds a clean upload folder at `dist/hf-space/` containing `Dockerfile`, `requirements.txt`, `README.md`, `deepfake_detector/`, `models/`, and any `.pt` checkpoints found locally.
3. Upload everything inside `dist/hf-space/` into your Hugging Face Space (**Files → Add file → Upload files**), and ensure `checkpoints/efficientnet_b0.pt` (from your Google Drive `framecheck-results/.../efficientnet_b0.pt`) is inside `checkpoints/`.
4. Wait ~3 minutes for the Space status to show **Running** and verify `https://<your-username>-<space-name>.hf.space/health` returns `{"status":"ok", ...}`.
5. Copy that Space URL (`https://<your-username>-<space-name>.hf.space`) into `DEEPFAKE_API_URL` on Vercel and redeploy.
