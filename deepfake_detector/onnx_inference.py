"""Lightweight ONNX Runtime inference engine designed for 512 MB RAM containers."""
from __future__ import annotations

import base64
import ctypes
import gc
import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from deepfake_detector.faces import aligned_face_crop, make_face_detector

DEFAULT_DIR = Path("public/models")
FALLBACK_DIR = Path("onnx-models")

BASELINE_REFERENCES = {
    "resnet50": {"accuracy": 0.754, "auc": 0.706, "run": "FF++ c23 YuNet-crop evaluation"},
    "efficientnet_b0": {"accuracy": 0.905, "auc": 0.973, "run": "FF++ c23 + Celeb-DF v2 dev (YuNet crops)"},
    "3d_cnn": {"accuracy": 0.756, "auc": 0.598, "run": "FF++ c23 YuNet-crop evaluation"},
}

LABELS = {
    "efficientnet_b0": "EfficientNet-B0",
    "resnet50": "ResNet-50",
    "3d_cnn": "3D CNN",
}

ARCHITECTURES = {
    "EfficientNet-B0": "efficientnet_b0",
    "ResNet-50": "resnet50",
    "3D CNN": "3d_cnn",
}

# Keep only one ONNX session resident in RAM so peak RSS stays well below 512 MB.
_ACTIVE_SESSION: tuple[str, ort.InferenceSession] | None = None


def resolve_model_dir() -> Path:
    configured = os.getenv("ONNX_MODEL_DIR") or os.getenv("CHECKPOINT_DIR")
    if configured:
        return Path(configured)
    if DEFAULT_DIR.is_dir():
        return DEFAULT_DIR
    return FALLBACK_DIR


def available_models(model_dir: Path | None = None) -> list[str]:
    root = model_dir or resolve_model_dir()
    return [
        arch
        for arch in ("efficientnet_b0", "resnet50", "3d_cnn")
        if (root / f"{arch}.onnx").is_file() and (root / f"{arch}.meta.json").is_file()
    ]


def _get_session(arch: str, model_dir: Path) -> ort.InferenceSession:
    global _ACTIVE_SESSION
    if _ACTIVE_SESSION and _ACTIVE_SESSION[0] == arch:
        return _ACTIVE_SESSION[1]

    if _ACTIVE_SESSION is not None:
        _ACTIVE_SESSION = None
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass

    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.enable_cpu_mem_arena = False
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1

    onnx_path = model_dir / f"{arch}.onnx"
    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    _ACTIVE_SESSION = (arch, session)
    return session


def _load_meta(arch: str, model_dir: Path) -> dict:
    return json.loads((model_dir / f"{arch}.meta.json").read_text())


def _softmax_fake(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs[:, 1]


def _normalize_image_batch(frames_rgb: list[np.ndarray], mean: list[float], std: list[float]) -> np.ndarray:
    arr = np.asarray(frames_rgb, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.transpose(arr, (0, 3, 1, 2)).copy()


def _temporal_clip(frames_rgb: list[np.ndarray], mean: list[float], std: list[float], size: int = 112) -> tuple[np.ndarray, np.ndarray]:
    indices = np.linspace(0, len(frames_rgb) - 1, 16).astype(int)
    sampled = [cv2.resize(frames_rgb[int(i)], (size, size)).astype(np.float32) / 255.0 for i in indices]
    arr = np.stack(sampled)
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    # Shape: [1, C, T, H, W]
    clip = np.expand_dims(np.transpose(arr, (3, 0, 1, 2)), axis=0).copy()
    return clip, indices


def _encode_overlay(frame_rgb: np.ndarray, cam_plane: np.ndarray) -> str | None:
    plane = np.maximum(cam_plane, 0.0)
    plane = (plane - plane.min()) / (plane.max() - plane.min() + 1e-8)
    resized = cv2.resize(plane.astype(np.float32), (224, 224), interpolation=cv2.INTER_LINEAR)
    heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(np.uint8(resized * 255), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(frame_rgb, 0.58, heatmap_rgb, 0.42, 0)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode() if ok else None


def _run_image_model(session: ort.InferenceSession, meta: dict, frames_rgb: list[np.ndarray], with_cam: bool) -> tuple[list[float], list[str | None]]:
    input_name = session.get_inputs()[0].name
    mean = meta.get("mean", [0.485, 0.456, 0.406])
    std = meta.get("std", [0.229, 0.224, 0.225])
    weights = np.asarray(meta.get("cam_weights", []), dtype=np.float32) if with_cam else None

    probs_all: list[float] = []
    overlays: list[str | None] = []
    for start in range(0, len(frames_rgb), 4):
        chunk = frames_rgb[start : start + 4]
        batch = _normalize_image_batch(chunk, mean, std)
        outputs = session.run(None, {input_name: batch})
        probs_all.extend(_softmax_fake(outputs[0]).tolist())

        if with_cam and len(outputs) > 1 and weights is not None and weights.size == outputs[1].shape[1]:
            feats = outputs[1]
            for idx, frame in enumerate(chunk):
                cam_map = np.tensordot(weights, feats[idx], axes=(0, 0))
                overlays.append(_encode_overlay(frame, cam_map))
        elif with_cam:
            overlays.extend([None] * len(chunk))
    return probs_all, overlays


def _run_temporal_model(session: ort.InferenceSession, meta: dict, frames_rgb: list[np.ndarray], with_cam: bool) -> tuple[float, list[tuple[int, float, str | None]]]:
    input_name = session.get_inputs()[0].name
    mean = meta.get("mean", [0.485, 0.456, 0.406])
    std = meta.get("std", [0.229, 0.224, 0.225])
    size = int(meta.get("input_size", 112))
    clip, clip_indices = _temporal_clip(frames_rgb, mean, std, size=size)
    outputs = session.run(None, {input_name: clip})
    prob = float(_softmax_fake(outputs[0])[0])

    temporal_steps: list[tuple[int, float, str | None]] = []
    if with_cam and len(outputs) > 1:
        weights = np.asarray(meta.get("cam_weights", []), dtype=np.float32)
        feats = outputs[1][0]  # [C, T', H', W']
        cam_vol = np.maximum(np.tensordot(weights, feats, axes=(0, 0)), 0.0) if weights.size == feats.shape[0] else feats.mean(axis=0)
        strengths = cam_vol.mean(axis=(1, 2)).astype(np.float32)
        low, high = float(strengths.min()), float(strengths.max())
        influences = (strengths - low) / (high - low + 1e-8) if high - low > 1e-8 else np.full_like(strengths, 0.5)
        step_map = np.linspace(0, len(clip_indices) - 1, cam_vol.shape[0]).round().astype(int)
        for step_idx in range(cam_vol.shape[0]):
            sampled_idx = int(clip_indices[step_map[step_idx]])
            overlay = _encode_overlay(frames_rgb[sampled_idx], cam_vol[step_idx])
            temporal_steps.append((sampled_idx, float(influences[step_idx]), overlay))
    return prob, temporal_steps


def _robustness_sweep(arch: str, model_dir: Path, frames_rgb: list[np.ndarray], threshold: float, baseline: float) -> dict:
    session = _get_session(arch, model_dir)
    meta = _load_meta(arch, model_dir)

    def score_frames(altered: list[np.ndarray]) -> float:
        if arch == "3d_cnn":
            prob, _ = _run_temporal_model(session, meta, altered, with_cam=False)
            return prob
        probs, _ = _run_image_model(session, meta, altered, with_cam=False)
        return float(np.mean(probs))

    results = []

    def add(name: str, altered: list[np.ndarray]) -> None:
        score = score_frames(altered)
        results.append({
            "name": name,
            "score": score,
            "delta": score - baseline,
            "label": "Manipulated" if score >= threshold else "Likely authentic",
            "decision_changed": (score >= threshold) != (baseline >= threshold),
            "threshold": threshold,
        })

    add("JPEG quality 40", [cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], cv2.IMREAD_COLOR)[:, :, ::-1] for f in frames_rgb])
    add("Half-size then upscaled", [cv2.resize(cv2.resize(f, (112, 112)), (224, 224)) for f in frames_rgb])
    add("Gaussian blur", [cv2.GaussianBlur(f, (7, 7), 2) for f in frames_rgb])
    add("Sparse 8-frame sampling", [frames_rgb[int(i)] for i in np.linspace(0, len(frames_rgb) - 1, min(8, len(frames_rgb))).astype(int)])
    return {"model": LABELS[arch], "baseline_score": baseline, "results": results}


def _quality_report(path: str, count: int, fps: float, frames: list[np.ndarray], frame_shapes: list[tuple[int, int]], detected_faces: int, blur_scores: list[float], scores: list[float], thresholds: list[float], robustness: dict | None) -> dict:
    duration = count / fps if fps > 0 else 0.0
    size = Path(path).stat().st_size
    width, height = frame_shapes[0] if frame_shapes else (0, 0)
    bitrate_kbps = (size * 8 / 1000 / duration) if duration > 0 else 0.0
    checks = []

    def check(code: str, severity: str, title: str, detail: str) -> None:
        checks.append({"code": code, "severity": severity, "title": title, "detail": detail})

    if duration < 1.5:
        check("short_clip", "severe", "Clip is very short", f"Decoded source duration is {duration:.2f} seconds; temporal evidence may be insufficient.")
    elif duration < 3:
        check("short_clip", "warning", "Short clip", f"Clip duration is {duration:.2f} seconds.")

    if min(width, height) < 160:
        check("low_resolution", "severe", "Very low resolution", f"Sampled frame size is {width}×{height}.")
    elif min(width, height) < 320:
        check("low_resolution", "warning", "Low resolution", f"Sampled frame size is {width}×{height}; facial artifacts may be lost.")

    if bitrate_kbps < 90:
        check("compression", "severe", "Likely heavy compression", f"Estimated bitrate is {bitrate_kbps:.0f} kb/s; this is a rough quality proxy, not a codec-level measurement.")
    elif bitrate_kbps < 220:
        check("compression", "warning", "Possible heavy compression", f"Estimated bitrate is {bitrate_kbps:.0f} kb/s; this is a rough quality proxy.")

    needed = max(3, min(5, int(np.ceil(len(frames) * 0.35))))
    if detected_faces < needed:
        check("few_faces", "severe", "Too few usable faces", f"Face detector found {detected_faces} usable faces in {len(frames)} sampled frames; at least {needed} are recommended.")
    elif detected_faces < len(frames) * 0.65:
        check("face_coverage", "warning", "Limited face coverage", f"Usable faces were found in {detected_faces} of {len(frames)} sampled frames; center crops filled the remaining samples.")

    median_blur = float(np.median(blur_scores)) if blur_scores else 0.0
    if blur_scores and median_blur < 8:
        check("blur", "severe", "Faces are heavily blurred", f"Median Laplacian variance is {median_blur:.1f}.")
    elif blur_scores and median_blur < 25:
        check("blur", "warning", "Faces may be blurred", f"Median Laplacian variance is {median_blur:.1f}.")

    spread = max(scores) - min(scores) if len(scores) > 1 else 0.0
    if len({"Manipulated" if s >= t else "Likely authentic" for s, t in zip(scores, thresholds)}) > 1:
        check("model_disagreement", "severe", "Models disagree", "The available model predictions fall on different sides of their decision thresholds.")
    elif spread > 0.25:
        check("model_spread", "warning", "Models give different scores", f"Model scores span {spread:.2f}; their outputs are not interchangeable.")

    margins = [abs(s - t) for s, t in zip(scores, thresholds)]
    if margins and min(margins) < 0.04:
        check("threshold_margin", "warning", "Score is near the decision boundary", "A small score change could reverse the model label.")

    if robustness:
        deltas = [abs(item["delta"]) for item in robustness["results"]]
        if any(item["decision_changed"] for item in robustness["results"]):
            check("robustness_flip", "severe", "Result changes under a quality transform", "At least one compression, resize, blur, or sampling variant crosses the decision threshold.")
        elif deltas and max(deltas) > 0.15:
            check("robustness_swing", "warning", "Result is sensitive to video quality", f"A tested transform changes the fake score by as much as {max(deltas):.2f}.")

    shift_codes = {"low_resolution", "compression", "blur", "robustness_flip", "robustness_swing"}
    possible_shift = any(c["code"] in shift_codes for c in checks)
    reasons = [c["title"] for c in checks if c["severity"] == "severe"]
    if margins and min(margins) < 0.04:
        reasons.append("score near decision boundary")
    if len({"Manipulated" if s >= t else "Likely authentic" for s, t in zip(scores, thresholds)}) > 1:
        reasons.append("models disagree")

    return {
        "status": "warning" if checks else "good",
        "possible_distribution_shift": possible_shift,
        "heuristic_only": True,
        "note": "These are input-quality and model-stability heuristics, not a trained out-of-distribution detector.",
        "duration_seconds": duration,
        "resolution": {"width": width, "height": height},
        "estimated_bitrate_kbps": bitrate_kbps,
        "usable_faces": detected_faces,
        "sampled_frames": len(frames),
        "checks": checks,
        "inconclusive_reasons": reasons,
    }


def analyze_video_onnx(path: str, choice: str, robustness: bool = False) -> dict:
    model_dir = resolve_model_dir()
    cap = cv2.VideoCapture(str(path))
    count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    indexes = np.linspace(0, count - 1, min(count, 16)).astype(int)

    face_detector = make_face_detector()
    frames: list[np.ndarray] = []
    frame_numbers: list[int] = []
    timestamps: list[float] = []
    detected_faces = 0
    blur_scores: list[float] = []
    frame_shapes: list[tuple[int, int]] = []

    for idx in indexes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        frame_shapes.append((frame.shape[1], frame.shape[0]))
        aligned = aligned_face_crop(frame, face_detector, size=224, margin=0.12)
        if aligned is not None:
            detected_faces += 1
            crop, _confidence = aligned
            blur_scores.append(float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()))
        else:
            h, w = frame.shape[:2]
            side = min(h, w)
            x, y = (w - side) // 2, (h - side) // 2
            crop = cv2.resize(frame[y : y + side, x : x + side], (224, 224))
        frames.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        frame_numbers.append(int(idx))
        timestamps.append(float(idx / fps) if fps > 0 else 0.0)
    cap.release()

    if not frames:
        raise ValueError("No decodable video frames were found.")

    compare_all = choice in ("Ensemble", "Compare all three")
    if not compare_all and choice not in ARCHITECTURES:
        raise ValueError(f"Unsupported model selection: {choice}")
    keys = list(ARCHITECTURES.values()) if compare_all else [ARCHITECTURES[choice]]
    if robustness and compare_all:
        raise ValueError("Run the robustness lab with one selected model at a time.")

    installed = set(available_models(model_dir))
    scores: list[float] = []
    thresholds: list[float] = []
    cam_data: str | None = None
    used: list[str] = []
    image_frame_scores: list[list[float]] = []
    evidence: list[dict] = []
    temporal_evidence: list[dict] = []
    model_comparison: list[dict] = []

    for key in keys:
        if key not in installed:
            continue
        meta = _load_meta(key, model_dir)
        session = _get_session(key, model_dir)
        threshold_val = float(meta.get("threshold", 0.5))
        used.append(key)
        thresholds.append(threshold_val)
        frame_probabilities: list[float] | None = None

        if key == "3d_cnn":
            prob, temporal_steps = _run_temporal_model(session, meta, frames, with_cam=True)
            for sampled_idx, influence, activation in temporal_steps:
                temporal_evidence.append({
                    "frame_number": frame_numbers[sampled_idx],
                    "timestamp": timestamps[sampled_idx],
                    "score": influence,
                    "activation": activation,
                    "score_kind": "temporal_influence",
                })
            if not image_frame_scores and temporal_evidence:
                cam_data = temporal_evidence[len(temporal_evidence) // 2]["activation"]
        else:
            frame_probabilities, overlays = _run_image_model(session, meta, frames, with_cam=True)
            prob = float(np.mean(frame_probabilities))
            image_frame_scores.append(frame_probabilities)
            this_evidence = [
                {
                    "frame_number": frame_numbers[ix],
                    "timestamp": timestamps[ix],
                    "score": float(score),
                    "activation": overlay,
                    "score_kind": "frame_score",
                }
                for ix, (score, overlay) in enumerate(zip(frame_probabilities, overlays))
            ]
            if not evidence or evidence[0].get("score_kind") == "frame_score":
                evidence = this_evidence
            ix = int(np.argmin(np.abs(np.asarray(frame_probabilities) - prob)))
            cam_data = this_evidence[ix]["activation"]

        scores.append(prob)
        ref = BASELINE_REFERENCES[key]
        model_comparison.append({
            "name": LABELS[key],
            "score": float(prob),
            "threshold": threshold_val,
            "label": "Manipulated" if prob >= threshold_val else "Likely authentic",
            "scope": "clip" if key == "3d_cnn" else "frames",
            "frame_scores": frame_probabilities,
            "baseline_accuracy": meta.get("baseline_accuracy", ref["accuracy"]),
            "baseline_auc": meta.get("baseline_auc", ref["auc"]),
            "baseline_run": meta.get("baseline_run", ref["run"]),
        })

    if not scores:
        raise RuntimeError(f"No ONNX models found in {model_dir}. Place at least efficientnet_b0.onnx and efficientnet_b0.meta.json there.")

    confidence = float(np.mean(scores))
    threshold = float(np.mean(thresholds))
    ensemble_file = model_dir / "ensemble-threshold.json"
    if compare_all and len(used) == len(keys) and ensemble_file.is_file():
        threshold = float(json.loads(ensemble_file.read_text()).get("threshold", threshold))
    raw_label = "Manipulated" if confidence >= threshold else "Likely authentic"

    if image_frame_scores:
        combined = np.mean(np.asarray(image_frame_scores), axis=0).tolist()
        for item, score in zip(evidence, combined):
            if item.get("score_kind") == "frame_score":
                item["score"] = float(score)
    elif temporal_evidence:
        evidence = temporal_evidence
        cam_data = evidence[len(evidence) // 2]["activation"]

    robustness_report = _robustness_sweep(used[0], model_dir, frames, float(thresholds[0]), float(scores[0])) if robustness else None
    quality = _quality_report(path, count, fps, frames, frame_shapes, detected_faces, blur_scores, scores, thresholds, robustness_report)
    inconclusive = bool(quality["inconclusive_reasons"])
    label = "Inconclusive" if inconclusive else raw_label

    warning = "Face detection missed some sampled frames; center crops were used." if detected_faces < len(frames) else None
    if compare_all and len(used) != len(keys):
        missing = [name for name, key in ARCHITECTURES.items() if key in keys and key not in used]
        note = f"Only {', '.join(used)} loaded on this server (missing: {', '.join(missing)})."
        warning = (warning + " " if warning else "") + note
    if "3d_cnn" in used and image_frame_scores:
        warning = (warning + " " if warning else "") + "The 3D CNN contributes a clip-level score; plotted frame scores combine the image models."

    selected_index = (
        int(np.argmin(np.abs(np.asarray([item["score"] for item in evidence]) - float(np.mean([item["score"] for item in evidence])))))
        if evidence and evidence[0]["score_kind"] == "frame_score"
        else max(0, len(evidence) // 2)
    )

    return {
        "label": label,
        "raw_label": raw_label,
        "inconclusive": inconclusive,
        "confidence": confidence if confidence >= 0.5 else 1 - confidence,
        "fake_score": confidence,
        "decision_threshold": threshold,
        "frames_analyzed": len(frames),
        "model": " + ".join(used),
        "heatmap": cam_data,
        "evidence": evidence,
        "selected_evidence_index": selected_index,
        "model_comparison": model_comparison if compare_all else None,
        "quality": quality,
        "robustness": robustness_report,
        "warning": warning,
    }
