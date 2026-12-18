"""Shared YuNet face detection and five-landmark crop alignment."""
from __future__ import annotations

from pathlib import Path
import math
import cv2

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "face_detection_yunet_2023mar.onnx"


def make_face_detector(score_threshold: float = 0.75):
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YuNet face detector model is missing: {MODEL_PATH}")
    return cv2.FaceDetectorYN_create(str(MODEL_PATH), "", (320, 320), score_threshold, 0.3, 5000)


def aligned_face_crop(frame_bgr, detector, size: int = 224, margin: float = 0.16):
    """Return a five-landmark-aligned face crop and confidence, or ``None``."""
    height, width = frame_bgr.shape[:2]
    scale = min(1.0, 320 / max(height, width))
    small = cv2.resize(frame_bgr, (max(1, round(width * scale)), max(1, round(height * scale)))) if scale < 1 else frame_bgr
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, detections = detector.detect(small)
    if detections is None or not len(detections):
        return None

    face = max(detections, key=lambda row: row[2] * row[3] * row[14])
    x, y, w, h = (int(value / scale) for value in face[:4])
    landmarks = face[4:14].reshape(5, 2) / scale
    pad = int(margin * max(w, h))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(width, x + w + pad), min(height, y + h + pad)
    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None

    left_eye, right_eye = landmarks[0], landmarks[1]
    if left_eye[0] > right_eye[0]:
        left_eye, right_eye = right_eye, left_eye
    angle = math.degrees(math.atan2(float(right_eye[1] - left_eye[1]), float(right_eye[0] - left_eye[0])))
    matrix = cv2.getRotationMatrix2D((crop.shape[1] / 2, crop.shape[0] / 2), angle, 1.0)
    crop = cv2.warpAffine(crop, matrix, (crop.shape[1], crop.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA), float(face[14])
