from __future__ import annotations

from pathlib import Path
from io import BytesIO
import random
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from deepfake_detector.faces import make_face_detector, aligned_face_crop

LABELS = {"real": 0, "fake": 1}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


class RandomJPEGCompression:
    """Simulate a face crop that has been resized and recompressed."""
    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() < 0.55:
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=random.randint(35, 92))
            buffer.seek(0)
            with Image.open(buffer) as compressed:
                return compressed.convert("RGB")
        width, height = image.size
        scale = random.uniform(0.55, 0.9)
        small = image.resize((max(32, int(width * scale)), max(32, int(height * scale))), Image.Resampling.BILINEAR)
        return small.resize((width, height), Image.Resampling.BILINEAR)


def image_transform(training: bool = False, size: int = 224):
    ops = [transforms.Resize((size, size))]
    if training:
        ops += [transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.15, 0.15, 0.15, 0.03),
                RandomJPEGCompression(), transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.15)]
    ops += [transforms.ToTensor(), transforms.Normalize((0.485, .456, .406), (.229, .224, .225))]
    return transforms.Compose(ops)


class ImageFolderDataset(Dataset):
    """Reads split/{real,fake}/ images or frames; labels must be real=0 and fake=1."""
    def __init__(self, root: str | Path, training: bool = False, extra_roots=()):
        self.root = Path(root)
        roots = [self.root, *(Path(p) for p in extra_roots)]
        self.items = [(p, label) for data_root in roots for name, label in LABELS.items()
                      for p in (data_root / name).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        if not self.items:
            raise FileNotFoundError(f"No image files under {self.root}/real and {self.root}/fake")
        self.transform = image_transform(training)

    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as im: x = self.transform(im.convert("RGB"))
        return x, label


def read_video_clip(path: str | Path, frames: int = 16, size: int = 112, training: bool = False, face_crop: bool = False) -> torch.Tensor:
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if count <= 0:
        cap.release(); raise ValueError(f"Cannot decode video: {path}")
    indexes = np.linspace(0, max(0, count - 1), frames).astype(int)
    sampled = []
    detector = make_face_detector() if face_crop else None
    for idx in indexes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx)); ok, frame = cap.read()
        if not ok: continue
        h, w = frame.shape[:2]
        aligned = aligned_face_crop(frame, detector, size=size, margin=.16) if detector is not None else None
        if aligned is not None:
            crop, _confidence = aligned
        else:
            side = min(h, w); y = (h-side)//2; x = (w-side)//2
            crop = cv2.resize(frame[y:y+side, x:x+side], (size, size))
        frame = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        sampled.append(frame.astype(np.float32) / 255.0)
    cap.release()
    if not sampled: raise ValueError(f"No readable frames in {path}")
    while len(sampled) < frames: sampled.append(sampled[-1].copy())
    arr = np.stack(sampled[:frames])
    if training:
        if random.random() < 0.5:
            arr = arr[:, :, ::-1].copy()
        contrast = random.uniform(0.85, 1.15)
        brightness = random.uniform(-0.06, 0.06)
        arr = np.clip((arr - 0.5) * contrast + 0.5 + brightness, 0, 1)
        if random.random() < 0.15:
            arr = np.stack([cv2.GaussianBlur(frame, (3, 3), random.uniform(0.1, 1.0)) for frame in arr])
    arr = (arr - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    return torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous()


class VideoFolderDataset(Dataset):
    """Reads split/{real,fake}/video files; alternatively each class can contain frame folders."""
    def __init__(self, root: str | Path, frames: int = 16, size: int = 112, training: bool = False, extra_roots=()):
        self.root, self.frames, self.size, self.training = Path(root), frames, size, training
        roots = [self.root, *(Path(p) for p in extra_roots)]
        self.items = []
        for data_root in roots:
            for name, label in LABELS.items():
                class_dir = data_root / name
                if not class_dir.exists(): continue
                self.items.extend((p, label, False) for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
                self.items.extend((p, label, True) for p in class_dir.iterdir() if p.is_dir() and any(q.suffix.lower() in IMAGE_EXTS for q in p.iterdir()))
        if not self.items: raise FileNotFoundError(f"No videos under {self.root}/real and {self.root}/fake")

    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        path, label, is_frames = self.items[i]
        if is_frames:
            files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            indices = np.linspace(0, len(files)-1, self.frames).astype(int)
            frames = []
            for idx in indices:
                with Image.open(files[idx]) as im:
                    a = np.asarray(im.convert("RGB").resize((self.size,self.size)), dtype=np.float32)/255
                    frames.append(a)
            arr = np.stack(frames)
            if self.training:
                if random.random() < 0.5:
                    arr = arr[:, :, ::-1].copy()
                contrast = random.uniform(0.85, 1.15)
                brightness = random.uniform(-0.06, 0.06)
                arr = np.clip((arr - 0.5) * contrast + 0.5 + brightness, 0, 1)
                if random.random() < 0.15:
                    arr = np.stack([cv2.GaussianBlur(frame, (3, 3), random.uniform(0.1, 1.0)) for frame in arr])
            arr = (arr-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
            clip = torch.from_numpy(arr).permute(3,0,1,2).contiguous()
        else: clip = read_video_clip(path, self.frames, self.size, training=self.training, face_crop=True)
        return clip, label
