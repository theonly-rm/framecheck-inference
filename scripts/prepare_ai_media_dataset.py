"""Stream balanced real and AI-generated videos/photos into train/val/test/unseen_generators splits.

Sources (all public, ungated):
- Real videos: minh132/pexels-videos (disjoint videos across splits)
- AI videos:   aslhlf/Gen_videos (training/val/test on one set of generators;
               Sora2 + Veo3_1 + Veo3_1_fast strictly held out under unseen_generators)
- Real/AI photos: Parveshiiii/AI-vs-Real (binary_label: 0=AI, 1=Real; mapped to Framecheck's real=0, fake=1)
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image

TRAIN_GENERATORS = (
    "FastWan2.2-TI2V-5B-FullAttn-Diffusers",
    "HunyuanVideo-1.5",
    "Kelin2_6",
    "LTX-2",
    "LongCat-Video",
    "Sora",
    "Wan2_6",
)
UNSEEN_GENERATORS = ("Sora2", "Veo3_1", "Veo3_1_fast")


def _hf_dataset_files(repo_id: str) -> list[str]:
    url = f"https://huggingface.co/api/datasets/{repo_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "FramecheckDatasetBuilder/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    return [item["rfilename"] for item in data.get("siblings", []) if item.get("rfilename")]


def _download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "FramecheckDatasetBuilder/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as fh:
        while chunk := resp.read(1024 * 1024):
            fh.write(chunk)


def _save_jpeg(rgb: np.ndarray, dest: Path, max_side: int = 960, quality: int = 95) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    h, w = rgb.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        rgb = cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    Image.fromarray(rgb).convert("RGB").save(dest, format="JPEG", quality=quality)


def _process_remote_video(repo_id: str, rel_path: str, out_folder: Path, frames_per_video: int) -> int:
    if out_folder.is_dir() and any(out_folder.glob("*.jpg")):
        return len(list(out_folder.glob("*.jpg")))

    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{quote(rel_path, safe='/')}"
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        try:
            _download_file(url, Path(tmp.name))
        except Exception:
            return 0
        cap = cv2.VideoCapture(tmp.name)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            cap.release()
            return 0
        indices = np.linspace(0, max(0, count - 1), min(count, frames_per_video)).astype(int)
        saved = 0
        for idx_pos, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            _save_jpeg(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), out_folder / f"frame_{idx_pos:02d}.jpg")
            saved += 1
        cap.release()
    return saved


def _split_list(items: list, ratios: tuple[float, float, float, float]) -> dict[str, list]:
    n = len(items)
    if ratios[3] == 0:
        n_train = min(n, max(1 if n > 0 else 0, int(round(n * ratios[0]))))
        rem = n - n_train
        n_val = min(rem, max(1 if rem >= 2 else 0, int(round(n * ratios[1]))))
        return {
            "train": items[:n_train],
            "val": items[n_train : n_train + n_val],
            "test": items[n_train + n_val :],
            "unseen_generators": [],
        }
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    n_test = int(n * ratios[2])
    return {
        "train": items[:n_train],
        "val": items[n_train : n_train + n_val],
        "test": items[n_train + n_val : n_train + n_val + n_test],
        "unseen_generators": items[n_train + n_val + n_test :],
    }


def _populate_videos(
    tasks: list[tuple[str, str, Path]],
    frames_per_video: int,
    workers: int,
    label: str,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_process_remote_video, repo, rel, out, frames_per_video): out for repo, rel, out in tasks}
        for fut in as_completed(futures):
            out = futures[fut]
            split = out.parents[1].name
            counts[split] = counts.get(split, 0) + fut.result()
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(json.dumps({"stage": label, "videos_done": done, "total_videos": len(tasks), "frames_by_split": counts}), flush=True)
    return counts


def _populate_photos(out_dir: Path, max_real: int, max_ai: int, seed: int) -> dict[str, dict[str, int]]:
    if max_real <= 0 and max_ai <= 0:
        return {}
    from datasets import load_dataset

    stream = load_dataset("Parveshiiii/AI-vs-Real", split="train", streaming=True)
    stream = stream.shuffle(seed=seed, buffer_size=2000)

    real_saved, ai_saved = 0, 0
    split_counts: dict[str, dict[str, int]] = {
        "train": {"real": 0, "fake": 0},
        "val": {"real": 0, "fake": 0},
        "test": {"real": 0, "fake": 0},
    }

    def pick_split(idx: int, total: int) -> str:
        if idx < int(total * 0.72):
            return "train"
        if idx < int(total * 0.86):
            return "val"
        return "test"

    for row in stream:
        if real_saved >= max_real and ai_saved >= max_ai:
            break
        raw_label = int(row["binary_label"])
        # Source dataset convention: binary_label 1 = Real, 0 = AI-generated.
        if raw_label == 1:
            if real_saved >= max_real:
                continue
            split = pick_split(real_saved, max_real)
            target = out_dir / split / "real" / f"photo_real_{real_saved:05d}" / "img.jpg"
            cls_key = "real"
            real_saved += 1
        else:
            if ai_saved >= max_ai:
                continue
            split = pick_split(ai_saved, max_ai)
            target = out_dir / split / "fake" / f"photo_ai_{ai_saved:05d}" / "img.jpg"
            cls_key = "fake"
            ai_saved += 1

        if not target.is_file():
            img = row["image"].convert("RGB")
            _save_jpeg(np.asarray(img), target)
        split_counts[split][cls_key] += 1

        if (real_saved + ai_saved) % 250 == 0:
            print(json.dumps({"stage": "photos", "real_saved": real_saved, "ai_saved": ai_saved}), flush=True)

    return split_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build balanced AI vs Real video/photo dataset for Framecheck.")
    parser.add_argument("--out", type=Path, default=Path("data/ai-media"))
    parser.add_argument("--max-real-videos", type=int, default=240, help="Total Pexels real clips across all splits.")
    parser.add_argument("--max-ai-videos-per-gen", type=int, default=35, help="AI clips per training/unseen generator.")
    parser.add_argument("--frames-per-video", type=int, default=6)
    parser.add_argument("--max-real-photos", type=int, default=1200)
    parser.add_argument("--max-ai-photos", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Real Pexels videos -> train / val / test / unseen_generators
    pexels_files = [f for f in _hf_dataset_files("minh132/pexels-videos") if f.lower().endswith(".mp4")]
    rng.shuffle(pexels_files)
    pexels_files = pexels_files[: args.max_real_videos]
    real_splits = _split_list(pexels_files, (0.62, 0.14, 0.12, 0.12))
    real_tasks = [
        ("minh132/pexels-videos", rel, args.out / split / "real" / f"pexels_{Path(rel).stem}")
        for split, files in real_splits.items()
        for rel in files
    ]
    print(f"Preparing {len(real_tasks)} real videos across splits...", flush=True)
    real_video_frames = _populate_videos(real_tasks, args.frames_per_video, args.workers, "real_videos")

    # 2. AI videos -> seen generators in train/val/test, unseen generators held strictly out
    gen_files = [f for f in _hf_dataset_files("aslhlf/Gen_videos") if f.lower().endswith(".mp4")]
    by_gen: dict[str, list[str]] = {}
    for rel in gen_files:
        by_gen.setdefault(rel.split("/")[0], []).append(rel)

    ai_tasks: list[tuple[str, str, Path]] = []
    seen_summary: dict[str, int] = {}
    unseen_summary: dict[str, int] = {}

    for gen in TRAIN_GENERATORS:
        pool = by_gen.get(gen, [])[:]
        rng.shuffle(pool)
        pool = pool[: args.max_ai_videos_per_gen]
        seen_summary[gen] = len(pool)
        splits = _split_list(pool, (0.72, 0.15, 0.13, 0.0))
        for split in ("train", "val", "test"):
            for rel in splits[split]:
                ai_tasks.append(("aslhlf/Gen_videos", rel, args.out / split / "fake" / f"{gen}_{Path(rel).stem}"))

    for gen in UNSEEN_GENERATORS:
        pool = by_gen.get(gen, [])[:]
        rng.shuffle(pool)
        pool = pool[: args.max_ai_videos_per_gen]
        unseen_summary[gen] = len(pool)
        for rel in pool:
            ai_tasks.append(("aslhlf/Gen_videos", rel, args.out / "unseen_generators" / "fake" / f"{gen}_{Path(rel).stem}"))

    print(f"Preparing {len(ai_tasks)} AI videos across generators...", flush=True)
    ai_video_frames = _populate_videos(ai_tasks, args.frames_per_video, args.workers, "ai_videos")

    # 3. Real & AI photos
    photo_counts = _populate_photos(args.out, args.max_real_photos, args.max_ai_photos, args.seed)

    manifest = {
        "real_video_frames": real_video_frames,
        "ai_video_frames": ai_video_frames,
        "seen_generators": seen_summary,
        "unseen_generators": unseen_summary,
        "photo_counts": photo_counts,
        "label_mapping": {"real": 0, "fake": 1},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
