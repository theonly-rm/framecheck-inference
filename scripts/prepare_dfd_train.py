"""Stage the FaceForensics++ DeepFakeDetection subset as training-only videos.

DFD is deliberately kept out of validation and test. Those remain the official
FF++ split videos so the model comparison stays on a fixed held-out benchmark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def stage(source: Path, destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in source.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS:
            continue
        target = destination / path.name
        if target.is_symlink():
            if target.resolve() == path.resolve():
                count += 1
                continue
            target.unlink()
        elif target.exists():
            raise FileExistsError(f"Refusing to overwrite staged file: {target}")
        target.symlink_to(path.resolve())
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True, help="FaceForensics++ root")
    parser.add_argument("--output", type=Path, default=Path("data/dfd-training-videos"))
    args = parser.parse_args()
    real_source = args.dataset_root / "original_sequences/actors/c23/videos"
    fake_source = args.dataset_root / "manipulated_sequences/DeepFakeDetection/c23/videos"
    if not real_source.is_dir() or not fake_source.is_dir():
        raise SystemExit("Missing DFD c23 originals or manipulated videos under dataset root")
    counts = {
        "real": stage(real_source, args.output / "real"),
        "fake": stage(fake_source, args.output / "fake"),
    }
    manifest = {
        "dataset": "FaceForensics++ DeepFakeDetection c23",
        "use": "training only",
        "held_out_data": "official FaceForensics++ train/val/test stays in separate directories",
        "counts": counts,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
