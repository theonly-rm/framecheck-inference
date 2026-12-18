"""Extract aligned face frames from class-folder videos, in parallel."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from deepfake_detector.data import VIDEO_EXTS
from deepfake_detector.faces import make_face_detector, aligned_face_crop

_FACE = None


def _init_worker():
    global _FACE
    _FACE = make_face_detector()


def _process(task):
    path, outdir, samples = task
    path, outdir = Path(path), Path(outdir)
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if count <= 0:
        cap.release()
        return 0
    indices = np.linspace(0, count - 1, min(samples, count)).astype(int)
    outdir.mkdir(parents=True, exist_ok=True)
    # A prior interrupted run may have left only some frames for this video.
    if (outdir / ".complete").is_file():
        cap.release()
        return 0
    kept = 0
    for i, index in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok:
            continue
        aligned = aligned_face_crop(frame, _FACE, size=224, margin=.16)
        if aligned is not None:
            face, _confidence = aligned
            if cv2.imwrite(str(outdir / f"{i:04d}.jpg"), face, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                kept += 1
    cap.release()
    (outdir / ".complete").write_text(f"{kept}\n")
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True, help="Directory containing real/ and fake/ video folders")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    tasks = []
    for label in ("real", "fake"):
        for path in (args.input / label).rglob("*"):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
                tasks.append((str(path), str(args.output / label / path.stem), args.samples))
    done = 0
    kept = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        futures = [pool.submit(_process, task) for task in tasks]
        for future in as_completed(futures):
            kept += future.result()
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"processed {done}/{len(tasks)} videos; kept {kept} face crops", flush=True)


if __name__ == "__main__":
    main()
