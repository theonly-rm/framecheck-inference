"""Create a Grad-CAM contact sheet for misclassified validation videos.

This is for error analysis only: it reads the validation split and does not
change model weights or decision thresholds.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from deepfake_detector.data import ImageFolderDataset
from deepfake_detector.inference import DEVICE, gradcam
from deepfake_detector.models.classifiers import build_image_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Prepared DATA root containing val/{real,fake}")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/validation-errors"))
    parser.add_argument("--max-errors", type=int, default=24)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    architecture = checkpoint["architecture"]
    if architecture not in {"resnet50", "efficientnet_b0"}:
        raise ValueError("Grad-CAM error sheet supports resnet50 and efficientnet_b0 image checkpoints")
    threshold = float(checkpoint.get("threshold", 0.5))
    dataset = ImageFolderDataset(args.data / "val")
    loader = DataLoader(dataset, batch_size=24, shuffle=False, num_workers=0)
    model = build_image_model(architecture, pretrained=False).to(DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    groups = defaultdict(list)
    offset = 0
    with torch.no_grad():
        for images, labels in loader:
            probabilities = model(images.to(DEVICE)).softmax(1)[:, 1].cpu().numpy()
            for label, probability in zip(labels.numpy(), probabilities):
                path, _ = dataset.items[offset]
                groups[(int(label), path.parent.name)].append((path, float(probability)))
                offset += 1

    errors = []
    for (label, video_id), rows in groups.items():
        score = float(np.mean([probability for _, probability in rows]))
        prediction = int(score >= threshold)
        if prediction != label:
            chosen_path, _ = min(rows, key=lambda row: abs(row[1] - score))
            errors.append((label, prediction, score, video_id, chosen_path))
    errors.sort(key=lambda row: (row[0], -abs(row[2] - threshold)))
    total_errors = len(errors)
    # Reserve equal space for false positives and false negatives so one class
    # cannot hide the other in the visual audit.
    per_class = max(1, args.max_errors // 2)
    errors = [row for label in (0, 1) for row in [e for e in errors if e[0] == label][:per_class]]

    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "validation-errors.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_label", "predicted_label", "mean_fake_probability", "video_id", "representative_frame"])
        writer.writerows([["fake" if y else "real", "fake" if p else "real", f"{s:.6f}", vid, str(path)] for y, p, s, vid, path in errors])

    if not errors:
        print(f"No validation video errors at threshold {threshold:.6f}; wrote {csv_path}", flush=True)
        return

    tiles = []
    for label, prediction, score, video_id, path in errors:
        with Image.open(path) as source:
            image = source.convert("RGB").resize((224, 224))
        x = dataset.transform(image).unsqueeze(0).to(DEVICE)
        heat = gradcam(model, x, architecture)
        base = np.asarray(image)
        overlay = cv2.addWeighted(base, 0.58, heat, 0.42, 0)
        tile = Image.fromarray(overlay)
        draw = ImageDraw.Draw(tile)
        draw.rectangle((0, 0, 223, 35), fill=(15, 25, 20))
        draw.text((6, 5), f"true={'fake' if label else 'real'} pred={'fake' if prediction else 'real'} p={score:.3f}", fill="white")
        draw.text((6, 21), video_id[:32], fill=(210, 230, 200))
        tiles.append(tile)

    columns = 4
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 224, rows * 224), (238, 240, 235))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % columns) * 224, (index // columns) * 224))
    image_path = args.output / "validation-gradcam-errors.jpg"
    sheet.save(image_path, quality=90)
    fp = sum(1 for row in errors if row[0] == 0)
    fn = sum(1 for row in errors if row[0] == 1)
    print(f"Validation videos: {len(groups)}; total errors: {total_errors}; shown FP/FN: {fp}/{fn}; threshold: {threshold:.6f}", flush=True)
    print(f"Wrote {csv_path} and {image_path}", flush=True)


if __name__ == "__main__":
    main()
