"""Evaluate fixed checkpoints over named dataset/method/compression cohorts.

Example:
  python -m scripts.evaluate_cohorts --checkpoints checkpoints/first-run \\
    --cohort 'FaceForensics++|All methods|c23|YuNet crops|data/faces-yunet/test' \\
    --cohort 'Celeb-DF v2|Face swap|source|YuNet crops|data/celebdf-yunet/test' \\
    --output public/evaluation/dashboard.json

Each cohort path must contain real/ and fake/ directories. Checkpoint thresholds
are reused unchanged so external cohorts are not calibrated on their test data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score,
                             roc_curve)
from torch.utils.data import DataLoader

from deepfake_detector.data import ImageFolderDataset, VideoFolderDataset
from deepfake_detector.models.classifiers import build_image_model, Temporal3DCNN

ARCHITECTURES = ("efficientnet_b0", "resnet50", "3d_cnn")
DISPLAY_NAMES = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50", "3d_cnn": "3D CNN"}
COLORS = {"efficientnet_b0": "#66896a", "resnet50": "#8a78ad", "3d_cnn": "#c78d57"}


def parse_cohort(value: str):
    fields = value.split("|", 4)
    if len(fields) != 5 or not all(field.strip() for field in fields):
        raise argparse.ArgumentTypeError("Cohorts use DATASET|MANIPULATION|COMPRESSION|PREPROCESSING|TEST_ROOT")
    dataset, manipulation, compression, preprocessing, root = (part.strip() for part in fields)
    return {"dataset": dataset, "manipulation": manipulation, "compression": compression,
            "preprocessing": preprocessing, "path": Path(root)}


def predict(model, loader, device):
    model.eval()
    labels, scores = [], []
    with torch.no_grad():
        for features, target in loader:
            logits = model(features.to(device))
            scores.extend(logits.softmax(1)[:, 1].cpu().numpy().tolist())
            labels.extend(target.numpy().tolist())
    return np.asarray(labels, dtype=np.int64), np.asarray(scores, dtype=np.float64)


def group_video_scores(dataset, labels, scores, root: Path, temporal: bool):
    grouped = {}
    for item, label, score in zip(dataset.items, labels, scores):
        path = item[0]
        if temporal:
            video_id = path.name if item[2] else path.stem
        else:
            relative = path.relative_to(root)
            video_id = relative.parts[1] if len(relative.parts) > 2 else path.stem
        grouped.setdefault((int(label), str(video_id)), []).append(float(score))
    ordered = sorted(grouped)
    return (np.asarray([label for label, _ in ordered], dtype=np.int64),
            np.asarray([np.mean(grouped[key]) for key in ordered], dtype=np.float64))


def summarize(labels, scores, threshold):
    predicted = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel().tolist()
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predicted, average="binary", zero_division=0)
    has_both_classes = len(np.unique(labels)) == 2
    curve = None
    auc = None
    if has_both_classes:
        fpr, tpr, _ = roc_curve(labels, scores)
        auc = float(roc_auc_score(labels, scores))
        curve = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    specificity = tn / (tn + fp) if tn + fp else 0.0
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    return {
        "examples": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float((specificity + sensitivity) / 2),
        "auc": auc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                              "false_negative": int(fn), "true_positive": int(tp)},
        "roc_curve": curve,
    }


def evaluate_model(architecture, checkpoint_dir, cohort, device, workers):
    temporal = architecture == "3d_cnn"
    root = cohort["path"]
    dataset_type = VideoFolderDataset if temporal else ImageFolderDataset
    kwargs = {"frames": 16, "size": 112} if temporal else {}
    dataset = dataset_type(root, **kwargs)
    batch_size = 4 if temporal else 24
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    model = Temporal3DCNN() if temporal else build_image_model(architecture, pretrained=False)
    checkpoint = torch.load(checkpoint_dir / f"{architecture}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    threshold = float(checkpoint.get("threshold", 0.5))
    model.to(device)
    labels, scores = predict(model, loader, device)
    labels, scores = group_video_scores(dataset, labels, scores, root, temporal)
    return {"architecture": architecture, "name": DISPLAY_NAMES[architecture], "color": COLORS[architecture],
            "threshold": threshold, "metrics": summarize(labels, scores, threshold)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--cohort", action="append", type=parse_cohort, required=True,
                        help="Repeat: DATASET|MANIPULATION|COMPRESSION|PREPROCESSING|TEST_ROOT")
    parser.add_argument("--architectures", nargs="+", choices=ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument("--output", type=Path, default=Path("public/evaluation/dashboard.json"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--primary-dataset", default="FaceForensics++")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    if args.output.exists():
        dashboard = json.loads(args.output.read_text())
    else:
        dashboard = {"version": 1, "cohorts": [], "primary_dataset": args.primary_dataset,
                     "cross_dataset_note": "Cross-dataset results use thresholds frozen on the training dataset."}
    dashboard["primary_dataset"] = args.primary_dataset
    for cohort in args.cohort:
        if not (cohort["path"] / "real").is_dir() or not (cohort["path"] / "fake").is_dir():
            parser.error(f"Expected real/ and fake/ under cohort path {cohort['path']}")
        results = [evaluate_model(arch, args.checkpoints, cohort, device, args.workers)
                   for arch in args.architectures]
        identity = (cohort["dataset"], cohort["manipulation"], cohort["compression"], cohort["preprocessing"])
        record = {key: value for key, value in cohort.items() if key != "path"}
        record.update({"status": "evaluated", "split": "test", "models": results,
                       "examples": results[0]["metrics"]["examples"] if results else None,
                       "cross_dataset": cohort["dataset"] != args.primary_dataset})
        dashboard["cohorts"] = [row for row in dashboard.get("cohorts", [])
                                if (row.get("dataset"), row.get("manipulation"), row.get("compression"), row.get("preprocessing")) != identity]
        dashboard["cohorts"].append(record)
        if cohort["dataset"] != args.primary_dataset:
            external = next((row for row in dashboard.get("cross_dataset", []) if row.get("dataset") == cohort["dataset"]), None)
            if external is None:
                external = {"dataset": cohort["dataset"]}
                dashboard.setdefault("cross_dataset", []).append(external)
            external.update({"status": "evaluated", "note": f"{record['manipulation']} · {record['compression']} · {record['preprocessing']}", "models": results})
        print(json.dumps({"cohort": identity, "models": [m["name"] for m in results], "device": str(device)}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dashboard, indent=2))
    print(f"Dashboard evaluation data written to {args.output}")


if __name__ == "__main__":
    main()
