"""Choose validation-only decision thresholds and report held-out test metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

from deepfake_detector.data import ImageFolderDataset, VideoFolderDataset
from deepfake_detector.models.classifiers import build_image_model, Temporal3DCNN


def probabilities(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            ps.extend(logits.softmax(1)[:, 1].cpu().numpy().tolist())
            ys.extend(y.numpy().tolist())
    return np.asarray(ys), np.asarray(ps)


def report(y, p, threshold):
    pred = (p >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float((np.mean(pred[y == 0] == 0) + np.mean(pred[y == 1] == 1)) / 2),
            "auc": float(roc_auc_score(y, p)), "precision": float(precision),
            "recall": float(recall), "f1": float(f1)}


def best_threshold(y, p):
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], p)))
    scores = [report(y, p, t)["balanced_accuracy"] for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def group_by_video(dataset, labels, probs, temporal):
    grouped = {}
    for item, label, prob in zip(dataset.items, labels, probs):
        path, item_label = item[0], int(item[1])
        video_id = path.name if temporal else path.parent.name
        key = f"{item_label}/{video_id}"
        grouped.setdefault(key, []).append(float(prob))
    return {key: float(np.mean(values)) for key, values in grouped.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--checkpoints", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--architectures", nargs="+", choices=["resnet50", "efficientnet_b0", "3d_cnn"],
                    default=["resnet50", "efficientnet_b0", "3d_cnn"])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    val_grouped, test_grouped = [], []
    for arch in args.architectures:
        temporal = arch == "3d_cnn"
        ds_cls = VideoFolderDataset if temporal else ImageFolderDataset
        kwargs = {"frames": 16, "size": 112} if temporal else {}
        val_ds, test_ds = ds_cls(args.data / "val", **kwargs), ds_cls(args.data / "test", **kwargs)
        batch = 4 if temporal else 12
        val_dl = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=args.workers)
        test_dl = DataLoader(test_ds, batch_size=batch, shuffle=False, num_workers=args.workers)
        model = Temporal3DCNN() if temporal else build_image_model(arch, pretrained=False)
        ckpt_path = args.checkpoints / f"{arch}.pt"
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        vy, vp = probabilities(model, val_dl, device)
        ty, tp = probabilities(model, test_dl, device)
        val_map = group_by_video(val_ds, vy, vp, temporal)
        test_map = group_by_video(test_ds, ty, tp, temporal)
        val_grouped.append(val_map)
        test_grouped.append(test_map)
        val_keys = sorted(val_map)
        test_keys = sorted(test_map)
        val_video_labels = np.asarray([int(key.split("/", 1)[0]) for key in val_keys])
        test_video_labels = np.asarray([int(key.split("/", 1)[0]) for key in test_keys])
        val_video_probs = np.asarray([val_map[key] for key in val_keys])
        test_video_probs = np.asarray([test_map[key] for key in test_keys])
        threshold = best_threshold(val_video_labels, val_video_probs)
        metrics = {"architecture": arch, "threshold": threshold, "threshold_selection": "max validation balanced accuracy",
                   "validation_unit": "video (mean frame probability)",
                   "validation": report(val_video_labels, val_video_probs, threshold),
                   "test": report(test_video_labels, test_video_probs, threshold),
                   "device": str(device), "validation_examples": len(val_video_labels), "test_examples": len(test_video_labels)}
        checkpoint["threshold"] = threshold
        torch.save(checkpoint, ckpt_path)
        (args.checkpoints / f"{arch}-metrics.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics), flush=True)
    if set(args.architectures) != {"resnet50", "efficientnet_b0", "3d_cnn"}:
        return
    val_keys = sorted(set.intersection(*(set(x) for x in val_grouped)))
    test_keys = sorted(set.intersection(*(set(x) for x in test_grouped)))
    ensemble_val = np.mean([[x[key] for key in val_keys] for x in val_grouped], axis=0)
    ensemble_test = np.mean([[x[key] for key in test_keys] for x in test_grouped], axis=0)
    val_video_labels = np.asarray([int(key.split("/", 1)[0]) for key in val_keys])
    test_video_labels = np.asarray([int(key.split("/", 1)[0]) for key in test_keys])
    threshold = best_threshold(val_video_labels, ensemble_val)
    metrics = {"architecture": "ensemble", "threshold": threshold,
               "threshold_selection": "max validation balanced accuracy",
               "validation_unit": "video (mean frame probability)",
               "validation": report(val_video_labels, ensemble_val, threshold),
               "test": report(test_video_labels, ensemble_test, threshold),
               "device": str(device), "validation_examples": len(val_video_labels), "test_examples": len(test_video_labels)}
    (args.checkpoints / "ensemble-threshold.json").write_text(json.dumps({"threshold": threshold}, indent=2))
    (args.checkpoints / "ensemble-metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
