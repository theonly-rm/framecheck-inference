"""Train Option 1: Framecheck's own full-frame AI-generated video & photo detector (ViT-Small 384).

Features:
- Aspect-preserving ShortestEdgeResize(440) + CenterCrop/RandomResizedCrop(384)
- Anti-compression-bias augmentations (matched random JPEG recompression, resize-bounce, blur)
- Source-balanced sampling (equal weight per source video or photo)
- Mixed-precision (AMP fp16) + cosine LR schedule + early stopping on validation AUC
- Threshold calibration on validation items (max balanced accuracy) + held-out unseen-generator test
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import functional as TF

from deepfake_detector.data import IMAGE_EXTS, LABELS, RandomJPEGCompression
from deepfake_detector.models.classifiers import DEFAULT_AI_BACKBONE, build_ai_detector_model

AI_MEAN = (0.5, 0.5, 0.5)
AI_STD = (0.5, 0.5, 0.5)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ShortestEdgeResize:
    """Scale image so min(H, W) == short_edge without squashing aspect ratio."""

    def __init__(self, short_edge: int = 440):
        self.short_edge = short_edge

    def __call__(self, image: Image.Image) -> Image.Image:
        w, h = image.size
        scale = float(self.short_edge) / float(max(1, min(w, h)))
        nw = max(self.short_edge, int(round(w * scale)))
        nh = max(self.short_edge, int(round(h * scale)))
        return image.resize((nw, nh), Image.Resampling.BICUBIC)


def build_ai_transform(training: bool, short_edge: int = 440, crop_size: int = 384) -> transforms.Compose:
    if training:
        ops = [
            ShortestEdgeResize(short_edge),
            transforms.RandomCrop((crop_size, crop_size), pad_if_needed=True),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.12, 0.12, 0.12, 0.02),
            RandomJPEGCompression(),
            transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.1))], p=0.15),
        ]
    else:
        ops = [
            ShortestEdgeResize(short_edge),
            transforms.CenterCrop((crop_size, crop_size)),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize(AI_MEAN, AI_STD)]
    return transforms.Compose(ops)


class AiMediaDataset(Dataset):
    """Loads split/{real,fake}/**/*.(jpg|jpeg|png|webp) preserving source group IDs."""

    def __init__(self, root: Path, training: bool = False, short_edge: int = 440, crop_size: int = 384):
        self.root = Path(root)
        self.items: list[tuple[Path, int, str]] = []
        for cls_name, label in LABELS.items():
            cls_dir = self.root / cls_name
            if not cls_dir.is_dir():
                continue
            for path in sorted(cls_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                    source_id = f"{label}/{path.parent.name}"
                    self.items.append((path, label, source_id))
        if not self.items:
            raise FileNotFoundError(f"No images found under {self.root}/{{real,fake}}")
        self.transform = build_ai_transform(training=training, short_edge=short_edge, crop_size=crop_size)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label, _ = self.items[index]
        with Image.open(path) as im:
            tensor = self.transform(im.convert("RGB"))
        return tensor, label


def source_balanced_sampler(dataset: AiMediaDataset, num_samples: int | None = None) -> tuple[WeightedRandomSampler, dict[int, int]]:
    groups: dict[str, list[int]] = {}
    for idx, (_, _, src_id) in enumerate(dataset.items):
        groups.setdefault(src_id, []).append(idx)
    sources_per_class = {
        lbl: sum(1 for key in groups if key.startswith(f"{lbl}/"))
        for lbl in (0, 1)
    }
    weights = torch.zeros(len(dataset), dtype=torch.double)
    for src_id, indices in groups.items():
        lbl = int(src_id.split("/", 1)[0])
        weights[indices] = 1.0 / max(1, sources_per_class[lbl] * len(indices))
    return WeightedRandomSampler(weights, num_samples=num_samples or len(dataset), replacement=True), sources_per_class


@torch.no_grad()
def predict_loader(model: nn.Module, dataset: AiMediaDataset, batch_size: int, workers: int, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda")
    model.eval()
    probs: list[float] = []
    use_amp = device.type == "cuda"
    for x, _ in loader:
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x.to(device, non_blocking=True)).squeeze(-1)
        probs.extend(torch.sigmoid(logits).float().cpu().tolist())

    grouped: dict[str, list[float]] = {}
    for (_, _, src_id), prob in zip(dataset.items, probs):
        grouped.setdefault(src_id, []).append(prob)

    keys = sorted(grouped)
    ys = np.asarray([int(k.split("/", 1)[0]) for k in keys], dtype=np.int64)
    ps = np.asarray([float(np.mean(grouped[k])) for k in keys], dtype=np.float64)
    return ys, ps


def compute_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    real_acc = float(np.mean(pred[y == 0] == 0)) if np.any(y == 0) else 0.0
    fake_acc = float(np.mean(pred[y == 1] == 1)) if np.any(y == 1) else 0.0
    return {
        "examples": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float((real_acc + fake_acc) / 2.0),
        "auc": float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else None,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def calibrate_threshold(y: np.ndarray, p: np.ndarray) -> float:
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], p)))
    scores = [compute_metrics(y, p, float(t))["balanced_accuracy"] for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom ViT-Small AI Video & Photo detector.")
    parser.add_argument("--data", type=Path, default=Path("data/ai-media"))
    parser.add_argument("--backbone", default=DEFAULT_AI_BACKBONE)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--samples-per-epoch", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/ai-detector"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    train_ds = AiMediaDataset(args.data / "train", training=True)
    val_ds = AiMediaDataset(args.data / "val", training=False)
    test_ds = AiMediaDataset(args.data / "test", training=False)
    unseen_dir = args.data / "unseen_generators"
    unseen_ds = AiMediaDataset(unseen_dir, training=False) if unseen_dir.is_dir() else None

    sampler, sources_per_class = source_balanced_sampler(train_ds, args.samples_per_epoch)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = build_ai_detector_model(args.backbone, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)
    loss_fn = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    args.output.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output / "ai_video_vit.pt"
    best_auc = -1.0
    no_improve = 0

    print(json.dumps({"device": str(device), "backbone": args.backbone, "sources_per_class": sources_per_class, "train_items": len(train_ds), "val_items": len(val_ds)}), flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for step, (x, y) in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x.to(device, non_blocking=True)).squeeze(-1)
                loss = loss_fn(logits, y.to(device, non_blocking=True).float())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))
            if step % 100 == 0:
                print(json.dumps({"epoch": epoch, "step": step, "steps": len(train_loader)}), flush=True)

        scheduler.step()
        vy, vp = predict_loader(model, val_ds, args.batch_size, args.workers, device)
        val_metrics = compute_metrics(vy, vp, 0.5)
        score_obj = val_metrics["auc"] if val_metrics["auc"] is not None else val_metrics["accuracy"]
        print(json.dumps({"epoch": epoch, "train_loss": float(np.mean(losses)), "val": val_metrics}), flush=True)

        if score_obj > best_auc:
            best_auc = score_obj
            no_improve = 0
            torch.save(
                {
                    "architecture": "ai_video_vit",
                    "backbone": args.backbone,
                    "state_dict": model.state_dict(),
                    "input_size": 384,
                    "resize_short_edge": 440,
                    "mean": list(AI_MEAN),
                    "std": list(AI_STD),
                    "threshold": 0.5,
                    "validation": val_metrics,
                    "epoch": epoch,
                    "seed": args.seed,
                    "trained_on": "Custom Framecheck AI Media (Pexels + Gen_videos + AI-vs-Real)",
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if args.patience and no_improve >= args.patience:
                print(json.dumps({"early_stopping": True, "epoch": epoch, "best_val_auc": best_auc}), flush=True)
                break

    # Calibrate decision threshold on validation set & evaluate test + unseen generators
    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    vy, vp = predict_loader(model, val_ds, args.batch_size, args.workers, device)
    threshold = calibrate_threshold(vy, vp)
    ty, tp = predict_loader(model, test_ds, args.batch_size, args.workers, device)

    final_report = {
        "architecture": "ai_video_vit",
        "backbone": args.backbone,
        "threshold": threshold,
        "validation": compute_metrics(vy, vp, threshold),
        "test": compute_metrics(ty, tp, threshold),
    }
    if unseen_ds is not None:
        uy, up = predict_loader(model, unseen_ds, args.batch_size, args.workers, device)
        final_report["unseen_generators"] = compute_metrics(uy, up, threshold)

    best_ckpt["threshold"] = threshold
    best_ckpt["test"] = final_report["test"]
    if "unseen_generators" in final_report:
        best_ckpt["unseen_generators"] = final_report["unseen_generators"]
    torch.save(best_ckpt, ckpt_path)
    (args.output / "ai_video_vit-metrics.json").write_text(json.dumps(final_report, indent=2))
    print(json.dumps(final_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
