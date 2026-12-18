"""Export trained Framecheck PyTorch checkpoints to self-contained ONNX bundles."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import onnx
import torch
from torch import nn

from deepfake_detector.models.classifiers import DEFAULT_AI_BACKBONE, Temporal3DCNN, build_ai_detector_model, build_image_model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "public" / "models"

BASELINE_REFERENCES = {
    "efficientnet_b0": {
        "name": "EfficientNet-B0",
        "baseline_accuracy": 0.905,
        "baseline_auc": 0.973,
        "baseline_run": "FF++ c23 + Celeb-DF v2 dev (YuNet crops)",
    },
    "resnet50": {
        "name": "ResNet-50",
        "baseline_accuracy": 0.754,
        "baseline_auc": 0.706,
        "baseline_run": "FF++ c23 YuNet-crop evaluation",
    },
    "3d_cnn": {
        "name": "3D CNN",
        "baseline_accuracy": 0.756,
        "baseline_auc": 0.598,
        "baseline_run": "FF++ c23 YuNet-crop evaluation",
    },
    "ai_video_vit": {
        "name": "Framecheck AI ViT",
        "baseline_accuracy": None,
        "baseline_auc": None,
        "baseline_run": "Custom trained on Pexels, Gen_videos, and AI-vs-Real",
    },
}


class EfficientNetExportWrapper(nn.Module):
    """Returns [B, 2] logits and [B, 1280, 7, 7] feature maps for Grad-CAM."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.features = base.features
        self.avgpool = base.avgpool
        self.classifier = base.classifier

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.features(x)
        pooled = self.avgpool(feat).flatten(1)
        logits = self.classifier(pooled)
        return logits, feat


class ResNetExportWrapper(nn.Module):
    """Returns [B, 2] logits and [B, 2048, 7, 7] layer4 feature maps for Grad-CAM."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        self.fc = base.fc

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        pooled = self.avgpool(x).flatten(1)
        logits = self.fc(pooled)
        return logits, x


class Temporal3DExportWrapper(nn.Module):
    """Returns [B, 2] logits and [B, 256, T', H', W'] feature maps before AdaptiveAvgPool3d."""

    def __init__(self, base: Temporal3DCNN):
        super().__init__()
        self.conv_blocks = nn.Sequential(*list(base.features.children())[:-1])
        self.pool = base.features[-1]
        self.classifier = base.classifier

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.conv_blocks(x)
        pooled = self.pool(feat).flatten(1)
        logits = self.classifier(pooled)
        return logits, feat


def _build_wrapper(architecture: str, state_dict: dict) -> tuple[nn.Module, torch.Tensor, list[float], int]:
    if architecture == "efficientnet_b0":
        base = build_image_model("efficientnet_b0", pretrained=False)
        base.load_state_dict(state_dict)
        base.eval()
        linear = base.classifier[1]
        weights = (linear.weight[1] - linear.weight[0]).detach().cpu().tolist()
        return EfficientNetExportWrapper(base).eval(), torch.randn(1, 3, 224, 224), weights, 224

    if architecture == "resnet50":
        base = build_image_model("resnet50", pretrained=False)
        base.load_state_dict(state_dict)
        base.eval()
        linear = base.fc
        weights = (linear.weight[1] - linear.weight[0]).detach().cpu().tolist()
        return ResNetExportWrapper(base).eval(), torch.randn(1, 3, 224, 224), weights, 224

    if architecture == "3d_cnn":
        base = Temporal3DCNN()
        base.load_state_dict(state_dict)
        base.eval()
        linear = base.classifier
        weights = (linear.weight[1] - linear.weight[0]).detach().cpu().tolist()
        return Temporal3DExportWrapper(base).eval(), torch.randn(1, 3, 16, 112, 112), weights, 112

    if architecture == "ai_video_vit":
        backbone = checkpoint.get("backbone", DEFAULT_AI_BACKBONE) if isinstance(checkpoint, dict) else DEFAULT_AI_BACKBONE
        model = build_ai_detector_model(backbone=backbone, pretrained=False)
        model.load_state_dict(state_dict)
        model.eval()
        return model, torch.randn(1, 3, 384, 384), [], 384

    raise ValueError(f"Unsupported architecture: {architecture}")


def export_architecture(architecture: str, checkpoint_path: Path, out_dir: Path, quantize: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if architecture == "ai_video_vit":
        backbone = checkpoint.get("backbone", DEFAULT_AI_BACKBONE)
        wrapper = build_ai_detector_model(backbone=backbone, pretrained=False)
        wrapper.load_state_dict(checkpoint["state_dict"])
        wrapper.eval()
        dummy = torch.randn(1, 3, int(checkpoint.get("input_size", 384)), int(checkpoint.get("input_size", 384)))
        cam_weights: list[float] = []
        input_size = int(checkpoint.get("input_size", 384))
    else:
        wrapper, dummy, cam_weights, input_size = _build_wrapper(architecture, checkpoint["state_dict"])

    onnx_path = out_dir / f"{architecture}.onnx"
    is_ai = architecture == "ai_video_vit"
    export_kwargs = {
        "export_params": True,
        "opset_version": 18 if is_ai else 17,
        "do_constant_folding": True,
        "input_names": ["pixel_values" if is_ai else "input"],
        "output_names": ["logits"] if is_ai else ["logits", "features"],
        "dynamic_axes": (
            {"pixel_values": {0: "batch"}, "logits": {0: "batch"}}
            if is_ai
            else {"input": {0: "batch"}, "logits": {0: "batch"}, "features": {0: "batch"}}
        ),
    }
    try:
        torch.onnx.export(wrapper, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(onnx_path), **export_kwargs)

    model_proto = onnx.load(str(onnx_path), load_external_data=True)
    onnx.save_model(model_proto, str(onnx_path), save_as_external_data=False)
    sidecar = onnx_path.with_suffix(".onnx.data")
    if sidecar.exists():
        sidecar.unlink()

    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        tmp_fp32 = out_dir / f"{architecture}.fp32.onnx"
        onnx_path.rename(tmp_fp32)
        q_kwargs = {"weight_type": QuantType.QUInt8}
        if architecture == "ai_video_vit":
            # Keep Conv in FP32 so onnxruntime-web WASM never hits ConvInteger errors.
            q_kwargs["op_types_to_quantize"] = ["MatMul"]
        quantize_dynamic(str(tmp_fp32), str(onnx_path), **q_kwargs)
        tmp_fp32.unlink()

    ref = BASELINE_REFERENCES[architecture]
    meta = {
        "architecture": architecture,
        "name": ref["name"],
        "scope": "ai_video" if architecture == "ai_video_vit" else ("clip" if architecture == "3d_cnn" else "frames"),
        "input_size": input_size,
        "mean": checkpoint.get("mean", [0.485, 0.456, 0.406]),
        "std": checkpoint.get("std", [0.229, 0.224, 0.225]),
        "threshold": float(checkpoint.get("threshold", 0.5)),
        "cam_weights": [round(float(v), 6) for v in cam_weights],
        "baseline_accuracy": checkpoint.get("test", {}).get("accuracy", ref["baseline_accuracy"]),
        "baseline_auc": checkpoint.get("test", {}).get("auc", ref["baseline_auc"]),
        "baseline_run": ref["baseline_run"],
    }
    if architecture == "ai_video_vit":
        meta["resize_short_edge"] = int(checkpoint.get("resize_short_edge", 440))
    meta_path = out_dir / f"{architecture}.meta.json"
    meta_path.write_text(json.dumps(meta))

    yunet_src = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
    yunet_dst = out_dir / "face_detection_yunet_2023mar.onnx"
    if yunet_src.is_file() and not yunet_dst.is_file():
        shutil.copy2(yunet_src, yunet_dst)

    print(f"Exported {architecture}: {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB), threshold={meta['threshold']:.4f}")


def export_directory(checkpoint_dir: Path, out_dir: Path, architectures: list[str], quantize_resnet: bool) -> None:
    for arch in architectures:
        ckpt = checkpoint_dir / f"{arch}.pt"
        if ckpt.is_file():
            export_architecture(arch, ckpt, out_dir, quantize=(quantize_resnet and arch == "resnet50"))
    ens = checkpoint_dir / "ensemble-threshold.json"
    if ens.is_file():
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ens, out_dir / "ensemble-threshold.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained Framecheck checkpoints to ONNX.")
    parser.add_argument("--checkpoint", type=Path, help="Single .pt checkpoint file to export.")
    parser.add_argument(
        "--architecture",
        choices=["efficientnet_b0", "resnet50", "3d_cnn", "ai_video_vit"],
        default="efficientnet_b0",
        help="Architecture name when exporting a single --checkpoint.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=ROOT / "checkpoints" / "yunet-crop-eval",
        help="Directory containing .pt checkpoints (used when --checkpoint is omitted).",
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        default=["efficientnet_b0", "resnet50", "3d_cnn"],
        help="Architectures to export from --checkpoint-dir.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Destination folder (default: public/models).",
    )
    parser.add_argument(
        "--quantize-resnet",
        action="store_true",
        help="Dynamically quantize resnet50 ONNX weights to uint8 (~24 MB instead of ~94 MB).",
    )
    parser.add_argument(
        "--quantize-ai",
        action="store_true",
        help="Dynamically quantize ai_video_vit MatMul layers to uint8 (~23 MB, WASM-safe).",
    )
    args = parser.parse_args()

    if args.checkpoint:
        quantize = args.quantize_resnet or (args.quantize_ai and args.architecture == "ai_video_vit")
        export_architecture(args.architecture, args.checkpoint, args.out_dir, quantize=quantize)
    else:
        export_directory(args.checkpoint_dir, args.out_dir, args.architectures, args.quantize_resnet)


if __name__ == "__main__":
    main()
