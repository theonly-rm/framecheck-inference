"""Image and short-clip classifiers used by the demo and training scripts."""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import efficientnet_b0, resnet50, EfficientNet_B0_Weights, ResNet50_Weights


def build_image_model(architecture: str, pretrained: bool = True) -> nn.Module:
    if architecture == "resnet50":
        model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        return model
    if architecture == "efficientnet_b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
        return model
    raise ValueError(f"Unsupported image architecture: {architecture}")


DEFAULT_AI_BACKBONE = "vit_small_patch16_384.augreg_in21k_ft_in1k"


def build_ai_detector_model(backbone: str = DEFAULT_AI_BACKBONE, pretrained: bool = True) -> nn.Module:
    """Option-1 single-logit Vision Transformer / ConvNeXt for general AI-generated media detection."""
    import timm

    return timm.create_model(backbone, pretrained=pretrained, num_classes=1)


class Temporal3DCNN(nn.Module):
    """Compact 3D CNN for a clip shaped [batch, channels, time, height, width]."""
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(3, 32, 3, padding=1), nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(32, 64, 3, padding=1), nn.BatchNorm3d(64), nn.ReLU(inplace=True),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(64, 128, 3, padding=1), nn.BatchNorm3d(128), nn.ReLU(inplace=True),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(128, 256, 3, padding=1), nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).flatten(1))
