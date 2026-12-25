"""Model registry and MC Dropout helpers for DoubtNet."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_BACKBONES = ("resnet18", "resnet50", "efficientnet_b0", "convnext_tiny")


def build_model(
    backbone: str,
    num_classes: int = 3,
    dropout_p: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    """Instantiate a supported backbone with an explicit Dropout head before classification."""
    name = backbone.lower().strip()
    if name not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported backbone '{backbone}'. Supported: {SUPPORTED_BACKBONES}"
        )

    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_features, num_classes))
        return model

    if name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_features, num_classes))
        return model

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p, inplace=False),
            nn.Linear(in_features, num_classes),
        )
        return model

    # convnext_tiny
    weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = models.convnext_tiny(weights=weights)
    norm_layer = model.classifier[0]
    flatten_layer = model.classifier[1]
    in_features = model.classifier[2].in_features
    model.classifier = nn.Sequential(
        norm_layer,
        flatten_layer,
        nn.Dropout(p=dropout_p),
        nn.Linear(in_features, num_classes),
    )
    return model


def enable_mc_dropout(model: nn.Module) -> int:
    """Set model to eval() so BatchNorm/LayerNorm stay frozen, then enable Dropout only.

    Returns the number of Dropout modules switched to train mode.
    """
    model.eval()
    count = 0
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()
            count += 1
    return count


def get_gradcam_target_layer(model: nn.Module, backbone: str) -> nn.Module:
    """Return the final spatial convolutional layer for Grad-CAM / Grad-CAM++."""
    name = backbone.lower().strip()
    if name in ("resnet18", "resnet50"):
        return model.layer4[-1]
    if name == "efficientnet_b0":
        return model.features[-1]
    if name == "convnext_tiny":
        return model.features[-1][-1]
    raise ValueError(f"Unknown backbone '{backbone}' for Grad-CAM target layer.")
