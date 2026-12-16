"""PyTorch Multi-Task EfficientNet-B0 architecture and preprocessing transforms."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

DEFAULT_FRESHNESS_CLASSES: List[str] = ["Fresh", "Rotten"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class FreshVisionEfficientNetB0(nn.Module):
    """Transfer-learning EfficientNet-B0 with produce and freshness classification heads."""

    def __init__(
        self,
        num_produce_classes: int,
        num_freshness_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights)

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        in_features = backbone.classifier[1].in_features

        self.shared_dropout = nn.Dropout(p=dropout)
        self.produce_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, max(1, num_produce_classes)),
        )
        self.freshness_head = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_freshness_classes),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (produce_logits, freshness_logits) for input tensor x."""
        feats = self.features(x)
        pooled = self.avgpool(feats)
        flattened = torch.flatten(pooled, 1)
        shared = self.shared_dropout(flattened)
        return self.produce_head(shared), self.freshness_head(shared)

    def get_target_layer(self) -> nn.Module:
        """Return final convolutional block for Grad-CAM explanation."""
        return self.features[-1]


def get_inference_transform(image_size: int = 224) -> transforms.Compose:
    """Deterministic preprocessing and ImageNet normalization for inference/validation."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_train_transform(image_size: int = 224) -> transforms.Compose:
    """Augmented preprocessing and normalization pipeline for training."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
