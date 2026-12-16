"""Compatibility alias re-exporting FreshVisionEfficientNetB0 from models.model."""

from models.model import (
    DEFAULT_FRESHNESS_CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    FreshVisionEfficientNetB0,
    get_inference_transform,
    get_train_transform,
)

__all__ = [
    "DEFAULT_FRESHNESS_CLASSES",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "FreshVisionEfficientNetB0",
    "get_inference_transform",
    "get_train_transform",
]
