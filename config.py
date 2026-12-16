"""Central configuration for FreshVision AI."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Application paths, model settings, and security limits."""

    SECRET_KEY = os.getenv("FRESHVISION_SECRET_KEY", "freshvision-dev-secret-key")
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB upload limit
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
    ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}
    IMAGE_SIZE = 224

    DATASET_DIR = Path(os.getenv("FRESHVISION_DATASET_DIR", BASE_DIR / "dataset")).resolve()
    MODELS_DIR = Path(os.getenv("FRESHVISION_MODELS_DIR", BASE_DIR / "models")).resolve()
    SAVED_MODELS_DIR = Path(os.getenv("FRESHVISION_SAVED_MODELS_DIR", BASE_DIR / "saved_models")).resolve()
    DATABASE_PATH = Path(os.getenv("FRESHVISION_DB_PATH", BASE_DIR / "database" / "inspections.db")).resolve()
    REPORTS_DIR = Path(os.getenv("FRESHVISION_REPORTS_DIR", BASE_DIR / "reports")).resolve()
    UPLOAD_FOLDER = Path(os.getenv("FRESHVISION_UPLOAD_DIR", BASE_DIR / "static" / "uploads")).resolve()

    MODEL_WEIGHTS_PATH = Path(
        os.getenv("FRESHVISION_WEIGHTS_PATH", MODELS_DIR / "efficientnet_b0.pth")
    ).resolve()
    CLASS_LABELS_PATH = SAVED_MODELS_DIR / "class_labels.json"
    METRICS_PATH = SAVED_MODELS_DIR / "evaluation_metrics.json"

    FRESHNESS_LABELS = ["Fresh", "Rotten"]

    @classmethod
    def ensure_directories(cls) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            cls.DATASET_DIR / "train",
            cls.DATASET_DIR / "val",
            cls.DATASET_DIR / "test",
            cls.MODELS_DIR,
            cls.SAVED_MODELS_DIR,
            cls.DATABASE_PATH.parent,
            cls.REPORTS_DIR,
            cls.UPLOAD_FOLDER,
        ):
            directory.mkdir(parents=True, exist_ok=True)
