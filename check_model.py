"""Automatic PyTorch EfficientNet-B0 model, dataset, and prediction verification script."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import Config  # noqa: E402
from models.predict import FreshVisionPredictor  # noqa: E402
from models.train import discover_split_samples  # noqa: E402


def check_dataset() -> Tuple[bool, Dict[str, int]]:
    """1. Verify dataset availability across train, val/validation, and test directories."""
    train_count = len(discover_split_samples(Config.DATASET_DIR / "train"))
    val_count = len(discover_split_samples(Config.DATASET_DIR / "val")) + len(
        discover_split_samples(Config.DATASET_DIR / "validation")
    )
    test_count = len(discover_split_samples(Config.DATASET_DIR / "test"))
    counts = {"train": train_count, "val": val_count, "test": test_count}
    return train_count > 0, counts


def run_verification() -> int:
    """Run all 6 FreshVision AI verification checks."""
    all_ok = True
    print("=== FreshVision AI Model Verification ===")
    print(f"Project root:      {BASE_DIR}")
    print(f"Dataset dir:       {Config.DATASET_DIR}")
    print(f"Expected weights:  {Config.MODEL_WEIGHTS_PATH}")
    print()

    # 1. Dataset availability
    torch_error = None
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        torch_available = True
    except (ImportError, OSError) as exc:
        torch_available = False
        torch_error = str(exc)

    dataset_ok, counts = check_dataset()
    print(
        f"[1] Dataset availability:        {'PASS' if dataset_ok else 'FAIL'} "
        f"(train={counts['train']}, val={counts['val']}, test={counts['test']})"
    )
    if not dataset_ok:
        all_ok = False
        print(
            "    -> Place labeled JPG/PNG images in dataset/train/apple_fresh/, dataset/train/apple_rotten/ "
            "(or dataset/train/fresh/, dataset/train/rotten/)."
        )

    # 2. Training completion
    training_ok = False
    if Config.CLASS_LABELS_PATH.is_file() and Config.METRICS_PATH.is_file():
        try:
            meta = json.loads(Config.CLASS_LABELS_PATH.read_text(encoding="utf-8"))
            training_ok = bool(meta.get("trained"))
        except Exception:
            training_ok = False
    print(f"[2] Training completion:         {'PASS' if training_ok else 'FAIL'}")
    if not training_ok:
        all_ok = False
        print("    -> Run 'python models/train.py' after adding a labeled dataset.")

    # 3. Model weights availability
    weights_ok = Config.MODEL_WEIGHTS_PATH.is_file() and Config.MODEL_WEIGHTS_PATH.stat().st_size > 0
    print(
        f"[3] Model weights availability:  {'PASS' if weights_ok else 'FAIL'} "
        f"({Config.MODEL_WEIGHTS_PATH})"
    )
    if not weights_ok:
        all_ok = False

    # 4. Architecture compatibility
    arch_ok = False
    if not torch_available:
        print(f"[4] Architecture compatibility:  FAIL (PyTorch unavailable: {torch_error})")
        all_ok = False
    elif not weights_ok:
        print("[4] Architecture compatibility:  FAIL (No saved .pth checkpoint to inspect)")
        all_ok = False
    else:
        try:
            import torch
            from models.model import FreshVisionEfficientNetB0

            ckpt = torch.load(str(Config.MODEL_WEIGHTS_PATH), map_location="cpu", weights_only=False)
            produce_classes = list(ckpt.get("produce_classes") or ["Produce"])
            freshness_classes = list(ckpt.get("freshness_classes") or Config.FRESHNESS_LABELS)
            net = FreshVisionEfficientNetB0(len(produce_classes), len(freshness_classes), pretrained=False)
            net.load_state_dict(ckpt["model_state_dict"])
            target_layer = net.get_target_layer()
            arch_ok = target_layer is not None and len(freshness_classes) == 2
            print(
                f"[4] Architecture compatibility:  {'PASS' if arch_ok else 'FAIL'} "
                f"(produce_classes={len(produce_classes)}, freshness_classes={freshness_classes})"
            )
        except Exception as exc:
            print(f"[4] Architecture compatibility:  FAIL ({exc})")
            arch_ok = False
        if not arch_ok:
            all_ok = False

    # 5. Model loading success
    predictor = FreshVisionPredictor()
    load_ok = predictor.model_loaded
    print(f"[5] Model loading success:       {'PASS' if load_ok else 'FAIL'} ({predictor.status_message})")
    if not load_ok:
        all_ok = False

    # 6. Prediction availability
    pred_ok = callable(getattr(predictor, "predict", None)) and load_ok
    if pred_ok and torch_available:
        try:
            import torch

            dummy = torch.zeros((1, 3, predictor.image_size, predictor.image_size), device=predictor.device)
            with torch.no_grad():
                p_out, f_out = predictor.model(dummy)
            pred_ok = f_out.shape[1] == len(predictor.freshness_labels) and p_out.shape[0] == 1
        except Exception as exc:
            pred_ok = False
            print(f"    -> Forward-pass verification failed: {exc}")
    print(f"[6] Prediction availability:     {'PASS' if pred_ok else 'FAIL'}")
    if not pred_ok:
        all_ok = False

    print()
    if all_ok:
        print("RESULT: ALL CHECKS PASSED. FreshVision AI is ready for live predictions.")
        return 0

    print("RESULT: VERIFICATION FAILED. Resolve the failed checks above.")
    return 1


if __name__ == "__main__":
    sys.exit(run_verification())
