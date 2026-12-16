"""PyTorch EfficientNet-B0 training, validation, and testing pipeline."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import Config  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _clean_produce_name(raw_name: str) -> str:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw_name.strip())
    text = re.sub(r"[_\-]+", " ", text).strip()
    singular_map = {
        "apples": "Apple",
        "bananas": "Banana",
        "oranges": "Orange",
        "tomatoes": "Tomato",
        "potatoes": "Potato",
        "strawberries": "Strawberry",
        "carrots": "Carrot",
        "cucumbers": "Cucumber",
        "grapes": "Grape",
        "capsicums": "Bell Pepper",
        "bellpeppers": "Bell Pepper",
        "bell peppers": "Bell Pepper",
        "peppers": "Bell Pepper",
    }
    lower = text.lower()
    if lower in singular_map:
        return singular_map[lower]
    return " ".join(part.capitalize() for part in text.split())


def parse_folder_label(folder_name: str) -> Optional[Tuple[Optional[str], str]]:
    """
    Parse folder names into (produce_name_or_None, freshness_status).

    Supports:
    - apple_fresh / apple_rotten / banana_fresh / banana_rotten
    - fresh_apple / rotten_apple / freshapples / rottenapples / FreshApple
    - fresh / rotten (freshness-only)
    """
    cleaned = folder_name.strip()
    lower = cleaned.lower()

    if lower in ("fresh", "rotten"):
        return None, ("Fresh" if lower == "fresh" else "Rotten")

    # Suffix pattern: apple_fresh, bell_pepper_rotten, applefresh
    for suffix, status in (("fresh", "Fresh"), ("rotten", "Rotten")):
        if lower.endswith(f"_{suffix}") or lower.endswith(f"-{suffix}") or lower.endswith(f" {suffix}"):
            produce_part = cleaned[: -(len(suffix) + 1)]
            if produce_part.strip():
                return _clean_produce_name(produce_part), status
        if lower.endswith(suffix) and len(lower) > len(suffix) and not lower.startswith(("fresh", "rotten")):
            produce_part = cleaned[: -len(suffix)]
            if produce_part.strip():
                return _clean_produce_name(produce_part), status

    # Prefix pattern: fresh_apple, freshapples, RottenBanana
    for prefix, status in (("fresh", "Fresh"), ("rotten", "Rotten")):
        if lower.startswith(prefix) and len(lower) > len(prefix):
            rest = re.sub(r"^[_\-\s]+", "", cleaned[len(prefix) :])
            if rest.strip():
                return _clean_produce_name(rest), status

    return None


def discover_split_samples(split_dir: Path) -> List[Tuple[Path, Optional[str], str]]:
    """
    Discover labeled samples in a split folder (train, val/validation, or test).

    Returns list of (image_path, produce_name_or_None, freshness_status).
    """
    if not split_dir.is_dir():
        return []

    samples: List[Tuple[Path, Optional[str], str]] = []

    for child in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        parsed = parse_folder_label(child.name)
        if parsed is not None:
            produce_name, freshness = parsed
            if produce_name is not None:
                for img_path in sorted(child.rglob("*")):
                    if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                        samples.append((img_path, produce_name, freshness))
                continue

            # fresh/ or rotten/ folder: check direct images AND produce subfolders
            for img_path in sorted(child.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                    samples.append((img_path, None, freshness))
            for sub in sorted(p for p in child.iterdir() if p.is_dir()):
                sub_produce = _clean_produce_name(sub.name)
                for img_path in sorted(sub.rglob("*")):
                    if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                        samples.append((img_path, sub_produce, freshness))
            continue

        # Nested <Produce>/<fresh|rotten>/ layout
        sub_produce = _clean_produce_name(child.name)
        for sub in sorted(p for p in child.iterdir() if p.is_dir()):
            sub_lower = sub.name.strip().lower()
            if sub_lower in ("fresh", "rotten"):
                freshness = "Fresh" if sub_lower == "fresh" else "Rotten"
                for img_path in sorted(sub.rglob("*")):
                    if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                        samples.append((img_path, sub_produce, freshness))

    return samples


def _build_torch_dataset(
    samples: List[Tuple[Path, Optional[str], str]],
    produce_to_idx: Dict[str, int],
    freshness_to_idx: Dict[str, int],
    transform,
):
    """Create a PyTorch Dataset returning (image_tensor, produce_idx, freshness_idx)."""
    from torch.utils.data import Dataset

    class _FreshVisionDataset(Dataset):
        def __init__(self) -> None:
            self.samples = samples
            self.produce_to_idx = produce_to_idx
            self.freshness_to_idx = freshness_to_idx
            self.transform = transform

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int):
            img_path, produce_name, freshness = self.samples[idx]
            with Image.open(img_path) as img:
                tensor = self.transform(img.convert("RGB"))
            p_idx = self.produce_to_idx.get(produce_name or "", 0)
            f_idx = self.freshness_to_idx[freshness]
            return tensor, p_idx, f_idx

    return _FreshVisionDataset()


def _compute_metrics_numpy(
    y_true: List[int],
    y_pred: List[int],
    num_classes: int,
) -> Tuple[float, float, float, float, List[List[int]]]:
    """Compute accuracy, weighted precision/recall/F1, and confusion matrix using NumPy."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t_val, p_val in zip(yt, yp):
        if 0 <= t_val < num_classes and 0 <= p_val < num_classes:
            cm[t_val, p_val] += 1

    total = int(len(yt))
    acc = float(np.sum(yt == yp) / total) if total > 0 else 0.0

    supports = cm.sum(axis=1)
    precisions = []
    recalls = []
    f1s = []
    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)

    total_support = float(supports.sum())
    if total_support > 0:
        weights = supports / total_support
        w_prec = float(np.sum(np.asarray(precisions) * weights))
        w_rec = float(np.sum(np.asarray(recalls) * weights))
        w_f1 = float(np.sum(np.asarray(f1s) * weights))
    else:
        w_prec = w_rec = w_f1 = 0.0

    return (
        round(acc * 100.0, 2),
        round(w_prec * 100.0, 2),
        round(w_rec * 100.0, 2),
        round(w_f1 * 100.0, 2),
        cm.tolist(),
    )


def _evaluate(
    model,
    loader,
    device,
    criterion,
    has_produce_labels: bool,
    freshness_classes: List[str],
) -> Dict[str, object]:
    import torch

    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true_f: List[int] = []
    y_pred_f: List[int] = []
    y_true_p: List[int] = []
    y_pred_p: List[int] = []

    with torch.no_grad():
        for images, p_targets, f_targets in loader:
            images = images.to(device)
            p_targets = p_targets.to(device)
            f_targets = f_targets.to(device)

            p_logits, f_logits = model(images)
            loss_f = criterion(f_logits, f_targets)
            loss = (0.4 * criterion(p_logits, p_targets) + 0.6 * loss_f) if has_produce_labels else loss_f

            bs = images.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs

            y_true_f.extend(f_targets.cpu().tolist())
            y_pred_f.extend(f_logits.argmax(dim=1).cpu().tolist())
            if has_produce_labels:
                y_true_p.extend(p_targets.cpu().tolist())
                y_pred_p.extend(p_logits.argmax(dim=1).cpu().tolist())

    if total_samples == 0:
        return {"loss": 0.0, "freshness_accuracy": 0.0, "produce_accuracy": 0.0}

    try:
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

        f_acc = round(float(accuracy_score(y_true_f, y_pred_f)) * 100.0, 2)
        f_prec = round(float(precision_score(y_true_f, y_pred_f, average="weighted", zero_division=0)) * 100.0, 2)
        f_rec = round(float(recall_score(y_true_f, y_pred_f, average="weighted", zero_division=0)) * 100.0, 2)
        f_f1 = round(float(f1_score(y_true_f, y_pred_f, average="weighted", zero_division=0)) * 100.0, 2)
        f_cm = confusion_matrix(y_true_f, y_pred_f, labels=list(range(len(freshness_classes)))).tolist()
        p_acc = round(float(accuracy_score(y_true_p, y_pred_p)) * 100.0, 2) if has_produce_labels else 0.0
    except (ImportError, OSError):
        f_acc, f_prec, f_rec, f_f1, f_cm = _compute_metrics_numpy(
            y_true_f, y_pred_f, len(freshness_classes)
        )
        if has_produce_labels:
            num_p = max(max(y_true_p, default=0), max(y_pred_p, default=0)) + 1
            p_acc, _, _, _, _ = _compute_metrics_numpy(y_true_p, y_pred_p, num_p)
        else:
            p_acc = 0.0

    return {
        "loss": round(total_loss / total_samples, 4),
        "freshness_accuracy": f_acc,
        "produce_accuracy": p_acc,
        "precision": f_prec,
        "recall": f_rec,
        "f1_score": f_f1,
        "confusion_matrix": f_cm,
        "samples": total_samples,
    }


def _resolve_eval_dir(dataset_dir: Path, names: Tuple[str, ...]) -> Optional[Path]:
    for name in names:
        candidate = dataset_dir / name
        if candidate.is_dir():
            return candidate
    return None


def train_pipeline(
    dataset_dir: Path = Config.DATASET_DIR,
    weights_path: Path = Config.MODEL_WEIGHTS_PATH,
    saved_models_dir: Path = Config.SAVED_MODELS_DIR,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 3e-4,
    image_size: int = Config.IMAGE_SIZE,
    pretrained: bool = True,
    seed: int = 42,
) -> Dict[str, object]:
    """Train EfficientNet-B0 on real labeled images and save checkpoint to models/efficientnet_b0.pth."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from models.model import (
        DEFAULT_FRESHNESS_CLASSES,
        FreshVisionEfficientNetB0,
        get_inference_transform,
        get_train_transform,
    )

    random.seed(seed)
    torch.manual_seed(seed)

    train_dir = dataset_dir / "train"
    val_dir = _resolve_eval_dir(dataset_dir, ("val", "validation"))
    test_dir = _resolve_eval_dir(dataset_dir, ("test",))

    train_samples = discover_split_samples(train_dir)
    if not train_samples:
        # Also allow root-level class folders if train/ is absent
        train_samples = discover_split_samples(dataset_dir)

    if not train_samples:
        raise FileNotFoundError(
            f"No labeled training images found in '{train_dir}'. "
            "Add real JPG/PNG images in dataset/train/apple_fresh/, dataset/train/apple_rotten/ "
            "(or dataset/train/fresh/, dataset/train/rotten/). See README.md or run prepare_dataset.py."
        )

    present_freshness = {s[2] for s in train_samples}
    if len(present_freshness) < 2:
        raise ValueError(
            f"Dataset must include both Fresh and Rotten training images; found only {sorted(present_freshness)}."
        )

    val_samples = discover_split_samples(val_dir) if val_dir else []
    if not val_samples:
        shuffled = list(train_samples)
        random.shuffle(shuffled)
        split_idx = max(1, int(len(shuffled) * 0.8))
        train_samples = shuffled[:split_idx]
        val_samples = shuffled[split_idx:] or shuffled[:1]

    test_samples = discover_split_samples(test_dir) if test_dir else []

    produce_classes = sorted({s[1] for s in (train_samples + val_samples) if s[1]})
    has_produce_labels = len(produce_classes) >= 2
    if not produce_classes:
        produce_classes = ["Produce"]

    freshness_classes = list(DEFAULT_FRESHNESS_CLASSES)
    produce_to_idx = {name: i for i, name in enumerate(produce_classes)}
    freshness_to_idx = {name: i for i, name in enumerate(freshness_classes)}

    train_ds = _build_torch_dataset(train_samples, produce_to_idx, freshness_to_idx, get_train_transform(image_size))
    val_ds = _build_torch_dataset(val_samples, produce_to_idx, freshness_to_idx, get_inference_transform(image_size))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FreshVisionEfficientNetB0(
        num_produce_classes=len(produce_classes),
        num_freshness_classes=len(freshness_classes),
        pretrained=pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_score = -1.0
    best_metrics: Dict[str, object] = {}
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    saved_models_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        train_correct_f = 0
        seen = 0

        for images, p_targets, f_targets in train_loader:
            images = images.to(device)
            p_targets = p_targets.to(device)
            f_targets = f_targets.to(device)

            optimizer.zero_grad()
            p_logits, f_logits = model(images)
            loss_f = criterion(f_logits, f_targets)
            loss = (0.4 * criterion(p_logits, p_targets) + 0.6 * loss_f) if has_produce_labels else loss_f
            loss.backward()
            optimizer.step()

            bs = images.size(0)
            running_loss += float(loss.item()) * bs
            train_correct_f += int((f_logits.argmax(dim=1) == f_targets).sum().item())
            seen += bs

        scheduler.step()
        train_loss = round(running_loss / max(1, seen), 4)
        train_acc = round((train_correct_f / max(1, seen)) * 100.0, 2)
        val_metrics = _evaluate(model, val_loader, device, criterion, has_produce_labels, freshness_classes)

        score = (
            0.6 * float(val_metrics["freshness_accuracy"]) + 0.4 * float(val_metrics["produce_accuracy"])
            if has_produce_labels
            else float(val_metrics["freshness_accuracy"])
        )

        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | train_acc={train_acc:.2f}% | "
            f"val_loss={val_metrics['loss']:.4f} | val_fresh_acc={val_metrics['freshness_accuracy']:.2f}% | "
            f"val_prod_acc={val_metrics['produce_accuracy']:.2f}%"
        )

        if score >= best_score:
            best_score = score
            best_metrics = {
                "train_loss": train_loss,
                "training_accuracy": train_acc,
                "val_loss": val_metrics["loss"],
                "validation_accuracy": val_metrics["freshness_accuracy"],
                "val_freshness_accuracy": val_metrics["freshness_accuracy"],
                "val_produce_accuracy": val_metrics["produce_accuracy"],
                "precision": val_metrics["precision"],
                "recall": val_metrics["recall"],
                "f1_score": val_metrics["f1_score"],
                "confusion_matrix": val_metrics["confusion_matrix"],
                "epochs": epochs,
                "train_samples": len(train_samples),
                "val_samples": len(val_samples),
            }

            checkpoint = {
                "trained": True,
                "architecture": "efficientnet_b0",
                "model_state_dict": model.state_dict(),
                "produce_classes": produce_classes,
                "has_produce_labels": has_produce_labels,
                "freshness_classes": freshness_classes,
                "image_size": image_size,
                "metrics": best_metrics,
                "trained_at": datetime.now(timezone.utc).isoformat(),
            }
            torch.save(checkpoint, str(weights_path))

    if not weights_path.is_file() or weights_path.stat().st_size == 0:
        raise RuntimeError(f"Checkpoint verification failed: '{weights_path}' was not created.")

    test_metrics: Optional[Dict[str, object]] = None
    if test_samples:
        ckpt = torch.load(str(weights_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        test_ds = _build_torch_dataset(test_samples, produce_to_idx, freshness_to_idx, get_inference_transform(image_size))
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        test_metrics = _evaluate(model, test_loader, device, criterion, has_produce_labels, freshness_classes)
        best_metrics["test_accuracy"] = test_metrics["freshness_accuracy"]
        best_metrics["test_samples"] = test_metrics["samples"]

    labels_payload = {
        "trained": True,
        "architecture": "efficientnet_b0",
        "weights_path": str(weights_path),
        "freshness_labels": freshness_classes,
        "produce_labels": produce_classes if has_produce_labels else [],
        "produce_stage_available": has_produce_labels,
        "image_size": image_size,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    (saved_models_dir / Config.CLASS_LABELS_PATH.name).write_text(
        json.dumps(labels_payload, indent=2), encoding="utf-8"
    )

    metrics_payload = {
        "trained_at": labels_payload["trained_at"],
        "device": str(device),
        "weights_path": str(weights_path),
        "validation": best_metrics,
        "test": test_metrics,
    }
    (saved_models_dir / Config.METRICS_PATH.name).write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    return {"labels": labels_payload, "metrics": metrics_payload}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FreshVision AI PyTorch EfficientNet-B0")
    parser.add_argument("--data-dir", type=Path, default=Config.DATASET_DIR)
    parser.add_argument("--output", type=Path, default=Config.MODEL_WEIGHTS_PATH)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--image-size", type=int, default=Config.IMAGE_SIZE)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    try:
        result = train_pipeline(
            dataset_dir=args.data_dir,
            weights_path=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            image_size=args.image_size,
            pretrained=not args.no_pretrained,
        )
    except (FileNotFoundError, ValueError, ImportError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    print("Training complete:", json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
