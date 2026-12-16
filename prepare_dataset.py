"""Dataset inspection, downloading/extraction, validation, and split utility for FreshVision AI."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import Config  # noqa: E402
from models.train import IMAGE_EXTS, discover_split_samples, parse_folder_label  # noqa: E402

VOC_LABEL_MAP = {
    "fresh_apple": "apple_fresh",
    "rotten_apple": "apple_rotten",
    "fresh_banana": "banana_fresh",
    "rotten_banana": "banana_rotten",
    "fresh_orange": "orange_fresh",
    "rotten_orange": "orange_rotten",
}


def inspect_dataset(dataset_dir: Path = Config.DATASET_DIR) -> Dict[str, object]:
    """Count labeled images across train, val/validation, and test splits with per-class breakdown."""
    counts: Dict[str, int] = {}
    per_class: Dict[str, Dict[str, int]] = {}
    for split_name, aliases in (
        ("train", ("train",)),
        ("val", ("val", "validation")),
        ("test", ("test",)),
    ):
        split_samples = []
        for alias in aliases:
            candidate = dataset_dir / alias
            if candidate.is_dir():
                split_samples.extend(discover_split_samples(candidate))
        counts[split_name] = len(split_samples)
        cls_map: Dict[str, int] = {}
        for _, prod, fresh in split_samples:
            key = f"{prod.lower().replace(' ', '_')}_{fresh.lower()}" if prod else fresh.lower()
            cls_map[key] = cls_map.get(key, 0) + 1
        per_class[split_name] = dict(sorted(cls_map.items()))
    return {"splits": counts, "per_class": per_class}


def _is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_class_mapping(target_dir: Path, per_class: Dict[str, Dict[str, int]]) -> None:
    classes = sorted({cls for split_map in per_class.values() for cls in split_map})
    mapping_path = Config.SAVED_MODELS_DIR / "dataset_class_mapping.json"
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    mapping_path.write_text(
        json.dumps(
            {
                "dataset_dir": str(target_dir),
                "classes": classes,
                "class_to_idx": {c: i for i, c in enumerate(classes)},
                "counts": per_class,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def prepare_from_voc_dir(
    voc_root: Path,
    target_dir: Path = Config.DATASET_DIR,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    include_normal_as_fresh: bool = False,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Organize Pascal-VOC style dataset (Annotations/*.xml + JPEGImages/*) into
    dataset/train/<class>/, dataset/val/<class>/, dataset/test/<class>/.

    Deduplicates images by SHA-256 hash and isolates whole source images per split
    to guarantee zero data leakage between train, val, and test.
    """
    ann_dir = voc_root / "Annotations"
    img_dir = voc_root / "JPEGImages"
    if not ann_dir.is_dir() or not img_dir.is_dir():
        raise FileNotFoundError(f"Expected 'Annotations/' and 'JPEGImages/' inside {voc_root}")

    label_map = dict(VOC_LABEL_MAP)
    if include_normal_as_fresh:
        label_map.update(
            {
                "normal_apple": "apple_fresh",
                "normal_banana": "banana_fresh",
                "normal_orange": "orange_fresh",
            }
        )

    by_class: Dict[str, List[Tuple[Path, Optional[Tuple[int, int, int, int]]]]] = {}
    seen_hashes = set()
    invalid_count = 0
    duplicate_count = 0

    for xml_path in sorted(ann_dir.glob("*.xml")):
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except ET.ParseError:
            invalid_count += 1
            continue

        filename = root.findtext("filename") or f"{xml_path.stem}.jpg"
        img_path = img_dir / Path(filename).name
        if not img_path.is_file():
            # fallback by matching stem
            matches = [p for p in img_dir.glob(f"{xml_path.stem}.*") if p.suffix.lower() in IMAGE_EXTS]
            if not matches:
                invalid_count += 1
                continue
            img_path = matches[0]

        if not _is_valid_image(img_path):
            invalid_count += 1
            continue

        digest = _file_sha256(img_path)
        if digest in seen_hashes:
            duplicate_count += 1
            continue

        objects = root.findall("object")
        obj_names = [(obj.findtext("name") or "").strip().lower() for obj in objects]
        mapped_names = [label_map[n] for n in obj_names if n in label_map]
        if not mapped_names:
            continue

        # Use images whose annotated objects share one clear class (or single-object images)
        unique_classes = set(mapped_names)
        if len(unique_classes) != 1:
            continue

        seen_hashes.add(digest)
        cls_slug = next(iter(unique_classes))
        by_class.setdefault(cls_slug, []).append((img_path, None))

    if not by_class:
        raise ValueError(f"No valid Fresh/Rotten single-label images found in {voc_root}")

    rng = random.Random(seed)
    for split_name in ("train", "val", "test"):
        split_dir = target_dir / split_name
        if split_dir.is_dir():
            for existing_cls in split_dir.iterdir():
                if existing_cls.is_dir():
                    shutil.rmtree(existing_cls, ignore_errors=True)

    copied = {"train": 0, "val": 0, "test": 0}
    for cls_slug, items in sorted(by_class.items()):
        rng.shuffle(items)
        n = len(items)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio)) if n >= 3 else 0
        splits = {
            "train": items[:n_train],
            "val": items[n_train : n_train + n_val],
            "test": items[n_train + n_val :],
        }
        for split_name, split_items in splits.items():
            dest_dir = target_dir / split_name / cls_slug
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src_path, _ in split_items:
                shutil.copy2(src_path, dest_dir / src_path.name)
                copied[split_name] += 1

    summary = inspect_dataset(target_dir)
    _write_class_mapping(target_dir, summary["per_class"])
    return {
        "copied": copied,
        "invalid_skipped": invalid_count,
        "duplicates_removed": duplicate_count,
        **summary,
    }


def prepare_from_zip(zip_path: Path, target_dir: Path = Config.DATASET_DIR) -> Dict[str, object]:
    """Extract a downloaded dataset zip and organize it into train/val/test."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Zip archive not found: {zip_path}")

    extract_root = target_dir / "_extracted_raw"
    if extract_root.exists():
        shutil.rmtree(extract_root, ignore_errors=True)
    extract_root.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_root)

        # Find VOC root (e.g. Fruit-freshness-detection-dataset-main/)
        voc_candidates = [p.parent for p in extract_root.rglob("Annotations") if p.is_dir()]
        if voc_candidates:
            return prepare_from_voc_dir(voc_candidates[0], target_dir=target_dir)
        return prepare_from_source(extract_root, target_dir=target_dir)
    finally:
        shutil.rmtree(extract_root, ignore_errors=True)


def prepare_from_source(
    source_dir: Path,
    target_dir: Path = Config.DATASET_DIR,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, object]:
    """Organize a folder-based raw produce dataset into train/val/test with SHA-256 deduplication."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {source_dir}")

    all_samples: List[Tuple[Path, str]] = []
    search_roots = [source_dir]
    for split_sub in ("train", "val", "validation", "test"):
        if (source_dir / split_sub).is_dir():
            search_roots.append(source_dir / split_sub)

    seen_hashes = set()
    invalid_count = 0
    duplicate_count = 0

    for root in search_roots:
        for child in sorted(p for p in root.iterdir() if p.is_dir()):
            parsed = parse_folder_label(child.name)
            if parsed is None:
                continue
            produce_name, freshness = parsed
            slug = (
                f"{produce_name.lower().replace(' ', '_')}_{freshness.lower()}"
                if produce_name
                else freshness.lower()
            )
            for img_path in sorted(child.rglob("*")):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                    if not _is_valid_image(img_path):
                        invalid_count += 1
                        continue
                    digest = _file_sha256(img_path)
                    if digest in seen_hashes:
                        duplicate_count += 1
                        continue
                    seen_hashes.add(digest)
                    all_samples.append((img_path.resolve(), slug))

    if not all_samples:
        raise ValueError(
            f"No recognizable produce class folders found in '{source_dir}'. "
            "Expected folders like apple_fresh/, apple_rotten/, freshapples/, rottenapples/, or fresh/rotten."
        )

    by_class: Dict[str, List[Path]] = {}
    for path, slug in all_samples:
        by_class.setdefault(slug, []).append(path)

    rng = random.Random(seed)
    copied = {"train": 0, "val": 0, "test": 0}

    for slug, files in sorted(by_class.items()):
        rng.shuffle(files)
        n = len(files)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio)) if n >= 3 else 0
        splits = {
            "train": files[:n_train],
            "val": files[n_train : n_train + n_val],
            "test": files[n_train + n_val :],
        }
        for split_name, split_files in splits.items():
            dest_dir = target_dir / split_name / slug
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src in split_files:
                shutil.copy2(src, dest_dir / src.name)
                copied[split_name] += 1

    summary = inspect_dataset(target_dir)
    _write_class_mapping(target_dir, summary["per_class"])
    return {
        "copied": copied,
        "invalid_skipped": invalid_count,
        "duplicates_removed": duplicate_count,
        **summary,
    }


def download_from_kaggle(
    dataset_slug: str = "sriramr/fruits-fresh-and-rotten-for-classification",
    target_dir: Path = Config.DATASET_DIR,
) -> Dict[str, object]:
    """Download a verified Kaggle dataset ZIP using local ~/.kaggle/kaggle.json credentials."""
    import os
    import subprocess

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_env = bool(os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
    if not kaggle_json.is_file() and not has_env:
        raise RuntimeError(
            f"Kaggle authentication is not configured. Place your API token at '{kaggle_json}' "
            "or set KAGGLE_USERNAME and KAGGLE_KEY environment variables before downloading."
        )

    download_dir = target_dir / "_kaggle_download"
    download_dir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [sys.executable, "-m", "kaggle.cli", "datasets", "download", "-d", dataset_slug, "-p", str(download_dir)],
            check=True,
        )
        zips = list(download_dir.glob("*.zip"))
        if not zips:
            raise FileNotFoundError(f"No ZIP archive downloaded by Kaggle CLI in {download_dir}")
        return prepare_from_zip(zips[0], target_dir=target_dir)
    finally:
        shutil.rmtree(download_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or organize FreshVision AI dataset")
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--zip-file", type=Path, default=None)
    parser.add_argument("--kaggle-dataset", type=str, default=None)
    parser.add_argument("--target-dir", type=Path, default=Config.DATASET_DIR)
    args = parser.parse_args()

    Config.ensure_directories()

    if args.kaggle_dataset is not None:
        try:
            result = download_from_kaggle(args.kaggle_dataset, args.target_dir)
            print(json.dumps(result, indent=2))
        except Exception as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            sys.exit(1)
        return

    if args.zip_file is not None:
        result = prepare_from_zip(args.zip_file, args.target_dir)
        print(json.dumps(result, indent=2))
        return

    if args.source_dir is not None:
        result = prepare_from_source(args.source_dir, args.target_dir)
        print(json.dumps(result, indent=2))
        return

    summary = inspect_dataset(args.target_dir)
    counts = summary["splits"]
    print(f"Dataset directory: {args.target_dir}")
    print(f"Discovered samples: train={counts['train']}, val={counts['val']}, test={counts['test']}")
    if summary["per_class"]["train"]:
        print("Per-class counts:", json.dumps(summary["per_class"], indent=2))
    else:
        print(
            "\nNo images found. Place labeled fruit/vegetable images into:\n"
            f"  {args.target_dir / 'train' / 'apple_fresh'}\n"
            f"  {args.target_dir / 'train' / 'apple_rotten'}\n"
            f"  {args.target_dir / 'val' / 'apple_fresh'}\n"
            f"  {args.target_dir / 'val' / 'apple_rotten'}\n"
            "Or pass --source-dir / --zip-file to extract and split automatically."
        )


if __name__ == "__main__":
    main()
