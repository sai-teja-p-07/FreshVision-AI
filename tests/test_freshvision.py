"""Comprehensive end-to-end tests for FreshVision AI (Flask + React API + PyTorch EfficientNet-B0)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from app import create_app
from config import Config
from models.predict import reset_predictor
from utils.database import (
    delete_inspection,
    get_all_inspections,
    get_dashboard_stats,
    get_inspection_by_id,
    init_db,
    save_inspection,
)


def _make_image_bytes(rgb: tuple[int, int, int], fmt: str = "JPEG") -> bytes:
    arr = np.full((64, 64, 3), rgb, dtype=np.uint8)
    arr[16:48, 16:48] = np.clip(np.array(rgb) - 35, 0, 255)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _create_sample_dataset(root: Path) -> None:
    layout = {
        ("train", "apple_fresh"): (40, 190, 60),
        ("train", "apple_rotten"): (115, 70, 40),
        ("train", "banana_fresh"): (220, 200, 45),
        ("train", "banana_rotten"): (95, 75, 35),
        ("val", "apple_fresh"): (45, 185, 65),
        ("val", "apple_rotten"): (110, 68, 38),
        ("val", "banana_fresh"): (215, 195, 50),
        ("val", "banana_rotten"): (90, 72, 32),
        ("test", "apple_fresh"): (48, 182, 62),
        ("test", "apple_rotten"): (108, 66, 36),
    }
    for (split, folder), rgb in layout.items():
        target = root / split / folder
        target.mkdir(parents=True, exist_ok=True)
        for idx in range(2):
            (target / f"{folder}_{idx}.jpg").write_bytes(
                _make_image_bytes(
                    (
                        min(255, rgb[0] + idx * 4),
                        min(255, rgb[1] + idx * 4),
                        min(255, rgb[2] + idx * 4),
                    )
                )
            )


@pytest.fixture()
def isolated_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dataset_dir = tmp_path / "dataset"
    models_dir = tmp_path / "models"
    saved_models_dir = tmp_path / "saved_models"
    weights_path = models_dir / "efficientnet_b0.pth"
    db_path = tmp_path / "database" / "inspections.db"
    reports_dir = tmp_path / "reports"
    upload_dir = tmp_path / "static" / "uploads"

    monkeypatch.setattr(Config, "DATASET_DIR", dataset_dir)
    monkeypatch.setattr(Config, "MODELS_DIR", models_dir)
    monkeypatch.setattr(Config, "SAVED_MODELS_DIR", saved_models_dir)
    monkeypatch.setattr(Config, "MODEL_WEIGHTS_PATH", weights_path)
    monkeypatch.setattr(Config, "CLASS_LABELS_PATH", saved_models_dir / "class_labels.json")
    monkeypatch.setattr(Config, "METRICS_PATH", saved_models_dir / "evaluation_metrics.json")
    monkeypatch.setattr(Config, "DATABASE_PATH", db_path)
    monkeypatch.setattr(Config, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(Config, "UPLOAD_FOLDER", upload_dir)

    Config.ensure_directories()
    init_db(db_path)
    reset_predictor(weights_path)

    return {
        "dataset_dir": dataset_dir,
        "weights_path": weights_path,
        "saved_models_dir": saved_models_dir,
        "db_path": db_path,
        "reports_dir": reports_dir,
        "upload_dir": upload_dir,
    }


def test_routes_and_missing_model_handling(isolated_app):
    app = create_app()
    client = app.test_client()

    assert client.get("/").status_code == 200
    assert client.head("/").status_code == 200
    assert client.get("/dashboard").status_code == 200
    assert client.get("/predict").status_code == 200
    assert client.get("/history").status_code == 200

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["model_loaded"] is False

    status_res = client.get("/api/model/status")
    assert status_res.status_code == 200
    assert status_res.get_json()["model_loaded"] is False

    res = client.post(
        "/predict",
        data={"image": (io.BytesIO(_make_image_bytes((50, 180, 70))), "apple.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 503
    assert b"Trained EfficientNet-B0 model weights were not found" in res.data

    api_res = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(_make_image_bytes((50, 180, 70))), "apple.jpg")},
        content_type="multipart/form-data",
    )
    assert api_res.status_code == 503
    assert api_res.get_json()["detail"]["code"] == "MODEL_WEIGHTS_MISSING"

    gcam_missing = client.post(
        "/api/gradcam",
        data={"file": (io.BytesIO(_make_image_bytes((50, 180, 70))), "apple.jpg")},
        content_type="multipart/form-data",
    )
    assert gcam_missing.status_code == 503

    app.config["MAX_CONTENT_LENGTH"] = 100
    oversize_res = client.post(
        "/predict",
        data={"image": (io.BytesIO(b"x" * 256), "large.jpg")},
        content_type="multipart/form-data",
    )
    assert oversize_res.status_code == 413


def test_lazy_loading_only_on_inference_or_gradcam(isolated_app, monkeypatch: pytest.MonkeyPatch):
    """Ensure /, HEAD /, /dashboard, /api/health, and /api/model/status never load weights."""
    from models.predict import FreshVisionPredictor

    # Create a placeholder file so weights_exists is True on disk
    isolated_app["weights_path"].write_bytes(b"placeholder-not-loaded-until-predict")
    predictor = reset_predictor(isolated_app["weights_path"])
    assert predictor.model_loaded is False

    load_calls = {"count": 0}
    orig_load = FreshVisionPredictor.load_models

    def spy_load(self):
        load_calls["count"] += 1
        return orig_load(self)

    monkeypatch.setattr(FreshVisionPredictor, "load_models", spy_load)

    app = create_app()
    client = app.test_client()

    assert client.head("/").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/dashboard").status_code == 200
    assert client.get("/predict").status_code == 200
    assert client.get("/api/health").get_json()["model_loaded"] is False
    status_payload = client.get("/api/model/status").get_json()
    assert status_payload["model_loaded"] is False
    assert status_payload["weights_exists"] is True
    assert "will load when a prediction is requested" in status_payload["message"]
    assert load_calls["count"] == 0

    # Inference request triggers lazy load
    pred_res = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(_make_image_bytes((50, 180, 70))), "apple.jpg")},
        content_type="multipart/form-data",
    )
    assert pred_res.status_code == 503
    assert load_calls["count"] == 1


def test_sqlite_history_dashboard_pdf_and_csv_generation(isolated_app):
    orig_path = isolated_app["upload_dir"] / "sample_apple.jpg"
    gcam_path = isolated_app["upload_dir"] / "gradcam_sample_apple.png"
    orig_path.write_bytes(_make_image_bytes((40, 190, 60), fmt="JPEG"))
    gcam_path.write_bytes(_make_image_bytes((200, 70, 40), fmt="PNG"))

    saved = save_inspection(
        {
            "inspection_id": "FV-TEST0001",
            "image_filename": "sample_apple.jpg",
            "stored_image_path": str(orig_path),
            "gradcam_image_path": str(gcam_path),
            "produce_category": "Apple",
            "produce_confidence": 94.5,
            "freshness_status": "Fresh",
            "confidence_score": 96.2,
        },
        db_path=isolated_app["db_path"],
    )
    assert saved["inspection_id"] == "FV-TEST0001"
    assert get_inspection_by_id("FV-TEST0001", db_path=isolated_app["db_path"]) is not None

    stats = get_dashboard_stats(db_path=isolated_app["db_path"])
    assert stats["total_inspections"] == 1
    assert stats["fresh_count"] == 1

    app = create_app()
    client = app.test_client()

    assert client.get("/dashboard").status_code == 200
    assert b"FV-TEST0001" in client.get("/history").data
    assert client.get("/results/FV-TEST0001").status_code == 200

    api_analytics = client.get("/api/analytics").get_json()
    assert api_analytics["total_inspections"] == 1
    assert api_analytics["fresh_percentage"] == 100.0

    pdf_res = client.get("/api/reports/pdf/FV-TEST0001")
    assert pdf_res.status_code == 200
    assert pdf_res.data.startswith(b"%PDF-")

    csv_res = client.get("/api/reports/csv")
    assert csv_res.status_code == 200
    df = pd.read_csv(io.BytesIO(csv_res.data))
    assert len(df) == 1
    assert df.iloc[0]["Inspection ID"] == "FV-TEST0001"

    deleted = delete_inspection("FV-TEST0001", db_path=isolated_app["db_path"])
    assert deleted is not None
    assert get_all_inspections(db_path=isolated_app["db_path"]) == []


def test_full_pytorch_workflow_train_predict_gradcam_and_api(isolated_app):
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except (ImportError, OSError) as exc:
        pytest.skip(f"PyTorch runtime unavailable in this environment: {exc}")
    from models.train import train_pipeline

    _create_sample_dataset(isolated_app["dataset_dir"])

    result = train_pipeline(
        dataset_dir=isolated_app["dataset_dir"],
        weights_path=isolated_app["weights_path"],
        saved_models_dir=isolated_app["saved_models_dir"],
        epochs=1,
        batch_size=4,
        image_size=64,
        pretrained=False,
    )

    assert isolated_app["weights_path"].is_file()
    assert (isolated_app["saved_models_dir"] / "class_labels.json").is_file()
    assert (isolated_app["saved_models_dir"] / "evaluation_metrics.json").is_file()
    assert set(result["labels"]["produce_labels"]) == {"Apple", "Banana"}

    predictor = reset_predictor(isolated_app["weights_path"])
    assert predictor.model_loaded is False
    assert predictor.get_status()["weights_exists"] is True

    app = create_app()
    client = app.test_client()

    # Reject invalid files
    assert (
        client.post(
            "/api/predict",
            data={"file": (io.BytesIO(b"not-an-image"), "notes.txt")},
            content_type="multipart/form-data",
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/predict",
            data={"file": (io.BytesIO(b"corrupt"), "bad.jpg")},
            content_type="multipart/form-data",
        ).status_code
        == 400
    )

    # Real prediction + Grad-CAM via JSON API (triggers lazy load)
    api_pred = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(_make_image_bytes((42, 188, 62), fmt="PNG")), "apple.png")},
        content_type="multipart/form-data",
    )
    assert api_pred.status_code == 200
    assert client.get("/api/health").get_json()["model_loaded"] is True
    payload = api_pred.get_json()
    insp_id = payload["id"]
    assert payload["product_name"] in ("Apple", "Banana")
    assert payload["freshness_status"] in ("Fresh", "Rotten")
    assert payload["gradcam_url"].startswith("/static/uploads/gradcam_")

    # Grad-CAM head switch via /api/gradcam
    gcam_res = client.post(
        "/api/gradcam",
        data={"inspection_id": insp_id, "target_head": "produce"},
    )
    assert gcam_res.status_code == 200

    # HTML /predict route
    html_pred = client.post(
        "/predict",
        data={"image": (io.BytesIO(_make_image_bytes((112, 70, 38))), "rotten.jpg")},
        content_type="multipart/form-data",
    )
    assert html_pred.status_code == 200
    assert b"Grad-CAM Visual Explanation" in html_pred.data

    # History & DELETE API
    hist_json = client.get("/api/history").get_json()
    assert hist_json["total"] == 2

    del_res = client.delete(f"/api/history/{insp_id}")
    assert del_res.status_code == 200
    assert client.get(f"/api/history/{insp_id}").status_code == 404
