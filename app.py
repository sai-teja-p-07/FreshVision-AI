"""Flask application entry point for FreshVision AI (HTML UI + JSON REST API)."""

from __future__ import annotations

import io
import os
import uuid
from pathlib import Path
from typing import Optional

from flask import Flask, abort, jsonify, render_template, request, send_file, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from config import Config
from models.predict import ModelNotTrainedError, get_predictor
from utils.csv_generator import generate_csv_report
from utils.database import (
    count_inspections,
    delete_inspection,
    get_all_inspections,
    get_dashboard_stats,
    get_inspection_by_id,
    init_db,
    save_inspection,
    update_inspection_gradcam,
)
from utils.pdf_generator import generate_pdf_report


def _is_allowed_filename(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def _safe_resolve_in_uploads(path_str: Optional[str]) -> Optional[Path]:
    if not path_str:
        return None
    try:
        base = Config.UPLOAD_FOLDER.resolve()
        candidate = Path(path_str).resolve()
        candidate.relative_to(base)
        return candidate
    except Exception:
        return None


def _validate_and_store_upload(file_storage) -> dict:
    """Validate uploaded image extension, size, and integrity; store under UUID filename."""
    if file_storage is None or not file_storage.filename:
        raise ValueError("Please choose a fruit or vegetable image to upload.")

    original_name = secure_filename(Path(file_storage.filename).name) or "upload.jpg"
    if not _is_allowed_filename(original_name):
        raise ValueError("Unsupported file format. Please upload a JPG, JPEG, or PNG image.")

    file_bytes = file_storage.read()
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")
    if len(file_bytes) > Config.MAX_CONTENT_LENGTH:
        raise ValueError("Image exceeds the maximum allowed size of 10 MB.")

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img_format = (img.format or "").upper()
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("Invalid or corrupted image file. Please upload a valid JPG or PNG image.") from exc

    if img_format not in Config.ALLOWED_PIL_FORMATS:
        raise ValueError("Unsupported image encoding. Only JPEG and PNG files are accepted.")

    uid = uuid.uuid4().hex[:10].upper()
    inspection_id = f"FV-{uid}"
    ext = ".png" if img_format == "PNG" else ".jpg"

    upload_dir = Config.UPLOAD_FOLDER
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_filename = f"insp_{uid.lower()}{ext}"
    stored_path = upload_dir / stored_filename
    stored_path.write_bytes(file_bytes)

    gradcam_path = upload_dir / f"gradcam_{uid.lower()}.png"

    return {
        "inspection_id": inspection_id,
        "original_filename": original_name,
        "stored_path": stored_path,
        "gradcam_path": gradcam_path,
    }


def create_app() -> Flask:
    """Application factory initializing directories, SQLite, HTML routes, and JSON APIs."""
    Config.ensure_directories()
    init_db()

    app = Flask(__name__)
    app.config["SECRET_KEY"] = Config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = Config.MAX_CONTENT_LENGTH

    @app.after_request
    def add_cors_headers(response):
        origin = request.headers.get("Origin")

        allowed_origins = {
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        }

        frontend_url = os.getenv("FRONTEND_URL", "").rstrip("/")

        if frontend_url:
            allowed_origins.add(frontend_url)

        if origin in allowed_origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
            response.headers["Vary"] = "Origin"

        return response

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_error):
        if request.path.startswith("/api/"):
            return jsonify({"detail": "File exceeds the 10 MB maximum upload size."}), 413
        predictor = get_predictor()
        return (
            render_template(
                "index.html",
                model_status=predictor.get_status(),
                stats=get_dashboard_stats(),
                error_message="Uploaded file exceeds the 10 MB size limit.",
            ),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(_error):
        if request.path.startswith("/api/"):
            return jsonify({"detail": "Resource not found."}), 404
        return render_template("base.html", error_page="The requested page or inspection was not found."), 404

    @app.errorhandler(500)
    def handle_internal_error(_error):
        if request.path.startswith("/api/"):
            return jsonify({"detail": "An unexpected internal server error occurred."}), 500
        return render_template("base.html", error_page="An unexpected server error occurred."), 500

    # ------------------------------------------------------------------
    # Classic Flask HTML Pages
    # ------------------------------------------------------------------
    @app.route("/", methods=["GET"])
    def home():
        predictor = get_predictor()
        stats = get_dashboard_stats()
        return render_template("index.html", model_status=predictor.get_status(), stats=stats)

    @app.route("/dashboard", methods=["GET"])
    def dashboard():
        predictor = get_predictor()
        stats = get_dashboard_stats()
        return render_template("dashboard.html", model_status=predictor.get_status(), stats=stats)

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        if request.method == "GET":
            predictor = get_predictor()
            return render_template(
                "index.html",
                model_status=predictor.get_status(),
                stats=get_dashboard_stats(),
            )

        max_len = app.config.get("MAX_CONTENT_LENGTH")
        if max_len and request.content_length and request.content_length > max_len:
            raise RequestEntityTooLarge()

        predictor = get_predictor()
        if not predictor.model_loaded:
            predictor.load_models()
        model_status = predictor.get_status()

        if not predictor.model_loaded:
            return (
                render_template(
                    "index.html",
                    model_status=model_status,
                    stats=get_dashboard_stats(),
                    error_message=model_status["message"],
                ),
                503,
            )

        uploaded_file = request.files.get("image") or request.files.get("file")
        try:
            saved = _validate_and_store_upload(uploaded_file)
        except ValueError as exc:
            return (
                render_template(
                    "index.html",
                    model_status=model_status,
                    stats=get_dashboard_stats(),
                    error_message=str(exc),
                ),
                400,
            )

        try:
            prediction = predictor.predict(
                image_path=saved["stored_path"],
                gradcam_output_path=saved["gradcam_path"],
            )
        except ModelNotTrainedError as exc:
            saved["stored_path"].unlink(missing_ok=True)
            return (
                render_template(
                    "index.html",
                    model_status=predictor.get_status(),
                    stats=get_dashboard_stats(),
                    error_message=str(exc),
                ),
                503,
            )
        except Exception:
            saved["stored_path"].unlink(missing_ok=True)
            saved["gradcam_path"].unlink(missing_ok=True)
            return (
                render_template(
                    "index.html",
                    model_status=model_status,
                    stats=get_dashboard_stats(),
                    error_message="Failed to analyze the uploaded image. Please try a valid JPG or PNG image.",
                ),
                500,
            )

        record = save_inspection(
            {
                "inspection_id": saved["inspection_id"],
                "image_filename": saved["original_filename"],
                "stored_image_path": str(saved["stored_path"]),
                "gradcam_image_path": prediction.get("gradcam_image_path"),
                "produce_category": prediction["produce_category"],
                "produce_confidence": prediction["produce_confidence"],
                "freshness_status": prediction["freshness_status"],
                "confidence_score": prediction["confidence_score"],
                "fresh_probability": prediction["fresh_probability"],
                "rotten_probability": prediction["rotten_probability"],
                "device_used": prediction["device_used"],
            }
        )

        return render_template(
            "results.html",
            inspection=record,
            prediction=prediction,
            model_status=model_status,
        )

    @app.route("/results/<inspection_id>", methods=["GET"])
    def view_result(inspection_id: str):
        record = get_inspection_by_id(inspection_id)
        if not record:
            abort(404)
        predictor = get_predictor()
        return render_template(
            "results.html",
            inspection=record,
            prediction=None,
            model_status=predictor.get_status(),
        )

    @app.route("/history", methods=["GET"])
    def history():
        status_filter = request.args.get("status", "All")
        search_query = request.args.get("q", "").strip()
        if status_filter not in ("All", "Fresh", "Rotten"):
            status_filter = "All"

        records = get_all_inspections(
            status_filter=None if status_filter == "All" else status_filter,
            search_query=search_query or None,
        )
        return render_template(
            "history.html",
            inspections=records,
            status_filter=status_filter,
            search_query=search_query,
        )

    @app.route("/download/pdf/<inspection_id>", methods=["GET"])
    def download_pdf(inspection_id: str):
        record = get_inspection_by_id(inspection_id)
        if not record:
            abort(404)
        pdf_path = generate_pdf_report(record)
        return send_file(
            str(pdf_path),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=pdf_path.name,
        )

    @app.route("/download/csv", methods=["GET"])
    def download_csv():
        status_filter = request.args.get("status", "All")
        search_query = request.args.get("q", "").strip()
        records = get_all_inspections(
            status_filter=None if status_filter == "All" else status_filter,
            search_query=search_query or None,
        )
        csv_path = generate_csv_report(records)
        return send_file(
            str(csv_path),
            mimetype="text/csv",
            as_attachment=True,
            download_name=csv_path.name,
        )

    # Alias /uploads/<filename> to static/uploads for React frontend compatibility
    @app.route("/uploads/<path:filename>", methods=["GET"])
    def serve_upload(filename: str):
        return send_from_directory(str(Config.UPLOAD_FOLDER), filename)

    # ------------------------------------------------------------------
    # JSON REST API Routes (for React Frontend)
    # ------------------------------------------------------------------
    @app.route("/api/health", methods=["GET"])
    def api_health():
        predictor = get_predictor()
        return jsonify(
            {
                "status": "ok",
                "service": "FreshVision AI",
                "model_loaded": bool(predictor.model_loaded),
                "device": str(predictor.device) if predictor.device is not None else "cpu",
            }
        )

    @app.route("/api/model/status", methods=["GET"])
    def api_model_status():
        return jsonify(get_predictor().get_status())

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        max_len = app.config.get("MAX_CONTENT_LENGTH")
        if max_len and request.content_length and request.content_length > max_len:
            raise RequestEntityTooLarge()

        predictor = get_predictor()
        if not predictor.model_loaded:
            predictor.load_models()
        status_info = predictor.get_status()
        if not predictor.model_loaded:
            return (
                jsonify(
                    {
                        "detail": {
                            "code": "MODEL_WEIGHTS_MISSING",
                            "message": status_info["message"],
                            "setup_hint": "Prepare dataset and run: python models/train.py",
                        }
                    }
                ),
                503,
            )

        uploaded_file = request.files.get("file") or request.files.get("image")
        try:
            saved = _validate_and_store_upload(uploaded_file)
        except ValueError as exc:
            return jsonify({"detail": str(exc)}), 400

        try:
            prediction = predictor.predict(
                image_path=saved["stored_path"],
                gradcam_output_path=saved["gradcam_path"],
            )
        except ModelNotTrainedError as exc:
            saved["stored_path"].unlink(missing_ok=True)
            return jsonify({"detail": {"code": "MODEL_WEIGHTS_MISSING", "message": str(exc)}}), 503
        except Exception:
            saved["stored_path"].unlink(missing_ok=True)
            saved["gradcam_path"].unlink(missing_ok=True)
            return jsonify({"detail": "Failed to analyze uploaded image."}), 500

        record = save_inspection(
            {
                "inspection_id": saved["inspection_id"],
                "image_filename": saved["original_filename"],
                "stored_image_path": str(saved["stored_path"]),
                "gradcam_image_path": prediction.get("gradcam_image_path"),
                "produce_category": prediction["produce_category"],
                "produce_confidence": prediction["produce_confidence"],
                "freshness_status": prediction["freshness_status"],
                "confidence_score": prediction["confidence_score"],
                "fresh_probability": prediction["fresh_probability"],
                "rotten_probability": prediction["rotten_probability"],
                "device_used": prediction["device_used"],
            }
        )

        return jsonify(
            {
                **record,
                "top_produce_predictions": prediction["top_produce_predictions"],
                "gradcam_meta": prediction["gradcam_meta"],
            }
        )

    @app.route("/api/gradcam", methods=["POST"])
    def api_gradcam():
        target_head = request.form.get("target_head", "freshness")
        if target_head not in ("freshness", "produce"):
            return jsonify({"detail": "target_head must be 'freshness' or 'produce'."}), 400

        predictor = get_predictor()
        if not predictor.model_loaded:
            predictor.load_models()
        if not predictor.model_loaded:
            return (
                jsonify(
                    {
                        "detail": {
                            "code": "MODEL_WEIGHTS_MISSING",
                            "message": predictor.get_status()["message"],
                        }
                    }
                ),
                503,
            )

        inspection_id = request.form.get("inspection_id")
        if inspection_id:
            record = get_inspection_by_id(inspection_id)
            if not record:
                return jsonify({"detail": "Inspection not found."}), 404
            src_path = _safe_resolve_in_uploads(record.get("stored_image_path"))
            if not src_path or not src_path.is_file():
                return jsonify({"detail": "Original inspection image file is missing."}), 404

            gcam_name = f"gradcam_{uuid.uuid4().hex[:10]}.png"
            gcam_path = Config.UPLOAD_FOLDER / gcam_name
            meta = predictor.generate_gradcam(src_path, gcam_path, target_head=target_head)
            updated = update_inspection_gradcam(inspection_id, str(gcam_path))
            return jsonify(
                {
                    "inspection_id": inspection_id,
                    "image_url": updated["image_url"] if updated else record["image_url"],
                    "gradcam_url": f"/static/uploads/{gcam_name}",
                    "meta": meta,
                }
            )

        uploaded_file = request.files.get("file") or request.files.get("image")
        if not uploaded_file:
            return jsonify({"detail": "Provide either an image 'file' or 'inspection_id'."}), 400

        try:
            saved = _validate_and_store_upload(uploaded_file)
        except ValueError as exc:
            return jsonify({"detail": str(exc)}), 400

        meta = predictor.generate_gradcam(
            saved["stored_path"], saved["gradcam_path"], target_head=target_head
        )
        return jsonify(
            {
                "image_url": f"/static/uploads/{saved['stored_path'].name}",
                "gradcam_url": f"/static/uploads/{saved['gradcam_path'].name}",
                "meta": meta,
            }
        )

    @app.route("/api/history", methods=["GET"])
    def api_history():
        status_filter = request.args.get("status", "All")
        if status_filter not in ("All", "Fresh", "Rotten"):
            return jsonify({"detail": "Invalid status filter. Allowed: All, Fresh, Rotten."}), 400
        search_query = request.args.get("search", "").strip()
        try:
            limit = max(1, min(500, int(request.args.get("limit", 100))))
            offset = max(0, int(request.args.get("offset", 0)))
        except ValueError:
            return jsonify({"detail": "Invalid pagination parameter."}), 400

        normalized = None if status_filter == "All" else status_filter
        items = get_all_inspections(
            status_filter=normalized,
            search_query=search_query or None,
            limit=limit,
            offset=offset,
        )
        total = count_inspections(status_filter=normalized, search_query=search_query or None)
        return jsonify({"items": items, "total": total, "limit": limit, "offset": offset})

    @app.route("/api/history/<inspection_id>", methods=["GET", "DELETE"])
    def api_history_detail(inspection_id: str):
        if request.method == "GET":
            record = get_inspection_by_id(inspection_id)
            if not record:
                return jsonify({"detail": f"Inspection '{inspection_id}' was not found."}), 404
            return jsonify(record)

        deleted = delete_inspection(inspection_id)
        if not deleted:
            return jsonify({"detail": f"Inspection '{inspection_id}' was not found."}), 404

        for key in ("stored_image_path", "gradcam_image_path"):
            safe_path = _safe_resolve_in_uploads(deleted.get(key))
            if safe_path and safe_path.is_file():
                safe_path.unlink(missing_ok=True)
        return jsonify({"deleted": True, "id": inspection_id})

    @app.route("/api/analytics", methods=["GET"])
    def api_analytics():
        return jsonify(get_dashboard_stats())

    @app.route("/api/reports/pdf/<inspection_id>", methods=["GET"])
    def api_report_pdf(inspection_id: str):
        record = get_inspection_by_id(inspection_id)
        if not record:
            return jsonify({"detail": f"Inspection '{inspection_id}' was not found."}), 404
        pdf_path = generate_pdf_report(record)
        return send_file(
            str(pdf_path),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=pdf_path.name,
        )

    @app.route("/api/reports/csv", methods=["GET"])
    def api_report_csv():
        status_filter = request.args.get("status", "All")
        if status_filter not in ("All", "Fresh", "Rotten"):
            return jsonify({"detail": "Invalid status filter."}), 400
        search_query = request.args.get("search", "").strip()
        records = get_all_inspections(
            status_filter=None if status_filter == "All" else status_filter,
            search_query=search_query or None,
            limit=5000,
        )
        csv_path = generate_csv_report(records)
        return send_file(
            str(csv_path),
            mimetype="text/csv",
            as_attachment=True,
            download_name=csv_path.name,
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
