"""Flask blueprint: AI Model Trainer + Model Manager."""

from __future__ import annotations

import os
import traceback

from flask import (
    Blueprint,
    current_app,
    jsonify,
    render_template,
    request,
    send_file,
)

from trainer.model_manager import (
    artifact_path,
    build_zip_package,
    delete_model,
    get_model,
    list_models,
    rename_model,
)
from trainer.inference import load_model_bundle, predict_with_model
from trainer.pipeline import run_comparison, run_lstm_training, start_thread
from trainer.preprocessing import dataset_overview, detect_columns, load_dataset
from trainer.utils import UPLOADS_DIR, create_job, ensure_dirs, get_job, now_stamp

trainer_bp = Blueprint("trainer", __name__)


def _page_context(active_page: str, **extra):
    # Prefer app helper if available
    fn = current_app.view_functions.get("home")
    # Use shared context builder injected on app
    builder = current_app.config.get("PAGE_CONTEXT_BUILDER")
    if builder:
        return builder(active_page, **extra)
    ctx = {"active_page": active_page, "activities": [], "max_length": 14, "stats": {}, "report": {"rows": [], "summary": {}}}
    ctx.update(extra)
    return ctx


@trainer_bp.route("/train-model")
def train_model_page():
    return render_template("train_model.html", **_page_context("train"))


@trainer_bp.route("/model-manager")
def model_manager_page():
    return render_template(
        "model_manager.html",
        **_page_context("models", models=list_models()),
    )


@trainer_bp.route("/predict-model/<model_id>")
def predict_model_page(model_id):
    """Dedicated prediction sandbox for one trained model (not the original /predict page)."""
    try:
        model, encoder, max_len, meta = load_model_bundle(model_id)
        metrics = meta.get("metrics") or {}
        return render_template(
            "predict_model.html",
            **_page_context(
                "models",
                model_meta=meta,
                model_id=model_id,
                activities=list(encoder.classes_),
                max_length=int(max_len),
                metrics={
                    "accuracy": metrics.get("accuracy", meta.get("accuracy")),
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"),
                    "f1": metrics.get("f1"),
                },
            ),
        )
    except Exception as e:
        return render_template(
            "predict_model.html",
            **_page_context(
                "models",
                model_error=str(e),
                model_id=model_id,
                model_meta={},
                activities=[],
                max_length=14,
                metrics={},
            ),
        ), 404


# ---------- Upload / inspect ----------
@trainer_bp.route("/api/trainer/upload", methods=["POST"])
def api_upload():
    try:
        ensure_dirs()
        if "file" not in request.files:
            return jsonify({"success": False, "error": "No file uploaded."}), 400
        f = request.files["file"]
        if not f.filename:
            return jsonify({"success": False, "error": "Empty filename."}), 400
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in (".csv", ".xlsx", ".xls"):
            return jsonify({"success": False, "error": "Only CSV and XLSX files are supported."}), 400

        save_name = f"{now_stamp()}_{os.path.basename(f.filename)}"
        path = os.path.join(UPLOADS_DIR, save_name)
        f.save(path)

        df = load_dataset(path)
        detected = detect_columns(list(df.columns))
        overview = dataset_overview(df, f.filename, detected)
        overview["upload_path"] = path
        return jsonify({"success": True, "overview": overview})
    except Exception as e:
        # Friendly message for Werkzeug/Flask size limits
        name = e.__class__.__name__
        msg = str(e)
        if "413" in msg or "too large" in msg.lower() or name == "RequestEntityTooLarge":
            return jsonify({
                "success": False,
                "error": "File is too large. Please upload a CSV/XLSX under 200 MB.",
            }), 413
        traceback.print_exc()
        return jsonify({"success": False, "error": msg}), 400


# ---------- Train LSTM ----------
@trainer_bp.route("/api/trainer/train", methods=["POST"])
def api_train():
    try:
        data = request.get_json(silent=True) or {}
        upload_path = data.get("upload_path")
        mapping = data.get("columns") or {}
        settings = data.get("settings") or {}
        dataset_name = data.get("dataset_name") or "Uploaded Dataset"

        if not upload_path or not os.path.exists(upload_path):
            return jsonify({"success": False, "error": "Uploaded dataset not found. Please upload again."}), 400
        if not mapping.get("case_id") or not mapping.get("activity"):
            return jsonify({"success": False, "error": "Case ID and Activity columns are required."}), 400

        df = load_dataset(upload_path)
        for key in ("case_id", "activity", "timestamp"):
            col = mapping.get(key)
            if col and col not in df.columns:
                return jsonify({"success": False, "error": f"Column '{col}' not found in dataset."}), 400

        job_id = create_job()
        start_thread(run_lstm_training, job_id, df, mapping, settings, dataset_name)
        return jsonify({"success": True, "job_id": job_id})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@trainer_bp.route("/api/trainer/status/<job_id>")
def api_status(job_id):
    job = get_job(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404
    return jsonify({"success": True, "job": job})


@trainer_bp.route("/api/trainer/compare", methods=["POST"])
def api_compare():
    try:
        data = request.get_json(silent=True) or {}
        job_id = data.get("job_id")
        if not job_id or not get_job(job_id):
            return jsonify({"success": False, "error": "Invalid job. Train LSTM first."}), 400
        start_thread(run_comparison, job_id)
        return jsonify({"success": True, "job_id": job_id})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ---------- Model manager APIs ----------
@trainer_bp.route("/api/models", methods=["GET"])
def api_list_models():
    return jsonify({"success": True, "models": list_models()})


@trainer_bp.route("/api/models/<model_id>/predict", methods=["POST"])
def api_predict_model(model_id):
    """Run inference using ONLY the selected trained model."""
    try:
        data = request.get_json(silent=True) or {}
        activities = data.get("activities") or []
        if not isinstance(activities, list):
            return jsonify({"success": False, "error": "'activities' must be a list."}), 400
        activities = [str(a).strip() for a in activities if str(a).strip()]
        result = predict_with_model(model_id, activities)
        return jsonify({"success": True, **result})
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@trainer_bp.route("/api/models/rename", methods=["POST"])
def api_rename():
    try:
        data = request.get_json(silent=True) or {}
        item = rename_model(data.get("model_id"), data.get("name", ""))
        return jsonify({"success": True, "model": item})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@trainer_bp.route("/api/models/delete", methods=["POST"])
def api_delete():
    try:
        data = request.get_json(silent=True) or {}
        delete_model(data.get("model_id"))
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@trainer_bp.route("/api/models/<model_id>/download/<kind>")
def api_download_artifact(model_id, kind):
    try:
        if kind == "zip":
            ensure_dirs()
            zip_path = os.path.join(UPLOADS_DIR, f"{model_id}_package.zip")
            build_zip_package(model_id, zip_path)
            return send_file(zip_path, as_attachment=True, download_name=f"{model_id}_package.zip")
        path = artifact_path(model_id, kind)
        return send_file(path, as_attachment=True, download_name=os.path.basename(path))
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 404


@trainer_bp.route("/api/models/<model_id>/plot/<name>")
def api_plot(model_id, name):
    try:
        path = artifact_path(model_id, name)
        return send_file(path)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 404
