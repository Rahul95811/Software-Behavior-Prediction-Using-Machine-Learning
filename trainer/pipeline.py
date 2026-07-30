"""Background training / comparison pipeline."""

from __future__ import annotations

import os
import threading
import traceback
from typing import Any

import numpy as np

from trainer.evaluation import (
    evaluate_model,
    recommend_model,
    save_training_plots,
    write_json,
    write_text_report,
)
from trainer.model_manager import create_run_dir, register_model, save_run_artifacts
from trainer.preprocessing import preprocess_event_log
from trainer.training import build_sequence_model, train_model
from trainer.utils import format_duration, update_job


# In-memory cache of last prepared data for comparison reuse
_SESSION: dict[str, Any] = {}
_SESSION_LOCK = threading.Lock()


def set_session(job_id: str, payload: dict) -> None:
    with _SESSION_LOCK:
        _SESSION[job_id] = payload


def get_session(job_id: str) -> dict | None:
    with _SESSION_LOCK:
        return _SESSION.get(job_id)


def run_lstm_training(job_id: str, df, mapping: dict, settings: dict, dataset_name: str) -> None:
    try:
        update_job(job_id, status="running", stage="preprocessing", progress=5, message="Preprocessing dataset…", log="Started preprocessing")

        def prep_cb(msg, pct):
            update_job(
                job_id,
                stage="preprocessing",
                progress=min(25, int(pct * 0.25)),
                message=msg,
                log=msg,
                preprocess_step=msg,
                preprocess_pct=pct,
            )

        data = preprocess_event_log(
            df,
            case_col=mapping["case_id"],
            activity_col=mapping["activity"],
            timestamp_col=mapping.get("timestamp"),
            max_length=int(settings.get("max_length") or 0) or None,
            random_seed=int(settings.get("random_seed", 42)),
            progress_cb=prep_cb,
        )

        update_job(job_id, stage="building", progress=28, message="Building LSTM model…", log="Building LSTM architecture")
        model = build_sequence_model(
            "LSTM",
            n_classes=data["n_classes"],
            max_length=data["max_length"],
            embedding_size=int(settings.get("embedding_size", 64)),
            units=int(settings.get("lstm_units", 64)),
            dropout=float(settings.get("dropout", 0.2)),
            learning_rate=float(settings.get("learning_rate", 0.001)),
        )

        def on_prog(p):
            update_job(
                job_id,
                stage="training",
                progress=30 + int(p["progress"] * 0.55),
                message=f"LSTM epoch {p['epoch']}/{p['epochs']}",
                epoch=p["epoch"],
                epochs=p["epochs"],
                accuracy=round(p["accuracy"] * 100, 2),
                loss=round(p["loss"], 4),
                val_accuracy=round(p["val_accuracy"] * 100, 2),
                val_loss=round(p["val_loss"], 4),
                eta=format_duration(p["eta_seconds"]),
                log=(
                    f"Epoch {p['epoch']}/{p['epochs']} — "
                    f"acc={p['accuracy']:.4f} val_acc={p['val_accuracy']:.4f} "
                    f"loss={p['loss']:.4f}"
                ),
            )

        update_job(job_id, stage="training", progress=30, message="Training LSTM…", log="LSTM training started")
        train_out = train_model(
            model,
            data["X_train"],
            data["y_train_cat"],
            data["X_test"],
            data["y_test_cat"],
            epochs=int(settings.get("epochs", 10)),
            batch_size=int(settings.get("batch_size", 64)),
            on_progress=on_prog,
        )

        update_job(job_id, stage="evaluating", progress=88, message="Evaluating LSTM…", log="Evaluating LSTM on hold-out set")
        metrics = evaluate_model(model, data["X_test"], data["y_test"], data["activity_names"])
        history = train_out["history"]
        final_loss = float(history.get("val_loss", [0])[-1]) if history.get("val_loss") else 0.0

        run_dir = create_run_dir("LSTM")
        plots_dir = os.path.join(run_dir, "plots")
        plot_paths = save_training_plots(
            plots_dir,
            history,
            metrics["confusion_matrix"],
            data["activity_names"],
            data["raw_activity_series"],
            data["seq_lengths"],
        )
        write_text_report(os.path.join(run_dir, "classification_report.txt"), metrics["classification_report"])

        metrics_payload = {
            "model_type": "LSTM",
            "accuracy": round(metrics["accuracy"] * 100, 2),
            "precision": round(metrics["precision"] * 100, 2),
            "recall": round(metrics["recall"] * 100, 2),
            "f1": round(metrics["f1"] * 100, 2),
            "val_loss": round(final_loss, 4),
            "train_time": round(train_out["train_time"], 2),
            "train_time_label": format_duration(train_out["train_time"]),
            "prediction_time": round(metrics["prediction_time"], 4),
            "params": train_out["params"],
            "dataset": dataset_name,
            "max_length": data["max_length"],
            "n_classes": data["n_classes"],
            "n_sequences": data["n_sequences"],
        }
        save_run_artifacts(
            run_dir, model, data["encoder"], data["max_length"], metrics_payload, history
        )
        write_json(os.path.join(run_dir, "metrics.json"), metrics_payload)

        model_id = os.path.basename(run_dir)
        entry = {
            "id": model_id,
            "name": f"LSTM — {dataset_name}",
            "model_type": "LSTM",
            "dataset": dataset_name,
            "accuracy": metrics_payload["accuracy"],
            "created_at": model_id.split("_LSTM")[0] if "_LSTM" in model_id else model_id,
            "status": "ready",
            "path": run_dir,
            "is_original": False,
            "metrics": metrics_payload,
        }
        register_model(entry)

        # Keep arrays for optional comparison (may use memory)
        set_session(job_id, {
            "data": {
                "X_train": data["X_train"],
                "X_test": data["X_test"],
                "y_train": data["y_train"],
                "y_test": data["y_test"],
                "y_train_cat": data["y_train_cat"],
                "y_test_cat": data["y_test_cat"],
                "n_classes": data["n_classes"],
                "max_length": data["max_length"],
                "activity_names": data["activity_names"],
                "raw_activity_series": data["raw_activity_series"],
                "seq_lengths": data["seq_lengths"],
                "encoder": data["encoder"],
            },
            "settings": settings,
            "dataset_name": dataset_name,
            "lstm_result": {**metrics_payload, "model_id": model_id, "path": run_dir},
            "comparison": None,
        })

        update_job(
            job_id,
            status="completed",
            stage="done",
            progress=100,
            message="LSTM training completed successfully",
            log="LSTM training finished",
            result={
                "model_id": model_id,
                "metrics": metrics_payload,
                "plots": {k: os.path.relpath(v, run_dir).replace("\\", "/") for k, v in plot_paths.items()},
                "classification_report": metrics["classification_report"],
                "path": run_dir,
            },
            can_compare=True,
        )
    except Exception as e:
        traceback.print_exc()
        update_job(
            job_id,
            status="error",
            stage="error",
            progress=100,
            message=str(e),
            error=str(e),
            log=f"ERROR: {e}",
        )


def run_comparison(job_id: str) -> None:
    try:
        session = get_session(job_id)
        if not session:
            raise ValueError("No LSTM training session found. Train LSTM first.")

        data = session["data"]
        settings = session["settings"]
        dataset_name = session["dataset_name"]
        lstm_result = session["lstm_result"]

        others = ["SimpleRNN", "GRU", "BiLSTM"]
        results = [dict(lstm_result)]
        update_job(job_id, status="comparing", stage="comparison", progress=5, message="Starting fair model comparison…", log="Comparison started (same data/split/hyperparams)")

        for idx, mtype in enumerate(others):
            base = int((idx / len(others)) * 90)
            update_job(
                job_id,
                stage="comparison",
                progress=base + 5,
                message=f"Training {mtype}…",
                log=f"Training comparison model: {mtype}",
                current_compare_model=mtype,
            )

            model = build_sequence_model(
                mtype,
                n_classes=data["n_classes"],
                max_length=data["max_length"],
                embedding_size=int(settings.get("embedding_size", 64)),
                units=int(settings.get("lstm_units", 64)),
                dropout=float(settings.get("dropout", 0.2)),
                learning_rate=float(settings.get("learning_rate", 0.001)),
            )

            def on_prog(p, mt=mtype, b=base):
                update_job(
                    job_id,
                    progress=b + int(p["progress"] * 0.2),
                    message=f"{mt} epoch {p['epoch']}/{p['epochs']}",
                    epoch=p["epoch"],
                    epochs=p["epochs"],
                    accuracy=round(p["accuracy"] * 100, 2),
                    loss=round(p["loss"], 4),
                    log=f"[{mt}] Epoch {p['epoch']}/{p['epochs']} acc={p['accuracy']:.4f}",
                )

            train_out = train_model(
                model,
                data["X_train"],
                data["y_train_cat"],
                data["X_test"],
                data["y_test_cat"],
                epochs=int(settings.get("epochs", 10)),
                batch_size=int(settings.get("batch_size", 64)),
                on_progress=on_prog,
            )
            metrics = evaluate_model(model, data["X_test"], data["y_test"], data["activity_names"])
            final_loss = float(train_out["history"].get("val_loss", [0])[-1]) if train_out["history"].get("val_loss") else 0.0

            run_dir = create_run_dir(mtype)
            save_training_plots(
                os.path.join(run_dir, "plots"),
                train_out["history"],
                metrics["confusion_matrix"],
                data["activity_names"],
                data["raw_activity_series"],
                data["seq_lengths"],
            )
            write_text_report(os.path.join(run_dir, "classification_report.txt"), metrics["classification_report"])
            payload = {
                "model_type": mtype if mtype != "BiLSTM" else "Bi-LSTM",
                "accuracy": round(metrics["accuracy"] * 100, 2),
                "precision": round(metrics["precision"] * 100, 2),
                "recall": round(metrics["recall"] * 100, 2),
                "f1": round(metrics["f1"] * 100, 2),
                "val_loss": round(final_loss, 4),
                "train_time": round(train_out["train_time"], 2),
                "train_time_label": format_duration(train_out["train_time"]),
                "prediction_time": round(metrics["prediction_time"], 4),
                "params": train_out["params"],
                "dataset": dataset_name,
            }
            # normalize display name
            display = {"SimpleRNN": "Simple RNN", "GRU": "GRU", "BiLSTM": "Bi-LSTM"}.get(mtype, mtype)
            payload["model_type"] = display
            save_run_artifacts(run_dir, model, data["encoder"], data["max_length"], payload, train_out["history"])

            model_id = os.path.basename(run_dir)
            register_model({
                "id": model_id,
                "name": f"{display} — {dataset_name}",
                "model_type": display,
                "dataset": dataset_name,
                "accuracy": payload["accuracy"],
                "created_at": model_id,
                "status": "ready",
                "path": run_dir,
                "is_original": False,
                "metrics": payload,
            })
            results.append({**payload, "model_id": model_id, "path": run_dir})

        # Ensure LSTM label
        results[0]["model_type"] = "LSTM"
        recommendation = recommend_model(results)
        session["comparison"] = {"results": results, "recommendation": recommendation}
        set_session(job_id, session)

        update_job(
            job_id,
            status="compared",
            stage="done",
            progress=100,
            message="Comparison completed",
            log="Model comparison finished",
            comparison={"results": results, "recommendation": recommendation},
        )
    except Exception as e:
        traceback.print_exc()
        update_job(
            job_id,
            status="error",
            stage="error",
            message=str(e),
            error=str(e),
            log=f"COMPARISON ERROR: {e}",
        )


def start_thread(target, *args):
    t = threading.Thread(target=target, args=args, daemon=True)
    t.start()
    return t
