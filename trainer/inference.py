"""Per-model inference helpers (isolated from the original project predictor)."""

from __future__ import annotations

import os
import pickle
import time
from functools import lru_cache
from typing import Any

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from trainer.model_manager import get_model
from trainer.utils import BASE_DIR


def resolve_model_artifacts(model_id: str) -> dict[str, str]:
    item = get_model(model_id)
    if not item:
        raise ValueError("Model not found.")

    if item.get("is_original") or model_id == "original_lstm":
        paths = {
            "model": os.path.join(BASE_DIR, "lstm_model.keras"),
            "encoder": os.path.join(BASE_DIR, "encoder.pkl"),
            "max_length": os.path.join(BASE_DIR, "max_length.pkl"),
        }
    else:
        root = item.get("path") or ""
        paths = {
            "model": os.path.join(root, "model.keras"),
            "encoder": os.path.join(root, "encoder.pkl"),
            "max_length": os.path.join(root, "max_length.pkl"),
        }

    for key, path in paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {key} artifact for model '{model_id}'.")
    return {**paths, "meta": item}


@lru_cache(maxsize=8)
def _load_bundle(model_id: str, model_path: str, enc_path: str, ml_path: str):
    """Cache loaded keras/encoder by absolute paths."""
    model = load_model(model_path)
    with open(enc_path, "rb") as f:
        encoder = pickle.load(f)
    with open(ml_path, "rb") as f:
        max_length = int(pickle.load(f))
    return model, encoder, max_length


def load_model_bundle(model_id: str):
    paths = resolve_model_artifacts(model_id)
    bundle = _load_bundle(model_id, paths["model"], paths["encoder"], paths["max_length"])
    return bundle[0], bundle[1], bundle[2], paths["meta"]


def clear_model_cache(model_id: str | None = None) -> None:
    _load_bundle.cache_clear()


def predict_with_model(model_id: str, activities: list[str]) -> dict[str, Any]:
    if not activities:
        raise ValueError("Select at least one previous activity.")

    model, encoder, max_length, meta = load_model_bundle(model_id)
    classes = list(encoder.classes_)
    invalid = [a for a in activities if a not in classes]
    if invalid:
        raise ValueError(f"Invalid activity name(s): {', '.join(invalid)}")

    if len(activities) > max_length:
        raise ValueError(f"Sequence too long. Max length is {max_length}.")

    encoded = encoder.transform(activities).tolist()
    padded = pad_sequences(
        [encoded],
        maxlen=max_length,
        padding="pre",
        truncating="pre",
        dtype="int32",
    )

    t0 = time.perf_counter()
    probs = model.predict(padded, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    order = np.argsort(probs)[::-1]
    top5 = []
    for idx in order[:5]:
        top5.append({
            "activity": str(encoder.inverse_transform([int(idx)])[0]),
            "probability": round(float(probs[idx]) * 100.0, 2),
        })

    best = top5[0]
    distribution = [
        {
            "activity": str(name),
            "probability": round(float(probs[i]) * 100.0, 2),
        }
        for i, name in enumerate(classes)
    ]
    distribution.sort(key=lambda x: x["probability"], reverse=True)

    return {
        "prediction": best["activity"],
        "confidence": best["probability"],
        "prediction_time_ms": round(elapsed_ms, 2),
        "top5": top5,
        "distribution": distribution,
        "input_sequence": activities,
        "model": {
            "id": meta.get("id"),
            "name": meta.get("name"),
            "model_type": meta.get("model_type"),
            "dataset": meta.get("dataset"),
            "accuracy": meta.get("accuracy"),
            "created_at": meta.get("created_at"),
            "metrics": meta.get("metrics") or {},
        },
        "max_length": max_length,
        "activities": classes,
    }
