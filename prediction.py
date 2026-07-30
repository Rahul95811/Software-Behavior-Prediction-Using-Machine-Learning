"""
Original Help Desk prediction pipeline (project LSTM only).

IMPORTANT
---------
This module is separate from the AI Model Trainer (`trainer/`).
It loads ONLY the root artifacts:
  - lstm_model.keras
  - encoder.pkl
  - max_length.pkl

Bug fixed
---------
LabelEncoder uses 0 for \"Assign seriousness\", while pad_sequences also uses 0
for padding. That made padded prefixes collide, e.g.:

  [Assign seriousness, Take in charge ticket]  ->  [0, 11]  ->  [0..0, 11]
  [Take in charge ticket]                      ->  [11]     ->  [0..0, 11]

Identical tensors => identical predictions.

Inference fix (does not modify saved files / training code):
  1. Shift encoded ids by +1 so real activities are 1..N
  2. Keep pad value = 0
  3. Rebuild Embedding(N+1, mask_zero=True) and copy original weights into rows 1..N
"""

from __future__ import annotations

import logging
import os
import pickle
from typing import Any

import numpy as np
from tensorflow.keras.layers import Dense, Embedding, LSTM
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

logger = logging.getLogger("helpdesk.predict")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[PREDICT] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "lstm_model.keras")
ENCODER_PATH = os.path.join(BASE_DIR, "encoder.pkl")
MAX_LENGTH_PATH = os.path.join(BASE_DIR, "max_length.pkl")

# Module state for the ORIGINAL project predictor
_raw_model = None
_infer_model = None
_encoder = None
_max_length = None
_activity_classes: list[str] = []


def get_activity_classes() -> list[str]:
    return list(_activity_classes)


def get_max_length() -> int:
    return int(_max_length) if _max_length is not None else 14


def get_encoder():
    return _encoder


def get_model():
    """Return the inference model used by /api/predict."""
    return _infer_model


def _build_masked_inference_model(raw_model, n_classes: int, max_length: int):
    """
    Create an inference-only network that reserves index 0 for PAD.

    Original embedding rows [0..n_classes-1] are copied to [1..n_classes].
    LSTM + Dense weights are reused unchanged. Output indices still match
    the original LabelEncoder (0..n_classes-1).
    """
    emb_layer = raw_model.get_layer("embedding")
    lstm_layer = raw_model.get_layer("lstm")
    dense_layer = raw_model.get_layer("dense")

    emb_w = emb_layer.get_weights()[0]
    if emb_w.shape[0] != n_classes:
        raise ValueError(
            f"Embedding vocab ({emb_w.shape[0]}) != encoder classes ({n_classes})."
        )

    infer = Sequential(
        [
            Embedding(
                input_dim=n_classes + 1,
                output_dim=emb_w.shape[1],
                mask_zero=True,
                name="embedding_infer",
            ),
            LSTM(lstm_layer.units, name="lstm_infer"),
            Dense(n_classes, activation="softmax", name="dense_infer"),
        ],
        name="helpdesk_infer",
    )
    infer.build(input_shape=(None, max_length))

    new_emb = np.zeros((n_classes + 1, emb_w.shape[1]), dtype=np.float32)
    new_emb[1:] = emb_w  # shift original class rows up by 1; row 0 = pad
    infer.get_layer("embedding_infer").set_weights([new_emb])
    infer.get_layer("lstm_infer").set_weights(lstm_layer.get_weights())
    infer.get_layer("dense_infer").set_weights(dense_layer.get_weights())
    return infer


def load_project_predictor() -> None:
    """Load root project artifacts and build the corrected inference model."""
    global _raw_model, _infer_model, _encoder, _max_length, _activity_classes

    for path, label in (
        (MODEL_PATH, "lstm_model.keras"),
        (ENCODER_PATH, "encoder.pkl"),
        (MAX_LENGTH_PATH, "max_length.pkl"),
    ):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing required artifact: {label} ({path})")

    logger.info("Loading model: %s", MODEL_PATH)
    _raw_model = load_model(MODEL_PATH)

    logger.info("Loading encoder: %s", ENCODER_PATH)
    with open(ENCODER_PATH, "rb") as f:
        _encoder = pickle.load(f)

    logger.info("Loading max_length: %s", MAX_LENGTH_PATH)
    with open(MAX_LENGTH_PATH, "rb") as f:
        _max_length = int(pickle.load(f))

    _activity_classes = list(_encoder.classes_)
    n_classes = len(_activity_classes)

    _infer_model = _build_masked_inference_model(_raw_model, n_classes, _max_length)

    logger.info(
        "Predictor ready | classes=%d | max_length=%d | model=%s | encoder=%s",
        n_classes,
        _max_length,
        MODEL_PATH,
        ENCODER_PATH,
    )


def encode_sequence(activities: list[str]) -> list[int]:
    """
    Encode activity names with the saved LabelEncoder, then shift by +1
    so 0 remains reserved for PAD.
    """
    if _encoder is None:
        raise RuntimeError("Predictor not loaded.")

    # Exact order preserved — never sort/reverse/shuffle
    raw_ids = [int(x) for x in _encoder.transform(activities)]
    shifted = [i + 1 for i in raw_ids]
    return shifted


def pad_sequence(shifted_ids: list[int]) -> np.ndarray:
    """Pad/truncate using max_length.pkl only (pre-padding, pad value 0)."""
    if _max_length is None:
        raise RuntimeError("Predictor not loaded.")

    seq = list(shifted_ids)
    if len(seq) > _max_length:
        seq = seq[-_max_length:]

    padded = pad_sequences(
        [seq],
        maxlen=int(_max_length),
        padding="pre",
        truncating="pre",
        value=0,
        dtype="int32",
    )
    return padded


def predict_next_activity(activities: list[str]) -> dict[str, Any]:
    """
    Run next-activity prediction for the original Help Desk LSTM.

    Returns prediction, confidence, and debug fields.
    """
    if _infer_model is None or _encoder is None or _max_length is None:
        raise RuntimeError("Project predictor is not loaded.")

    if not activities:
        raise ValueError("At least one previous activity is required.")

    # Validate against encoder vocabulary — never silently replace
    invalid = [a for a in activities if a not in _activity_classes]
    if invalid:
        raise ValueError(
            f"Invalid activity name(s): {', '.join(invalid)}. "
            f"Choose from the trained encoder vocabulary."
        )

    # Preserve user order exactly
    selected = [str(a) for a in activities]

    if len(selected) > int(_max_length):
        raise ValueError(
            f"Sequence too long. Maximum length is {_max_length}. "
            f"You provided {len(selected)}."
        )

    # Raw encoder ids (for debug) and shifted ids (for model input)
    raw_ids = [int(x) for x in _encoder.transform(selected)]
    shifted_ids = [i + 1 for i in raw_ids]
    padded = pad_sequence(shifted_ids)

    probs = _infer_model.predict(padded, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx]) * 100.0
    prediction = str(_encoder.inverse_transform([pred_idx])[0])

    top_idx = np.argsort(probs)[::-1][:5]
    top5 = [
        {
            "index": int(i),
            "activity": str(_encoder.inverse_transform([int(i)])[0]),
            "probability": round(float(probs[i]) * 100.0, 2),
        }
        for i in top_idx
    ]

    # Temporary debug logging (investigation requirement)
    logger.info("----- prediction debug -----")
    logger.info("model_path   = %s", MODEL_PATH)
    logger.info("encoder_path = %s", ENCODER_PATH)
    logger.info("max_length   = %s", _max_length)
    logger.info("selected     = %s", selected)
    logger.info("encoded_raw  = %s", raw_ids)
    logger.info("encoded_+1   = %s", shifted_ids)
    logger.info("padded       = %s", padded[0].tolist())
    logger.info("prob_sum     = %.6f", float(np.sum(probs)))
    logger.info("top5_idx     = %s", [t["index"] for t in top5])
    logger.info("top5_act     = %s", [t["activity"] for t in top5])
    logger.info("top5_prob    = %s", [t["probability"] for t in top5])
    logger.info("final        = %s (%.2f%%)", prediction, confidence)

    return {
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "top5": top5,
        "debug": {
            "selected": selected,
            "encoded_raw": raw_ids,
            "encoded_shifted": shifted_ids,
            "padded": padded[0].tolist(),
            "prob_sum": round(float(np.sum(probs)), 6),
            "model_path": MODEL_PATH,
            "encoder_path": ENCODER_PATH,
            "max_length": int(_max_length),
        },
    }
