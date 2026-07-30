"""Neural sequence model builders and training helpers."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import Callback, EarlyStopping
from tensorflow.keras.layers import (
    LSTM,
    Bidirectional,
    Dense,
    Dropout,
    Embedding,
    SimpleRNN,
    GRU,
)
from tensorflow.keras.optimizers import Adam


class ProgressCallback(Callback):
    """Push epoch metrics to an external progress callback."""

    def __init__(self, epochs: int, on_progress: Callable[[dict], None] | None = None):
        super().__init__()
        self.epochs = max(1, epochs)
        self.on_progress = on_progress
        self.epoch_times: list[float] = []
        self._t0 = None

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        elapsed = time.time() - (self._t0 or time.time())
        self.epoch_times.append(elapsed)
        avg = sum(self.epoch_times) / len(self.epoch_times)
        remaining = avg * (self.epochs - epoch - 1)
        payload = {
            "epoch": epoch + 1,
            "epochs": self.epochs,
            "accuracy": float(logs.get("accuracy", 0.0)),
            "loss": float(logs.get("loss", 0.0)),
            "val_accuracy": float(logs.get("val_accuracy", 0.0)),
            "val_loss": float(logs.get("val_loss", 0.0)),
            "eta_seconds": remaining,
            "progress": int(((epoch + 1) / self.epochs) * 100),
        }
        if self.on_progress:
            self.on_progress(payload)


def build_sequence_model(
    model_type: str,
    n_classes: int,
    max_length: int,
    embedding_size: int = 64,
    units: int = 64,
    dropout: float = 0.2,
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    model_type = (model_type or "LSTM").upper().replace("-", "")
    vocab = n_classes + 2  # pad + safety margin

    layers = [
        Embedding(input_dim=vocab, output_dim=embedding_size, input_length=max_length),
    ]

    if model_type in ("LSTM",):
        layers.append(LSTM(units, return_sequences=False))
    elif model_type in ("GRU",):
        layers.append(GRU(units, return_sequences=False))
    elif model_type in ("SIMPLERNN", "RNN"):
        layers.append(SimpleRNN(units, return_sequences=False))
    elif model_type in ("BILSTM", "BIDIRECTIONALLSTM"):
        layers.append(Bidirectional(LSTM(units, return_sequences=False)))
    else:
        layers.append(LSTM(units, return_sequences=False))

    layers.extend([
        Dropout(float(dropout)),
        Dense(n_classes, activation="softmax"),
    ])

    model = Sequential(layers)
    model.compile(
        optimizer=Adam(learning_rate=float(learning_rate)),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    # Build weights
    model.build(input_shape=(None, max_length))
    return model


def train_model(
    model: tf.keras.Model,
    X_train,
    y_train_cat,
    X_test,
    y_test_cat,
    epochs: int = 10,
    batch_size: int = 64,
    on_progress: Callable[[dict], None] | None = None,
) -> dict[str, Any]:
    cb = ProgressCallback(epochs=epochs, on_progress=on_progress)
    early = EarlyStopping(
        monitor="val_accuracy",
        patience=max(3, epochs // 3),
        restore_best_weights=True,
        verbose=0,
    )
    t0 = time.time()
    history = model.fit(
        X_train,
        y_train_cat,
        validation_data=(X_test, y_test_cat),
        epochs=int(epochs),
        batch_size=int(batch_size),
        verbose=0,
        callbacks=[cb, early],
    )
    train_time = time.time() - t0
    return {
        "history": history.history,
        "train_time": train_time,
        "params": int(model.count_params()),
    }
