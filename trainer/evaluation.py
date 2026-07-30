"""Evaluation metrics and chart generation for trained models."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(model, X_test, y_test, activity_names: list[str]) -> dict[str, Any]:
    t0 = time.time()
    probs = model.predict(X_test, verbose=0)
    pred_time = time.time() - t0
    y_pred = np.argmax(probs, axis=1)

    labels = list(range(len(activity_names)))
    acc = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    report = classification_report(
        y_test, y_pred, labels=labels, target_names=[str(a) for a in activity_names],
        zero_division=0, digits=2,
    )
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "prediction_time": pred_time,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_pred": y_pred,
    }


def save_training_plots(
    out_dir: str,
    history: dict,
    cm: np.ndarray,
    activity_names: list[str],
    activity_series,
    seq_lengths: list[int],
) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {}

    # Accuracy
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history.get("accuracy", []), label="Training Accuracy", color="#2563eb", linewidth=2.2)
    ax.plot(history.get("val_accuracy", []), label="Validation Accuracy", color="#f97316", linewidth=2.2)
    ax.set_title("Training vs Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.grid(True, alpha=0.25)
    ax.legend()
    p = os.path.join(out_dir, "accuracy_graph.png")
    fig.tight_layout()
    fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths["accuracy_graph"] = p

    # Loss
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history.get("loss", []), label="Training Loss", color="#2563eb", linewidth=2.2)
    ax.plot(history.get("val_loss", []), label="Validation Loss", color="#f97316", linewidth=2.2)
    ax.set_title("Training vs Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    p = os.path.join(out_dir, "loss_graph.png")
    fig.tight_layout()
    fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths["loss_graph"] = p

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=False, cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    # tick labels if not too many
    if len(activity_names) <= 16:
        ax.set_xticklabels(activity_names, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(activity_names, rotation=0, fontsize=7)
    p = os.path.join(out_dir, "confusion_matrix.png")
    fig.tight_layout()
    fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths["confusion_matrix"] = p

    # Activity distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    counts = activity_series.value_counts().head(20)
    ax.barh(counts.index.astype(str)[::-1], counts.values[::-1], color="#2563eb")
    ax.set_title("Activity Distribution")
    ax.set_xlabel("Count")
    p = os.path.join(out_dir, "activity_distribution.png")
    fig.tight_layout()
    fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths["activity_distribution"] = p

    # Sequence length distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(seq_lengths, bins=min(30, max(5, len(set(seq_lengths)))), color="#0ea5e9", edgecolor="white")
    ax.set_title("Sequence Length Distribution")
    ax.set_xlabel("Prefix length")
    ax.set_ylabel("Frequency")
    p = os.path.join(out_dir, "sequence_length_distribution.png")
    fig.tight_layout()
    fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths["sequence_length_distribution"] = p

    return paths


def write_text_report(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_json(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def recommend_model(results: list[dict]) -> dict:
    """Pick best model by accuracy then F1 then lowest loss."""
    if not results:
        return {"model_type": "LSTM", "reason": ["No comparison results available"]}

    def key(r):
        return (
            float(r.get("accuracy", 0)),
            float(r.get("f1", 0)),
            -float(r.get("val_loss", 9e9)),
        )

    best = max(results, key=key)
    reasons = []
    if best["model_type"] == max(results, key=lambda r: r.get("accuracy", 0))["model_type"]:
        reasons.append("Highest Accuracy")
    if best["model_type"] == max(results, key=lambda r: r.get("f1", 0))["model_type"]:
        reasons.append("Highest F1 Score")
    if best["model_type"] == min(results, key=lambda r: r.get("val_loss", 9e9))["model_type"]:
        reasons.append("Lowest Validation Loss")
    if not reasons:
        reasons.append("Best overall weighted score")
    return {"model_type": best["model_type"], "reason": reasons, "metrics": best}
