"""Dataset loading, column detection, and sequence preprocessing."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical


CASE_HINTS = ["case", "caseid", "case_id", "case id", "ticket", "id"]
ACTIVITY_HINTS = ["activity", "event", "action", "task", "concept:name", "concept_name"]
TIME_HINTS = ["timestamp", "time", "datetime", "complete", "start", "date"]
RESOURCE_HINTS = ["resource", "org:resource", "agent", "user", "worker"]
LIFECYCLE_HINTS = ["lifecycle", "lifecycle:transition", "transition", "state"]


def _norm(name: str) -> str:
    return str(name).strip().lower().replace("_", " ").replace("-", " ")


def detect_columns(columns: list[str]) -> dict[str, str | None]:
    cols = list(columns)
    norms = {_norm(c): c for c in cols}

    def find(hints: list[str]) -> str | None:
        for h in hints:
            for n, original in norms.items():
                if h == n or h in n:
                    return original
        return None

    return {
        "case_id": find(CASE_HINTS),
        "activity": find(ACTIVITY_HINTS),
        "timestamp": find(TIME_HINTS),
        "resource": find(RESOURCE_HINTS),
        "lifecycle": find(LIFECYCLE_HINTS),
    }


def load_dataset(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError("Unsupported file type. Please upload CSV or XLSX.")


def dataset_overview(df: pd.DataFrame, name: str, detected: dict) -> dict[str, Any]:
    case_col = detected.get("case_id")
    act_col = detected.get("activity")
    return {
        "name": name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_names": list(map(str, df.columns)),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_activities": int(df[act_col].nunique()) if act_col and act_col in df.columns else None,
        "unique_cases": int(df[case_col].nunique()) if case_col and case_col in df.columns else None,
        "detected_columns": detected,
        "preview": df.head(10).fillna("").astype(str).to_dict(orient="records"),
    }


def preprocess_event_log(
    df: pd.DataFrame,
    case_col: str,
    activity_col: str,
    timestamp_col: str | None = None,
    max_length: int | None = None,
    test_size: float = 0.2,
    random_seed: int = 42,
    progress_cb=None,
) -> dict[str, Any]:
    """
    Clean log → encode activities → build next-activity sequences → pad → split.
    """

    def step(msg: str, pct: float):
        if progress_cb:
            progress_cb(msg, pct)

    step("Removing rows with missing Case ID / Activity…", 5)
    work = df.copy()
    work = work.dropna(subset=[case_col, activity_col])
    work[case_col] = work[case_col].astype(str)
    work[activity_col] = work[activity_col].astype(str)

    step("Sorting by Case ID and Timestamp…", 15)
    if timestamp_col and timestamp_col in work.columns:
        work[timestamp_col] = pd.to_datetime(work[timestamp_col], errors="coerce")
        work = work.sort_values([case_col, timestamp_col], kind="mergesort")
    else:
        work = work.sort_values([case_col], kind="mergesort")

    step("Label-encoding activities…", 30)
    encoder = LabelEncoder()
    work["_act_id"] = encoder.fit_transform(work[activity_col])
    n_classes = len(encoder.classes_)
    if n_classes < 2:
        raise ValueError("Need at least 2 distinct activities to train a classifier.")

    step("Generating next-activity event sequences…", 50)
    X_raw, y_raw = [], []
    for _, group in work.groupby(case_col, sort=False):
        acts = group["_act_id"].tolist()
        if len(acts) < 2:
            continue
        for i in range(1, len(acts)):
            X_raw.append(acts[:i])
            y_raw.append(acts[i])

    if len(X_raw) < 20:
        raise ValueError(
            f"Not enough sequences to train ({len(X_raw)}). "
            "Upload a richer event log with longer cases."
        )

    step("Computing max sequence length and padding…", 70)
    lengths = [len(s) for s in X_raw]
    if max_length is None or int(max_length) <= 0:
        max_length = int(min(max(lengths), 50))
    else:
        max_length = int(max_length)

    X = pad_sequences(X_raw, maxlen=max_length, padding="pre", truncating="pre")
    y = np.array(y_raw, dtype=np.int32)

    step("Splitting train / test sets…", 85)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_seed, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_seed
        )

    y_train_cat = to_categorical(y_train, num_classes=n_classes)
    y_test_cat = to_categorical(y_test, num_classes=n_classes)

    step("Preprocessing complete.", 100)
    return {
        "encoder": encoder,
        "max_length": max_length,
        "n_classes": n_classes,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_train_cat": y_train_cat,
        "y_test_cat": y_test_cat,
        "seq_lengths": lengths,
        "n_sequences": len(X_raw),
        "activity_names": list(encoder.classes_),
        "raw_activity_series": work[activity_col],
    }
