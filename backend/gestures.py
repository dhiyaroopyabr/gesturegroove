"""Landmark preprocessing and custom classifier helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "models" / "gesture_rf.joblib"
FEATURE_COUNT = 63


def normalize_landmarks(points: Sequence[Sequence[float]]) -> list[float]:
    """Translate wrist to origin and scale by the hand's largest extent."""
    arr = np.asarray(points, dtype=np.float32)
    if arr.shape != (21, 3) or not np.isfinite(arr).all():
        raise ValueError("landmarks must contain 21 finite [x, y, z] points")
    arr = arr - arr[0]
    scale = float(np.max(np.linalg.norm(arr[:, :2], axis=1)))
    if scale < 1e-6:
        raise ValueError("landmarks have no measurable hand span")
    return (arr / scale).reshape(-1).astype(float).tolist()


def load_model():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            return None
    return None


def train_model(csv_path: Path = Path(__file__).resolve().parents[1] / "data" / "datasets" / "gestures.csv") -> dict:
    if not csv_path.exists():
        raise ValueError("No dataset found. Record at least two gesture labels first.")
    rows = np.genfromtxt(csv_path, delimiter=",", dtype=str, skip_header=1)
    if rows.ndim == 1 and rows.size:
        rows = rows.reshape(1, -1)
    if rows.size == 0 or rows.shape[1] != FEATURE_COUNT + 1:
        raise ValueError("Dataset is empty or malformed")
    labels = rows[:, 0]
    X = rows[:, 1:].astype(np.float32)
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Train at least two different gesture labels")
    if int(counts.min()) < 2:
        raise ValueError("Each gesture needs at least two samples")
    test_count = max(len(classes), int(np.ceil(0.25 * len(rows))))
    test_count = min(test_count, len(rows) - len(classes))
    stratify = labels if counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=test_count, random_state=42,
        stratify=stratify
    )
    model = RandomForestClassifier(n_estimators=240, class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    score = accuracy_score(y_test, model.predict(X_test))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return {"accuracy": round(float(score), 4), "samples": int(len(rows)),
            "classes": classes.tolist(), "report": classification_report(y_test, model.predict(X_test), output_dict=True, zero_division=0)}
