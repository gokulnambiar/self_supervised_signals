from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_raw_summary_features(windows: np.ndarray) -> np.ndarray:
    means = windows.mean(axis=1)
    stds = windows.std(axis=1)
    mins = windows.min(axis=1)
    maxs = windows.max(axis=1)
    lasts = windows[:, -1, :]
    slopes = (windows[:, -1, :] - windows[:, 0, :]) / max(1, windows.shape[1] - 1)
    return np.concatenate([means, stds, mins, maxs, lasts, slopes], axis=1).astype(np.float32)


def sample_limited_labels(labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    unique_classes = np.unique(labels)
    if len(unique_classes) < 2:
        raise ValueError("The downstream training split must contain both classes.")

    rng = np.random.default_rng(seed)
    sampled_indices: list[np.ndarray] = []
    for class_label in unique_classes:
        class_indices = np.where(labels == class_label)[0]
        target_count = max(1, int(round(len(class_indices) * fraction)))
        target_count = min(target_count, len(class_indices))
        sampled_indices.append(rng.choice(class_indices, size=target_count, replace=False))

    merged = np.concatenate(sampled_indices, axis=0)
    return np.sort(merged.astype(np.int64))


def train_logistic_regression(features: np.ndarray, labels: np.ndarray, seed: int) -> Pipeline:
    classifier = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    classifier.fit(features, labels)
    return classifier


def predict_anomaly_scores(model: Pipeline, features: np.ndarray) -> np.ndarray:
    return model.predict_proba(features)[:, 1].astype(np.float32)
