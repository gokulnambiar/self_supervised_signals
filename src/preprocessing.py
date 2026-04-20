from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_standardizer(series_by_channel: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    stacked_train = np.concatenate([splits["train"] for splits in series_by_channel.values()], axis=0)
    scaler = StandardScaler()
    scaler.fit(stacked_train)
    scale = scaler.scale_.astype(np.float32)
    scale[scale < 1e-6] = 1.0
    return {"mean": scaler.mean_.astype(np.float32), "scale": scale}


def apply_standardizer(
    series_by_channel: dict[str, dict[str, np.ndarray]],
    stats: dict[str, np.ndarray],
) -> dict[str, dict[str, np.ndarray]]:
    normalized: dict[str, dict[str, np.ndarray]] = {}
    mean = stats["mean"]
    scale = stats["scale"]

    for channel, splits in series_by_channel.items():
        normalized[channel] = {}
        for split_name, values in splits.items():
            normalized[channel][split_name] = ((values - mean) / scale).astype(np.float32)

    return normalized


def denormalize_windows(windows: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    return (windows * stats["scale"]) + stats["mean"]


def save_standardizer(stats: dict[str, np.ndarray], destination: Path) -> None:
    np.savez(destination, mean=stats["mean"], scale=stats["scale"])
