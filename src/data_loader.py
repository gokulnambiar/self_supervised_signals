from __future__ import annotations

from pathlib import Path

import numpy as np


def verify_dataset(
    data_dir: str | Path,
    train_file: str,
    test_file: str,
    label_file: str,
) -> None:
    data_dir = Path(data_dir)
    missing_paths = []

    for filename in (train_file, test_file, label_file):
        file_path = data_dir / filename
        if not file_path.exists():
            missing_paths.append(str(file_path))

    if missing_paths:
        joined = "\n".join(missing_paths)
        raise FileNotFoundError(
            "Dataset files are missing. Run `python data/download_msl.py` first.\n"
            f"Missing paths:\n{joined}"
        )


def load_msl_series(
    data_dir: str | Path,
    series_id: str,
    train_file: str,
    test_file: str,
) -> dict[str, dict[str, np.ndarray]]:
    data_dir = Path(data_dir)
    return {
        series_id: {
            "train": np.load(data_dir / train_file).astype(np.float32),
            "test": np.load(data_dir / test_file).astype(np.float32),
        }
    }


def load_test_labels(data_dir: str | Path, label_file: str) -> np.ndarray:
    return np.load(Path(data_dir) / label_file).astype(np.int64).reshape(-1)


def labels_to_intervals(labels: np.ndarray) -> list[tuple[int, int]]:
    padded = np.pad(labels.astype(np.int64), (1, 1))
    transitions = np.diff(padded)
    starts = np.where(transitions == 1)[0]
    ends = np.where(transitions == -1)[0] - 1
    return [(int(start), int(end)) for start, end in zip(starts, ends, strict=False)]
