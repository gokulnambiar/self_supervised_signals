from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def create_rolling_windows(series: np.ndarray, window_size: int, stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if series.shape[0] < window_size:
        feature_dim = series.shape[1]
        empty_windows = np.empty((0, window_size, feature_dim), dtype=np.float32)
        empty_index = np.empty((0,), dtype=np.int32)
        return empty_windows, empty_index, empty_index

    starts = np.arange(0, series.shape[0] - window_size + 1, stride, dtype=np.int32)
    ends = starts + window_size - 1
    windows = np.stack([series[start : start + window_size] for start in starts]).astype(np.float32)
    return windows, starts, ends


def _empty_metadata() -> pd.DataFrame:
    return pd.DataFrame(columns=["channel_id", "source_split", "split", "start_idx", "end_idx", "label"])


def _label_windows(starts: np.ndarray, ends: np.ndarray, intervals: list[tuple[int, int]]) -> np.ndarray:
    labels = np.zeros(len(starts), dtype=np.int64)
    for interval_start, interval_end in intervals:
        overlaps = (starts <= interval_end) & (ends >= interval_start)
        labels[overlaps] = 1
    return labels


def _concatenate(parts: list[np.ndarray], window_size: int, feature_dim: int) -> np.ndarray:
    if not parts:
        return np.empty((0, window_size, feature_dim), dtype=np.float32)
    return np.concatenate(parts, axis=0).astype(np.float32)


def build_ssl_splits(
    series_by_channel: dict[str, dict[str, np.ndarray]],
    window_size: int,
    stride: int,
    pretrain_train_fraction: float,
) -> tuple[dict[str, np.ndarray], dict[str, pd.DataFrame]]:
    first_channel = next(iter(series_by_channel.values()))
    feature_dim = first_channel["train"].shape[1]

    windows_by_split: dict[str, list[np.ndarray]] = {"train": [], "val": []}
    metadata_frames: dict[str, list[pd.DataFrame]] = {"train": [], "val": []}

    for channel, splits in series_by_channel.items():
        train_values = splits["train"]
        cutoff = int(train_values.shape[0] * pretrain_train_fraction)
        partitions = {
            "train": (train_values[:cutoff], 0),
            "val": (train_values[cutoff:], cutoff),
        }

        for split_name, (segment, offset) in partitions.items():
            windows, starts, ends = create_rolling_windows(segment, window_size, stride)
            if len(windows) == 0:
                continue
            windows_by_split[split_name].append(windows)
            metadata_frames[split_name].append(
                pd.DataFrame(
                    {
                        "channel_id": channel,
                        "source_split": "train",
                        "split": split_name,
                        "start_idx": starts + offset,
                        "end_idx": ends + offset,
                        "label": 0,
                    }
                )
            )

    ssl_windows = {
        split_name: _concatenate(parts, window_size, feature_dim)
        for split_name, parts in windows_by_split.items()
    }
    ssl_metadata = {
        split_name: pd.concat(frames, ignore_index=True) if frames else _empty_metadata()
        for split_name, frames in metadata_frames.items()
    }
    return ssl_windows, ssl_metadata


def build_downstream_splits(
    series_by_channel: dict[str, dict[str, np.ndarray]],
    anomaly_intervals: dict[str, list[tuple[int, int]]],
    window_size: int,
    stride: int,
    downstream_train_fraction: float,
    downstream_val_fraction: float,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, pd.DataFrame]]:
    first_channel = next(iter(series_by_channel.values()))
    feature_dim = first_channel["test"].shape[1]

    windows_by_split: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    labels_by_split: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    metadata_frames: dict[str, list[pd.DataFrame]] = {"train": [], "val": [], "test": []}

    for channel, splits in series_by_channel.items():
        test_values = splits["test"]
        windows, starts, ends = create_rolling_windows(test_values, window_size, stride)
        if len(windows) == 0:
            continue

        labels = _label_windows(starts, ends, anomaly_intervals[channel])
        train_cutoff = int(test_values.shape[0] * downstream_train_fraction)
        val_cutoff = int(test_values.shape[0] * (downstream_train_fraction + downstream_val_fraction))

        split_names = np.full(len(ends), "test", dtype=object)
        split_names[ends < train_cutoff] = "train"
        split_names[(ends >= train_cutoff) & (ends < val_cutoff)] = "val"

        for split_name in ("train", "val", "test"):
            mask = split_names == split_name
            if not np.any(mask):
                continue
            windows_by_split[split_name].append(windows[mask])
            labels_by_split[split_name].append(labels[mask])
            metadata_frames[split_name].append(
                pd.DataFrame(
                    {
                        "channel_id": channel,
                        "source_split": "test",
                        "split": split_name,
                        "start_idx": starts[mask],
                        "end_idx": ends[mask],
                        "label": labels[mask],
                    }
                )
            )

    downstream_windows = {
        split_name: _concatenate(parts, window_size, feature_dim)
        for split_name, parts in windows_by_split.items()
    }
    downstream_labels = {
        split_name: np.concatenate(parts, axis=0).astype(np.int64)
        if parts
        else np.empty((0,), dtype=np.int64)
        for split_name, parts in labels_by_split.items()
    }
    downstream_metadata = {
        split_name: pd.concat(frames, ignore_index=True) if frames else _empty_metadata()
        for split_name, frames in metadata_frames.items()
    }

    return downstream_windows, downstream_labels, downstream_metadata


def summarize_split(metadata_by_split: dict[str, pd.DataFrame]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for split_name, metadata in metadata_by_split.items():
        if metadata.empty:
            records.append({"split": split_name, "num_windows": 0, "anomaly_rate": 0.0})
            continue
        records.append(
            {
                "split": split_name,
                "num_windows": int(len(metadata)),
                "anomaly_rate": float(metadata["label"].mean()),
            }
        )
    return pd.DataFrame(records)
