from __future__ import annotations

import os
from pathlib import Path
import subprocess

matplotlib_dir = Path(__file__).resolve().parents[1] / "outputs" / ".matplotlib"
matplotlib_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_dir))

_original_check_output = subprocess.check_output


def _safe_check_output(command, *args, **kwargs):
    if isinstance(command, (list, tuple)) and command and command[0] == "fc-list":
        return b""
    return _original_check_output(command, *args, **kwargs)


subprocess.check_output = _safe_check_output

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

subprocess.check_output = _original_check_output


def plot_anomaly_timeline(
    timeline: pd.DataFrame,
    anomaly_intervals: list[tuple[int, int]],
    output_path: Path,
    title: str,
) -> None:
    if timeline.empty:
        return

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    series_map = {
        "Raw summary feature score": timeline["raw_score"].to_numpy(),
        "SSL embedding score": timeline["ssl_score"].to_numpy(),
    }

    for axis, (label, values) in zip(axes, series_map.items(), strict=False):
        axis.plot(timeline["end_idx"], values, linewidth=1.5, color="#0b5d7a")
        for interval_start, interval_end in anomaly_intervals:
            axis.axvspan(interval_start, interval_end, color="#d1495b", alpha=0.18)
        axis.set_ylabel("Score")
        axis.set_title(label)

    axes[-1].set_xlabel("Telemetry timestep")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_performance_comparison(metrics: pd.DataFrame, output_path: Path) -> None:
    test_metrics = metrics[metrics["split"] == "test"].copy()
    if test_metrics.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for representation, frame in test_metrics.groupby("representation"):
        ordered = frame.sort_values("label_fraction")
        label = "SSL embeddings" if representation == "ssl_embeddings" else "Raw summary features"
        axes[0].plot(ordered["label_fraction"], ordered["f1"], marker="o", linewidth=2, label=label)
        axes[1].plot(ordered["label_fraction"], ordered["pr_auc"], marker="o", linewidth=2, label=label)

    axes[0].set_title("Test F1 vs. labeled fraction")
    axes[0].set_xlabel("Labeled fraction")
    axes[0].set_ylabel("F1")
    axes[1].set_title("Test PR-AUC vs. labeled fraction")
    axes[1].set_xlabel("Labeled fraction")
    axes[1].set_ylabel("PR-AUC")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_embedding_projection(
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    title: str,
    max_points: int,
) -> None:
    if len(embeddings) == 0:
        return

    if len(embeddings) > max_points:
        rng = np.random.default_rng(42)
        indices = rng.choice(len(embeddings), size=max_points, replace=False)
        embeddings = embeddings[indices]
        labels = labels[indices]

    projection = PCA(n_components=2).fit_transform(embeddings)

    fig, axis = plt.subplots(figsize=(7, 6))
    normal_mask = labels == 0
    anomaly_mask = labels == 1
    axis.scatter(
        projection[normal_mask, 0],
        projection[normal_mask, 1],
        s=12,
        alpha=0.5,
        label="Normal",
        color="#0b5d7a",
    )
    axis.scatter(
        projection[anomaly_mask, 0],
        projection[anomaly_mask, 1],
        s=18,
        alpha=0.8,
        label="Anomaly",
        color="#d1495b",
    )
    axis.set_title(title)
    axis.set_xlabel("PC 1")
    axis.set_ylabel("PC 2")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_reconstruction_example(
    original: np.ndarray,
    corrupted: np.ndarray,
    reconstruction: np.ndarray,
    mask: np.ndarray,
    output_path: Path,
    feature_index: int,
) -> None:
    timesteps = np.arange(original.shape[0])
    fig, axis = plt.subplots(figsize=(11, 4.5))

    for masked_index in np.where(mask)[0]:
        axis.axvspan(masked_index - 0.5, masked_index + 0.5, color="#d9d9d9", alpha=0.35)

    axis.plot(timesteps, original[:, feature_index], label="Original", linewidth=2, color="#0b5d7a")
    axis.plot(timesteps, corrupted[:, feature_index], label="Masked input", linewidth=1.2, color="#8d99ae")
    axis.plot(timesteps, reconstruction[:, feature_index], label="Reconstruction", linewidth=2, color="#d1495b")
    axis.set_xlabel("Window timestep")
    axis.set_ylabel("Telemetry value")
    axis.set_title("Masked reconstruction example")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_ablation(results: pd.DataFrame, output_path: Path) -> None:
    if results.empty:
        return

    ordered = results.sort_values("mask_ratio")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(ordered["mask_ratio"], ordered["test_f1"], marker="o", linewidth=2, color="#0b5d7a")
    axes[1].plot(ordered["mask_ratio"], ordered["test_pr_auc"], marker="o", linewidth=2, color="#d1495b")
    axes[0].set_title("Ablation: mask ratio vs. test F1")
    axes[1].set_title("Ablation: mask ratio vs. test PR-AUC")
    for axis, metric_name in zip(axes, ("F1", "PR-AUC"), strict=False):
        axis.set_xlabel("Mask ratio")
        axis.set_ylabel(metric_name)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
