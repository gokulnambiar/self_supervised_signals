from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.ablation import run_mask_ratio_ablation
from src.config import create_run_directory, load_config, save_config_snapshot
from src.data_loader import labels_to_intervals, load_msl_series, load_test_labels, verify_dataset
from src.downstream_models import (
    build_raw_summary_features,
    predict_anomaly_scores,
    sample_limited_labels,
    train_logistic_regression,
)
from src.evaluation import compute_binary_metrics, metrics_dataframe
from src.preprocessing import apply_standardizer, denormalize_windows, fit_standardizer, save_standardizer
from src.ssl_model import MaskedConvAutoencoder
from src.ssl_training import extract_embeddings, reconstruct_example, train_ssl_model
from src.visualization import (
    plot_ablation,
    plot_anomaly_timeline,
    plot_embedding_projection,
    plot_performance_comparison,
    plot_reconstruction_example,
)
from src.windowing import build_downstream_splits, build_ssl_splits, summarize_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Self-supervised telemetry anomaly detection pipeline.")
    default_config = Path(__file__).resolve().parents[1] / "configs" / "msl.yaml"
    parser.add_argument("--config", default=str(default_config), help="Path to the YAML config file.")
    parser.add_argument("--seed", type=int, default=None, help="Override the random seed from the config.")
    parser.add_argument("--run-name", default=None, help="Override the auto-generated run directory name.")
    return parser.parse_args()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def format_fraction_tag(fraction: float) -> str:
    return f"{int(round(fraction * 100)):02d}pct"


def save_metadata(metadata_by_split: dict[str, pd.DataFrame], output_dir: Path, prefix: str) -> None:
    for split_name, metadata in metadata_by_split.items():
        metadata.to_csv(output_dir / f"{prefix}_{split_name}_metadata.csv", index=False)


def select_example_window(
    windows: np.ndarray,
    metadata: pd.DataFrame,
    channel_id: str,
) -> np.ndarray:
    channel_mask = metadata["channel_id"].to_numpy() == channel_id
    anomaly_mask = metadata["label"].to_numpy() == 1
    candidate_positions = np.flatnonzero(channel_mask & anomaly_mask)
    if len(candidate_positions) == 0:
        candidate_positions = np.flatnonzero(channel_mask)
    if len(candidate_positions) == 0:
        candidate_positions = np.array([0])
    index = int(candidate_positions[0])
    return windows[index : index + 1]


def save_feature_bundle(
    output_path: Path,
    train_features: np.ndarray,
    val_features: np.ndarray,
    test_features: np.ndarray,
    labels: dict[str, np.ndarray],
) -> None:
    np.savez(
        output_path,
        train=train_features,
        val=val_features,
        test=test_features,
        train_labels=labels["train"],
        val_labels=labels["val"],
        test_labels=labels["test"],
    )


def create_run_summary(
    metrics: pd.DataFrame,
    ablation_results: pd.DataFrame,
    config: dict,
    run_dir: Path,
) -> pd.DataFrame:
    test_metrics = metrics[metrics["split"] == "test"].copy()
    best_f1_row = test_metrics.sort_values("f1", ascending=False).iloc[0]
    best_pr_auc_row = test_metrics.sort_values("pr_auc", ascending=False).iloc[0]

    summary = {
        "run_name": run_dir.name,
        "seed": int(config["seed"]),
        "best_test_f1_representation": str(best_f1_row["representation"]),
        "best_test_f1_label_fraction": float(best_f1_row["label_fraction"]),
        "best_test_f1": float(best_f1_row["f1"]),
        "best_test_pr_auc_representation": str(best_pr_auc_row["representation"]),
        "best_test_pr_auc_label_fraction": float(best_pr_auc_row["label_fraction"]),
        "best_test_pr_auc": float(best_pr_auc_row["pr_auc"]),
    }

    for label_fraction in sorted(test_metrics["label_fraction"].unique()):
        fraction_rows = test_metrics[test_metrics["label_fraction"] == label_fraction]
        fraction_tag = f"{int(round(float(label_fraction) * 100)):02d}pct"
        for representation in ("raw_features", "ssl_embeddings"):
            row = fraction_rows[fraction_rows["representation"] == representation].iloc[0]
            representation_tag = "raw" if representation == "raw_features" else "ssl"
            summary[f"{representation_tag}_test_f1_{fraction_tag}"] = float(row["f1"])
            summary[f"{representation_tag}_test_pr_auc_{fraction_tag}"] = float(row["pr_auc"])
            summary[f"{representation_tag}_test_roc_auc_{fraction_tag}"] = float(row["roc_auc"])

    best_mask_row = ablation_results.sort_values("test_pr_auc", ascending=False).iloc[0]
    summary["best_mask_ratio_by_pr_auc"] = float(best_mask_row["mask_ratio"])
    summary["best_mask_ratio_test_pr_auc"] = float(best_mask_row["test_pr_auc"])
    summary["best_mask_ratio_test_f1"] = float(best_mask_row["test_f1"])
    return pd.DataFrame([summary])


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = int(args.seed)
    if args.run_name:
        config.setdefault("outputs", {})
        config["outputs"]["run_name"] = str(args.run_name)
    set_global_seed(int(config["seed"]))

    run_dir, subdirs = create_run_directory(config)
    save_config_snapshot(config, run_dir / "config_snapshot.yaml")

    verify_dataset(
        config["dataset"]["data_dir"],
        config["dataset"]["train_file"],
        config["dataset"]["test_file"],
        config["dataset"]["label_file"],
    )

    series_id = str(config["dataset"]["series_id"])
    series_by_channel = load_msl_series(
        config["dataset"]["data_dir"],
        series_id,
        config["dataset"]["train_file"],
        config["dataset"]["test_file"],
    )
    test_labels = load_test_labels(config["dataset"]["data_dir"], config["dataset"]["label_file"])
    anomaly_intervals = {series_id: labels_to_intervals(test_labels)}
    np.save(subdirs["artifacts"] / "test_labels.npy", test_labels)

    standardizer = fit_standardizer(series_by_channel)
    save_standardizer(standardizer, subdirs["artifacts"] / "standardizer_stats.npz")
    normalized_series = apply_standardizer(series_by_channel, standardizer)

    window_config = config["windowing"]
    ssl_windows, ssl_metadata = build_ssl_splits(
        normalized_series,
        int(window_config["window_size"]),
        int(window_config["stride"]),
        float(window_config["pretrain_train_fraction"]),
    )
    downstream_windows, downstream_labels, downstream_metadata = build_downstream_splits(
        normalized_series,
        anomaly_intervals,
        int(window_config["window_size"]),
        int(window_config["stride"]),
        float(window_config["downstream_train_fraction"]),
        float(window_config["downstream_val_fraction"]),
    )

    save_metadata(ssl_metadata, subdirs["artifacts"], "ssl")
    save_metadata(downstream_metadata, subdirs["artifacts"], "downstream")
    summarize_split(ssl_metadata).to_csv(subdirs["metrics"] / "ssl_split_summary.csv", index=False)
    summarize_split(downstream_metadata).to_csv(subdirs["metrics"] / "downstream_split_summary.csv", index=False)

    for split_name in ("train", "test"):
        if len(np.unique(downstream_labels[split_name])) < 2:
            raise ValueError(
                f"Downstream {split_name} split does not contain both classes. "
                "Adjust the selected channels or downstream split boundaries."
            )

    device = torch.device(str(config["device"]))
    input_dim = ssl_windows["train"].shape[2]
    window_size = ssl_windows["train"].shape[1]
    model = MaskedConvAutoencoder(
        input_dim=input_dim,
        window_size=window_size,
        hidden_channels=int(config["ssl_model"]["hidden_channels"]),
        embedding_dim=int(config["ssl_model"]["embedding_dim"]),
        dropout=float(config["ssl_model"]["dropout"]),
    ).to(device)

    ssl_history = train_ssl_model(
        model=model,
        train_windows=ssl_windows["train"],
        val_windows=ssl_windows["val"],
        training_config=config["ssl_training"],
        device=device,
        output_dir=subdirs["artifacts"],
        artifact_name="ssl_model",
    )
    ssl_history.to_csv(subdirs["metrics"] / "ssl_training_history.csv", index=False)

    batch_size = int(config["ssl_training"]["batch_size"])
    pretrain_embeddings = {
        split_name: extract_embeddings(model, ssl_windows[split_name], batch_size, device)
        for split_name in ("train", "val")
    }
    downstream_embeddings = {
        split_name: extract_embeddings(model, downstream_windows[split_name], batch_size, device)
        for split_name in ("train", "val", "test")
    }
    raw_features = {
        split_name: build_raw_summary_features(downstream_windows[split_name])
        for split_name in ("train", "val", "test")
    }

    np.savez(
        subdirs["embeddings"] / "ssl_embeddings.npz",
        pretrain_train=pretrain_embeddings["train"],
        pretrain_val=pretrain_embeddings["val"],
        downstream_train=downstream_embeddings["train"],
        downstream_val=downstream_embeddings["val"],
        downstream_test=downstream_embeddings["test"],
        downstream_train_labels=downstream_labels["train"],
        downstream_val_labels=downstream_labels["val"],
        downstream_test_labels=downstream_labels["test"],
    )
    save_feature_bundle(
        subdirs["embeddings"] / "raw_summary_features.npz",
        raw_features["train"],
        raw_features["val"],
        raw_features["test"],
        downstream_labels,
    )

    threshold = float(config["downstream"]["threshold"])
    representations = {
        "raw_features": raw_features,
        "ssl_embeddings": downstream_embeddings,
    }
    prediction_lookup: dict[tuple[str, str, str], pd.DataFrame] = {}
    metric_rows: list[dict[str, float]] = []

    for fraction in config["downstream"]["labeled_fractions"]:
        fraction = float(fraction)
        fraction_tag = format_fraction_tag(fraction)
        sampled_indices = sample_limited_labels(downstream_labels["train"], fraction, int(config["seed"]))
        labeled_subset = downstream_metadata["train"].iloc[sampled_indices].copy()
        labeled_subset.to_csv(subdirs["predictions"] / f"{fraction_tag}_labeled_subset.csv", index=False)

        for representation_name, feature_map in representations.items():
            classifier = train_logistic_regression(
                feature_map["train"][sampled_indices],
                downstream_labels["train"][sampled_indices],
                int(config["seed"]),
            )

            for split_name in ("val", "test"):
                scores = predict_anomaly_scores(classifier, feature_map[split_name])
                predictions = downstream_metadata[split_name].copy()
                predictions["score"] = scores
                predictions["representation"] = representation_name
                predictions["label_fraction"] = fraction
                predictions.to_csv(
                    subdirs["predictions"] / f"{representation_name}_{fraction_tag}_{split_name}.csv",
                    index=False,
                )
                prediction_lookup[(representation_name, fraction_tag, split_name)] = predictions

                metrics = compute_binary_metrics(downstream_labels[split_name], scores, threshold)
                metric_rows.append(
                    {
                        "representation": representation_name,
                        "label_fraction": fraction,
                        "split": split_name,
                        "labeled_samples": int(len(sampled_indices)),
                        "positive_labeled_samples": int(downstream_labels["train"][sampled_indices].sum()),
                        **metrics,
                    }
                )

    metrics = metrics_dataframe(metric_rows).sort_values(["split", "label_fraction", "representation"])
    metrics.to_csv(subdirs["metrics"] / "limited_label_metrics.csv", index=False)
    metrics[metrics["split"] == "test"].to_csv(subdirs["metrics"] / "test_comparison.csv", index=False)
    metrics[metrics["split"] == "val"].to_csv(subdirs["metrics"] / "val_comparison.csv", index=False)
    plot_performance_comparison(metrics, subdirs["plots"] / "limited_label_comparison.png")

    primary_channel = str(config["dataset"]["primary_plot_channel"])
    timeline_fraction_tag = format_fraction_tag(float(config["visualization"]["timeline_fraction"]))
    raw_timeline = prediction_lookup[("raw_features", timeline_fraction_tag, "test")]
    ssl_timeline = prediction_lookup[("ssl_embeddings", timeline_fraction_tag, "test")]
    timeline = (
        raw_timeline[raw_timeline["channel_id"] == primary_channel][["end_idx", "score"]]
        .rename(columns={"score": "raw_score"})
        .merge(
            ssl_timeline[ssl_timeline["channel_id"] == primary_channel][["end_idx", "score"]].rename(
                columns={"score": "ssl_score"}
            ),
            on="end_idx",
            how="inner",
        )
        .sort_values("end_idx")
    )
    timeline.to_csv(subdirs["predictions"] / f"{primary_channel}_{timeline_fraction_tag}_timeline.csv", index=False)
    plot_anomaly_timeline(
        timeline,
        anomaly_intervals[primary_channel],
        subdirs["plots"] / f"{primary_channel}_{timeline_fraction_tag}_timeline.png",
        title=f"{primary_channel} anomaly scores at {timeline_fraction_tag}",
    )

    plot_embedding_projection(
        downstream_embeddings["test"],
        downstream_labels["test"],
        subdirs["plots"] / "embedding_projection.png",
        title="PCA projection of SSL embeddings",
        max_points=int(config["visualization"]["max_projection_points"]),
    )

    example_window = select_example_window(
        downstream_windows["test"],
        downstream_metadata["test"],
        primary_channel,
    )
    original, corrupted, reconstruction, mask = reconstruct_example(
        model,
        example_window,
        float(config["ssl_training"]["mask_ratio"]),
        device,
    )
    plot_reconstruction_example(
        denormalize_windows(original, standardizer)[0],
        denormalize_windows(corrupted, standardizer)[0],
        denormalize_windows(reconstruction, standardizer)[0],
        mask[0],
        subdirs["plots"] / "reconstruction_example.png",
        feature_index=int(config["visualization"]["reconstruction_feature_index"]),
    )

    ablation_results = run_mask_ratio_ablation(
        config=config,
        ssl_windows=ssl_windows,
        downstream_windows=downstream_windows,
        downstream_labels=downstream_labels,
        device=device,
        output_dir=subdirs["artifacts"],
    )
    ablation_results.to_csv(subdirs["metrics"] / "mask_ratio_ablation.csv", index=False)
    plot_ablation(ablation_results, subdirs["plots"] / "mask_ratio_ablation.png")

    run_summary = create_run_summary(metrics, ablation_results, config, run_dir)
    run_summary.to_csv(subdirs["metrics"] / "run_summary.csv", index=False)

    best_test_row = metrics[metrics["split"] == "test"].sort_values("f1", ascending=False).iloc[0]
    print(f"Run directory: {run_dir}")
    print(
        "Best test F1: "
        f"{best_test_row['representation']} at {best_test_row['label_fraction']:.0%} labels = {best_test_row['f1']:.3f}"
    )


if __name__ == "__main__":
    main()
