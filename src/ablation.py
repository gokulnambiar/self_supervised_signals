from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from src.downstream_models import predict_anomaly_scores, sample_limited_labels, train_logistic_regression
from src.evaluation import compute_binary_metrics
from src.ssl_model import MaskedConvAutoencoder
from src.ssl_training import extract_embeddings, train_ssl_model


def run_mask_ratio_ablation(
    config: dict,
    ssl_windows: dict[str, object],
    downstream_windows: dict[str, object],
    downstream_labels: dict[str, object],
    device: torch.device,
    output_dir: Path,
) -> pd.DataFrame:
    ablation_dir = output_dir / "mask_ratio_ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)

    model_config = config["ssl_model"]
    training_config = dict(config["ssl_training"])
    training_config["epochs"] = int(config["ablation"]["epochs"])

    input_dim = ssl_windows["train"].shape[2]
    window_size = ssl_windows["train"].shape[1]
    label_fraction = float(config["ablation"]["label_fraction"])
    threshold = float(config["downstream"]["threshold"])
    batch_size = int(training_config["batch_size"])

    results: list[dict[str, float]] = []
    for mask_ratio in config["ablation"]["mask_ratios"]:
        training_config["mask_ratio"] = float(mask_ratio)
        run_name = f"mask_{int(round(mask_ratio * 100)):02d}"

        model = MaskedConvAutoencoder(
            input_dim=input_dim,
            window_size=window_size,
            hidden_channels=int(model_config["hidden_channels"]),
            embedding_dim=int(model_config["embedding_dim"]),
            dropout=float(model_config["dropout"]),
        ).to(device)

        train_ssl_model(
            model=model,
            train_windows=ssl_windows["train"],
            val_windows=ssl_windows["val"],
            training_config=training_config,
            device=device,
            output_dir=ablation_dir,
            artifact_name=run_name,
        )

        train_embeddings = extract_embeddings(model, downstream_windows["train"], batch_size, device)
        val_embeddings = extract_embeddings(model, downstream_windows["val"], batch_size, device)
        test_embeddings = extract_embeddings(model, downstream_windows["test"], batch_size, device)

        sampled_indices = sample_limited_labels(
            downstream_labels["train"],
            label_fraction,
            int(config["seed"]) + int(round(mask_ratio * 1000)),
        )
        classifier = train_logistic_regression(
            train_embeddings[sampled_indices],
            downstream_labels["train"][sampled_indices],
            int(config["seed"]),
        )

        val_scores = predict_anomaly_scores(classifier, val_embeddings)
        test_scores = predict_anomaly_scores(classifier, test_embeddings)
        val_metrics = compute_binary_metrics(downstream_labels["val"], val_scores, threshold)
        test_metrics = compute_binary_metrics(downstream_labels["test"], test_scores, threshold)

        results.append(
            {
                "mask_ratio": float(mask_ratio),
                "label_fraction": label_fraction,
                "val_f1": val_metrics["f1"],
                "val_pr_auc": val_metrics["pr_auc"],
                "test_f1": test_metrics["f1"],
                "test_pr_auc": test_metrics["pr_auc"],
            }
        )

    results_df = pd.DataFrame(results).sort_values("mask_ratio")
    results_df.to_csv(ablation_dir / "mask_ratio_metrics.csv", index=False)
    return results_df
