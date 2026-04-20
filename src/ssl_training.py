from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class WindowTensorDataset(Dataset):
    def __init__(self, windows: np.ndarray) -> None:
        self.windows = torch.from_numpy(windows.astype(np.float32))

    def __len__(self) -> int:
        return int(self.windows.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.windows[index]


def mask_batch(batch: torch.Tensor, mask_ratio: float) -> tuple[torch.Tensor, torch.Tensor]:
    mask = torch.rand(batch.size(0), batch.size(1), device=batch.device) < mask_ratio
    missing_mask = ~mask.any(dim=1)
    if missing_mask.any():
        replacement_steps = torch.randint(batch.size(1), (int(missing_mask.sum().item()),), device=batch.device)
        mask[missing_mask, replacement_steps] = True

    corrupted = batch.clone()
    corrupted[mask.unsqueeze(-1).expand_as(corrupted)] = 0.0
    return corrupted, mask


def masked_mse_loss(reconstruction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.unsqueeze(-1).float()
    squared_error = (reconstruction - target) ** 2
    return (squared_error * mask).sum() / mask.sum().clamp_min(1.0)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    mask_ratio: float,
    device: torch.device,
) -> float:
    losses: list[float] = []
    is_training = optimizer is not None
    model.train(is_training)

    for batch in loader:
        batch = batch.to(device)
        corrupted, mask = mask_batch(batch, mask_ratio)

        if is_training:
            optimizer.zero_grad()

        reconstruction, _ = model(corrupted)
        loss = masked_mse_loss(reconstruction, batch, mask)

        if is_training:
            loss.backward()
            optimizer.step()

        losses.append(float(loss.detach().cpu().item()))

    return float(np.mean(losses)) if losses else 0.0


def train_ssl_model(
    model: nn.Module,
    train_windows: np.ndarray,
    val_windows: np.ndarray,
    training_config: dict,
    device: torch.device,
    output_dir: Path,
    artifact_name: str,
) -> pd.DataFrame:
    if len(train_windows) == 0 or len(val_windows) == 0:
        raise ValueError("SSL training requires non-empty train and validation windows.")

    train_loader = DataLoader(
        WindowTensorDataset(train_windows),
        batch_size=int(training_config["batch_size"]),
        shuffle=True,
    )
    val_loader = DataLoader(
        WindowTensorDataset(val_windows),
        batch_size=int(training_config["batch_size"]),
        shuffle=False,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )

    best_state = deepcopy(model.state_dict())
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, int(training_config["epochs"]) + 1):
        train_loss = _run_epoch(model, train_loader, optimizer, float(training_config["mask_ratio"]), device)
        with torch.no_grad():
            val_loss = _run_epoch(model, val_loader, None, float(training_config["mask_ratio"]), device)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= int(training_config["patience"]):
            break

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), output_dir / f"{artifact_name}.pt")

    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / f"{artifact_name}_history.csv", index=False)
    return history_df


def extract_embeddings(
    model: nn.Module,
    windows: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    if len(windows) == 0:
        return np.empty((0, 0), dtype=np.float32)

    loader = DataLoader(WindowTensorDataset(windows), batch_size=batch_size, shuffle=False)
    embeddings: list[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            embedding = model.encode(batch)
            embeddings.append(embedding.cpu().numpy().astype(np.float32))

    return np.concatenate(embeddings, axis=0)


def reconstruct_example(
    model: nn.Module,
    window: np.ndarray,
    mask_ratio: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        batch = torch.from_numpy(window.astype(np.float32)).to(device)
        corrupted, mask = mask_batch(batch, mask_ratio)
        reconstruction, _ = model(corrupted)

    return (
        batch.cpu().numpy(),
        corrupted.cpu().numpy(),
        reconstruction.cpu().numpy(),
        mask.cpu().numpy(),
    )
