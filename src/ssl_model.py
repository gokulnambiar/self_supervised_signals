from __future__ import annotations

import torch
from torch import nn


class MaskedConvAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        window_size: int,
        hidden_channels: int,
        embedding_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.window_size = window_size

        self.encoder = nn.Sequential(
            nn.Conv1d(input_dim, hidden_channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.embedding_head = nn.Linear(hidden_channels * window_size, embedding_dim)
        self.decoder_input = nn.Linear(embedding_dim, hidden_channels * window_size)
        self.decoder = nn.Sequential(
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, input_dim, kernel_size=3, padding=1),
        )

    def encode(self, windows: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(windows.transpose(1, 2))
        return self.embedding_head(hidden.flatten(start_dim=1))

    def decode(self, embedding: torch.Tensor) -> torch.Tensor:
        hidden = self.decoder_input(embedding).view(-1, self.hidden_channels, self.window_size)
        return self.decoder(hidden).transpose(1, 2)

    def forward(self, windows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encode(windows)
        reconstruction = self.decode(embedding)
        return reconstruction, embedding
